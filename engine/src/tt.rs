//! Lockless transposition table: 4 entries per 64-byte cluster, key XOR data for tear detection.

use crate::types::Move;
use std::sync::atomic::{AtomicU64, Ordering};

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct TTEntry {
    pub mv: Move,
    pub depth: i32,
    pub bound: u8,
    pub pv: bool,
    pub score: i32,
    pub eval: i32,
}

#[repr(C, align(64))]
struct Cluster {
    e: [(AtomicU64, AtomicU64); 4],
}

pub struct TT {
    table: Vec<Cluster>,
    gen: AtomicU64,
}

#[inline(always)]
fn pack(mv: Move, depth: i32, gen: u8, pv: bool, bound: u8, score: i32, eval: i32) -> u64 {
    let gb = (gen << 3) | ((pv as u8) << 2) | bound;
    (mv.0 as u64)
        | ((depth.clamp(0, 255) as u64) << 16)
        | ((gb as u64) << 24)
        | (((score as i16) as u16 as u64) << 32)
        | (((eval as i16) as u16 as u64) << 48)
}

#[inline(always)]
fn unpack(d: u64) -> (TTEntry, u8) {
    let gb = (d >> 24) as u8;
    (
        TTEntry {
            mv: Move(d as u16),
            depth: ((d >> 16) & 0xFF) as i32,
            bound: gb & 3,
            pv: gb & 4 != 0,
            score: ((d >> 32) as u16) as i16 as i32,
            eval: ((d >> 48) as u16) as i16 as i32,
        },
        gb >> 3,
    )
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let n = (mb.max(1) * 1024 * 1024 / 64).max(1);
        let mut table = Vec::with_capacity(n);
        for _ in 0..n {
            table.push(Cluster {
                e: [
                    (AtomicU64::new(0), AtomicU64::new(0)),
                    (AtomicU64::new(0), AtomicU64::new(0)),
                    (AtomicU64::new(0), AtomicU64::new(0)),
                    (AtomicU64::new(0), AtomicU64::new(0)),
                ],
            });
        }
        TT { table, gen: AtomicU64::new(0) }
    }

    pub fn clear(&self) {
        for c in &self.table {
            for (a, b) in &c.e {
                a.store(0, Ordering::Relaxed);
                b.store(0, Ordering::Relaxed);
            }
        }
        self.gen.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        self.gen.fetch_add(1, Ordering::Relaxed);
    }
    fn generation(&self) -> u8 {
        (self.gen.load(Ordering::Relaxed) & 31) as u8
    }

    #[inline(always)]
    fn cluster(&self, key: u64) -> &Cluster {
        let i = ((key as u128 * self.table.len() as u128) >> 64) as usize;
        unsafe { self.table.get_unchecked(i) }
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch(self.cluster(key) as *const _ as *const i8, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let c = self.cluster(key);
        for (k, d) in &c.e {
            let dv = d.load(Ordering::Relaxed);
            let kv = k.load(Ordering::Relaxed);
            if kv ^ dv == key && dv != 0 {
                return Some(unpack(dv).0);
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, key: u64, mv: Move, depth: i32, bound: u8, pv: bool, score: i32, eval: i32) {
        let c = self.cluster(key);
        let gen = self.generation();
        let mut idx = 0;
        let mut worst = i32::MAX;
        for (i, (k, d)) in c.e.iter().enumerate() {
            let dv = d.load(Ordering::Relaxed);
            let kv = k.load(Ordering::Relaxed);
            if dv == 0 || kv ^ dv == key {
                idx = i;
                if dv != 0 {
                    let (old, _) = unpack(dv);
                    // Keep a deeper exact-ish entry unless this one is relevant.
                    if bound != BOUND_EXACT && old.depth > depth + 4 && old.bound == BOUND_EXACT {
                        return;
                    }
                    let mv = if mv.is_null() { old.mv } else { mv };
                    let nd = pack(mv, depth, gen, pv, bound, score, eval);
                    d.store(nd, Ordering::Relaxed);
                    k.store(key ^ nd, Ordering::Relaxed);
                    return;
                }
                worst = i32::MIN;
                break;
            }
            let (e, g) = unpack(dv);
            let age = ((32 + gen as i32 - g as i32) & 31) * 8;
            let v = e.depth - age;
            if v < worst {
                worst = v;
                idx = i;
            }
        }
        let _ = worst;
        let nd = pack(mv, depth, gen, pv, bound, score, eval);
        let (k, d) = &c.e[idx];
        d.store(nd, Ordering::Relaxed);
        k.store(key ^ nd, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let gen = self.generation();
        let n = self.table.len().min(250);
        let mut used = 0;
        for c in &self.table[..n] {
            for (_, d) in &c.e {
                let dv = d.load(Ordering::Relaxed);
                if dv != 0 && unpack(dv).1 == gen {
                    used += 1;
                }
            }
        }
        used * 1000 / (n * 4)
    }
}
