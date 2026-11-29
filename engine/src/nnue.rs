//! NNUE inference for the TJNN format (see DESIGN.md).
//!
//! Accumulators are updated lazily: making a move only records the feature delta; the
//! accumulator is materialised when the position is evaluated. King-bucket changes use a
//! per-thread refresh cache ("Finny table") so a refresh costs a diff, not a full rebuild.

use crate::board::Board;
use crate::types::*;
use std::sync::atomic::{AtomicPtr, Ordering};

pub const LANES: usize = 32;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Blk(pub [i16; LANES]);
const ZB: Blk = Blk([0; LANES]);

pub struct Network {
    pub kb: usize,
    pub h: usize,
    pub nb: usize, // blocks per accumulator = h / LANES
    pub ob: usize,
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
    pub mirror: bool,
    pub bucket_map: [u8; 64],
    pub ft_w: Vec<Blk>, // [kb*768][nb]
    pub ft_b: Vec<Blk>, // [nb]
    pub out_w: Vec<Blk>, // [ob][2*nb]
    pub out_b: Vec<i32>, // [ob]
}

fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, String> {
    let v = b.get(*o..*o + 4).ok_or("truncated net")?;
    *o += 4;
    Ok(u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
}

fn rd_blocks(b: &[u8], o: &mut usize, n_i16: usize) -> Result<Vec<Blk>, String> {
    let bytes = b.get(*o..*o + n_i16 * 2).ok_or("truncated net weights")?;
    *o += n_i16 * 2;
    let mut v = vec![ZB; n_i16 / LANES];
    for (i, c) in bytes.chunks_exact(2).enumerate() {
        v[i / LANES].0[i % LANES] = i16::from_le_bytes([c[0], c[1]]);
    }
    Ok(v)
}

impl Network {
    pub fn parse(b: &[u8]) -> Result<Network, String> {
        if b.len() < 4 || &b[0..4] != b"TJNN" {
            return Err("bad magic (expected TJNN)".into());
        }
        let mut o = 4;
        let version = rd_u32(b, &mut o)?;
        if version != 1 {
            return Err(format!("unsupported TJNN version {}", version));
        }
        let kb = rd_u32(b, &mut o)? as usize;
        let h = rd_u32(b, &mut o)? as usize;
        let ob = rd_u32(b, &mut o)? as usize;
        let qa = rd_u32(b, &mut o)? as i32;
        let qb = rd_u32(b, &mut o)? as i32;
        let scale = rd_u32(b, &mut o)? as i32;
        let flags = rd_u32(b, &mut o)?;
        if h == 0 || h % 64 != 0 || kb == 0 || ob == 0 || kb > 64 || ob > 32 {
            return Err(format!("bad dims kb={} h={} ob={}", kb, h, ob));
        }
        let mut bucket_map = [0u8; 64];
        bucket_map.copy_from_slice(b.get(o..o + 64).ok_or("truncated bucket map")?);
        o += 64;
        if bucket_map.iter().any(|&x| x as usize >= kb) {
            return Err("bucket map out of range".into());
        }
        let ft_w = rd_blocks(b, &mut o, kb * 768 * h)?;
        let ft_b = rd_blocks(b, &mut o, h)?;
        let out_w = rd_blocks(b, &mut o, ob * 2 * h)?;
        let mut out_b = Vec::with_capacity(ob);
        for _ in 0..ob {
            let v = b.get(o..o + 2).ok_or("truncated out bias")?;
            out_b.push(i16::from_le_bytes([v[0], v[1]]) as i32);
            o += 2;
        }
        if o != b.len() {
            return Err(format!("trailing bytes in net: {} of {}", o, b.len()));
        }
        Ok(Network { kb, h, nb: h / LANES, ob, qa, qb, scale, mirror: flags & 1 != 0, bucket_map, ft_w, ft_b, out_w, out_b })
    }

    /// (bucket, mirrored) for a perspective given its own king square.
    #[inline(always)]
    pub fn king_key(&self, persp: usize, ksq: Square) -> (usize, bool) {
        let mut k = relative(ksq, persp);
        let m = self.mirror && file_of(k) >= 4;
        if m {
            k ^= 7;
        }
        (self.bucket_map[k as usize] as usize, m)
    }

    #[inline(always)]
    pub fn feature(&self, persp: usize, key: (usize, bool), piece: u8, s: Square) -> usize {
        let mut s2 = relative(s, persp);
        if key.1 {
            s2 ^= 7;
        }
        let side = if piece_color(piece) == persp { 0 } else { 384 };
        key.0 * 768 + side + piece_type(piece) * 64 + s2 as usize
    }

    #[inline(always)]
    fn row(&self, f: usize) -> &[Blk] {
        unsafe { self.ft_w.get_unchecked(f * self.nb..(f + 1) * self.nb) }
    }

    #[inline(always)]
    pub fn out_bucket(&self, b: &Board) -> usize {
        let n = b.occ().count_ones() as usize;
        let div = 32usize.div_ceil(self.ob);
        ((n.saturating_sub(2)) / div).min(self.ob - 1)
    }
}

static NET: AtomicPtr<Network> = AtomicPtr::new(std::ptr::null_mut());

include!(concat!(env!("OUT_DIR"), "/embedded_net.rs"));

/// Installs a network (leaks the previous one; nets are swapped only at setoption time).
pub fn set_network(n: Network) {
    NET.store(Box::into_raw(Box::new(n)), Ordering::SeqCst);
}
pub fn clear_network() {
    NET.store(std::ptr::null_mut(), Ordering::SeqCst);
}
#[inline(always)]
pub fn net() -> Option<&'static Network> {
    let p = NET.load(Ordering::Relaxed);
    if p.is_null() {
        None
    } else {
        Some(unsafe { &*p })
    }
}

pub fn load_embedded() -> Result<(), String> {
    if EMBEDDED_NET.is_empty() {
        return Err("no embedded net".into());
    }
    set_network(Network::parse(EMBEDDED_NET)?);
    Ok(())
}

pub fn load_file(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    set_network(Network::parse(&bytes)?);
    Ok(())
}

// ---------------- kernels ----------------

#[inline(always)]
fn add_row(dst: &mut [Blk], w: &[Blk]) {
    for (d, s) in dst.iter_mut().zip(w) {
        for j in 0..LANES {
            d.0[j] = d.0[j].wrapping_add(s.0[j]);
        }
    }
}
#[inline(always)]
fn sub_row(dst: &mut [Blk], w: &[Blk]) {
    for (d, s) in dst.iter_mut().zip(w) {
        for j in 0..LANES {
            d.0[j] = d.0[j].wrapping_sub(s.0[j]);
        }
    }
}
/// dst = src + Σadds - Σsubs in one pass (fused, the common move case).
#[inline(always)]
fn apply(dst: &mut [Blk], src: &[Blk], net: &Network, adds: &[usize], subs: &[usize]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if adds.len() <= 2 && subs.len() <= 2 && !adds.is_empty() {
            neon_apply(dst, src, net, adds, subs);
            return;
        }
    }
    match (adds.len(), subs.len()) {
        (1, 1) => {
            let (a, s) = (net.row(adds[0]), net.row(subs[0]));
            for i in 0..dst.len() {
                for j in 0..LANES {
                    dst[i].0[j] = src[i].0[j].wrapping_add(a[i].0[j]).wrapping_sub(s[i].0[j]);
                }
            }
        }
        (1, 2) => {
            let (a, s1, s2) = (net.row(adds[0]), net.row(subs[0]), net.row(subs[1]));
            for i in 0..dst.len() {
                for j in 0..LANES {
                    dst[i].0[j] =
                        src[i].0[j].wrapping_add(a[i].0[j]).wrapping_sub(s1[i].0[j]).wrapping_sub(s2[i].0[j]);
                }
            }
        }
        (2, 2) => {
            let (a1, a2) = (net.row(adds[0]), net.row(adds[1]));
            let (s1, s2) = (net.row(subs[0]), net.row(subs[1]));
            for i in 0..dst.len() {
                for j in 0..LANES {
                    dst[i].0[j] = src[i].0[j]
                        .wrapping_add(a1[i].0[j])
                        .wrapping_add(a2[i].0[j])
                        .wrapping_sub(s1[i].0[j])
                        .wrapping_sub(s2[i].0[j]);
                }
            }
        }
        _ => {
            dst.copy_from_slice(src);
            for &f in adds {
                add_row(dst, net.row(f));
            }
            for &f in subs {
                sub_row(dst, net.row(f));
            }
        }
    }
}

/// NEON refresh: cache += adds - subs (any count), then out = cache, one pass.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_refresh(cache: &mut [Blk], out: &mut [Blk], net: &Network, adds: &[usize], subs: &[usize]) {
    use std::arch::aarch64::*;
    let n = net.nb;
    let c = cache.as_mut_ptr() as *mut i16;
    let d = out.as_mut_ptr() as *mut i16;
    let w = net.ft_w.as_ptr() as *const i16;
    for i in 0..n {
        let o = i * LANES;
        let mut v0 = vld1q_s16(c.add(o));
        let mut v1 = vld1q_s16(c.add(o + 8));
        let mut v2 = vld1q_s16(c.add(o + 16));
        let mut v3 = vld1q_s16(c.add(o + 24));
        for &f in adds {
            let p = w.add(f * n * LANES + o);
            v0 = vaddq_s16(v0, vld1q_s16(p));
            v1 = vaddq_s16(v1, vld1q_s16(p.add(8)));
            v2 = vaddq_s16(v2, vld1q_s16(p.add(16)));
            v3 = vaddq_s16(v3, vld1q_s16(p.add(24)));
        }
        for &f in subs {
            let p = w.add(f * n * LANES + o);
            v0 = vsubq_s16(v0, vld1q_s16(p));
            v1 = vsubq_s16(v1, vld1q_s16(p.add(8)));
            v2 = vsubq_s16(v2, vld1q_s16(p.add(16)));
            v3 = vsubq_s16(v3, vld1q_s16(p.add(24)));
        }
        vst1q_s16(c.add(o), v0);
        vst1q_s16(c.add(o + 8), v1);
        vst1q_s16(c.add(o + 16), v2);
        vst1q_s16(c.add(o + 24), v3);
        vst1q_s16(d.add(o), v0);
        vst1q_s16(d.add(o + 8), v1);
        vst1q_s16(d.add(o + 16), v2);
        vst1q_s16(d.add(o + 24), v3);
    }
}

/// NEON fused accumulator update: dst = src + adds - subs, 32 lanes (4 q-registers) per step.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_apply(dst: &mut [Blk], src: &[Blk], net: &Network, adds: &[usize], subs: &[usize]) {
    use std::arch::aarch64::*;
    let n = net.nb;
    debug_assert!(dst.len() == n && src.len() == n);
    let d = dst.as_mut_ptr() as *mut i16;
    let s = src.as_ptr() as *const i16;
    let row = |f: usize| net.ft_w.as_ptr().add(f * n) as *const i16;
    let a0 = row(adds[0]);
    let a1 = if adds.len() > 1 { row(adds[1]) } else { std::ptr::null() };
    let s0 = if !subs.is_empty() { row(subs[0]) } else { std::ptr::null() };
    let s1 = if subs.len() > 1 { row(subs[1]) } else { std::ptr::null() };
    let (na, ns) = (adds.len(), subs.len());
    for i in 0..n {
        let o = i * LANES;
        let mut v0 = vld1q_s16(s.add(o));
        let mut v1 = vld1q_s16(s.add(o + 8));
        let mut v2 = vld1q_s16(s.add(o + 16));
        let mut v3 = vld1q_s16(s.add(o + 24));
        macro_rules! acc {
            ($p:expr, $op:ident) => {
                v0 = $op(v0, vld1q_s16($p.add(o)));
                v1 = $op(v1, vld1q_s16($p.add(o + 8)));
                v2 = $op(v2, vld1q_s16($p.add(o + 16)));
                v3 = $op(v3, vld1q_s16($p.add(o + 24)));
            };
        }
        acc!(a0, vaddq_s16);
        if na > 1 {
            acc!(a1, vaddq_s16);
        }
        if ns > 0 {
            acc!(s0, vsubq_s16);
        }
        if ns > 1 {
            acc!(s1, vsubq_s16);
        }
        vst1q_s16(d.add(o), v0);
        vst1q_s16(d.add(o + 8), v1);
        vst1q_s16(d.add(o + 16), v2);
        vst1q_s16(d.add(o + 24), v3);
    }
}

/// Σ_i clamp(us_i)^2 * w_i + clamp(them_i)^2 * w'_i  (SCReLU dot product, i32).
#[inline(always)]
fn screlu_dot(us: &[Blk], them: &[Blk], w: &[Blk], qa: i16) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm512_setzero_si512();
        let max = _mm512_set1_epi16(qa);
        let mut sum = _mm512_setzero_si512();
        let n = us.len();
        for (half, acc) in [us, them].iter().enumerate() {
            for i in 0..n {
                let v = _mm512_load_si512(acc[i].0.as_ptr() as *const _);
                let v = _mm512_min_epi16(_mm512_max_epi16(v, zero), max);
                let ww = _mm512_load_si512(w[half * n + i].0.as_ptr() as *const _);
                let vw = _mm512_mullo_epi16(v, ww);
                sum = _mm512_add_epi32(sum, _mm512_madd_epi16(vw, v));
            }
        }
        return _mm512_reduce_add_epi32(sum);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
    unsafe {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi16(qa);
        let mut sum = _mm256_setzero_si256();
        let n = us.len();
        for (half, acc) in [us, them].iter().enumerate() {
            for i in 0..n {
                for k in 0..2 {
                    let v = _mm256_load_si256(acc[i].0.as_ptr().add(16 * k) as *const _);
                    let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), max);
                    let ww = _mm256_load_si256(w[half * n + i].0.as_ptr().add(16 * k) as *const _);
                    let vw = _mm256_mullo_epi16(v, ww);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v));
                }
            }
        }
        let lo = _mm256_castsi256_si128(sum);
        let hi = _mm256_extracti128_si256(sum, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        return _mm_cvtsi128_si32(s);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let zero = vdupq_n_s16(0);
        let max = vdupq_n_s16(qa);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let n = us.len();
        for (half, acc) in [us, them].iter().enumerate() {
            for i in 0..n {
                let ap = acc[i].0.as_ptr();
                let wp = w[half * n + i].0.as_ptr();
                for k in 0..LANES / 8 {
                    let v = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(8 * k)), zero), max);
                    let vw = vmulq_s16(v, vld1q_s16(wp.add(8 * k)));
                    s0 = vmlal_s16(s0, vget_low_s16(vw), vget_low_s16(v));
                    s1 = vmlal_high_s16(s1, vw, v);
                }
            }
        }
        return vaddvq_s32(vaddq_s32(s0, s1));
    }
    #[allow(unreachable_code)]
    {
        let n = us.len();
        let mut sum = 0i32;
        for (half, acc) in [us, them].iter().enumerate() {
            for i in 0..n {
                let wb = &w[half * n + i].0;
                let mut s = 0i32;
                for j in 0..LANES {
                    let v = acc[i].0[j].clamp(0, qa) as i32;
                    // (v*w) fits in i16 by construction of the quantisation (|w| <= 127).
                    let vw = (v * wb[j] as i32) as i16 as i32;
                    s += vw * v;
                }
                sum = sum.wrapping_add(s);
            }
        }
        sum
    }
}

// ---------------- accumulator stack ----------------

#[derive(Clone, Copy, Default)]
pub struct Delta {
    pub adds: [(u8, u8); 2], // (piece, square)
    pub subs: [(u8, u8); 2],
    pub n_add: u8,
    pub n_sub: u8,
}

impl Delta {
    /// Feature delta of playing `m` on `b` (board before the move).
    pub fn of(b: &Board, m: Move) -> Delta {
        let mut d = Delta::default();
        let us = b.stm;
        let from = m.from();
        let to = m.to();
        let p = b.piece_at(from);
        d.subs[0] = (p, from);
        d.n_sub = 1;
        let placed = if m.is_promo() { make_piece(us, m.promo_piece()) } else { p };
        d.adds[0] = (placed, to);
        d.n_add = 1;
        if m.is_ep() {
            let cs = if us == WHITE { to - 8 } else { to + 8 };
            d.subs[1] = (make_piece(us ^ 1, PAWN), cs);
            d.n_sub = 2;
        } else if m.is_capture() {
            d.subs[1] = (b.piece_at(to), to);
            d.n_sub = 2;
        } else if m.is_castle() {
            let (rf, rt) = match (us, m.flags()) {
                (WHITE, KING_CASTLE) => (7, 5),
                (WHITE, _) => (0, 3),
                (_, KING_CASTLE) => (63, 61),
                _ => (56, 59),
            };
            let r = make_piece(us, ROOK);
            d.subs[1] = (r, rf);
            d.adds[1] = (r, rt);
            d.n_sub = 2;
            d.n_add = 2;
        }
        d
    }
}

struct Entry {
    acc: [Vec<Blk>; 2],
    computed: [bool; 2],
    delta: Delta,
    /// Board after the move that led here (needed for king keys/refresh).
    kings: [Square; 2],
}

struct CacheEntry {
    acc: Vec<Blk>,
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
}

pub struct AccStack {
    entries: Vec<Entry>,
    top: usize,
    /// cache[persp][bucket*2 + mirrored]
    cache: [Vec<CacheEntry>; 2],
    net_ptr: *const Network,
}

unsafe impl Send for AccStack {}

impl AccStack {
    pub fn new(max_ply: usize) -> AccStack {
        AccStack { entries: Vec::new(), top: 0, cache: [Vec::new(), Vec::new()], net_ptr: std::ptr::null() }.with_cap(max_ply)
    }
    fn with_cap(mut self, max_ply: usize) -> AccStack {
        self.entries = (0..max_ply + 4)
            .map(|_| Entry { acc: [Vec::new(), Vec::new()], computed: [false; 2], delta: Delta::default(), kings: [0; 2] })
            .collect();
        self
    }

    fn ensure_net(&mut self, net: &Network) {
        if self.net_ptr == net as *const _ {
            return;
        }
        self.net_ptr = net;
        for e in self.entries.iter_mut() {
            e.acc = [vec![ZB; net.nb], vec![ZB; net.nb]];
        }
        for p in 0..2 {
            self.cache[p] = (0..net.kb * 2)
                .map(|_| CacheEntry { acc: net.ft_b.clone(), pieces: [0; 6], colors: [0; 2] })
                .collect();
        }
    }

    /// Resets the stack to the root position.
    pub fn reset(&mut self, b: &Board) {
        if let Some(net) = net() {
            self.ensure_net(net);
            self.top = 0;
            let e = &mut self.entries[0];
            e.computed = [false; 2];
            e.kings = [b.king_sq(WHITE), b.king_sq(BLACK)];
            for p in 0..2 {
                self.refresh(net, b, p, 0);
            }
        }
    }

    /// Records the move `m` played on `b` (board before) leading to `after`.
    #[inline(always)]
    pub fn push(&mut self, b: &Board, m: Move, after: &Board) {
        self.top += 1;
        let e = unsafe { self.entries.get_unchecked_mut(self.top) };
        e.computed = [false; 2];
        e.delta = Delta::of(b, m);
        e.kings = [after.king_sq(WHITE), after.king_sq(BLACK)];
    }
    /// Null move: copy accumulators forward cheaply (no feature change).
    #[inline(always)]
    pub fn push_null(&mut self) {
        self.top += 1;
        let (prev, cur) = self.entries.split_at_mut(self.top);
        let p = &prev[self.top - 1];
        let c = &mut cur[0];
        c.delta = Delta::default();
        c.kings = p.kings;
        c.computed = [false; 2];
    }
    #[inline(always)]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    fn refresh(&mut self, net: &Network, b: &Board, persp: usize, idx: usize) {
        let ksq = b.king_sq(persp);
        let key = net.king_key(persp, ksq);
        let ci = key.0 * 2 + key.1 as usize;
        let ce = &mut self.cache[persp][ci];
        let mut adds: [usize; 32] = [0; 32];
        let mut subs: [usize; 32] = [0; 32];
        let (mut na, mut ns) = (0, 0);
        for c in 0..2 {
            for pt in 0..6 {
                let now = b.pieces[pt] & b.colors[c];
                let was = ce.pieces[pt] & ce.colors[c];
                let piece = make_piece(c, pt);
                let mut add = now & !was;
                let mut sub = was & !now;
                while add != 0 {
                    adds[na] = net.feature(persp, key, piece, pop_lsb(&mut add));
                    na += 1;
                }
                while sub != 0 {
                    subs[ns] = net.feature(persp, key, piece, pop_lsb(&mut sub));
                    ns += 1;
                }
            }
        }
        ce.pieces = b.pieces;
        ce.colors = b.colors;
        let out = &mut self.entries[idx].acc[persp];
        // One pass over the accumulator: apply every change in registers, write cache and entry.
        let adds = &adds[..na];
        let subs = &subs[..ns];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon_refresh(&mut ce.acc, out, net, adds, subs);
            self.entries[idx].computed[persp] = true;
            return;
        }
        #[allow(unreachable_code)]
        for i in 0..net.nb {
            let mut v = ce.acc[i];
            for &f in adds {
                let r = unsafe { net.ft_w.get_unchecked(f * net.nb + i) };
                for j in 0..LANES {
                    v.0[j] = v.0[j].wrapping_add(r.0[j]);
                }
            }
            for &f in subs {
                let r = unsafe { net.ft_w.get_unchecked(f * net.nb + i) };
                for j in 0..LANES {
                    v.0[j] = v.0[j].wrapping_sub(r.0[j]);
                }
            }
            ce.acc[i] = v;
            out[i] = v;
        }
        self.entries[idx].computed[persp] = true;
    }

    fn materialise(&mut self, net: &Network, b: &Board, persp: usize) {
        let top = self.top;
        if self.entries[top].computed[persp] {
            return;
        }
        let key_now = net.king_key(persp, self.entries[top].kings[persp]);
        // Walk back to a computed entry with the same king key for this perspective.
        let mut i = top;
        loop {
            let e = &self.entries[i];
            if net.king_key(persp, e.kings[persp]) != key_now {
                // the king changed bucket somewhere after i: refresh from cache.
                self.refresh(net, b, persp, top);
                return;
            }
            if e.computed[persp] {
                break;
            }
            if i == 0 {
                self.refresh(net, b, persp, top);
                return;
            }
            i -= 1;
        }
        // Apply deltas i+1 ..= top.
        while i < top {
            let (prev, cur) = self.entries.split_at_mut(i + 1);
            let src = &prev[i].acc[persp];
            let c = &mut cur[0];
            let d = c.delta;
            let mut adds = [0usize; 2];
            let mut subs = [0usize; 2];
            for k in 0..d.n_add as usize {
                adds[k] = net.feature(persp, key_now, d.adds[k].0, d.adds[k].1);
            }
            for k in 0..d.n_sub as usize {
                subs[k] = net.feature(persp, key_now, d.subs[k].0, d.subs[k].1);
            }
            apply(&mut c.acc[persp], src, net, &adds[..d.n_add as usize], &subs[..d.n_sub as usize]);
            c.computed[persp] = true;
            i += 1;
        }
    }

    /// Evaluates `b` (which must be the position at the top of the stack), side-to-move centipawns.
    #[inline]
    pub fn evaluate(&mut self, b: &Board) -> i32 {
        let net = match net() {
            Some(n) => n,
            None => return crate::hce::evaluate(b),
        };
        self.ensure_net(net);
        self.materialise(net, b, WHITE);
        self.materialise(net, b, BLACK);
        let e = &self.entries[self.top];
        let ob = net.out_bucket(b);
        let w = &net.out_w[ob * 2 * net.nb..(ob + 1) * 2 * net.nb];
        let dot = screlu_dot(&e.acc[b.stm], &e.acc[b.stm ^ 1], w, net.qa as i16);
        let out = dot / net.qa + net.out_b[ob];
        (out as i64 * net.scale as i64 / (net.qa as i64 * net.qb as i64)) as i32
    }
}

/// Scalar from-scratch evaluation (reference for tests).
pub fn evaluate_scratch(net: &Network, b: &Board) -> i32 {
    let mut accs = [vec![0i32; net.h], vec![0i32; net.h]];
    for p in 0..2 {
        let key = net.king_key(p, b.king_sq(p));
        for j in 0..net.h {
            accs[p][j] = net.ft_b[j / LANES].0[j % LANES] as i32;
        }
        for s in 0..64u8 {
            let pc = b.piece_at(s);
            if pc == NO_PIECE {
                continue;
            }
            let f = net.feature(p, key, pc, s);
            for j in 0..net.h {
                accs[p][j] += net.ft_w[f * net.nb + j / LANES].0[j % LANES] as i32;
            }
        }
    }
    let ob = net.out_bucket(b);
    let mut sum = 0i64;
    for (half, p) in [b.stm, b.stm ^ 1].iter().enumerate() {
        for j in 0..net.h {
            let v = (accs[*p][j] as i16).clamp(0, net.qa as i16) as i64;
            let wi = ob * 2 * net.h + half * net.h + j;
            let w = net.out_w[wi / LANES].0[wi % LANES] as i64;
            sum += ((v * w) as i16 as i64) * v;
        }
    }
    let out = sum as i32 / net.qa + net.out_b[ob];
    (out as i64 * net.scale as i64 / (net.qa as i64 * net.qb as i64)) as i32
}

/// Builds a random network (for tests).
pub fn random_network(kb: usize, h: usize, ob: usize, mirror: bool, seed: u64) -> Network {
    let mut rng = Rng(seed);
    let mut r = |range: i64| ((rng.next() % (2 * range as u64 + 1)) as i64 - range) as i16;
    let nb = h / LANES;
    let mut bucket_map = [0u8; 64];
    for (i, m) in bucket_map.iter_mut().enumerate() {
        *m = ((i / 8 + i % 4) % kb) as u8;
    }
    let mut blocks = |n: usize, range: i64| -> Vec<Blk> {
        let mut v = vec![ZB; n];
        for b in v.iter_mut() {
            for x in b.0.iter_mut() {
                *x = r(range);
            }
        }
        v
    };
    let ft_w = blocks(kb * 768 * nb, 40);
    let ft_b = blocks(nb, 60);
    let out_w = blocks(ob * 2 * nb, 120);
    Network {
        kb,
        h,
        nb,
        ob,
        qa: 255,
        qb: 64,
        scale: 400,
        mirror,
        bucket_map,
        ft_w,
        ft_b,
        out_w,
        out_b: (0..ob).map(|i| i as i32 * 100 - 300).collect(),
    }
}
