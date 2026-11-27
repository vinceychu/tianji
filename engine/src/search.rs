//! Alpha-beta search: PVS, iterative deepening, aspiration windows, Lazy SMP.

use crate::attacks::*;
use crate::board::{Board, Gen};
use crate::nnue::AccStack;
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const INF: i32 = 32000;
pub const MATE: i32 = 31000;
pub const MATE_BOUND: i32 = MATE - 512;
pub const MAX_PLY: usize = 246;
pub const NO_SCORE: i32 = 32001;

// ---------------- tunable parameters ----------------

macro_rules! params {
    ($($name:ident: $v:expr, $min:expr, $max:expr;)*) => {
        #[allow(non_snake_case)]
        pub struct Params { $(pub $name: i32,)* }
        impl Params {
            pub const fn default() -> Params { Params { $($name: $v,)* } }
            pub fn set(&mut self, name: &str, v: i32) -> bool {
                match name { $(stringify!($name) => { self.$name = v; true })* _ => false }
            }
            /// `name, default, min, max` lines (for SPSA config and UCI options).
            pub fn list() -> Vec<(&'static str, i32, i32, i32)> {
                vec![$((stringify!($name), $v, $min, $max),)*]
            }
        }
    };
}

params! {
    rfp_margin: 75, 30, 150;
    rfp_depth: 9, 4, 14;
    razor_margin: 260, 100, 500;
    nmp_base: 4, 2, 6;
    nmp_div: 3, 2, 6;
    nmp_eval_div: 200, 80, 400;
    probcut_margin: 210, 100, 350;
    lmp_base: 3, 1, 8;
    fut_base: 100, 30, 250;
    fut_mult: 110, 40, 220;
    hist_prune: 2048, 512, 8192;
    see_quiet: 60, 20, 120;
    see_noisy: 30, 10, 80;
    se_depth: 6, 4, 10;
    se_mult: 16, 8, 32;
    se_double: 18, 0, 50;
    se_triple: 90, 30, 200;
    lmr_base: 77, 40, 120;
    lmr_div: 236, 150, 350;
    lmr_hist_div: 8192, 4096, 16384;
    hist_bonus_mult: 170, 80, 300;
    hist_bonus_base: 60, 0, 200;
    hist_bonus_max: 1700, 800, 3000;
    asp_window: 14, 5, 40;
    qs_futility: 150, 50, 300;
    corr_pawn_w: 30, 0, 80;
    corr_np_w: 26, 0, 80;
    corr_minor_w: 20, 0, 80;
    corr_cont_w: 22, 0, 80;
    tm_soft: 55, 30, 90;
    tm_hard: 300, 150, 500;
    tm_node_base: 150, 100, 250;
    tm_node_mult: 135, 50, 250;
}

pub static mut PARAMS: Params = Params::default();
#[inline(always)]
pub fn p() -> &'static Params {
    unsafe { &*std::ptr::addr_of!(PARAMS) }
}

static mut LMR: [[i32; 64]; 64] = [[0; 64]; 64];
pub fn init_lmr() {
    let pr = p();
    unsafe {
        let t = &mut *std::ptr::addr_of_mut!(LMR);
        for d in 1..64 {
            for m in 1..64 {
                t[d][m] = (1024.0
                    * (pr.lmr_base as f64 / 100.0 + (d as f64).ln() * (m as f64).ln() / (pr.lmr_div as f64 / 100.0)))
                    as i32;
            }
        }
    }
}
#[inline(always)]
fn lmr(d: i32, m: usize) -> i32 {
    unsafe { (*std::ptr::addr_of!(LMR))[(d as usize).min(63)][m.min(63)] }
}

// ---------------- history tables ----------------

const CORR_SIZE: usize = 16384;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = 64 * CORR_GRAIN;
const CONT_ROWS: usize = 12 * 64 + 1;
const NULL_CONT: usize = 12 * 64;

type ContTable = [[i16; 12 * 64]; CONT_ROWS];

pub struct Histories {
    quiet: Box<[[[[i16; 64]; 64]; 4]; 2]>, // [stm][threat_from*2+threat_to][from][to]
    capture: Box<[[[i16; 6]; 64]; 12]>,   // [piece][to][captured]
    cont: Box<[ContTable; 2]>,              // [prev was noisy][prev piece-to][piece-to]
    corr_pawn: Box<[[i32; CORR_SIZE]; 2]>,
    corr_np: Box<[[[i32; CORR_SIZE]; 2]; 2]>, // [stm][color]
    corr_minor: Box<[[i32; CORR_SIZE]; 2]>,
    corr_cont: Box<[[i16; 12 * 64]; CONT_ROWS]>,
}

fn zeroed_box<T>() -> Box<T> {
    unsafe {
        let layout = std::alloc::Layout::new::<T>();
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

impl Histories {
    pub fn new() -> Histories {
        Histories {
            quiet: zeroed_box(),
            capture: zeroed_box(),
            cont: zeroed_box(),
            corr_pawn: zeroed_box(),
            corr_np: zeroed_box(),
            corr_minor: zeroed_box(),
            corr_cont: zeroed_box(),
        }
    }
    pub fn clear(&mut self) {
        *self = Histories::new();
    }
}
impl Default for Histories {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn gravity(v: &mut i16, bonus: i32) {
    let b = bonus.clamp(-16384, 16384);
    let x = *v as i32;
    *v = (x + b - x * b.abs() / 16384) as i16;
}

// ---------------- search stack ----------------

#[derive(Clone, Copy)]
struct Ply {
    static_eval: i32,
    killer: Move,
    mv: Move,
    cont_idx: usize, // piece*64+to of the move made at this ply (NULL_CONT for none)
    cont_noisy: usize,
    excluded: Move,
    tt_pv: bool,
    cutoffs: i32,
    reduction: i32,
    in_check: bool,
}
const PLY0: Ply = Ply {
    static_eval: NO_SCORE,
    killer: Move::NULL,
    mv: Move::NULL,
    cont_idx: NULL_CONT,
    cont_noisy: 0,
    excluded: Move::NULL,
    tt_pv: false,
    cutoffs: 0,
    reduction: 0,
    in_check: false,
};

// ---------------- limits / shared state ----------------

#[derive(Clone, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub soft_nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub time: Option<u64>,
    pub inc: u64,
    pub movestogo: Option<u64>,
    pub infinite: bool,
}

pub struct Shared {
    pub tt: TT,
    pub stop: AtomicBool,
    pub nodes: Vec<AtomicU64>,
}

impl Shared {
    pub fn new(mb: usize, threads: usize) -> Shared {
        Shared { tt: TT::new(mb), stop: AtomicBool::new(false), nodes: (0..threads).map(|_| AtomicU64::new(0)).collect() }
    }
    pub fn total_nodes(&self) -> u64 {
        self.nodes.iter().map(|n| n.load(Ordering::Relaxed)).sum()
    }
}

pub struct SearchResult {
    pub best: Move,
    pub ponder: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

pub struct Worker {
    pub id: usize,
    pub shared: Arc<Shared>,
    pub hist: Histories,
    acc: AccStack,
    stack: Vec<Ply>,
    pv: Vec<[Move; MAX_PLY + 1]>,
    pv_len: Vec<usize>,
    keys: Vec<u64>, // position keys of the game + search path
    nodes: u64,
    seldepth: usize,
    root_depth: i32,
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    limits: Limits,
    node_table: Box<[[u64; 64]; 64]>,
    pub silent: bool,
    pub completed_depth: i32,
    pub best_move: Move,
    pub best_score: i32,
    stopped: bool,
}

#[inline(always)]
fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}
#[inline(always)]
fn score_from_tt(s: i32, ply: usize, halfmove: u16) -> i32 {
    if s >= MATE_BOUND {
        // don't trust mate scores that would cross the 50-move horizon
        if MATE - s > 100 - halfmove as i32 {
            return MATE_BOUND - 1;
        }
        s - ply as i32
    } else if s <= -MATE_BOUND {
        if MATE + s > 100 - halfmove as i32 {
            return -MATE_BOUND + 1;
        }
        s + ply as i32
    } else {
        s
    }
}

/// Squares attacked by the side not to move.
#[inline]
fn threats(b: &Board) -> Bitboard {
    let them = b.stm ^ 1;
    let occ = b.occ();
    let mut t = 0u64;
    let p = b.pc(them, PAWN);
    t |= if them == WHITE {
        ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
    } else {
        ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
    };
    let mut n = b.pc(them, KNIGHT);
    while n != 0 {
        t |= knight_attacks(pop_lsb(&mut n));
    }
    let mut d = b.pc(them, BISHOP) | b.pc(them, QUEEN);
    while d != 0 {
        t |= bishop_attacks(pop_lsb(&mut d), occ);
    }
    let mut r = b.pc(them, ROOK) | b.pc(them, QUEEN);
    while r != 0 {
        t |= rook_attacks(pop_lsb(&mut r), occ);
    }
    t |= king_attacks(b.king_sq(them));
    t
}

const SEE_VAL: [i32; 6] = [100, 300, 300, 500, 900, 0];

// ---------------- move picker ----------------

#[derive(PartialEq, PartialOrd, Clone, Copy)]
enum Stage {
    TT,
    GenNoisy,
    GoodNoisy,
    Killer,
    GenQuiet,
    Quiet,
    BadNoisy,
    Done,
}

struct Picker {
    stage: Stage,
    tt: Move,
    killer: Move,
    list: MoveList,
    scores: [i32; 256],
    idx: usize,
    noisy_end: usize,
    bad: [Move; 64],
    n_bad: usize,
    bad_idx: usize,
    skip_quiets: bool,
    qsearch: bool,
}

impl Picker {
    fn new(tt: Move, killer: Move, qsearch: bool) -> Picker {
        Picker {
            stage: if tt.is_null() { Stage::GenNoisy } else { Stage::TT },
            tt,
            killer,
            list: MoveList::new(),
            scores: [0; 256],
            idx: 0,
            noisy_end: 0,
            bad: [Move::NULL; 64],
            n_bad: 0,
            bad_idx: 0,
            skip_quiets: false,
            qsearch,
        }
    }

    #[inline]
    fn best_from(&mut self, start: usize, end: usize) -> usize {
        let mut bi = start;
        for i in start + 1..end {
            if self.scores[i] > self.scores[bi] {
                bi = i;
            }
        }
        self.scores.swap(start, bi);
        self.list.moves.swap(start, bi);
        start
    }

    fn next(&mut self, w: &Worker, b: &Board, ply: usize, threats: Bitboard) -> Move {
        loop {
            match self.stage {
                Stage::TT => {
                    self.stage = Stage::GenNoisy;
                    // In qsearch (not in check) only noisy TT moves are relevant.
                    if (!self.qsearch || self.tt.is_noisy() || b.in_check()) && b.is_legal(self.tt) {
                        return self.tt;
                    }
                }
                Stage::GenNoisy => {
                    let gen_all = self.qsearch && b.in_check();
                    b.gen(&mut self.list, if gen_all { Gen::All } else { Gen::Noisy });
                    for i in 0..self.list.len {
                        let m = self.list.moves[i];
                        self.scores[i] = if gen_all && !m.is_noisy() {
                            w.quiet_score(b, m, ply, threats) - 1_000_000
                        } else {
                            w.noisy_score(b, m)
                        };
                    }
                    self.noisy_end = self.list.len;
                    self.idx = 0;
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    while self.idx < self.noisy_end {
                        let i = self.best_from(self.idx, self.noisy_end);
                        self.idx += 1;
                        let m = self.list.moves[i];
                        if m == self.tt {
                            continue;
                        }
                        if !self.qsearch && !m.is_noisy() {
                            return m;
                        }
                        if self.qsearch {
                            return m; // qsearch prunes by SEE itself
                        }
                        // Bad captures go last.
                        if m.is_promo() && m.promo_piece() != QUEEN {
                            if self.n_bad < 64 {
                                self.bad[self.n_bad] = m;
                                self.n_bad += 1;
                            }
                            continue;
                        }
                        if !b.see_ge(m, 0) && self.n_bad < 64 {
                            self.bad[self.n_bad] = m;
                            self.n_bad += 1;
                            continue;
                        }
                        return m;
                    }
                    if self.qsearch {
                        self.stage = Stage::Done;
                        return Move::NULL;
                    }
                    self.stage = Stage::Killer;
                }
                Stage::Killer => {
                    self.stage = Stage::GenQuiet;
                    let k = self.killer;
                    if !self.skip_quiets && k != self.tt && !k.is_noisy() && b.is_legal(k) {
                        return k;
                    }
                }
                Stage::GenQuiet => {
                    if !self.skip_quiets {
                        let start = self.list.len;
                        b.gen(&mut self.list, Gen::Quiet);
                        for i in start..self.list.len {
                            self.scores[i] = w.quiet_score(b, self.list.moves[i], ply, threats);
                        }
                        self.idx = start;
                    } else {
                        self.idx = self.list.len;
                    }
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet => {
                    if !self.skip_quiets {
                        while self.idx < self.list.len {
                            let i = self.best_from(self.idx, self.list.len);
                            self.idx += 1;
                            let m = self.list.moves[i];
                            if m == self.tt || m == self.killer {
                                continue;
                            }
                            return m;
                        }
                    }
                    self.stage = Stage::BadNoisy;
                }
                Stage::BadNoisy => {
                    while self.bad_idx < self.n_bad {
                        let m = self.bad[self.bad_idx];
                        self.bad_idx += 1;
                        if m != self.tt {
                            return m;
                        }
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return Move::NULL,
            }
        }
    }
}

impl Worker {
    pub fn new(id: usize, shared: Arc<Shared>) -> Worker {
        Worker {
            id,
            shared,
            hist: Histories::new(),
            acc: AccStack::new(MAX_PLY + 8),
            stack: vec![PLY0; MAX_PLY + 16],
            pv: vec![[Move::NULL; MAX_PLY + 1]; MAX_PLY + 2],
            pv_len: vec![0; MAX_PLY + 2],
            keys: Vec::with_capacity(1024),
            nodes: 0,
            seldepth: 0,
            root_depth: 0,
            start: Instant::now(),
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
            limits: Limits::default(),
            node_table: zeroed_box(),
            silent: false,
            completed_depth: 0,
            best_move: Move::NULL,
            best_score: -INF,
            stopped: false,
        }
    }

    // ---------- scoring ----------

    #[inline]
    fn noisy_score(&self, b: &Board, m: Move) -> i32 {
        let cap = b.captured(m);
        let ct = if cap == NO_PIECE { PAWN } else { piece_type(cap) };
        let pc = b.piece_at(m.from()) as usize;
        let mut s = if cap == NO_PIECE { 0 } else { SEE_VAL[ct] * 16 };
        if m.is_promo() {
            s += if m.promo_piece() == QUEEN { 900 * 16 } else { -100_000 };
        }
        s + self.hist.capture[pc][m.to() as usize][ct] as i32
    }

    #[inline]
    fn cont(&self, ply: usize, back: usize, pc_to: usize) -> i32 {
        if ply < back {
            return 0;
        }
        let e = &self.stack[ply - back];
        self.hist.cont[e.cont_noisy][e.cont_idx][pc_to] as i32
    }

    #[inline]
    fn quiet_score(&self, b: &Board, m: Move, ply: usize, threats: Bitboard) -> i32 {
        let pc = b.piece_at(m.from()) as usize;
        let pc_to = pc * 64 + m.to() as usize;
        let ti = ((threats >> m.from()) & 1) as usize * 2 + ((threats >> m.to()) & 1) as usize;
        let mut s = self.hist.quiet[b.stm][ti][m.from() as usize][m.to() as usize] as i32;
        s += self.cont(ply, 1, pc_to) + self.cont(ply, 2, pc_to) + self.cont(ply, 4, pc_to) / 2;
        // Escaping a threatened square / walking into one.
        let pt = piece_type(pc as u8);
        if pt != PAWN && pt != KING {
            if threats & bb(m.from()) != 0 {
                s += 4000 * (pt as i32);
            }
            if threats & bb(m.to()) != 0 {
                s -= 3000 * (pt as i32);
            }
        }
        s
    }

    fn update_quiet(&mut self, b: &Board, m: Move, ply: usize, threats: Bitboard, bonus: i32) {
        let pc = b.piece_at(m.from()) as usize;
        let pc_to = pc * 64 + m.to() as usize;
        let ti = ((threats >> m.from()) & 1) as usize * 2 + ((threats >> m.to()) & 1) as usize;
        gravity(&mut self.hist.quiet[b.stm][ti][m.from() as usize][m.to() as usize], bonus);
        for back in [1usize, 2, 4] {
            if ply >= back {
                let e = self.stack[ply - back];
                let mult = if back == 4 { 2 } else { 1 };
                gravity(&mut self.hist.cont[e.cont_noisy][e.cont_idx][pc_to], bonus / mult);
            }
        }
    }

    fn update_capture(&mut self, b: &Board, m: Move, bonus: i32) {
        let cap = b.captured(m);
        let ct = if cap == NO_PIECE { PAWN } else { piece_type(cap) };
        let pc = b.piece_at(m.from()) as usize;
        gravity(&mut self.hist.capture[pc][m.to() as usize][ct], bonus);
    }

    // ---------- correction history ----------

    #[inline]
    fn corrected(&self, b: &Board, raw: i32, ply: usize) -> i32 {
        let pr = p();
        let stm = b.stm;
        let h = &self.hist;
        let pi = (b.pawn_hash as usize) % CORR_SIZE;
        let mut c = h.corr_pawn[stm][pi] * pr.corr_pawn_w;
        c += h.corr_np[stm][WHITE][(b.nonpawn_hash[WHITE] as usize) % CORR_SIZE] * pr.corr_np_w;
        c += h.corr_np[stm][BLACK][(b.nonpawn_hash[BLACK] as usize) % CORR_SIZE] * pr.corr_np_w;
        c += h.corr_minor[stm][(b.minor_hash as usize) % CORR_SIZE] * pr.corr_minor_w;
        if ply >= 2 {
            let a = &self.stack[ply - 1];
            let bb2 = &self.stack[ply - 2];
            c += h.corr_cont[bb2.cont_idx][a.cont_idx.min(12 * 64 - 1)] as i32 * pr.corr_cont_w;
        }
        let v = raw + c / (CORR_GRAIN * 32);
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn update_correction(&mut self, b: &Board, ply: usize, depth: i32, diff: i32) {
        let stm = b.stm;
        let scaled = (diff * CORR_GRAIN).clamp(-CORR_MAX, CORR_MAX);
        let w = (depth + 1).min(16);
        let upd = |e: &mut i32| {
            *e = ((*e * (256 - w) + scaled * w) / 256).clamp(-CORR_MAX, CORR_MAX);
        };
        let h = &mut self.hist;
        upd(&mut h.corr_pawn[stm][(b.pawn_hash as usize) % CORR_SIZE]);
        upd(&mut h.corr_np[stm][WHITE][(b.nonpawn_hash[WHITE] as usize) % CORR_SIZE]);
        upd(&mut h.corr_np[stm][BLACK][(b.nonpawn_hash[BLACK] as usize) % CORR_SIZE]);
        upd(&mut h.corr_minor[stm][(b.minor_hash as usize) % CORR_SIZE]);
        if ply >= 2 {
            let a = self.stack[ply - 1].cont_idx.min(12 * 64 - 1);
            let bi = self.stack[ply - 2].cont_idx;
            let e = &mut h.corr_cont[bi][a];
            let mut x = *e as i32;
            x = (x * (256 - w) + (diff * 32).clamp(-16000, 16000) * w) / 256;
            *e = x.clamp(-16000, 16000) as i16;
        }
    }

    // ---------- helpers ----------

    #[inline]
    fn eval(&mut self, b: &Board) -> i32 {
        let e = self.acc.evaluate(b);
        // Scale toward zero as the 50-move counter grows.
        let e = e * (200 - b.halfmove.min(100) as i32) / 200;
        e.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn is_repetition(&self, b: &Board, ply: usize) -> bool {
        let n = self.keys.len();
        let lim = (b.halfmove as usize).min(n);
        let mut i = 4;
        let mut count = 0;
        while i <= lim {
            if self.keys[n - i] == b.hash {
                // repetition inside the search tree is enough; before root need two
                if i <= ply {
                    return true;
                }
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
            i += 2;
        }
        false
    }

    #[inline]
    fn check_time(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if self.nodes & 1023 == 0 {
            self.shared.nodes[self.id].store(self.nodes, Ordering::Relaxed);
            if self.shared.stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }
            if self.id == 0 {
                if let Some(n) = self.limits.nodes {
                    if self.shared.total_nodes() >= n {
                        self.stopped = true;
                    }
                }
                if self.start.elapsed().as_millis() as u64 >= self.hard_ms {
                    self.stopped = true;
                }
                if self.stopped {
                    self.shared.stop.store(true, Ordering::Relaxed);
                }
            }
        }
        if let Some(n) = self.limits.nodes {
            if self.shared.nodes.len() == 1 && self.nodes >= n {
                self.stopped = true;
            }
        }
        self.stopped
    }

    #[inline]
    fn make(&mut self, b: &Board, m: Move, ply: usize) -> Board {
        let nb = b.make_move(m);
        self.acc.push(b, m, &nb);
        self.keys.push(b.hash);
        let pc = b.piece_at(m.from()) as usize;
        let e = &mut self.stack[ply];
        e.mv = m;
        e.cont_idx = pc * 64 + m.to() as usize;
        e.cont_noisy = m.is_noisy() as usize;
        self.nodes += 1;
        nb
    }
    #[inline]
    fn unmake(&mut self) {
        self.acc.pop();
        self.keys.pop();
    }

    fn update_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][0] = m;
        let n = self.pv_len[ply + 1];
        for i in 0..n {
            self.pv[ply][i + 1] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = n + 1;
    }

    // ---------- quiescence ----------

    fn qsearch(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize, pv_node: bool) -> i32 {
        if pv_node {
            self.pv_len[ply] = 0;
        }
        if self.check_time() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if ply >= MAX_PLY {
            return if b.in_check() { 0 } else { self.eval(b) };
        }
        if b.halfmove >= 100 || b.insufficient_material() || self.is_repetition(b, ply) {
            return 0;
        }
        let in_check = b.in_check();
        let tte = self.shared.tt.probe(b.hash);
        let mut tt_move = Move::NULL;
        let mut tt_pv = pv_node;
        if let Some(e) = tte {
            tt_move = e.mv;
            tt_pv |= e.pv;
            let s = score_from_tt(e.score, ply, b.halfmove);
            if !pv_node
                && e.score != NO_SCORE
                && (e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && s >= beta)
                    || (e.bound == BOUND_UPPER && s <= alpha))
            {
                return s;
            }
        }
        let (raw, mut stand) = if in_check {
            (NO_SCORE, -INF)
        } else {
            let raw = match tte {
                Some(e) if e.eval != NO_SCORE => e.eval,
                _ => self.eval(b),
            };
            let mut s = self.corrected(b, raw, ply);
            if let Some(e) = tte {
                let ts = score_from_tt(e.score, ply, b.halfmove);
                if e.score != NO_SCORE
                    && (e.bound == BOUND_EXACT
                        || (e.bound == BOUND_LOWER && ts > s)
                        || (e.bound == BOUND_UPPER && ts < s))
                {
                    s = ts;
                }
            }
            (raw, s)
        };
        if !in_check {
            if stand >= beta {
                if tte.is_none() {
                    self.shared.tt.store(b.hash, Move::NULL, 0, BOUND_LOWER, tt_pv, score_to_tt(stand, ply), raw);
                }
                return if stand.abs() < MATE_BOUND { (stand + beta) / 2 } else { stand };
            }
            if stand > alpha {
                alpha = stand;
            }
        }
        let futility = stand + p().qs_futility;
        let thr = if in_check { 0 } else { threats(b) };
        let mut picker = Picker::new(tt_move, Move::NULL, true);
        let mut best = stand;
        let mut best_move = Move::NULL;
        let mut moves = 0;
        loop {
            let m = picker.next(self, b, ply, thr);
            if m.is_null() {
                break;
            }
            if best > -MATE_BOUND {
                if !in_check {
                    if !m.is_noisy() {
                        continue;
                    }
                    if m.is_promo() && m.promo_piece() != QUEEN {
                        continue;
                    }
                    if m.is_capture() && futility <= alpha && !b.see_ge(m, 1) {
                        best = best.max(futility);
                        continue;
                    }
                    if !b.see_ge(m, -20) {
                        continue;
                    }
                } else {
                    if !m.is_noisy() && moves >= 2 {
                        break;
                    }
                    if m.is_noisy() && !b.see_ge(m, -20) {
                        continue;
                    }
                }
            }
            self.shared.tt.prefetch(b.key_after(m));
            let nb = self.make(b, m, ply);
            moves += 1;
            let s = -self.qsearch(&nb, -beta, -alpha, ply + 1, pv_node);
            self.unmake();
            if self.stopped {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    best_move = m;
                    if pv_node {
                        self.update_pv(ply, m);
                    }
                    if s >= beta {
                        break;
                    }
                    alpha = s;
                }
            }
        }
        if in_check && moves == 0 {
            return -MATE + ply as i32;
        }
        if best >= beta && best.abs() < MATE_BOUND {
            best = (best + beta) / 2;
        }
        let bound = if best >= beta { BOUND_LOWER } else { BOUND_UPPER };
        self.shared.tt.store(b.hash, best_move, 0, bound, tt_pv, score_to_tt(best, ply), raw);
        let _ = &mut stand;
        best
    }

    // ---------- main search ----------

    #[allow(clippy::too_many_arguments)]
    fn search(&mut self, b: &Board, mut alpha: i32, mut beta: i32, mut depth: i32, ply: usize, cut: bool) -> i32 {
        let pv_node = beta - alpha > 1;
        let root = ply == 0;
        if pv_node {
            self.pv_len[ply] = 0;
        }
        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply, pv_node);
        }
        if self.check_time() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        let in_check = b.in_check();
        let excluded = self.stack[ply].excluded;

        if !root {
            if b.halfmove >= 100 || b.insufficient_material() || self.is_repetition(b, ply) {
                if b.halfmove >= 100 && in_check && b.legal_moves().len == 0 {
                    return -MATE + ply as i32;
                }
                return 1 - (self.nodes & 2) as i32;
            }
            if ply >= MAX_PLY {
                return if in_check { 0 } else { self.eval(b) };
            }
            // Mate distance pruning.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let tte = if excluded.is_null() { self.shared.tt.probe(b.hash) } else { None };
        let mut tt_move = Move::NULL;
        let mut tt_score = NO_SCORE;
        let mut tt_depth = -1;
        let mut tt_bound = BOUND_NONE;
        let tt_pv = pv_node || tte.map_or(false, |e| e.pv);
        if let Some(e) = tte {
            tt_move = e.mv;
            tt_depth = e.depth;
            tt_bound = e.bound;
            if e.score != NO_SCORE {
                tt_score = score_from_tt(e.score, ply, b.halfmove);
            }
        }
        if root && self.best_move != Move::NULL {
            tt_move = self.best_move;
        }
        self.stack[ply].tt_pv = tt_pv;
        self.stack[ply].in_check = in_check;

        // TT cutoff.
        if !pv_node
            && tt_score != NO_SCORE
            && tt_depth >= depth
            && b.halfmove < 90
            && (tt_bound == BOUND_EXACT
                || (tt_bound == BOUND_LOWER && tt_score >= beta)
                || (tt_bound == BOUND_UPPER && tt_score <= alpha))
        {
            if tt_score >= beta && !tt_move.is_null() && !tt_move.is_noisy() {
                let bonus = self.hist_bonus(depth);
                let thr = threats(b);
                if b.is_legal(tt_move) {
                    self.update_quiet(b, tt_move, ply, thr, bonus);
                }
            }
            return tt_score;
        }

        // Static evaluation.
        let raw_eval;
        let eval;
        if in_check {
            raw_eval = NO_SCORE;
            eval = NO_SCORE;
            self.stack[ply].static_eval = NO_SCORE;
        } else if !excluded.is_null() {
            raw_eval = NO_SCORE;
            eval = self.stack[ply].static_eval;
        } else {
            raw_eval = match tte {
                Some(e) if e.eval != NO_SCORE => e.eval,
                _ => self.eval(b),
            };
            let se = self.corrected(b, raw_eval, ply);
            self.stack[ply].static_eval = se;
            // TT score can refine the eval used for pruning.
            eval = if tt_score != NO_SCORE
                && (tt_bound == BOUND_EXACT
                    || (tt_bound == BOUND_LOWER && tt_score > se)
                    || (tt_bound == BOUND_UPPER && tt_score < se))
            {
                tt_score
            } else {
                se
            };
            if tte.is_none() {
                self.shared.tt.store(b.hash, Move::NULL, -1, BOUND_NONE, tt_pv, NO_SCORE, raw_eval);
            }
        }
        let static_eval = self.stack[ply].static_eval;

        let improving = !in_check
            && ply >= 2
            && (if self.stack[ply - 2].static_eval != NO_SCORE {
                static_eval > self.stack[ply - 2].static_eval
            } else {
                ply >= 4 && self.stack[ply - 4].static_eval != NO_SCORE && static_eval > self.stack[ply - 4].static_eval
            });
        let opp_worsening = !in_check
            && ply >= 1
            && self.stack[ply - 1].static_eval != NO_SCORE
            && static_eval > -self.stack[ply - 1].static_eval;

        self.stack[ply + 1].killer = Move::NULL;
        self.stack[ply + 2].cutoffs = 0;
        let pr = p();

        // Hindsight depth adjustment.
        if !root && !in_check && excluded.is_null() && ply >= 1 {
            let prev = self.stack[ply - 1];
            if prev.reduction >= 3 && prev.static_eval != NO_SCORE && static_eval + prev.static_eval < 0 {
                depth += 1;
            }
        }

        if !pv_node && !in_check && excluded.is_null() {
            // Reverse futility pruning.
            if depth <= pr.rfp_depth
                && eval < MATE_BOUND
                && eval - pr.rfp_margin * (depth - improving as i32) - 20 * opp_worsening as i32 >= beta
                && (tt_move.is_null() || tt_move.is_noisy() == false || tt_bound != BOUND_UPPER)
            {
                return (eval + beta) / 2;
            }
            // Razoring.
            if depth <= 4 && eval + pr.razor_margin * depth < alpha {
                let s = self.qsearch(b, alpha, alpha + 1, ply, false);
                if s <= alpha {
                    return s;
                }
            }
            // Null move pruning.
            if depth >= 3
                && eval >= beta
                && static_eval >= beta - 20 * depth + 180
                && ply >= 1
                && !self.stack[ply - 1].mv.is_null()
                && b.has_non_pawn(b.stm)
                && beta > -MATE_BOUND
                && !(tt_bound == BOUND_UPPER && tt_score != NO_SCORE && tt_score < beta)
            {
                let r = pr.nmp_base + depth / pr.nmp_div + ((eval - beta) / pr.nmp_eval_div).min(3);
                let nb = b.make_null();
                self.acc.push_null();
                self.keys.push(b.hash);
                self.stack[ply].mv = Move::NULL;
                self.stack[ply].cont_idx = NULL_CONT;
                self.stack[ply].cont_noisy = 0;
                self.nodes += 1;
                let s = -self.search(&nb, -beta, -beta + 1, depth - r, ply + 1, !cut);
                self.unmake();
                if self.stopped {
                    return 0;
                }
                if s >= beta {
                    let s = if s >= MATE_BOUND { beta } else { s };
                    if depth < 14 {
                        return s;
                    }
                    // Verification at high depth.
                    let v = self.search(b, beta - 1, beta, depth - r, ply, false);
                    if v >= beta {
                        return s;
                    }
                }
            }
        }

        // Internal iterative reduction.
        if (pv_node || cut) && depth >= 4 && tt_move.is_null() && excluded.is_null() {
            depth -= 1 + (pv_node && depth >= 8) as i32;
        }

        // ProbCut.
        let pc_beta = beta + pr.probcut_margin - 60 * improving as i32;
        if !pv_node
            && !in_check
            && depth >= 5
            && excluded.is_null()
            && beta.abs() < MATE_BOUND
            && !(tt_score != NO_SCORE && tt_depth >= depth - 3 && tt_score < pc_beta)
        {
            let thr = threats(b);
            let mut picker = Picker::new(if tt_move.is_noisy() { tt_move } else { Move::NULL }, Move::NULL, true);
            loop {
                let m = picker.next(self, b, ply, thr);
                if m.is_null() {
                    break;
                }
                if !m.is_noisy() || !b.see_ge(m, pc_beta - static_eval) {
                    continue;
                }
                self.shared.tt.prefetch(b.key_after(m));
                let nb = self.make(b, m, ply);
                let mut s = -self.qsearch(&nb, -pc_beta, -pc_beta + 1, ply + 1, false);
                if s >= pc_beta {
                    s = -self.search(&nb, -pc_beta, -pc_beta + 1, depth - 4, ply + 1, !cut);
                }
                self.unmake();
                if self.stopped {
                    return 0;
                }
                if s >= pc_beta {
                    self.shared.tt.store(b.hash, m, depth - 3, BOUND_LOWER, tt_pv, score_to_tt(s, ply), raw_eval);
                    return if s.abs() < MATE_BOUND { s - (pc_beta - beta) } else { s };
                }
            }
        }

        // ---------- move loop ----------
        let thr = threats(b);
        let killer = self.stack[ply].killer;
        let mut picker = Picker::new(tt_move, killer, false);
        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut moves = 0usize;
        let mut quiets: [Move; 64] = [Move::NULL; 64];
        let mut nq = 0;
        let mut noisies: [Move; 32] = [Move::NULL; 32];
        let mut nn = 0;
        let orig_alpha = alpha;
        let lmp_limit = (pr.lmp_base + depth * depth) / (2 - improving as i32);

        loop {
            let m = picker.next(self, b, ply, thr);
            if m.is_null() {
                break;
            }
            if m == excluded {
                continue;
            }
            let is_quiet = !m.is_noisy();
            let hist_score = if is_quiet { self.quiet_score(b, m, ply, thr) } else { self.noisy_score(b, m) };
            let base_r = lmr(depth, moves + 1);

            // Shallow-depth pruning.
            if !root && best > -MATE_BOUND && b.has_non_pawn(b.stm) {
                let lmr_depth = (depth - base_r / 1024).max(0);
                if is_quiet {
                    if moves as i32 >= lmp_limit {
                        picker.skip_quiets = true;
                        continue;
                    }
                    if !in_check
                        && lmr_depth <= 8
                        && static_eval + pr.fut_base + pr.fut_mult * lmr_depth <= alpha
                        && hist_score < 12000
                    {
                        picker.skip_quiets = true;
                        continue;
                    }
                    if lmr_depth <= 5 && hist_score < -pr.hist_prune * depth {
                        continue;
                    }
                    if !b.see_ge(m, -pr.see_quiet * lmr_depth * lmr_depth) {
                        continue;
                    }
                } else if depth <= 8 && !b.see_ge(m, -pr.see_noisy * depth * depth) {
                    continue;
                }
            }

            // Singular extensions.
            let mut ext = 0;
            if !root
                && m == tt_move
                && excluded.is_null()
                && depth >= pr.se_depth
                && tt_score != NO_SCORE
                && tt_score.abs() < MATE_BOUND
                && tt_bound & BOUND_LOWER != 0
                && tt_depth >= depth - 3
                && ply < 2 * self.root_depth as usize
            {
                let s_beta = tt_score - pr.se_mult * depth / 16 - (tt_pv && !pv_node) as i32 * depth;
                let s_depth = (depth - 1) / 2;
                self.stack[ply].excluded = m;
                let s = self.search(b, s_beta - 1, s_beta, s_depth, ply, cut);
                self.stack[ply].excluded = Move::NULL;
                if self.stopped {
                    return 0;
                }
                if s < s_beta {
                    ext = 1;
                    if !pv_node && s < s_beta - pr.se_double {
                        ext = 2;
                        if is_quiet && s < s_beta - pr.se_triple {
                            ext = 3;
                        }
                    }
                } else if s_beta >= beta && s.abs() < MATE_BOUND {
                    return s_beta; // multi-cut
                } else if tt_score >= beta {
                    ext = -2 + pv_node as i32;
                } else if cut {
                    ext = -2;
                } else if tt_score <= alpha {
                    ext = -1;
                }
            }

            self.shared.tt.prefetch(b.key_after(m));
            let nodes_before = self.nodes;
            let nb = self.make(b, m, ply);
            moves += 1;
            let new_depth = depth - 1 + ext;
            let mut s;

            if moves == 1 {
                s = -self.search(&nb, -beta, -alpha, new_depth, ply + 1, !pv_node && !cut);
            } else {
                // Late move reductions.
                let mut r = 0;
                if depth >= 2 && moves > 1 + root as usize + pv_node as usize {
                    let mut rr = base_r;
                    rr += (!pv_node) as i32 * 1024 / 2;
                    rr -= tt_pv as i32 * 1024;
                    rr += cut as i32 * 2048;
                    rr -= improving as i32 * 512;
                    rr -= nb.in_check() as i32 * 512;
                    if tt_move.is_noisy() {
                        rr += 512;
                    }
                    if m == killer {
                        rr -= 768;
                    }
                    if self.stack[ply + 1].cutoffs > 3 {
                        rr += 1024;
                    }
                    if is_quiet {
                        rr -= hist_score * 1024 / pr.lmr_hist_div;
                    } else {
                        rr -= hist_score * 1024 / (pr.lmr_hist_div * 2);
                        rr = rr.min(2048);
                    }
                    r = (rr / 1024).clamp(0, new_depth.max(1) - 1).max(0);
                    if !is_quiet && r > 0 && pv_node {
                        r -= 1;
                    }
                }
                self.stack[ply].reduction = r;
                s = -self.search(&nb, -alpha - 1, -alpha, new_depth - r, ply + 1, true);
                self.stack[ply].reduction = 0;
                if s > alpha && r > 0 {
                    // Deeper/shallower re-search based on the reduced result.
                    let deeper = s > best + 40 + 2 * new_depth;
                    let shallower = s < best + 8;
                    let nd = new_depth + deeper as i32 - shallower as i32;
                    if nd > new_depth - r {
                        s = -self.search(&nb, -alpha - 1, -alpha, nd, ply + 1, !cut);
                    }
                    if is_quiet {
                        let bonus = if s > alpha { self.hist_bonus(depth) } else { -self.hist_bonus(depth) };
                        let pc_to = b.piece_at(m.from()) as usize * 64 + m.to() as usize;
                        for back in [1usize, 2] {
                            if ply >= back {
                                let e = self.stack[ply - back];
                                gravity(&mut self.hist.cont[e.cont_noisy][e.cont_idx][pc_to], bonus / 2);
                            }
                        }
                    }
                }
                if pv_node && s > alpha && s < beta {
                    s = -self.search(&nb, -beta, -alpha, new_depth, ply + 1, false);
                }
            }
            self.unmake();
            if self.stopped {
                return 0;
            }
            if root {
                self.node_table[m.from() as usize][m.to() as usize] += self.nodes - nodes_before;
            }

            if s > best {
                best = s;
                if s > alpha {
                    best_move = m;
                    if pv_node {
                        self.update_pv(ply, m);
                    }
                    if s >= beta {
                        break;
                    }
                    alpha = s;
                }
            }
            if m != best_move {
                if is_quiet && nq < 64 {
                    quiets[nq] = m;
                    nq += 1;
                } else if !is_quiet && nn < 32 {
                    noisies[nn] = m;
                    nn += 1;
                }
            }
        }

        if moves == 0 {
            return if !excluded.is_null() {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                0
            };
        }

        // History updates.
        if best >= beta {
            self.stack[ply].cutoffs += 1;
            let bonus = self.hist_bonus(depth + (best > beta + 80) as i32);
            let malus = bonus;
            if !best_move.is_noisy() {
                self.update_quiet(b, best_move, ply, thr, bonus);
                for &q in &quiets[..nq] {
                    self.update_quiet(b, q, ply, thr, -malus);
                }
                self.stack[ply].killer = best_move;
            } else {
                self.update_capture(b, best_move, bonus);
            }
            for &c in &noisies[..nn] {
                self.update_capture(b, c, -malus);
            }
            // Penalise the opponent's previous quiet move that led to an early cutoff.
        }

        if root && !best_move.is_null() {
            self.best_move = best_move;
        }
        if excluded.is_null() {
            let bound = if best >= beta {
                BOUND_LOWER
            } else if best > orig_alpha {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            // Correction history update.
            if !in_check
                && (best_move.is_null() || !best_move.is_noisy())
                && !(bound == BOUND_LOWER && best <= static_eval)
                && !(bound == BOUND_UPPER && best >= static_eval)
                && best.abs() < MATE_BOUND
            {
                self.update_correction(b, ply, depth, best - static_eval);
            }
            let store_move = if best_move.is_null() { tt_move } else { best_move };
            self.shared.tt.store(b.hash, store_move, depth, bound, tt_pv, score_to_tt(best, ply), raw_eval);
        }
        best
    }

    #[inline]
    fn hist_bonus(&self, depth: i32) -> i32 {
        let pr = p();
        (pr.hist_bonus_mult * depth - pr.hist_bonus_base).clamp(0, pr.hist_bonus_max)
    }

    // ---------- iterative deepening ----------

    pub fn setup(&mut self, keys: &[u64], limits: &Limits, soft_ms: u64, hard_ms: u64) {
        self.keys.clear();
        self.keys.extend_from_slice(keys);
        self.limits = limits.clone();
        self.soft_ms = soft_ms;
        self.hard_ms = hard_ms;
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.completed_depth = 0;
        self.best_move = Move::NULL;
        self.best_score = -INF;
        for e in self.stack.iter_mut() {
            *e = PLY0;
        }
        for row in self.node_table.iter_mut() {
            row.fill(0);
        }
    }

    pub fn iterate(&mut self, root: &Board) -> SearchResult {
        self.acc.reset(root);
        let max_depth = self.limits.depth.unwrap_or(MAX_PLY as i32 - 10).min(MAX_PLY as i32 - 10);
        let root_moves = root.legal_moves();
        let mut score = 0;
        let mut best = Move::NULL;
        let mut ponder = Move::NULL;
        let mut stability = 0;
        let mut prev_best = Move::NULL;
        let mut prev_score = NO_SCORE;
        if root_moves.len == 0 {
            return SearchResult { best: Move::NULL, ponder: Move::NULL, score: 0, depth: 0, nodes: 0 };
        }
        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.seldepth = 0;
            let mut delta = p().asp_window;
            let (mut alpha, mut beta) = if depth >= 4 {
                ((score - delta).max(-INF), (score + delta).min(INF))
            } else {
                (-INF, INF)
            };
            let mut d = depth;
            let s;
            loop {
                let r = self.search(root, alpha, beta, d.max(1), 0, false);
                if self.stopped {
                    s = r;
                    break;
                }
                if r <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (r - delta).max(-INF);
                    d = depth;
                } else if r >= beta {
                    beta = (r + delta).min(INF);
                    if r.abs() < MATE_BOUND {
                        d = (d - 1).max(depth - 3);
                    }
                } else {
                    s = r;
                    break;
                }
                delta += delta * 2 / 3;
                if !self.silent && self.id == 0 && self.start.elapsed().as_millis() > 2000 {
                    self.print_info(depth, r, if r <= alpha { "upperbound" } else { "lowerbound" });
                }
            }
            if self.stopped && depth > 1 {
                break;
            }
            score = s;
            best = self.pv[0][0];
            if best.is_null() {
                best = self.best_move;
            }
            ponder = if self.pv_len[0] > 1 { self.pv[0][1] } else { Move::NULL };
            self.completed_depth = depth;
            self.best_score = score;
            if !self.silent && self.id == 0 {
                self.print_info(depth, score, "");
            }
            if self.id != 0 {
                continue;
            }
            // Soft limits.
            if let Some(sn) = self.limits.soft_nodes {
                if self.nodes >= sn {
                    break;
                }
            }
            if best == prev_best {
                stability = (stability + 1).min(10);
            } else {
                stability = 0;
            }
            prev_best = best;
            if self.soft_ms != u64::MAX && depth >= 4 {
                let pr = p();
                let total = self.nodes.max(1);
                let bn = self.node_table[best.from() as usize][best.to() as usize];
                let frac = bn as f64 / total as f64;
                let node_scale = (pr.tm_node_base as f64 / 100.0 - frac) * (pr.tm_node_mult as f64 / 100.0);
                let stab_scale = [2.2, 1.6, 1.3, 1.1, 1.0, 0.95, 0.9, 0.85, 0.8, 0.78, 0.75][stability];
                let score_scale = if prev_score != NO_SCORE {
                    (1.0 + (prev_score - score).clamp(-20, 60) as f64 * 0.012).clamp(0.8, 1.6)
                } else {
                    1.0
                };
                let limit = self.soft_ms as f64 * node_scale * stab_scale * score_scale;
                if self.start.elapsed().as_millis() as f64 >= limit {
                    break;
                }
            }
            prev_score = score;
            if let Some(mt) = self.limits.movetime {
                let _ = mt;
            }
        }
        if best.is_null() {
            best = root_moves.moves[0];
        }
        SearchResult { best, ponder, score, depth: self.completed_depth, nodes: self.nodes }
    }

    fn print_info(&self, depth: i32, score: i32, bound: &str) {
        let ms = self.start.elapsed().as_millis() as u64;
        let nodes = self.shared.total_nodes().max(self.nodes);
        let nps = nodes * 1000 / ms.max(1);
        let sc = if score.abs() >= MATE_BOUND {
            let m = if score > 0 { (MATE - score + 1) / 2 } else { -(MATE + score) / 2 };
            format!("mate {}", m)
        } else {
            format!("cp {}", score)
        };
        let mut pv = String::new();
        for i in 0..self.pv_len[0] {
            pv.push(' ');
            pv.push_str(&self.pv[0][i].to_uci());
        }
        println!(
            "info depth {} seldepth {} score {}{}{} nodes {} nps {} hashfull {} time {} pv{}",
            depth,
            self.seldepth,
            sc,
            if bound.is_empty() { "" } else { " " },
            bound,
            nodes,
            nps,
            self.shared.tt.hashfull(),
            ms,
            pv
        );
    }

    pub fn clear(&mut self) {
        self.hist.clear();
    }
}

/// Computes soft/hard time limits (ms) for the side to move.
pub fn time_limits(l: &Limits, overhead: u64) -> (u64, u64) {
    if let Some(mt) = l.movetime {
        let t = mt.saturating_sub(overhead).max(1);
        return (u64::MAX, t);
    }
    if let Some(t) = l.time {
        let pr = p();
        let t = t.saturating_sub(overhead).max(1);
        let mtg = l.movestogo.unwrap_or(25).clamp(1, 50);
        let base = t / mtg + l.inc * 3 / 4;
        let soft = (base * pr.tm_soft as u64 / 100).min(t * 2 / 5);
        let hard = (base * pr.tm_hard as u64 / 100).min(t * 3 / 4);
        return (soft.max(1), hard.max(1));
    }
    (u64::MAX, u64::MAX)
}
