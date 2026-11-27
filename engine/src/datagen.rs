//! Self-play data generation: `tianji datagen <out_dir> [threads] [games_per_thread] [soft_nodes] [seed]`.
//! Output: text shards `<FEN> | <white cp> | <white result>` (see DESIGN.md).

use crate::board::Board;
use crate::engine::Engine;
use crate::search::{Limits, MATE_BOUND};
use crate::types::*;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub struct Config {
    pub out_dir: String,
    pub threads: usize,
    pub games: u64,
    pub soft_nodes: u64,
    pub seed: u64,
    pub random_plies: usize,
}

pub fn cli(args: &[String]) {
    let get = |i: usize, d: u64| args.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
    let cfg = Config {
        out_dir: args.first().cloned().unwrap_or_else(|| "data".to_string()),
        threads: get(1, 1) as usize,
        games: get(2, 1000),
        soft_nodes: get(3, 5000),
        seed: get(4, 0x7151_A11),
        random_plies: get(5, 8) as usize,
    };
    run(&cfg);
}

pub fn run(cfg: &Config) {
    std::fs::create_dir_all(&cfg.out_dir).expect("create out dir");
    let positions = Arc::new(AtomicU64::new(0));
    let games = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicU64::new(0));
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for t in 0..cfg.threads {
            let positions = positions.clone();
            let games = games.clone();
            let done = done.clone();
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, move || {
                    worker(cfg, t, &positions, &games);
                    done.fetch_add(1, Ordering::SeqCst);
                })
                .unwrap();
        }
        // progress reporter
        let positions = positions.clone();
        let games = games.clone();
        let threads = cfg.threads as u64;
        s.spawn(move || loop {
            for _ in 0..30 {
                if done.load(Ordering::SeqCst) >= threads {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            let g = games.load(Ordering::Relaxed);
            let p = positions.load(Ordering::Relaxed);
            let secs = start.elapsed().as_secs_f64();
            eprintln!("datagen: {} games, {} positions, {:.0} pos/s", g, p, p as f64 / secs);
            if done.load(Ordering::SeqCst) >= threads {
                break;
            }
        });
    });
}

fn random_opening(rng: &mut Rng, plies: usize) -> Option<(Board, Vec<u64>)> {
    let mut b = Board::startpos();
    let mut keys = Vec::new();
    let n = plies + (rng.next() % 2) as usize;
    for _ in 0..n {
        let l = b.legal_moves();
        if l.len == 0 {
            return None;
        }
        let m = l.moves[rng.below(l.len as u64) as usize];
        keys.push(b.hash);
        b = b.make_move(m);
    }
    if b.legal_moves().len == 0 {
        return None;
    }
    Some((b, keys))
}

fn worker(cfg: &Config, tid: usize, positions: &AtomicU64, games: &AtomicU64) {
    let mut rng = Rng(cfg.seed ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let path = format!("{}/data_{:x}_{}.txt", cfg.out_dir, cfg.seed, tid);
    let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).expect("open shard");
    let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
    let engine = Engine::new(8, 1);
    let mut lines: Vec<(String, i32)> = Vec::with_capacity(512);
    for _ in 0..cfg.games {
        let Some((mut b, mut keys)) = random_opening(&mut rng, cfg.random_plies) else { continue };
        engine.new_game();
        // Reject very unbalanced openings.
        let probe = engine.search(&b, &keys, &Limits { nodes: Some(20_000), ..Default::default() }, true);
        if probe.score.abs() > 400 {
            continue;
        }
        lines.clear();
        let mut win_plies = 0;
        let mut draw_plies = 0;
        let result: f32; // white-relative
        let mut ply = 0;
        loop {
            let l = b.legal_moves();
            if l.len == 0 {
                result = if b.in_check() { if b.stm == WHITE { 0.0 } else { 1.0 } } else { 0.5 };
                break;
            }
            if b.halfmove >= 100 || b.insufficient_material() || repeated(&b, &keys) {
                result = 0.5;
                break;
            }
            let lim = Limits { soft_nodes: Some(cfg.soft_nodes), nodes: Some(cfg.soft_nodes * 8), ..Default::default() };
            let r = engine.search(&b, &keys, &lim, true);
            let m = r.best;
            if m.is_null() {
                result = 0.5;
                break;
            }
            let score = r.score; // side to move
            let white_score = if b.stm == WHITE { score } else { -score };
            // Adjudication.
            if score.abs() >= 2500 {
                win_plies += 1;
            } else {
                win_plies = 0;
            }
            if win_plies >= 4 {
                result = if white_score > 0 { 1.0 } else { 0.0 };
                break;
            }
            if ply >= 80 && score.abs() <= 10 {
                draw_plies += 1;
            } else {
                draw_plies = 0;
            }
            if draw_plies >= 12 {
                result = 0.5;
                break;
            }
            if !b.in_check() && !m.is_noisy() && score.abs() < MATE_BOUND {
                lines.push((b.to_fen(), white_score));
            }
            keys.push(b.hash);
            b = b.make_move(m);
            ply += 1;
        }
        let rs = if result == 1.0 { "1.0" } else if result == 0.0 { "0.0" } else { "0.5" };
        for (fen, sc) in &lines {
            writeln!(out, "{} | {} | {}", fen, sc, rs).unwrap();
        }
        positions.fetch_add(lines.len() as u64, Ordering::Relaxed);
        games.fetch_add(1, Ordering::Relaxed);
    }
    out.flush().unwrap();
}

fn repeated(b: &Board, keys: &[u64]) -> bool {
    let n = keys.len();
    let lim = (b.halfmove as usize).min(n);
    let mut count = 0;
    let mut i = 4;
    while i <= lim {
        if keys[n - i] == b.hash {
            count += 1;
            if count >= 2 {
                return true;
            }
        }
        i += 2;
    }
    false
}
