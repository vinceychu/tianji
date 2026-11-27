//! UCI protocol loop.

use crate::board::{Board, START_FEN};
use crate::engine::Engine;
use crate::nnue;
use crate::search::{self, Limits};
use std::io::BufRead;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::sync::Mutex;

pub const NAME: &str = concat!("Tianji ", env!("CARGO_PKG_VERSION"));

fn parse_position(tokens: &[&str]) -> Option<(Board, Vec<u64>)> {
    let i;
    let mut b = if tokens.get(1) == Some(&"startpos") {
        i = 2;
        Board::from_fen(START_FEN)?
    } else if tokens.get(1) == Some(&"fen") {
        let end = tokens.iter().position(|&t| t == "moves").unwrap_or(tokens.len());
        let fen = tokens[2..end].join(" ");
        i = end;
        Board::from_fen(&fen)?
    } else {
        return None;
    };
    let mut keys = Vec::new();
    if tokens.get(i) == Some(&"moves") {
        for t in &tokens[i + 1..] {
            let m = b.parse_uci_move(t)?;
            keys.push(b.hash);
            b = b.make_move(m);
        }
    }
    Some((b, keys))
}

fn parse_go(tokens: &[&str], stm: usize) -> Limits {
    let mut l = Limits::default();
    let mut i = 1;
    let num = |i: usize| tokens.get(i).and_then(|x| x.parse::<i64>().ok()).unwrap_or(0).max(0) as u64;
    while i < tokens.len() {
        match tokens[i] {
            "depth" => l.depth = Some(num(i + 1) as i32),
            "nodes" => l.nodes = Some(num(i + 1)),
            "movetime" => l.movetime = Some(num(i + 1)),
            "wtime" if stm == 0 => l.time = Some(num(i + 1)),
            "btime" if stm == 1 => l.time = Some(num(i + 1)),
            "winc" if stm == 0 => l.inc = num(i + 1),
            "binc" if stm == 1 => l.inc = num(i + 1),
            "movestogo" => l.movestogo = Some(num(i + 1)),
            "infinite" | "ponder" => l.infinite = true,
            _ => {}
        }
        i += 1;
    }
    l
}

pub fn run() {
    let engine = Arc::new(Mutex::new(Engine::new(16, 1)));
    let mut board = Board::startpos();
    let mut keys: Vec<u64> = Vec::new();
    let mut handle: Option<std::thread::JoinHandle<()>> = None;
    let tune = std::env::var("TIANJI_TUNE").is_ok();
    let shared_stop = {
        let e = engine.lock().unwrap();
        Arc::new(Mutex::new(e.shared.clone()))
    };
    let ss = shared_stop.clone();
    let stop_handle = move |h: &mut Option<std::thread::JoinHandle<()>>, _e: &Arc<Mutex<Engine>>| {
        if let Some(t) = h.take() {
            ss.lock().unwrap().stop.store(true, Ordering::SeqCst);
            t.join().ok();
        }
    };

    for line in std::io::stdin().lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                println!("id name {}", NAME);
                println!("id author Vincent Chu");
                println!("option name Hash type spin default 16 min 1 max 65536");
                println!("option name Threads type spin default 1 min 1 max 512");
                println!("option name Move Overhead type spin default 10 min 0 max 5000");
                println!("option name EvalFile type string default <embedded>");
                println!("option name Clear Hash type button");
                if tune {
                    for (n, d, lo, hi) in search::Params::list() {
                        println!("option name {} type spin default {} min {} max {}", n, d, lo, hi);
                    }
                }
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                stop_handle(&mut handle, &engine);
                engine.lock().unwrap().new_game();
            }
            "setoption" => {
                stop_handle(&mut handle, &engine);
                let ni = tokens.iter().position(|&t| t == "name");
                let vi = tokens.iter().position(|&t| t == "value");
                let name = match (ni, vi) {
                    (Some(n), Some(v)) => tokens[n + 1..v].join(" "),
                    (Some(n), None) => tokens[n + 1..].join(" "),
                    _ => continue,
                };
                let value = vi.map(|v| tokens[v + 1..].join(" ")).unwrap_or_default();
                let mut e = engine.lock().unwrap();
                match name.to_lowercase().as_str() {
                    "hash" => {
                        let mb = value.parse().unwrap_or(16);
                        let t = e.threads;
                        e.resize(mb, t);
                    }
                    "threads" => {
                        let t = value.parse().unwrap_or(1);
                        let mb = e.hash_mb;
                        e.resize(mb, t);
                    }
                    "move overhead" => e.overhead = value.parse().unwrap_or(10),
                    "clear hash" => e.new_game(),
                    "evalfile" => {
                        let r = if value == "<embedded>" || value.is_empty() {
                            nnue::load_embedded()
                        } else if value == "classical" {
                            nnue::clear_network();
                            Ok(())
                        } else {
                            nnue::load_file(&value)
                        };
                        if let Err(err) = r {
                            println!("info string EvalFile error: {}", err);
                        }
                    }
                    _ => {
                        if let Ok(v) = value.parse::<i32>() {
                            #[allow(static_mut_refs)]
                            unsafe {
                                if search::PARAMS.set(&name, v) {
                                    search::init_lmr();
                                }
                            }
                        }
                    }
                }
                *shared_stop.lock().unwrap() = e.shared.clone();
            }
            "position" => {
                stop_handle(&mut handle, &engine);
                if let Some((b, k)) = parse_position(&tokens) {
                    board = b;
                    keys = k;
                } else {
                    println!("info string invalid position");
                }
            }
            "go" => {
                stop_handle(&mut handle, &engine);
                if tokens.get(1) == Some(&"perft") {
                    let d = tokens.get(2).and_then(|x| x.parse().ok()).unwrap_or(5);
                    let t = std::time::Instant::now();
                    let mut total = 0;
                    for &m in board.legal_moves().as_slice() {
                        let n = if d > 1 { board.make_move(m).perft(d - 1) } else { 1 };
                        println!("{}: {}", m.to_uci(), n);
                        total += n;
                    }
                    println!("\nNodes searched: {} ({} ms)", total, t.elapsed().as_millis());
                    continue;
                }
                let limits = parse_go(&tokens, board.stm);
                let e = engine.clone();
                let b = board;
                let k = keys.clone();
                handle = Some(
                    std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn(move || {
                            let eng = e.lock().unwrap();
                            let r = eng.search(&b, &k, &limits, false);
                            let mut best = r.best;
                            if best.is_null() {
                                best = b.legal_moves().moves[0];
                            }
                            if r.ponder.is_null() {
                                println!("bestmove {}", best.to_uci());
                            } else {
                                println!("bestmove {} ponder {}", best.to_uci(), r.ponder.to_uci());
                            }
                        })
                        .unwrap(),
                );
            }
            "stop" | "ponderhit" => {
                stop_handle(&mut handle, &engine);
            }
            "quit" => {
                stop_handle(&mut handle, &engine);
                break;
            }
            "d" => println!("{}", board.to_fen()),
            "eval" => {
                let mut acc = nnue::AccStack::new(8);
                acc.reset(&board);
                println!("eval {} cp (side to move), hce {}", acc.evaluate(&board), crate::hce::evaluate(&board));
            }
            "bench" => {
                stop_handle(&mut handle, &engine);
                crate::bench::run(tokens.get(1).and_then(|x| x.parse().ok()).unwrap_or(crate::bench::DEPTH));
            }
            _ => {}
        }
    }
}
