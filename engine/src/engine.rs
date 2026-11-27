//! Search controller: owns the workers, runs Lazy SMP, picks the final move.

use crate::board::Board;
use crate::search::*;
use crate::types::Move;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

pub struct Engine {
    pub shared: Arc<Shared>,
    pub workers: Arc<Mutex<Vec<Worker>>>,
    pub threads: usize,
    pub hash_mb: usize,
    pub overhead: u64,
}

impl Engine {
    pub fn new(hash_mb: usize, threads: usize) -> Engine {
        let shared = Arc::new(Shared::new(hash_mb, threads));
        let workers = (0..threads).map(|i| Worker::new(i, shared.clone())).collect();
        Engine { shared, workers: Arc::new(Mutex::new(workers)), threads, hash_mb, overhead: 10 }
    }

    pub fn resize(&mut self, hash_mb: usize, threads: usize) {
        let hist_keep = hash_mb == self.hash_mb && threads == self.threads;
        if hist_keep {
            return;
        }
        *self = Engine { overhead: self.overhead, ..Engine::new(hash_mb, threads) };
    }

    pub fn new_game(&self) {
        self.shared.tt.clear();
        for w in self.workers.lock().unwrap().iter_mut() {
            w.clear();
        }
    }

    /// Runs a search synchronously (call from a dedicated thread for UCI).
    pub fn search(&self, root: &Board, keys: &[u64], limits: &Limits, silent: bool) -> SearchResult {
        let (soft, hard) = if limits.infinite { (u64::MAX, u64::MAX) } else { time_limits(limits, self.overhead) };
        self.shared.stop.store(false, Ordering::SeqCst);
        for n in &self.shared.nodes {
            n.store(0, Ordering::Relaxed);
        }
        self.shared.tt.new_search();
        let mut workers = self.workers.lock().unwrap();
        let mut results: Vec<(i32, i32, Move, Move)> = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for w in workers.iter_mut() {
                w.silent = silent || w.id != 0;
                w.setup(keys, limits, soft, hard);
                let b = *root;
                let shared = self.shared.clone();
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn_scoped(s, move || {
                            let r = w.iterate(&b);
                            if w.id == 0 {
                                shared.stop.store(true, Ordering::SeqCst);
                            }
                            shared.nodes[w.id].store(r.nodes, Ordering::Relaxed);
                            (r.depth, r.score, r.best, r.ponder)
                        })
                        .unwrap(),
                );
            }
            for h in handles {
                results.push(h.join().unwrap());
            }
        });
        // Main thread's move unless a helper completed a deeper iteration with a score at least as good.
        let mut best = results[0];
        for &r in &results[1..] {
            if r.0 > best.0 && r.1 >= best.1 && !r.2.is_null() {
                best = r;
            }
        }
        SearchResult { best: best.2, ponder: best.3, score: best.1, depth: best.0, nodes: self.shared.total_nodes() }
    }
}
