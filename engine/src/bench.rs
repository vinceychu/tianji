//! Fixed-depth bench: the node count is the search signature of a commit.

use crate::board::Board;
use crate::engine::Engine;
use crate::search::Limits;

pub const DEPTH: i32 = 12;

pub const FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2QKB1R w KQ - 1 8",
    "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 4 14",
    "r2q1rk1/1b1nbppp/pp1ppn2/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 w - - 0 11",
    "6k1/5pp1/4p2p/3pP3/1r1P4/5PP1/R5KP/8 w - - 0 35",
    "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
    "r1b2rk1/2q1b1pp/p2ppn2/1p6/3QP3/1BN1B3/PPP3PP/R4RK1 w - - 0 15",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "3r1rk1/2qn1ppp/p3p3/1p2b3/4P3/1BN1Q3/PPP3PP/3R1R1K w - - 2 20",
    "8/8/8/4k3/8/8/2K5/3Q4 w - - 0 1",
    "1r3k2/4q3/2Pp3b/3Bp3/2Q2p2/1p1P2P1/1P2KP2/3N4 w - - 0 1",
];

pub fn run(depth: i32) {
    let engine = Engine::new(16, 1);
    let mut nodes = 0u64;
    let t = std::time::Instant::now();
    for fen in FENS {
        let b = Board::from_fen(fen).expect(fen);
        engine.new_game();
        let l = Limits { depth: Some(depth), ..Default::default() };
        let r = engine.search(&b, &[], &l, true);
        nodes += r.nodes;
    }
    let ms = t.elapsed().as_millis().max(1) as u64;
    println!("{} nodes {} nps", nodes, nodes * 1000 / ms);
}
