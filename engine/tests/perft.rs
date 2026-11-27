use tianji::board::Board;

const CASES: &[(&str, &[u64])] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[20, 400, 8902, 197281, 4865609]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862, 4085603]),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624, 11030083]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422333, 15833292]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379, 2103487]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890, 3894594]),
    ("8/8/8/2k5/2pP4/8/B7/4K3 b - d3 0 3", &[8, 72, 492]),
    ("8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", &[15, 126, 1928, 13931, 206379]),
    ("8/5bk1/8/2Pp4/8/1K6/8/8 w - d6 0 1", &[8, 104, 736, 9287, 62297, 824064]),
    ("3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", &[18, 92, 1670, 10138, 185429, 1134888]),
    ("8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", &[13, 102, 1266, 10276, 135655, 1015133]),
    ("r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", &[26, 1141, 27826, 1274206]),
    ("r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", &[44, 1494, 50509, 1720476]),
    ("2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", &[11, 133, 1442, 19174, 266199, 3821001]),
    ("8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", &[29, 165, 5160, 31961, 1004658]),
    ("4k3/1P6/8/8/8/8/K7/8 w - - 0 1", &[9, 40, 472, 2661, 38983, 217342]),
    ("8/P1k5/K7/8/8/8/8/8 w - - 0 1", &[6, 27, 273, 1329, 18135, 92683]),
    ("K1k5/8/P7/8/8/8/8/8 w - - 0 1", &[2, 6, 13, 63, 382, 2217]),
    ("8/k1P5/8/1K6/8/8/8/8 w - - 0 1", &[10, 25, 268, 926, 10857, 43261]),
    ("8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", &[37, 183, 6559, 23527, 811573]),
];

#[test]
fn perft_suite() {
    tianji::init();
    for (fen, counts) in CASES {
        let b = Board::from_fen(fen).expect(fen);
        assert_eq!(b.to_fen().split(' ').next(), fen.split(' ').next());
        for (d, &c) in counts.iter().enumerate() {
            assert_eq!(b.perft(d as u32 + 1), c, "{} depth {}", fen, d + 1);
        }
    }
}

fn check_hash(b: &Board, d: u32) {
    assert_eq!(b.hash, b.compute_hash(), "{}", b.to_fen());
    if d == 0 {
        return;
    }
    for &m in b.legal_moves().as_slice() {
        let n = b.make_move(m);
        let fen = n.to_fen();
        let r = Board::from_fen(&fen).unwrap();
        assert_eq!(r.hash, n.hash, "fen roundtrip {}", fen);
        assert_eq!(r.pawn_hash, n.pawn_hash);
        check_hash(&n, d - 1);
    }
}

#[test]
fn incremental_hash() {
    tianji::init();
    for fen in [CASES[1].0, CASES[2].0, CASES[3].0, CASES[7].0] {
        check_hash(&Board::from_fen(fen).unwrap(), 3);
    }
}

#[test]
fn is_legal_matches_movegen() {
    tianji::init();
    use tianji::types::*;
    let mut rng = Rng(5);
    for (fen, _) in CASES {
        let mut b = Board::from_fen(fen).unwrap();
        for _ in 0..300 {
            let legal = b.legal_moves();
            if legal.len == 0 {
                break;
            }
            // every legal move passes; random encodings agree with movegen
            for &m in legal.as_slice() {
                assert!(b.is_legal(m), "{} {}", b.to_fen(), m.to_uci());
            }
            for _ in 0..200 {
                let m = Move((rng.next() & 0xFFFF) as u16);
                assert_eq!(b.is_legal(m), legal.contains(m), "{} {:?} {}", b.to_fen(), m, m.to_uci());
            }
            // moves from a sibling position
            let m = legal.moves[rng.below(legal.len as u64) as usize];
            b = b.make_move(m);
        }
    }
}
