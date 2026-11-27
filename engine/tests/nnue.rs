use tianji::board::Board;
use tianji::nnue::*;
use tianji::types::*;

fn flip(b: &Board) -> Board {
    // colour-flipped mirror position
    let fen = b.to_fen();
    let parts: Vec<&str> = fen.split(' ').collect();
    let rows: Vec<String> = parts[0]
        .split('/')
        .rev()
        .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
        .collect();
    let stm = if parts[1] == "w" { "b" } else { "w" };
    let castle: String = if parts[2] == "-" {
        "-".into()
    } else {
        let mut v: Vec<char> = parts[2]
            .chars()
            .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
            .collect();
        v.sort_by_key(|c| "KQkq".find(*c).unwrap());
        v.into_iter().collect()
    };
    Board::from_fen(&format!("{} {} {} - 0 1", rows.join("/"), stm, castle)).unwrap()
}

#[test]
fn incremental_matches_scratch() {
    tianji::init();
    for (kb, mirror) in [(1usize, false), (4, true), (16, true)] {
        set_network(random_network(kb, 64, 8, mirror, 7 + kb as u64));
        let net = net().unwrap();
        let mut rng = Rng(99 + kb as u64);
        let mut acc = AccStack::new(400);
        for _game in 0..40 {
            let mut b = Board::startpos();
            acc.reset(&b);
            let mut boards = vec![b];
            for _ply in 0..200 {
                let l = b.legal_moves();
                if l.len == 0 {
                    break;
                }
                let e1 = acc.evaluate(&b);
                let e2 = evaluate_scratch(net, &b);
                assert_eq!(e1, e2, "kb={} fen={}", kb, b.to_fen());
                assert_eq!(e2, evaluate_scratch(net, &flip(&b)), "symmetry {}", b.to_fen());
                // occasionally pop back to test lazy walk-back
                if rng.next() % 7 == 0 && boards.len() > 2 {
                    acc.pop();
                    boards.pop();
                    b = *boards.last().unwrap();
                    continue;
                }
                let m = l.moves[rng.below(l.len as u64) as usize];
                let nb = b.make_move(m);
                acc.push(&b, m, &nb);
                b = nb;
                boards.push(b);
            }
        }
    }
    clear_network();
}
