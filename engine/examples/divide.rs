fn main() {
    tianji::init();
    let a: Vec<String> = std::env::args().collect();
    let b = tianji::board::Board::from_fen(&a[1]).unwrap();
    let d: u32 = a[2].parse().unwrap();
    for &m in b.legal_moves().as_slice() {
        let n = b.make_move(m);
        println!("{} {} {}", m.to_uci(), if d > 1 { n.perft(d - 1) } else { 1 }, n.to_fen());
    }
}
