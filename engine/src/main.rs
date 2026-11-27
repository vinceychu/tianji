fn main() {
    tianji::init();
    let args: Vec<String> = std::env::args().collect();
    let b = tianji::board::Board::startpos();
    let d: u32 = args.get(1).and_then(|x| x.parse().ok()).unwrap_or(5);
    let t = std::time::Instant::now();
    let n = b.perft(d);
    println!("{} {:?}", n, t.elapsed());
}
