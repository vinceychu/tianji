fn main() {
    tianji::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench") => tianji::bench::run(args.get(2).and_then(|x| x.parse().ok()).unwrap_or(tianji::bench::DEPTH)),
        Some("datagen") => tianji::datagen::cli(&args[2..]),
        Some("perft") => {
            let d = args.get(2).and_then(|x| x.parse().ok()).unwrap_or(6);
            let fen = args.get(3).cloned().unwrap_or(tianji::board::START_FEN.to_string());
            let b = tianji::board::Board::from_fen(&fen).expect("bad fen");
            let t = std::time::Instant::now();
            println!("{} nodes {:?}", b.perft(d), t.elapsed());
        }
        _ => tianji::uci::run(),
    }
}
