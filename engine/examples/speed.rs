// Bench with a random net of a given shape: cargo run --release --example speed -- <kb> <hidden>
fn main() {
    tianji::init();
    let a: Vec<usize> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (kb, h) = (a.first().copied().unwrap_or(4), a.get(1).copied().unwrap_or(512));
    if std::env::var("TIANJI_EVALFILE").is_err() {
        tianji::nnue::set_network(tianji::nnue::random_network(kb, h, 8, true, 1));
    }
    tianji::bench::run(11);
}
