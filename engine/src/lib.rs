pub mod attacks;
pub mod bench;
pub mod board;
pub mod datagen;
pub mod engine;
pub mod hce;
pub mod nnue;
pub mod search;
pub mod tt;
pub mod types;
pub mod uci;
pub mod zobrist;

pub fn init() {
    attacks::init();
    zobrist::init();
    search::init_lmr();
    match std::env::var("TIANJI_EVALFILE") {
        Ok(path) if path == "classical" => nnue::clear_network(),
        Ok(path) => nnue::load_file(&path).unwrap_or_else(|e| panic!("TIANJI_EVALFILE {}: {}", path, e)),
        Err(_) => {
            let _ = nnue::load_embedded();
        }
    }
}
