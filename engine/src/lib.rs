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
    let _ = nnue::load_embedded();
}
