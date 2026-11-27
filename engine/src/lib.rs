pub mod attacks;
pub mod board;
pub mod types;
pub mod zobrist;

pub fn init() {
    attacks::init();
    zobrist::init();
}
