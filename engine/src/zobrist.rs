//! Zobrist keys, generated deterministically at init.

use crate::types::Rng;
use std::sync::Once;

pub struct Keys {
    pub piece: [[u64; 64]; 12],
    pub castle: [u64; 16],
    pub ep: [u64; 8],
    pub side: u64,
}

static mut K: Keys = Keys { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], side: 0 };
static INIT: Once = Once::new();

pub fn init() {
    INIT.call_once(|| unsafe {
        let k = &mut *std::ptr::addr_of_mut!(K);
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for p in 0..12 {
            for s in 0..64 {
                k.piece[p][s] = rng.next();
            }
        }
        for c in 0..16 {
            k.castle[c] = rng.next();
        }
        for f in 0..8 {
            k.ep[f] = rng.next();
        }
        k.side = rng.next();
    });
}

#[inline(always)]
pub fn keys() -> &'static Keys {
    unsafe { &*std::ptr::addr_of!(K) }
}
