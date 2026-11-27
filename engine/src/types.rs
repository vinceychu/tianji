//! Basic types: colours, pieces, squares, moves.

pub type Bitboard = u64;
pub type Square = u8;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

/// Piece code in the mailbox: `colour * 6 + type`, `NO_PIECE` when empty.
pub const NO_PIECE: u8 = 12;

#[inline(always)]
pub const fn make_piece(color: usize, pt: usize) -> u8 {
    (color * 6 + pt) as u8
}
#[inline(always)]
pub const fn piece_type(p: u8) -> usize {
    (p % 6) as usize
}
#[inline(always)]
pub const fn piece_color(p: u8) -> usize {
    (p / 6) as usize
}

#[inline(always)]
pub const fn file_of(s: Square) -> u8 {
    s & 7
}
#[inline(always)]
pub const fn rank_of(s: Square) -> u8 {
    s >> 3
}
#[inline(always)]
pub const fn sq(file: u8, rank: u8) -> Square {
    rank * 8 + file
}
#[inline(always)]
pub const fn bb(s: Square) -> Bitboard {
    1u64 << s
}
/// Square as seen from `color` (rank flip for black).
#[inline(always)]
pub const fn relative(s: Square, color: usize) -> Square {
    if color == WHITE {
        s
    } else {
        s ^ 56
    }
}

pub const RANK_1: Bitboard = 0xFF;
pub const RANK_2: Bitboard = 0xFF << 8;
pub const RANK_3: Bitboard = 0xFF << 16;
pub const RANK_4: Bitboard = 0xFF << 24;
pub const RANK_5: Bitboard = 0xFF << 32;
pub const RANK_6: Bitboard = 0xFF << 40;
pub const RANK_7: Bitboard = 0xFF << 48;
pub const RANK_8: Bitboard = 0xFF << 56;
pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = FILE_A << 7;

pub fn square_name(s: Square) -> String {
    let f = (b'a' + file_of(s)) as char;
    let r = (b'1' + rank_of(s)) as char;
    format!("{}{}", f, r)
}

pub fn parse_square(s: &str) -> Option<Square> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].wrapping_sub(b'a');
    let r = b[1].wrapping_sub(b'1');
    if f < 8 && r < 8 {
        Some(sq(f, r))
    } else {
        None
    }
}

/// Move flags (4 bits).
pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const KING_CASTLE: u16 = 2;
pub const QUEEN_CASTLE: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EP_CAPTURE: u16 = 5;
pub const PROMO: u16 = 8; // + 0..3 for N,B,R,Q
pub const PROMO_CAPTURE: u16 = 12; // + 0..3

/// A move packed into 16 bits: from (6) | to (6) | flags (4). `Move::NULL` is 0.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flags: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flags << 12)
    }
    #[inline(always)]
    pub const fn from(self) -> Square {
        (self.0 & 63) as Square
    }
    #[inline(always)]
    pub const fn to(self) -> Square {
        ((self.0 >> 6) & 63) as Square
    }
    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        self.flags() & CAPTURE != 0
    }
    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        self.flags() & PROMO != 0
    }
    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == KING_CASTLE || f == QUEEN_CASTLE
    }
    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flags() == EP_CAPTURE
    }
    /// Captures and promotions ("noisy" moves).
    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        self.flags() & (CAPTURE | PROMO) != 0
    }
    /// Promotion piece type (KNIGHT..QUEEN). Only valid if `is_promo`.
    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        ((self.flags() & 3) + 1) as usize
    }

    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = square_name(self.from()) + &square_name(self.to());
        if self.is_promo() {
            s.push(['n', 'b', 'r', 'q'][(self.flags() & 3) as usize]);
        }
        s
    }
}

/// Fixed-capacity move list (no heap).
pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NULL; 256], len: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < 256);
        unsafe {
            *self.moves.get_unchecked_mut(self.len) = m;
        }
        self.len += 1;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    pub fn contains(&self, m: Move) -> bool {
        self.as_slice().contains(&m)
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
pub fn pop_lsb(b: &mut Bitboard) -> Square {
    let s = b.trailing_zeros() as Square;
    *b &= *b - 1;
    s
}

#[inline(always)]
pub fn lsb(b: Bitboard) -> Square {
    b.trailing_zeros() as Square
}

/// Small deterministic PRNG (xorshift64*), used for zobrist keys, magics and datagen.
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() >> 32) * n) >> 32
    }
}
