//! Board representation (copy-make), FEN, legal move generation, SEE.

use crate::attacks::*;
use crate::types::*;
use crate::zobrist::keys;

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;
pub const NO_SQ: u8 = 64;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const fn castle_masks() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ; // a1
    m[4] = 15 & !(WK | WQ); // e1
    m[7] = 15 & !WK; // h1
    m[56] = 15 & !BQ; // a8
    m[60] = 15 & !(BK | BQ); // e8
    m[63] = 15 & !BK; // h8
    m
}
const CASTLE_MASK: [u8; 64] = castle_masks();

#[derive(Clone, Copy)]
pub struct Board {
    pub pieces: [Bitboard; 6],
    pub colors: [Bitboard; 2],
    pub mailbox: [u8; 64],
    pub stm: usize,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub nonpawn_hash: [u64; 2],
    pub minor_hash: u64,
    pub checkers: Bitboard,
    pub pinned: Bitboard,
}

pub enum Gen {
    All,
    Noisy,
    Quiet,
}

impl Board {
    pub fn empty() -> Board {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NO_PIECE; 64],
            stm: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            nonpawn_hash: [0; 2],
            minor_hash: 0,
            checkers: 0,
            pinned: 0,
        }
    }

    pub fn startpos() -> Board {
        Board::from_fen(START_FEN).unwrap()
    }

    #[inline(always)]
    pub fn occ(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn pc(&self, color: usize, pt: usize) -> Bitboard {
        self.pieces[pt] & self.colors[color]
    }
    #[inline(always)]
    pub fn piece_at(&self, s: Square) -> u8 {
        unsafe { *self.mailbox.get_unchecked(s as usize) }
    }
    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> Square {
        lsb(self.pc(color, KING))
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    #[inline(always)]
    fn toggle(&mut self, p: u8, s: Square) {
        let b = bb(s);
        let pt = piece_type(p);
        let c = piece_color(p);
        self.pieces[pt] ^= b;
        self.colors[c] ^= b;
        let k = keys().piece[p as usize][s as usize];
        self.hash ^= k;
        if pt == PAWN {
            self.pawn_hash ^= k;
        } else {
            self.nonpawn_hash[c] ^= k;
            if pt == KNIGHT || pt == BISHOP || pt == KING {
                self.minor_hash ^= k;
            }
        }
    }
    #[inline(always)]
    fn put(&mut self, p: u8, s: Square) {
        self.toggle(p, s);
        self.mailbox[s as usize] = p;
    }
    #[inline(always)]
    fn remove(&mut self, s: Square) -> u8 {
        let p = self.mailbox[s as usize];
        self.toggle(p, s);
        self.mailbox[s as usize] = NO_PIECE;
        p
    }

    pub fn from_fen(fen: &str) -> Option<Board> {
        let mut b = Board::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return None;
        }
        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += ch as i32 - '0' as i32,
                _ => {
                    let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    let pt = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return None,
                    };
                    if !(0..8).contains(&file) || !(0..8).contains(&rank) {
                        return None;
                    }
                    b.put(make_piece(color, pt), sq(file as u8, rank as u8));
                    file += 1;
                }
            }
        }
        b.stm = if parts[1] == "b" { BLACK } else { WHITE };
        if let Some(c) = parts.get(2) {
            for ch in c.chars() {
                b.castling |= match ch {
                    'K' => WK,
                    'Q' => WQ,
                    'k' => BK,
                    'q' => BQ,
                    _ => 0,
                };
            }
        }
        // Drop castling rights that are impossible (keeps hashing consistent).
        if b.piece_at(4) != make_piece(WHITE, KING) {
            b.castling &= !(WK | WQ);
        }
        if b.piece_at(7) != make_piece(WHITE, ROOK) {
            b.castling &= !WK;
        }
        if b.piece_at(0) != make_piece(WHITE, ROOK) {
            b.castling &= !WQ;
        }
        if b.piece_at(60) != make_piece(BLACK, KING) {
            b.castling &= !(BK | BQ);
        }
        if b.piece_at(63) != make_piece(BLACK, ROOK) {
            b.castling &= !BK;
        }
        if b.piece_at(56) != make_piece(BLACK, ROOK) {
            b.castling &= !BQ;
        }
        if let Some(e) = parts.get(3) {
            if let Some(s) = parse_square(e) {
                b.ep = s;
            }
        }
        b.halfmove = parts.get(4).and_then(|x| x.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|x| x.parse().ok()).unwrap_or(1);
        if b.pc(WHITE, KING).count_ones() != 1 || b.pc(BLACK, KING).count_ones() != 1 {
            return None;
        }
        // Only keep the ep square if an ep capture is pseudo-possible.
        if b.ep != NO_SQ && pawn_attacks(b.stm ^ 1, b.ep) & b.pc(b.stm, PAWN) == 0 {
            b.ep = NO_SQ;
        }
        b.hash ^= keys().castle[b.castling as usize];
        if b.ep != NO_SQ {
            b.hash ^= keys().ep[file_of(b.ep) as usize];
        }
        if b.stm == BLACK {
            b.hash ^= keys().side;
        }
        b.update_check_info();
        // The side not to move must not be in check.
        if b.attackers_to(b.king_sq(b.stm ^ 1), b.occ()) & b.colors[b.stm] != 0 {
            return None;
        }
        Some(b)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.piece_at(sq(f, r));
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let ch = b"pnbrqk"[piece_type(p)] as char;
                    s.push(if piece_color(p) == WHITE { ch.to_ascii_uppercase() } else { ch });
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        } else {
            for (bit, ch) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
                if self.castling & bit != 0 {
                    s.push(ch);
                }
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push_str(&square_name(self.ep));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    pub fn attackers_to(&self, s: Square, occ: Bitboard) -> Bitboard {
        (pawn_attacks(WHITE, s) & self.pc(BLACK, PAWN))
            | (pawn_attacks(BLACK, s) & self.pc(WHITE, PAWN))
            | (knight_attacks(s) & self.pieces[KNIGHT])
            | (king_attacks(s) & self.pieces[KING])
            | (bishop_attacks(s, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_attacks(s, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    #[inline(always)]
    pub fn sq_attacked(&self, s: Square, by: usize, occ: Bitboard) -> bool {
        let them = self.colors[by];
        (pawn_attacks(by ^ 1, s) & self.pieces[PAWN] & them) != 0
            || (knight_attacks(s) & self.pieces[KNIGHT] & them) != 0
            || (king_attacks(s) & self.pieces[KING] & them) != 0
            || (bishop_attacks(s, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them) != 0
            || (rook_attacks(s, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them) != 0
    }

    fn update_check_info(&mut self) {
        let us = self.stm;
        let them = us ^ 1;
        let k = self.king_sq(us);
        let occ = self.occ();
        self.checkers = self.attackers_to(k, occ) & self.colors[them];
        let mut pinned = 0u64;
        let snipers = ((rook_attacks(k, 0) & (self.pieces[ROOK] | self.pieces[QUEEN]))
            | (bishop_attacks(k, 0) & (self.pieces[BISHOP] | self.pieces[QUEEN])))
            & self.colors[them];
        let mut sn = snipers;
        while sn != 0 {
            let s = pop_lsb(&mut sn);
            let blockers = between(k, s) & occ;
            if blockers.count_ones() == 1 && blockers & self.colors[us] != 0 {
                pinned |= blockers;
            }
        }
        self.pinned = pinned;
    }

    /// Plays a legal move and returns the new position.
    #[inline]
    pub fn make_move(&self, m: Move) -> Board {
        let mut b = *self;
        let k = keys();
        let us = self.stm;
        let them = us ^ 1;
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let moving = self.piece_at(from);
        let pt = piece_type(moving);

        b.hash ^= k.castle[b.castling as usize];
        if b.ep != NO_SQ {
            b.hash ^= k.ep[file_of(b.ep) as usize];
        }
        b.ep = NO_SQ;
        b.halfmove += 1;

        if flags == EP_CAPTURE {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            b.remove(cap_sq);
            b.halfmove = 0;
        } else if m.is_capture() {
            b.remove(to);
            b.halfmove = 0;
        }
        b.remove(from);
        if m.is_promo() {
            b.put(make_piece(us, m.promo_piece()), to);
        } else {
            b.put(moving, to);
        }
        if pt == PAWN {
            b.halfmove = 0;
            if flags == DOUBLE_PUSH {
                let ep = if us == WHITE { from + 8 } else { from - 8 };
                if pawn_attacks(us, ep) & b.pc(them, PAWN) != 0 {
                    b.ep = ep;
                    b.hash ^= k.ep[file_of(ep) as usize];
                }
            }
        } else if flags == KING_CASTLE {
            let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
            let r = b.remove(rf);
            b.put(r, rt);
        } else if flags == QUEEN_CASTLE {
            let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
            let r = b.remove(rf);
            b.put(r, rt);
        }
        b.castling &= CASTLE_MASK[from as usize] & CASTLE_MASK[to as usize];
        b.hash ^= k.castle[b.castling as usize];
        b.hash ^= k.side;
        b.stm = them;
        if us == BLACK {
            b.fullmove += 1;
        }
        b.update_check_info();
        b
    }

    pub fn make_null(&self) -> Board {
        let mut b = *self;
        let k = keys();
        if b.ep != NO_SQ {
            b.hash ^= k.ep[file_of(b.ep) as usize];
            b.ep = NO_SQ;
        }
        b.hash ^= k.side;
        b.stm ^= 1;
        b.halfmove += 1;
        b.update_check_info();
        b
    }

    /// Key of the position after `m` (approximate: ignores ep/castling changes), for TT prefetch.
    #[inline(always)]
    pub fn key_after(&self, m: Move) -> u64 {
        let k = keys();
        let p = self.piece_at(m.from()) as usize;
        let mut h = self.hash ^ k.side ^ k.piece[p][m.from() as usize] ^ k.piece[p][m.to() as usize];
        let cap = self.piece_at(m.to());
        if cap != NO_PIECE {
            h ^= k.piece[cap as usize][m.to() as usize];
        }
        h
    }

    #[inline(always)]
    pub fn captured(&self, m: Move) -> u8 {
        if m.is_ep() {
            make_piece(self.stm ^ 1, PAWN)
        } else {
            self.piece_at(m.to())
        }
    }

    pub fn has_non_pawn(&self, color: usize) -> bool {
        (self.colors[color] & !(self.pieces[PAWN] | self.pieces[KING])) != 0
    }

    // ---------------- move generation (fully legal) ----------------

    pub fn gen(&self, list: &mut MoveList, mode: Gen) {
        let us = self.stm;
        let them = us ^ 1;
        let occ = self.occ();
        let own = self.colors[us];
        let enemy = self.colors[them];
        let ksq = self.king_sq(us);
        let (noisy, quiet) = match mode {
            Gen::All => (true, true),
            Gen::Noisy => (true, false),
            Gen::Quiet => (false, true),
        };

        // King moves.
        let occ_nok = occ ^ bb(ksq);
        let mut targets = king_attacks(ksq) & !own;
        if !noisy {
            targets &= !enemy;
        }
        if !quiet {
            targets &= enemy;
        }
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            if !self.sq_attacked(to, them, occ_nok) {
                let f = if enemy & bb(to) != 0 { CAPTURE } else { QUIET };
                list.push(Move::new(ksq, to, f));
            }
        }
        if self.checkers.count_ones() > 1 {
            return;
        }
        let check_mask = if self.checkers != 0 {
            between(ksq, lsb(self.checkers)) | self.checkers
        } else {
            !0u64
        };

        // Castling.
        if quiet && self.checkers == 0 {
            if us == WHITE {
                if self.castling & WK != 0
                    && occ & 0x60 == 0
                    && !self.sq_attacked(5, them, occ)
                    && !self.sq_attacked(6, them, occ)
                {
                    list.push(Move::new(4, 6, KING_CASTLE));
                }
                if self.castling & WQ != 0
                    && occ & 0x0E == 0
                    && !self.sq_attacked(3, them, occ)
                    && !self.sq_attacked(2, them, occ)
                {
                    list.push(Move::new(4, 2, QUEEN_CASTLE));
                }
            } else {
                if self.castling & BK != 0
                    && occ & (0x60 << 56) == 0
                    && !self.sq_attacked(61, them, occ)
                    && !self.sq_attacked(62, them, occ)
                {
                    list.push(Move::new(60, 62, KING_CASTLE));
                }
                if self.castling & BQ != 0
                    && occ & (0x0E << 56) == 0
                    && !self.sq_attacked(59, them, occ)
                    && !self.sq_attacked(58, them, occ)
                {
                    list.push(Move::new(60, 58, QUEEN_CASTLE));
                }
            }
        }

        let mut piece_targets = 0u64;
        if noisy {
            piece_targets |= enemy;
        }
        if quiet {
            piece_targets |= !occ;
        }
        piece_targets &= check_mask;

        // Pieces.
        for pt in [KNIGHT, BISHOP, ROOK, QUEEN] {
            let mut pcs = self.pc(us, pt);
            if pt == KNIGHT {
                pcs &= !self.pinned;
            }
            while pcs != 0 {
                let from = pop_lsb(&mut pcs);
                let mut t = attacks(pt, from, occ) & piece_targets;
                if self.pinned & bb(from) != 0 {
                    t &= line(ksq, from);
                }
                while t != 0 {
                    let to = pop_lsb(&mut t);
                    let f = if enemy & bb(to) != 0 { CAPTURE } else { QUIET };
                    list.push(Move::new(from, to, f));
                }
            }
        }

        // Pawns.
        let pawns = self.pc(us, PAWN);
        let up: i8 = if us == WHITE { 8 } else { -8 };
        let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };
        let dbl_rank = if us == WHITE { RANK_3 } else { RANK_6 };
        let mut p = pawns;
        while p != 0 {
            let from = pop_lsb(&mut p);
            let pin_mask = if self.pinned & bb(from) != 0 { line(ksq, from) } else { !0u64 };
            let to1 = (from as i8 + up) as Square;
            // Pushes.
            if occ & bb(to1) == 0 {
                let legal1 = bb(to1) & check_mask & pin_mask != 0;
                if bb(to1) & promo_rank != 0 {
                    if noisy && legal1 {
                        for pr in (0..4).rev() {
                            list.push(Move::new(from, to1, PROMO + pr));
                        }
                    }
                } else if quiet {
                    if legal1 {
                        list.push(Move::new(from, to1, QUIET));
                    }
                    if bb(to1) & dbl_rank != 0 {
                        let to2 = (to1 as i8 + up) as Square;
                        if occ & bb(to2) == 0 && bb(to2) & check_mask & pin_mask != 0 {
                            list.push(Move::new(from, to2, DOUBLE_PUSH));
                        }
                    }
                }
            }
            // Captures.
            if noisy {
                let mut caps = pawn_attacks(us, from) & enemy & check_mask & pin_mask;
                while caps != 0 {
                    let to = pop_lsb(&mut caps);
                    if bb(to) & promo_rank != 0 {
                        for pr in (0..4).rev() {
                            list.push(Move::new(from, to, PROMO_CAPTURE + pr));
                        }
                    } else {
                        list.push(Move::new(from, to, CAPTURE));
                    }
                }
                if self.ep != NO_SQ && pawn_attacks(us, from) & bb(self.ep) != 0 {
                    let cap_sq = (self.ep as i8 - up) as Square;
                    // Full legality test (handles horizontal pins and check evasions).
                    let occ2 = (occ ^ bb(from) ^ bb(cap_sq)) | bb(self.ep);
                    let theirs = self.colors[them] ^ bb(cap_sq);
                    let rq = (self.pieces[ROOK] | self.pieces[QUEEN]) & theirs;
                    let bq = (self.pieces[BISHOP] | self.pieces[QUEEN]) & theirs;
                    let attacked = rook_attacks(ksq, occ2) & rq != 0
                        || bishop_attacks(ksq, occ2) & bq != 0
                        || self.checkers & !bb(cap_sq) & (self.pieces[KNIGHT] | self.pieces[PAWN]) != 0;
                    if !attacked {
                        list.push(Move::new(from, self.ep, EP_CAPTURE));
                    }
                }
            }
        }
    }

    pub fn legal_moves(&self) -> MoveList {
        let mut l = MoveList::new();
        self.gen(&mut l, Gen::All);
        l
    }

    /// Is `m` a legal move in this position? (Used to validate TT/killer moves.)
    pub fn is_legal(&self, m: Move) -> bool {
        if m.is_null() {
            return false;
        }
        let us = self.stm;
        let from = m.from();
        let to = m.to();
        let p = self.piece_at(from);
        if p == NO_PIECE || piece_color(p) != us {
            return false;
        }
        let pt = piece_type(p);
        if m.flags() == 6 || m.flags() == 7 {
            return false;
        }
        if m.is_castle() || m.is_ep() {
            if (m.is_castle() && pt != KING) || (m.is_ep() && (pt != PAWN || to != self.ep)) {
                return false;
            }
            let mut l = MoveList::new();
            self.gen(&mut l, if m.is_ep() { Gen::Noisy } else { Gen::Quiet });
            return l.contains(m);
        }
        let occ = self.occ();
        let tgt = self.piece_at(to);
        if tgt != NO_PIECE && (piece_color(tgt) == us || piece_type(tgt) == KING) {
            return false;
        }
        if m.is_capture() != (tgt != NO_PIECE) {
            return false;
        }
        let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };
        if pt == PAWN {
            if (bb(to) & promo_rank != 0) != m.is_promo() {
                return false;
            }
            let up: i8 = if us == WHITE { 8 } else { -8 };
            let f = m.flags();
            let ok = if m.is_capture() {
                pawn_attacks(us, from) & bb(to) != 0
            } else if f == DOUBLE_PUSH {
                let start = if us == WHITE { RANK_2 } else { RANK_7 };
                bb(from) & start != 0
                    && to as i8 == from as i8 + 2 * up
                    && occ & (bb(to) | bb((from as i8 + up) as u8)) == 0
            } else {
                to as i8 == from as i8 + up && occ & bb(to) == 0
            };
            if !ok {
                return false;
            }
        } else {
            if m.is_promo() || m.flags() == DOUBLE_PUSH {
                return false;
            }
            if attacks(pt, from, occ) & bb(to) == 0 {
                return false;
            }
        }
        // Legality.
        let ksq = self.king_sq(us);
        if pt == KING {
            return !self.sq_attacked(to, us ^ 1, occ ^ bb(from));
        }
        if self.checkers != 0 {
            if self.checkers.count_ones() > 1 {
                return false;
            }
            let mask = between(ksq, lsb(self.checkers)) | self.checkers;
            if mask & bb(to) == 0 {
                return false;
            }
        }
        if self.pinned & bb(from) != 0 && line(ksq, from) & bb(to) == 0 {
            return false;
        }
        true
    }

    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let l = self.legal_moves();
        l.as_slice().iter().copied().find(|m| m.to_uci() == s)
    }

    // ---------------- static exchange evaluation ----------------

    /// True if the SEE of `m` is >= `threshold`.
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const VAL: [i32; 6] = [100, 300, 300, 500, 900, 0];
        if m.is_castle() || m.is_promo() || m.is_ep() {
            return 0 >= threshold;
        }
        let from = m.from();
        let to = m.to();
        let cap = self.piece_at(to);
        let mut swap = if cap == NO_PIECE { 0 } else { VAL[piece_type(cap)] } - threshold;
        if swap < 0 {
            return false;
        }
        swap = VAL[piece_type(self.piece_at(from))] - swap;
        if swap <= 0 {
            return true;
        }
        let mut occ = self.occ() ^ bb(from) ^ bb(to);
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut stm = self.stm;
        let mut res = 1i32;
        let bishops = self.pieces[BISHOP] | self.pieces[QUEEN];
        let rooks = self.pieces[ROOK] | self.pieces[QUEEN];
        loop {
            stm ^= 1;
            attackers &= occ;
            let mut my = attackers & self.colors[stm];
            if my == 0 {
                break;
            }
            res ^= 1;
            let mut pt = PAWN;
            for t in PAWN..=KING {
                if my & self.pieces[t] != 0 {
                    pt = t;
                    break;
                }
            }
            if pt == KING {
                // King can capture only if the opponent has no more attackers.
                if attackers & self.colors[stm ^ 1] != 0 {
                    res ^= 1;
                }
                break;
            }
            swap = VAL[pt] - swap;
            if swap < res {
                break;
            }
            my &= self.pieces[pt];
            occ ^= bb(lsb(my));
            if pt == PAWN || pt == BISHOP || pt == QUEEN {
                attackers |= bishop_attacks(to, occ) & bishops;
            }
            if pt == ROOK || pt == QUEEN {
                attackers |= rook_attacks(to, occ) & rooks;
            }
        }
        res != 0
    }

    pub fn perft(&self, depth: u32) -> u64 {
        let l = self.legal_moves();
        if depth == 1 {
            return l.len as u64;
        }
        if depth == 0 {
            return 1;
        }
        let mut n = 0;
        for &m in l.as_slice() {
            n += self.make_move(m).perft(depth - 1);
        }
        n
    }

    /// Recomputes all hashes from scratch (for debug assertions/tests).
    pub fn compute_hash(&self) -> u64 {
        let k = keys();
        let mut h = 0u64;
        for s in 0..64u8 {
            let p = self.piece_at(s);
            if p != NO_PIECE {
                h ^= k.piece[p as usize][s as usize];
            }
        }
        h ^= k.castle[self.castling as usize];
        if self.ep != NO_SQ {
            h ^= k.ep[file_of(self.ep) as usize];
        }
        if self.stm == BLACK {
            h ^= k.side;
        }
        h
    }

    /// Insufficient material (K vs K, K+minor vs K).
    pub fn insufficient_material(&self) -> bool {
        if self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] != 0 {
            return false;
        }
        (self.pieces[KNIGHT] | self.pieces[BISHOP]).count_ones() <= 1
    }
}
