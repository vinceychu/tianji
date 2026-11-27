//! Small hand-crafted evaluation, used only to bootstrap the first self-play generation.

use crate::attacks::*;
use crate::board::Board;
use crate::types::*;

const MG_VAL: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VAL: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

fn center_dist(s: Square) -> i32 {
    let f = file_of(s) as i32;
    let r = rank_of(s) as i32;
    let df = (2 * f - 7).abs();
    let dr = (2 * r - 7).abs();
    (df + dr) / 2 // 1..7
}

/// Piece-square bonus for a white piece on `s` (mg, eg).
fn pst(pt: usize, s: Square) -> (i32, i32) {
    let r = rank_of(s) as i32;
    let f = file_of(s) as i32;
    let cd = center_dist(s);
    match pt {
        PAWN => {
            let center = if (f == 3 || f == 4) && (r == 3 || r == 4) { 15 } else { 0 };
            (r * 4 + center - if (f == 3 || f == 4) && r == 1 { 8 } else { 0 }, r * r * 2)
        }
        KNIGHT => (20 - cd * 7, 15 - cd * 6),
        BISHOP => (10 - cd * 3, 8 - cd * 3),
        ROOK => (if r == 6 { 15 } else { 0 } + if f == 3 || f == 4 { 5 } else { 0 }, 0),
        QUEEN => (2 - cd, 10 - cd * 3),
        KING => {
            let mg = match r {
                0 => {
                    if f <= 2 || f >= 6 {
                        20
                    } else {
                        0
                    }
                }
                1 => -10,
                _ => -30 - r * 5,
            };
            (mg, 30 - cd * 10)
        }
        _ => (0, 0),
    }
}

const PASSED: [i32; 8] = [0, 5, 10, 18, 32, 55, 90, 0];

pub fn evaluate(b: &Board) -> i32 {
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0;
    let occ = b.occ();
    for c in [WHITE, BLACK] {
        let them = c ^ 1;
        let their_pawns = b.pc(them, PAWN);
        let their_pawn_att = {
            let p = their_pawns;
            if them == WHITE {
                ((p & !FILE_A) << 7) | ((p & !FILE_H) << 9)
            } else {
                ((p & !FILE_A) >> 9) | ((p & !FILE_H) >> 7)
            }
        };
        let safe = !(b.colors[c] | their_pawn_att);
        for pt in 0..6 {
            let mut pcs = b.pc(c, pt);
            while pcs != 0 {
                let s = pop_lsb(&mut pcs);
                let rs = relative(s, c);
                let (pm, pe) = pst(pt, rs);
                mg[c] += MG_VAL[pt] + pm;
                eg[c] += EG_VAL[pt] + pe;
                phase += PHASE[pt];
                match pt {
                    PAWN => {
                        // passed pawn: no enemy pawns ahead on same/adjacent files
                        let f = file_of(s);
                        let mut files = FILE_A << f;
                        if f > 0 {
                            files |= FILE_A << (f - 1);
                        }
                        if f < 7 {
                            files |= FILE_A << (f + 1);
                        }
                        let ahead = if c == WHITE {
                            files & !((2u64 << s) - 1) & !(0xFFu64 << (8 * rank_of(s)))
                        } else {
                            files & ((1u64 << s) - 1) & !(0xFFu64 << (8 * rank_of(s)))
                        };
                        if ahead & their_pawns == 0 {
                            let rr = rank_of(rs) as usize;
                            mg[c] += PASSED[rr] / 2;
                            eg[c] += PASSED[rr];
                        }
                    }
                    KNIGHT | BISHOP | ROOK | QUEEN => {
                        let mob = (attacks(pt, s, occ) & safe).count_ones() as i32;
                        let (wm, we) = match pt {
                            KNIGHT => (4, 4),
                            BISHOP => (5, 5),
                            ROOK => (2, 4),
                            _ => (1, 2),
                        };
                        mg[c] += wm * mob;
                        eg[c] += we * mob;
                    }
                    _ => {}
                }
            }
        }
        if b.pc(c, BISHOP).count_ones() >= 2 {
            mg[c] += 30;
            eg[c] += 50;
        }
    }
    let phase = phase.min(24);
    let w = (mg[WHITE] - mg[BLACK]) * phase + (eg[WHITE] - eg[BLACK]) * (24 - phase);
    let s = w / 24;
    if b.stm == WHITE {
        s + 10
    } else {
        -s + 10
    }
}
