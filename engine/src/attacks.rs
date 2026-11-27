//! Attack tables: leapers, between/line rays, and sliding attacks (PEXT on BMI2, magics elsewhere).

use crate::types::*;
use std::sync::Once;

const ROOK_TABLE: usize = 102_400;
const BISHOP_TABLE: usize = 5_248;

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: u32,
}
const MZ: Magic = Magic { mask: 0, magic: 0, shift: 0, offset: 0 };

struct Tables {
    pawn: [[u64; 64]; 2],
    knight: [u64; 64],
    king: [u64; 64],
    between: [[u64; 64]; 64],
    line: [[u64; 64]; 64],
    rook_m: [Magic; 64],
    bishop_m: [Magic; 64],
    rook: [u64; ROOK_TABLE],
    bishop: [u64; BISHOP_TABLE],
}

static mut T: Tables = Tables {
    pawn: [[0; 64]; 2],
    knight: [0; 64],
    king: [0; 64],
    between: [[0; 64]; 64],
    line: [[0; 64]; 64],
    rook_m: [MZ; 64],
    bishop_m: [MZ; 64],
    rook: [0; ROOK_TABLE],
    bishop: [0; BISHOP_TABLE],
};
static INIT: Once = Once::new();

#[inline(always)]
fn t() -> &'static Tables {
    // SAFETY: written exactly once inside `init` before any reader runs.
    unsafe { &*std::ptr::addr_of!(T) }
}

#[inline(always)]
pub fn pawn_attacks(color: usize, s: Square) -> u64 {
    unsafe { *t().pawn.get_unchecked(color).get_unchecked(s as usize) }
}
#[inline(always)]
pub fn knight_attacks(s: Square) -> u64 {
    unsafe { *t().knight.get_unchecked(s as usize) }
}
#[inline(always)]
pub fn king_attacks(s: Square) -> u64 {
    unsafe { *t().king.get_unchecked(s as usize) }
}
/// Squares strictly between a and b if aligned, else 0.
#[inline(always)]
pub fn between(a: Square, b: Square) -> u64 {
    unsafe { *t().between.get_unchecked(a as usize).get_unchecked(b as usize) }
}
/// Full line through a and b (edge to edge) if aligned, else 0.
#[inline(always)]
pub fn line(a: Square, b: Square) -> u64 {
    unsafe { *t().line.get_unchecked(a as usize).get_unchecked(b as usize) }
}

#[inline(always)]
fn index(m: &Magic, occ: u64) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let _ = m.magic;
        m.offset as usize + unsafe { std::arch::x86_64::_pext_u64(occ, m.mask) } as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        m.offset as usize + (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize
    }
}

#[inline(always)]
pub fn rook_attacks(s: Square, occ: u64) -> u64 {
    unsafe {
        let m = t().rook_m.get_unchecked(s as usize);
        *t().rook.get_unchecked(index(m, occ))
    }
}
#[inline(always)]
pub fn bishop_attacks(s: Square, occ: u64) -> u64 {
    unsafe {
        let m = t().bishop_m.get_unchecked(s as usize);
        *t().bishop.get_unchecked(index(m, occ))
    }
}
#[inline(always)]
pub fn queen_attacks(s: Square, occ: u64) -> u64 {
    rook_attacks(s, occ) | bishop_attacks(s, occ)
}

#[inline(always)]
pub fn attacks(pt: usize, s: Square, occ: u64) -> u64 {
    match pt {
        KNIGHT => knight_attacks(s),
        BISHOP => bishop_attacks(s, occ),
        ROOK => rook_attacks(s, occ),
        QUEEN => queen_attacks(s, occ),
        KING => king_attacks(s),
        _ => 0,
    }
}

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn slide(s: Square, occ: u64, dirs: &[(i8, i8); 4]) -> u64 {
    let mut a = 0u64;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (file_of(s) as i8, rank_of(s) as i8);
        loop {
            f += df;
            r += dr;
            if !(0..8).contains(&f) || !(0..8).contains(&r) {
                break;
            }
            let t = sq(f as u8, r as u8);
            a |= bb(t);
            if occ & bb(t) != 0 {
                break;
            }
        }
    }
    a
}

fn relevant_mask(s: Square, dirs: &[(i8, i8); 4]) -> u64 {
    let mut m = 0u64;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (file_of(s) as i8, rank_of(s) as i8);
        loop {
            f += df;
            r += dr;
            let nf = f + df;
            let nr = r + dr;
            if !(0..8).contains(&f) || !(0..8).contains(&r) {
                break;
            }
            if !(0..8).contains(&nf) || !(0..8).contains(&nr) {
                break; // edge square not relevant
            }
            m |= bb(sq(f as u8, r as u8));
        }
    }
    m
}

fn subsets(mask: u64) -> Vec<u64> {
    let mut v = Vec::with_capacity(1 << mask.count_ones());
    let mut sub = 0u64;
    loop {
        v.push(sub);
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    v
}

fn build_sliders(dirs: &[(i8, i8); 4], magics: &mut [Magic; 64], table: &mut [u64], rng: &mut Rng) {
    let mut offset = 0u32;
    for s in 0..64u8 {
        let mask = relevant_mask(s, dirs);
        let bits = mask.count_ones();
        let occs = subsets(mask);
        let atts: Vec<u64> = occs.iter().map(|&o| slide(s, o, dirs)).collect();
        let size = 1usize << bits;
        #[allow(unused_mut)]
        let mut m = Magic { mask, magic: 0, shift: 64 - bits, offset };
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        {
            for (o, a) in occs.iter().zip(&atts) {
                table[index(&m, *o)] = *a;
            }
            let _ = rng;
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        {
            let mut used = vec![0u64; size];
            let mut epoch = vec![0u32; size];
            let mut attempt = 0u32;
            loop {
                attempt += 1;
                let cand = rng.sparse();
                if ((mask.wrapping_mul(cand)) >> 56).count_ones() < 6 {
                    continue;
                }
                m.magic = cand;
                let mut ok = true;
                for (o, a) in occs.iter().zip(&atts) {
                    let i = (((o & mask).wrapping_mul(cand)) >> m.shift) as usize;
                    if epoch[i] != attempt {
                        epoch[i] = attempt;
                        used[i] = *a;
                    } else if used[i] != *a {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    break;
                }
            }
            for (o, a) in occs.iter().zip(&atts) {
                table[index(&m, *o)] = *a;
            }
        }
        magics[s as usize] = m;
        offset += size as u32;
    }
}

pub fn init() {
    INIT.call_once(|| unsafe {
        let tp = &mut *std::ptr::addr_of_mut!(T);
        for s in 0..64u8 {
            let b = bb(s);
            let nota = !FILE_A;
            let noth = !FILE_H;
            tp.pawn[WHITE][s as usize] = ((b & nota) << 7) | ((b & noth) << 9);
            tp.pawn[BLACK][s as usize] = ((b & nota) >> 9) | ((b & noth) >> 7);
            let mut k = 0u64;
            let mut n = 0u64;
            for df in -2i8..=2 {
                for dr in -2i8..=2 {
                    let f = file_of(s) as i8 + df;
                    let r = rank_of(s) as i8 + dr;
                    if !(0..8).contains(&f) || !(0..8).contains(&r) {
                        continue;
                    }
                    let t = bb(sq(f as u8, r as u8));
                    if df.abs().max(dr.abs()) == 1 {
                        k |= t;
                    }
                    if df.abs() * dr.abs() == 2 {
                        n |= t;
                    }
                }
            }
            tp.king[s as usize] = k;
            tp.knight[s as usize] = n;
        }
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        build_sliders(&ROOK_DIRS, &mut tp.rook_m, &mut tp.rook, &mut rng);
        build_sliders(&BISHOP_DIRS, &mut tp.bishop_m, &mut tp.bishop, &mut rng);
        for a in 0..64u8 {
            for b in 0..64u8 {
                if a == b {
                    continue;
                }
                let ra = slide(a, 0, &ROOK_DIRS);
                let ba = slide(a, 0, &BISHOP_DIRS);
                if ra & bb(b) != 0 {
                    tp.line[a as usize][b as usize] =
                        (slide(a, 0, &ROOK_DIRS) & slide(b, 0, &ROOK_DIRS)) | bb(a) | bb(b);
                    tp.between[a as usize][b as usize] = slide(a, bb(b), &ROOK_DIRS) & slide(b, bb(a), &ROOK_DIRS);
                } else if ba & bb(b) != 0 {
                    tp.line[a as usize][b as usize] =
                        (slide(a, 0, &BISHOP_DIRS) & slide(b, 0, &BISHOP_DIRS)) | bb(a) | bb(b);
                    tp.between[a as usize][b as usize] =
                        slide(a, bb(b), &BISHOP_DIRS) & slide(b, bb(a), &BISHOP_DIRS);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sliders_match_reference() {
        init();
        let mut rng = Rng(12345);
        for _ in 0..20000 {
            let occ = rng.next() & rng.next();
            let s = (rng.next() % 64) as u8;
            assert_eq!(rook_attacks(s, occ), slide(s, occ, &ROOK_DIRS));
            assert_eq!(bishop_attacks(s, occ), slide(s, occ, &BISHOP_DIRS));
        }
    }
}
