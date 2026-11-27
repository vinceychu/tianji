//! TJNN net file format (DESIGN.md, version 1) and a plain scalar reference evaluator.
//!
//! This module has NO dependency on bullet (or anything outside `std`) on purpose: it is the
//! reference the engine's SIMD inference can be compared against. Everything here follows
//! DESIGN.md literally; keep it boring.

use std::fmt;

pub const MAGIC: &[u8; 4] = b"TJNN";
pub const VERSION: u32 = 1;
pub const FLAG_MIRROR: u32 = 1;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

/// A TJNN network, weights kept exactly as stored (i16).
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub kb: usize,
    pub hidden: usize,
    pub ob: usize,
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
    pub mirror: bool,
    pub bucket_map: [u8; 64],
    /// `[kb*768][hidden]`, row per feature.
    pub ft_w: Vec<i16>,
    /// `[hidden]`
    pub ft_b: Vec<i16>,
    /// `[ob][2*hidden]`, first `hidden` see the side-to-move accumulator.
    pub out_w: Vec<i16>,
    /// `[ob]`, quantised to `qa*qb`.
    pub out_b: Vec<i16>,
}

fn rd_u32(b: &[u8], o: &mut usize) -> Result<u32, String> {
    let v = b.get(*o..*o + 4).ok_or("truncated header")?;
    *o += 4;
    Ok(u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
}

fn rd_i16s(b: &[u8], o: &mut usize, n: usize, what: &str) -> Result<Vec<i16>, String> {
    let bytes = b.get(*o..*o + 2 * n).ok_or_else(|| format!("truncated {what}"))?;
    *o += 2 * n;
    Ok(bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

impl Net {
    pub fn header_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(36 + 64);
        v.extend_from_slice(MAGIC);
        for x in [
            VERSION,
            self.kb as u32,
            self.hidden as u32,
            self.ob as u32,
            self.qa as u32,
            self.qb as u32,
            self.scale as u32,
            if self.mirror { FLAG_MIRROR } else { 0 },
        ] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v.extend_from_slice(&self.bucket_map);
        v
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = self.header_bytes();
        for arr in [&self.ft_w, &self.ft_b, &self.out_w, &self.out_b] {
            for x in arr.iter() {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
        v
    }

    pub fn parse(b: &[u8]) -> Result<Net, String> {
        if b.len() < 4 || &b[0..4] != MAGIC {
            return Err("bad magic (expected TJNN)".into());
        }
        let mut o = 4;
        let version = rd_u32(b, &mut o)?;
        if version != VERSION {
            return Err(format!("unsupported TJNN version {version}"));
        }
        let kb = rd_u32(b, &mut o)? as usize;
        let hidden = rd_u32(b, &mut o)? as usize;
        let ob = rd_u32(b, &mut o)? as usize;
        let qa = rd_u32(b, &mut o)? as i32;
        let qb = rd_u32(b, &mut o)? as i32;
        let scale = rd_u32(b, &mut o)? as i32;
        let flags = rd_u32(b, &mut o)?;
        if kb == 0 || hidden == 0 || hidden % 64 != 0 || ob == 0 || kb > 64 || ob > 32 {
            return Err(format!("bad dims kb={kb} hidden={hidden} ob={ob}"));
        }
        let mut bucket_map = [0u8; 64];
        bucket_map.copy_from_slice(b.get(o..o + 64).ok_or("truncated bucket map")?);
        o += 64;
        if bucket_map.iter().any(|&x| x as usize >= kb) {
            return Err("bucket map out of range".into());
        }
        let ft_w = rd_i16s(b, &mut o, kb * 768 * hidden, "ft_w")?;
        let ft_b = rd_i16s(b, &mut o, hidden, "ft_b")?;
        let out_w = rd_i16s(b, &mut o, ob * 2 * hidden, "out_w")?;
        let out_b = rd_i16s(b, &mut o, ob, "out_b")?;
        if o != b.len() {
            return Err(format!("trailing bytes: parsed {o} of {}", b.len()));
        }
        Ok(Net {
            kb,
            hidden,
            ob,
            qa,
            qb,
            scale,
            mirror: flags & FLAG_MIRROR != 0,
            bucket_map,
            ft_w,
            ft_b,
            out_w,
            out_b,
        })
    }

    pub fn load(path: &str) -> Result<Net, String> {
        Net::parse(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    }

    /// DESIGN.md feature index for perspective `persp`, piece colour `c`, type `t` (P..K = 0..5)
    /// on square `s` (a1 = 0), with `persp`'s own king on `ksq`.
    pub fn feature(&self, persp: usize, ksq: usize, c: usize, t: usize, s: usize) -> usize {
        feature_index(&self.bucket_map, self.mirror, persp, ksq, c, t, s)
    }

    /// Output bucket: `(popcount(occupied) - 2) / ceil(32 / ob)`, clamped to `ob - 1`.
    pub fn out_bucket(&self, pieces: usize) -> usize {
        (pieces.saturating_sub(2) / 32usize.div_ceil(self.ob)).min(self.ob - 1)
    }

    /// Accumulator (pre-activation, i32, no wrapping) of `persp` for `pos`.
    pub fn accumulator(&self, pos: &Position, persp: usize) -> Vec<i32> {
        let h = self.hidden;
        let ksq = pos.king_sq(persp);
        let mut acc: Vec<i32> = self.ft_b.iter().map(|&x| x as i32).collect();
        for (s, p) in pos.board.iter().enumerate() {
            if let Some((c, t)) = *p {
                let f = self.feature(persp, ksq, c, t, s);
                for (a, w) in acc.iter_mut().zip(&self.ft_w[f * h..(f + 1) * h]) {
                    *a += *w as i32;
                }
            }
        }
        acc
    }

    /// Raw output in units of `qa*qb` (before `* scale / (qa*qb)`).
    pub fn raw_output(&self, pos: &Position) -> i64 {
        let h = self.hidden;
        let ob = self.out_bucket(pos.piece_count());
        let w = &self.out_w[ob * 2 * h..(ob + 1) * 2 * h];
        let mut sum: i64 = 0;
        for (half, persp) in [pos.stm, pos.stm ^ 1].into_iter().enumerate() {
            let acc = self.accumulator(pos, persp);
            for j in 0..h {
                let v = acc[j].clamp(0, self.qa) as i64;
                sum += v * v * w[half * h + j] as i64;
            }
        }
        // Integer division truncates toward zero, like the engine's `dot / qa`.
        sum / self.qa as i64 + self.out_b[ob] as i64
    }

    /// Centipawns from the side to move: `out * scale / (qa*qb)` (truncating).
    pub fn eval(&self, pos: &Position) -> i32 {
        (self.raw_output(pos) * self.scale as i64 / (self.qa as i64 * self.qb as i64)) as i32
    }

    /// Unrounded centipawns (for comparisons against float evaluators).
    pub fn eval_f64(&self, pos: &Position) -> f64 {
        self.raw_output(pos) as f64 * self.scale as f64 / (self.qa as f64 * self.qb as f64)
    }
}

/// DESIGN.md "Feature index", written out step by step.
pub fn feature_index(
    bucket_map: &[u8; 64],
    mirror: bool,
    persp: usize,
    ksq: usize,
    c: usize,
    t: usize,
    s: usize,
) -> usize {
    // 1. perspective-relative squares
    let (mut s2, mut k2) = if persp == WHITE { (s, ksq) } else { (s ^ 56, ksq ^ 56) };
    // 2. horizontal mirroring when the own king is on files e-h
    if mirror && (k2 & 7) >= 4 {
        s2 ^= 7;
        k2 ^= 7;
    }
    // 3. bucket * 768 + side * 384 + type * 64 + square
    bucket_map[k2] as usize * 768 + if c == persp { 0 } else { 384 } + t * 64 + s2
}

/// Minimal position: piece placement and side to move (all the net needs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    /// `(colour, type)` per square, a1 = 0.
    pub board: [Option<(usize, usize)>; 64],
    pub stm: usize,
}

#[derive(Debug)]
pub struct FenError(pub String);
impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bad FEN: {}", self.0)
    }
}

impl Position {
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let mut parts = fen.split_whitespace();
        let placement = parts.next().ok_or_else(|| FenError("empty".into()))?;
        let stm = match parts.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            x => return Err(FenError(format!("side to move '{x}'"))),
        };
        let mut board = [None; 64];
        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(FenError(format!("{} ranks", ranks.len())));
        }
        for (i, row) in ranks.iter().enumerate() {
            let rank = 7 - i;
            let mut file = 0usize;
            for ch in row.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file += d as usize;
                } else {
                    let t = "pnbrqk".find(ch.to_ascii_lowercase()).ok_or_else(|| FenError(format!("piece '{ch}'")))?;
                    let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    if file >= 8 {
                        return Err(FenError(format!("rank {} too long", rank + 1)));
                    }
                    board[rank * 8 + file] = Some((c, t));
                    file += 1;
                }
            }
            if file != 8 {
                return Err(FenError(format!("rank {} has {file} files", rank + 1)));
            }
        }
        for c in [WHITE, BLACK] {
            if board.iter().filter(|p| **p == Some((c, 5))).count() != 1 {
                return Err(FenError("each side needs exactly one king".into()));
            }
        }
        Ok(Position { board, stm })
    }

    /// Placement + side to move (castling/ep/clocks are irrelevant to the net).
    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.board[rank * 8 + file] {
                    None => empty += 1,
                    Some((c, t)) => {
                        if empty > 0 {
                            out.push(char::from(b'0' + empty));
                            empty = 0;
                        }
                        let ch = b"pnbrqk"[t] as char;
                        out.push(if c == WHITE { ch.to_ascii_uppercase() } else { ch });
                    }
                }
            }
            if empty > 0 {
                out.push(char::from(b'0' + empty));
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push_str(if self.stm == WHITE { " w - - 0 1" } else { " b - - 0 1" });
        out
    }

    pub fn king_sq(&self, c: usize) -> usize {
        self.board.iter().position(|p| *p == Some((c, 5))).expect("king")
    }

    pub fn piece_count(&self) -> usize {
        self.board.iter().filter(|p| p.is_some()).count()
    }

    /// Vertical flip with colours swapped (and side to move swapped): same position for the other side.
    pub fn color_flipped(&self) -> Position {
        let mut board = [None; 64];
        for (s, p) in self.board.iter().enumerate() {
            board[s ^ 56] = p.map(|(c, t)| (c ^ 1, t));
        }
        Position { board, stm: self.stm ^ 1 }
    }

    /// Horizontal mirror (a<->h). Without castling rights this is the same position.
    pub fn h_mirrored(&self) -> Position {
        let mut board = [None; 64];
        for (s, p) in self.board.iter().enumerate() {
            board[s ^ 7] = *p;
        }
        Position { board, stm: self.stm }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layouts::Layout;

    const P: usize = 0;
    const N: usize = 1;
    const Q: usize = 4;
    const K: usize = 5;

    /// Ten hand-computed cases against DESIGN.md (kb16 map, mirroring on).
    /// kb16 (perspective-relative, files a-d; e-h mirror):
    ///   rank1: 0 1 2 3   rank2: 4 5 6 7   rank3: 8 8 9 9   rank4: 10 10 11 11
    ///   rank5-6: 12 12 13 13   rank7-8: 14 14 15 15
    #[test]
    fn feature_index_hand_cases() {
        let map = Layout::Kb16.bucket_map();
        let sq = |name: &str| {
            let b = name.as_bytes();
            ((b[1] - b'1') * 8 + (b[0] - b'a')) as usize
        };
        // (persp, own king sq, colour, type, square, expected)
        let cases: [(usize, &str, usize, usize, &str, usize); 10] = [
            // 1. white persp, king e1 -> mirror (file e), k'=d1 bucket 3; white pawn e2 -> d2 (11)
            (WHITE, "e1", WHITE, P, "e2", 3 * 768 + 0 + 0 * 64 + 11),
            // 2. white persp, king d1 (no mirror) bucket 3; white pawn e2 stays (12)
            (WHITE, "d1", WHITE, P, "e2", 3 * 768 + 0 + 0 * 64 + 12),
            // 3. white persp, king a1 bucket 0; black knight g8 (62) opp side
            (WHITE, "a1", BLACK, N, "g8", 0 * 768 + 384 + 1 * 64 + 62),
            // 4. black persp, king e8: e8^56 = e1 -> mirror -> d1 bucket 3; black pawn d7: ^56 -> d2(11) ^7 -> e2(12)
            (BLACK, "e8", BLACK, P, "d7", 3 * 768 + 0 + 0 * 64 + 12),
            // 5. black persp, king b8 -> b1 bucket 1; white queen d1 -> d8 (59), opp
            (BLACK, "b8", WHITE, Q, "d1", 1 * 768 + 384 + 4 * 64 + 59),
            // 6. white persp, king h1 -> a1 bucket 0; white king itself h1 -> a1 (0)
            (WHITE, "h1", WHITE, K, "h1", 0 * 768 + 0 + 5 * 64 + 0),
            // 7. white persp, king g2 (14) -> b2 (9) bucket 5; black king c7 (50) -> f7 (53)
            (WHITE, "g2", BLACK, K, "c7", 5 * 768 + 384 + 5 * 64 + 53),
            // 8. black persp, king h1: h1^56 = h8 -> a8 (56) bucket 14; white pawn a2: ^56 -> a7 (48) ^7 -> h7 (55)
            (BLACK, "h1", WHITE, P, "a2", 14 * 768 + 384 + 0 * 64 + 55),
            // 9. white persp, king f4 -> c4 (26) bucket 11; white queen h5 (39) -> a5 (32)
            (WHITE, "f4", WHITE, Q, "h5", 11 * 768 + 0 + 4 * 64 + 32),
            // 10. black persp, king c3 -> c6 (42) bucket 13; black knight a1 -> a8 (56), own
            (BLACK, "c3", BLACK, N, "a1", 13 * 768 + 0 + 1 * 64 + 56),
        ];
        for (i, &(p, k, c, t, s, want)) in cases.iter().enumerate() {
            let got = feature_index(&map, true, p, sq(k), c, t, sq(s));
            assert_eq!(got, want, "case {}", i + 1);
        }
        // and with mirroring off, case 1 does not mirror: king e1 -> bucket map[e1] (= 3 by symmetry), pawn e2 = 12
        assert_eq!(feature_index(&map, false, WHITE, sq("e1"), WHITE, P, sq("e2")), 3 * 768 + 12);
    }

    #[test]
    fn fen_round_trip() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b - - 0 1",
            "8/8/8/8/8/8/6k1/4K3 w - - 0 1",
        ] {
            assert_eq!(Position::from_fen(fen).unwrap().to_fen(), fen);
        }
    }
}
