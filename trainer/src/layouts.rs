//! King-bucket layouts (32-square half board, perspective-relative, files a-d; files e-h
//! are the horizontal mirror). No bullet dependency.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    None,
    Kb4,
    Kb10,
    Kb16,
}

#[rustfmt::skip]
const NONE: [usize; 32] = [0; 32];

#[rustfmt::skip]
const KB4: [usize; 32] = [
    0, 0, 1, 1,     // rank 1: queen side / king side
    2, 2, 2, 2,     // rank 2
    3, 3, 3, 3,     // ranks 3-8: king has left home
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];

#[rustfmt::skip]
const KB10: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

/// One bucket per square on ranks 1-2 (files a-d), coarser further up the board.
#[rustfmt::skip]
const KB16: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

impl Layout {
    pub fn parse(s: &str) -> Result<Layout, String> {
        match s {
            "none" => Ok(Layout::None),
            "kb4" => Ok(Layout::Kb4),
            "kb10" => Ok(Layout::Kb10),
            "kb16" => Ok(Layout::Kb16),
            _ => Err(format!("unknown --kb-layout '{s}' (none, kb4, kb10, kb16)")),
        }
    }

    pub fn half(self) -> [usize; 32] {
        match self {
            Layout::None => NONE,
            Layout::Kb4 => KB4,
            Layout::Kb10 => KB10,
            Layout::Kb16 => KB16,
        }
    }

    pub fn num_buckets(self) -> usize {
        self.half().iter().max().unwrap() + 1
    }

    /// Expanded to 64 squares exactly like bullet's `ChessBucketsMirrored::new`
    /// (files e-h get the value of their mirror square), as stored in TJNN `bucket_map`.
    pub fn bucket_map(self) -> [u8; 64] {
        let half = self.half();
        let mut m = [0u8; 64];
        for (sq, e) in m.iter_mut().enumerate() {
            *e = half[(sq / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][sq % 8]] as u8;
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bucket_counts() {
        assert_eq!(Layout::None.num_buckets(), 1);
        assert_eq!(Layout::Kb4.num_buckets(), 4);
        assert_eq!(Layout::Kb10.num_buckets(), 10);
        assert_eq!(Layout::Kb16.num_buckets(), 16);
        for l in [Layout::None, Layout::Kb4, Layout::Kb10, Layout::Kb16] {
            let m = l.bucket_map();
            for s in 0..64 {
                assert_eq!(m[s], m[s ^ 7]);
            }
            // every bucket is used
            for b in 0..l.num_buckets() {
                assert!(m.iter().any(|&x| x as usize == b));
            }
        }
    }
}
