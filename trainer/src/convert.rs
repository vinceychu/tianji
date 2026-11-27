//! Text shards (`<FEN> | <white cp> | <white result>`, plain or gzip) -> bulletformat `ChessBoard`
//! records, with an external shuffle that keeps RAM bounded for arbitrarily large outputs.
//!
//! Parsing uses bulletformat's own `ChessBoard::from_str` (the same code `bullet-utils convert --from text`
//! runs). On top of it we store the side to move in the otherwise unused `extra[0]` byte
//! (`1` = white, `2` = black, `0` = unknown) so a record can be decoded back to the exact
//! FEN placement / side to move / white-relative score / result. Bullet ignores `extra`.

use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use bulletformat::ChessBoard;

use crate::tjnn::{BLACK, Position, WHITE};

pub const RECORD: usize = std::mem::size_of::<ChessBoard>();
const _: () = assert!(RECORD == 32);

/// splitmix64: tiny, fast, good enough for shuffling.
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

pub fn to_bytes(b: &ChessBoard) -> [u8; RECORD] {
    let mut out = [0u8; RECORD];
    out[0..8].copy_from_slice(&b.occ.to_le_bytes());
    out[8..24].copy_from_slice(&b.pcs);
    out[24..26].copy_from_slice(&b.score.to_le_bytes());
    out[26] = b.result;
    out[27] = b.ksq;
    out[28] = b.opp_ksq;
    out[29..32].copy_from_slice(&b.extra);
    out
}

pub fn from_bytes(x: &[u8]) -> ChessBoard {
    ChessBoard {
        occ: u64::from_le_bytes(x[0..8].try_into().unwrap()),
        pcs: x[8..24].try_into().unwrap(),
        score: i16::from_le_bytes([x[24], x[25]]),
        result: x[26],
        ksq: x[27],
        opp_ksq: x[28],
        extra: [x[29], x[30], x[31]],
    }
}

/// Parses one text line with bulletformat and records the side to move.
pub fn parse_line(line: &str) -> Result<ChessBoard, String> {
    let mut b: ChessBoard = line.parse()?;
    let stm = line.split('|').next().unwrap_or("").split_whitespace().nth(1).unwrap_or("w");
    b.extra[0] = if stm == "b" { 2 } else { 1 };
    Ok(b)
}

/// Decoded record: position (real colours), white-relative score and result.
pub struct Decoded {
    pub pos: Position,
    pub white_score: i32,
    pub white_result: f32,
    /// false if the record had no side-to-move marker (then `pos` is the stm-relative board, white to move).
    pub stm_known: bool,
}

pub fn decode(b: &ChessBoard) -> Decoded {
    let stm = if b.extra[0] == 2 { BLACK } else { WHITE };
    let mut board = [None; 64];
    for (piece, sq) in *b {
        let rel_c = usize::from(piece & 8 > 0);
        let t = usize::from(piece & 7);
        let (s, c) = if stm == BLACK { (sq as usize ^ 56, rel_c ^ 1) } else { (sq as usize, rel_c) };
        board[s] = Some((c, t));
    }
    let (ws, wr) = if stm == BLACK {
        (-(b.score as i32), (2 - b.result) as f32 / 2.0)
    } else {
        (b.score as i32, b.result as f32 / 2.0)
    };
    Decoded { pos: Position { board, stm }, white_score: ws, white_result: wr, stm_known: b.extra[0] != 0 }
}

pub fn format_decoded(d: &Decoded) -> String {
    format!("{} | {} | {:.1}", d.pos.to_fen(), d.white_score, d.white_result)
}

fn open_text(path: &Path) -> io::Result<Box<dyn BufRead + Send>> {
    let f = File::open(path)?;
    let mut magic = [0u8; 2];
    let gz = {
        let mut r = BufReader::new(File::open(path)?);
        r.read(&mut magic)? == 2 && magic == [0x1f, 0x8b]
    };
    if gz {
        Ok(Box::new(BufReader::with_capacity(1 << 20, flate2::read::MultiGzDecoder::new(f))))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, f)))
    }
}

/// Expands files and directories (recursively; `*.txt`, `*.gz` files) into a sorted file list.
pub fn collect_inputs(inputs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
        if p.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(p)?.collect::<Result<_, _>>()?;
            entries.sort_by_key(|e| e.path());
            for e in entries {
                let q = e.path();
                if q.is_dir() {
                    walk(&q, out)?;
                } else {
                    let name = q.to_string_lossy();
                    if name.ends_with(".txt") || name.ends_with(".gz") {
                        out.push(q);
                    }
                }
            }
            Ok(())
        } else if p.is_file() {
            out.push(p.to_path_buf());
            Ok(())
        } else {
            Err(io::Error::new(io::ErrorKind::NotFound, format!("{} not found", p.display())))
        }
    }
    let mut out = Vec::new();
    for p in inputs {
        walk(p, &mut out)?;
    }
    Ok(out)
}

pub struct ConvertOptions {
    pub inputs: Vec<PathBuf>,
    pub output: PathBuf,
    pub threads: usize,
    pub shuffle: bool,
    /// RAM budget for the in-memory shuffle of one temp bucket.
    pub mem_mb: usize,
    pub tmp_dir: Option<PathBuf>,
    pub seed: u64,
}

#[derive(Debug, Default)]
pub struct ConvertStats {
    pub positions: u64,
    pub errors: u64,
    pub wdl: [u64; 3],
}

/// Shared sink: either one output file, or N temp bucket files records are scattered into.
struct Sink {
    files: Vec<Mutex<BufWriter<File>>>,
}

impl Sink {
    fn write(&self, bucket: usize, bytes: &[u8]) -> io::Result<()> {
        self.files[bucket].lock().unwrap().write_all(bytes)
    }
}

fn tmp_path(dir: &Path, tag: &str, i: usize) -> PathBuf {
    dir.join(format!("tj-shuffle-{}-{tag}-{i}.bin", std::process::id()))
}

/// Rough upper estimate of the converted size, used only to pick the temp bucket count.
fn estimate_output_bytes(files: &[PathBuf]) -> u64 {
    files
        .iter()
        .map(|p| {
            let len = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            // ~60 bytes per text line; gzip text compresses ~4-5x.
            let text = if p.to_string_lossy().ends_with(".gz") { len * 5 } else { len };
            text / 60 * RECORD as u64
        })
        .sum()
}

pub fn convert(opts: &ConvertOptions) -> io::Result<ConvertStats> {
    let timer = Instant::now();
    let files = collect_inputs(&opts.inputs)?;
    if files.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "no input files"));
    }
    let mem = (opts.mem_mb.max(1) as u64) << 20;
    let tmp_dir = opts
        .tmp_dir
        .clone()
        .unwrap_or_else(|| opts.output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).into());
    let n_buckets =
        if opts.shuffle { (estimate_output_bytes(&files) * 3 / 2).div_ceil(mem).max(1) as usize } else { 1 };

    let mut bucket_paths = Vec::new();
    let sink = if opts.shuffle {
        fs::create_dir_all(&tmp_dir)?;
        let mut v = Vec::new();
        for i in 0..n_buckets {
            let p = tmp_path(&tmp_dir, "a", i);
            v.push(Mutex::new(BufWriter::with_capacity(1 << 20, File::create(&p)?)));
            bucket_paths.push(p);
        }
        Sink { files: v }
    } else {
        Sink { files: vec![Mutex::new(BufWriter::with_capacity(1 << 22, File::create(&opts.output)?))] }
    };

    eprintln!(
        "# converting {} file(s) with {} thread(s){}",
        files.len(),
        opts.threads,
        if opts.shuffle {
            format!(", scattering into {n_buckets} temp bucket(s) in {}", tmp_dir.display())
        } else {
            String::new()
        }
    );

    let next = AtomicUsize::new(0);
    let positions = AtomicU64::new(0);
    let errors = AtomicU64::new(0);
    let wdl = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let first_err: Mutex<Option<io::Error>> = Mutex::new(None);

    std::thread::scope(|s| {
        for t in 0..opts.threads.max(1) {
            let (files, next, positions, errors, wdl, sink, first_err) =
                (&files, &next, &positions, &errors, &wdl, &sink, &first_err);
            let mut rng = Rng(opts.seed ^ (0xA5A5_0000 + t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s.spawn(move || {
                let mut bufs: Vec<Vec<u8>> = vec![Vec::with_capacity(1 << 16); sink.files.len()];
                let mut run = || -> io::Result<()> {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = files.get(i) else { return Ok(()) };
                        let reader = open_text(path)?;
                        let (mut n, mut e, mut w) = (0u64, 0u64, [0u64; 3]);
                        for line in reader.lines() {
                            let line = line?;
                            let l = line.trim();
                            if l.is_empty() || l.starts_with('#') {
                                continue;
                            }
                            match parse_line(l) {
                                Ok(b) => {
                                    n += 1;
                                    w[b.result as usize % 3] += 1;
                                    let k = if sink.files.len() > 1 {
                                        rng.below(sink.files.len() as u64) as usize
                                    } else {
                                        0
                                    };
                                    bufs[k].extend_from_slice(&to_bytes(&b));
                                    if bufs[k].len() >= 1 << 16 {
                                        sink.write(k, &bufs[k])?;
                                        bufs[k].clear();
                                    }
                                }
                                Err(msg) => {
                                    if e < 5 {
                                        eprintln!("warning: {}: skipping unparsable line ({msg}): {l}", path.display());
                                    }
                                    e += 1;
                                }
                            }
                        }
                        positions.fetch_add(n, Ordering::Relaxed);
                        errors.fetch_add(e, Ordering::Relaxed);
                        for j in 0..3 {
                            wdl[j].fetch_add(w[j], Ordering::Relaxed);
                        }
                    }
                };
                let mut res = run();
                if res.is_ok() {
                    for (k, b) in bufs.iter().enumerate() {
                        if let Err(e) = sink.write(k, b) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                if let Err(e) = res {
                    first_err.lock().unwrap().get_or_insert(e);
                }
            });
        }
    });
    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    for f in &sink.files {
        f.lock().unwrap().flush()?;
    }
    drop(sink);

    let stats = ConvertStats {
        positions: positions.load(Ordering::Relaxed),
        errors: errors.load(Ordering::Relaxed),
        wdl: [wdl[0].load(Ordering::Relaxed), wdl[1].load(Ordering::Relaxed), wdl[2].load(Ordering::Relaxed)],
    };
    eprintln!(
        "# parsed {} positions ({} skipped) in {:.1}s; stm-relative W/D/L {}/{}/{}",
        stats.positions,
        stats.errors,
        timer.elapsed().as_secs_f32(),
        stats.wdl[2],
        stats.wdl[1],
        stats.wdl[0]
    );

    if opts.shuffle {
        let mut out = BufWriter::with_capacity(1 << 22, File::create(&opts.output)?);
        let mut rng = Rng(opts.seed);
        for p in &bucket_paths {
            shuffle_bucket(p, &mut out, mem, &tmp_dir, &mut rng, 0, true)?;
        }
        out.flush()?;
        eprintln!("# shuffled into {} in {:.1}s total", opts.output.display(), timer.elapsed().as_secs_f32());
    }
    Ok(stats)
}

/// Shuffles the records of `path` into `out` and deletes `path`. If the file is larger than the
/// RAM budget it is scattered into sub-buckets first (recursively), so RAM stays bounded.
fn shuffle_bucket(
    path: &Path,
    out: &mut impl Write,
    mem: u64,
    tmp: &Path,
    rng: &mut Rng,
    depth: usize,
    owned: bool,
) -> io::Result<()> {
    let len = fs::metadata(path)?.len();
    if len % RECORD as u64 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: not a multiple of 32 bytes", path.display()),
        ));
    }
    if len <= mem || depth >= 8 {
        let mut data = fs::read(path)?;
        shuffle_records(&mut data, rng);
        out.write_all(&data)?;
    } else {
        let k = len.div_ceil(mem / 2).max(2) as usize;
        let tag = format!("d{depth}-{:x}", rng.next() & 0xffff_ffff);
        let paths: Vec<PathBuf> = (0..k).map(|i| tmp_path(tmp, &tag, i)).collect();
        {
            let mut ws = paths
                .iter()
                .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1 << 20, f)))
                .collect::<io::Result<Vec<_>>>()?;
            let mut r = BufReader::with_capacity(1 << 22, File::open(path)?);
            let mut rec = [0u8; RECORD];
            loop {
                match r.read_exact(&mut rec) {
                    Ok(()) => ws[rng.below(k as u64) as usize].write_all(&rec)?,
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(e),
                }
            }
            for w in ws.iter_mut() {
                w.flush()?;
            }
        }
        if owned {
            fs::remove_file(path)?;
        }
        for p in &paths {
            shuffle_bucket(p, out, mem, tmp, rng, depth + 1, true)?;
        }
        return Ok(());
    }
    if owned { fs::remove_file(path) } else { Ok(()) }
}

/// In-place Fisher-Yates over 32-byte records.
pub fn shuffle_records(data: &mut [u8], rng: &mut Rng) {
    let n = data.len() / RECORD;
    for i in (1..n).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        if i != j {
            let (a, b) = data.split_at_mut(i * RECORD);
            a[j * RECORD..(j + 1) * RECORD].swap_with_slice(&mut b[..RECORD]);
        }
    }
}

/// Externally shuffles an existing bulletformat file (bounded RAM).
pub fn shuffle_file(input: &Path, output: &Path, mem_mb: usize, tmp_dir: &Path, seed: u64) -> io::Result<()> {
    fs::create_dir_all(tmp_dir)?;
    let mem = (mem_mb.max(1) as u64) << 20;
    let mut rng = Rng(seed);
    let mut out = BufWriter::with_capacity(1 << 22, File::create(output)?);
    // The input is never modified or deleted (owned = false).
    shuffle_bucket(input, &mut out, mem, tmp_dir, &mut rng, 0, false)?;
    out.flush()
}

/// Reads records from a bulletformat file.
pub fn read_records(path: &Path, limit: usize) -> io::Result<Vec<ChessBoard>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut out = Vec::new();
    let mut rec = [0u8; RECORD];
    while out.len() < limit {
        match r.read_exact(&mut rec) {
            Ok(()) => out.push(from_bytes(&rec)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_bytes_match_memory_layout() {
        let b = parse_line("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1 | -35 | 0.0").unwrap();
        // ChessBoard is repr(C) 32 bytes; bulletformat writes it raw. Our explicit LE encoding must agree.
        let raw: [u8; 32] = unsafe { std::mem::transmute(b) };
        assert_eq!(raw, to_bytes(&b));
        let back = from_bytes(&raw);
        assert_eq!(to_bytes(&back), raw);
    }

    #[test]
    fn decode_round_trip() {
        for line in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1 | 25 | 0.5",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b - - 0 1 | -35 | 0.0",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1 | 120 | 1.0",
            "4k3/8/8/8/8/8/8/4K2R w - - 0 1 | 900 | 1.0",
        ] {
            let b = parse_line(line).unwrap();
            let d = decode(&from_bytes(&to_bytes(&b)));
            assert!(d.stm_known);
            assert_eq!(format_decoded(&d), line, "round trip");
        }
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut data: Vec<u8> = (0..1000u32)
            .flat_map(|i| {
                let mut r = [0u8; 32];
                r[..4].copy_from_slice(&i.to_le_bytes());
                r
            })
            .collect();
        let orig = data.clone();
        shuffle_records(&mut data, &mut Rng(7));
        assert_ne!(data, orig);
        let mut ids: Vec<u32> = data.chunks(32).map(|c| u32::from_le_bytes(c[..4].try_into().unwrap())).collect();
        ids.sort();
        assert_eq!(ids, (0..1000).collect::<Vec<_>>());
    }
}
