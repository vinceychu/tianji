//! `tj-convert --in <files/dirs...> --out <file.bin> [--threads N] [--mem-mb M] [--tmp-dir D] [--seed S] [--no-shuffle]`
//! `tj-convert --shuffle-only --in <file.bin> --out <file.bin> [--mem-mb M] [--tmp-dir D] [--seed S]`
//! `tj-convert --decode <file.bin> [--limit N]`   (prints `<FEN> | <white cp> | <white result>`)

use std::path::PathBuf;

use tianji_trainer::{args::Args, convert};

const USAGE: &str = "usage:
  tj-convert --in <text shards: .txt/.txt.gz files or dirs>... --out <file.bin> [--threads N] [--mem-mb 4096] [--tmp-dir DIR] [--seed S] [--no-shuffle]
  tj-convert --shuffle-only --in <file.bin> --out <shuffled.bin> [--mem-mb 4096] [--tmp-dir DIR] [--seed S]
  tj-convert --decode <file.bin> [--limit N]";

fn main() {
    if let Err(e) = run() {
        eprintln!("tj-convert: {e}\n{USAGE}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = Args::parse(&["no-shuffle", "shuffle-only", "help"])?;
    if a.flag("help") {
        return Err("help".into());
    }
    a.check_known(&[
        "in",
        "out",
        "threads",
        "mem-mb",
        "tmp-dir",
        "seed",
        "no-shuffle",
        "shuffle-only",
        "decode",
        "limit",
        "help",
    ])?;
    let seed: u64 = a.get("seed", 0x7143_6a69_u64)?;
    let mem_mb: usize = a.get("mem-mb", 4096)?;
    if let Some(path) = a.str("decode") {
        let limit: usize = a.get("limit", usize::MAX)?;
        let recs = convert::read_records(path.as_ref(), limit).map_err(|e| e.to_string())?;
        for r in &recs {
            println!("{}", convert::format_decoded(&convert::decode(r)));
        }
        return Ok(());
    }
    let out = PathBuf::from(a.require("out")?);
    let inputs: Vec<PathBuf> = a.list("in").into_iter().map(PathBuf::from).collect();
    if inputs.is_empty() {
        return Err("missing --in".into());
    }
    let tmp_dir = a.str("tmp-dir").map(PathBuf::from);
    if a.flag("shuffle-only") {
        if inputs.len() != 1 {
            return Err("--shuffle-only takes exactly one --in file".into());
        }
        let tmp = tmp_dir
            .unwrap_or_else(|| out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(".".as_ref()).into());
        let t = std::time::Instant::now();
        convert::shuffle_file(&inputs[0], &out, mem_mb, &tmp, seed).map_err(|e| e.to_string())?;
        eprintln!("# shuffled {} -> {} in {:.1}s", inputs[0].display(), out.display(), t.elapsed().as_secs_f32());
        return Ok(());
    }
    let threads: usize = a.get("threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))?;
    let opts =
        convert::ConvertOptions { inputs, output: out, threads, shuffle: !a.flag("no-shuffle"), mem_mb, tmp_dir, seed };
    let stats = convert::convert(&opts).map_err(|e| e.to_string())?;
    if stats.positions == 0 {
        return Err("no positions converted".into());
    }
    Ok(())
}
