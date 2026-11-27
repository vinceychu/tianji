//! End-to-end: random material-only dataset -> tj-convert -> bullet training (2 superbatches)
//! -> TJNN export -> compare bullet's evaluation with the scalar reference (`tj-eval`).
//!
//! Requires a working bullet backend. With the default `cpu` feature it runs anywhere.

use std::{
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

use tianji_trainer::{
    convert::Rng,
    layouts::Layout,
    tjnn::{BLACK, Net, Position, WHITE},
    train::{self, TrainConfig},
};

const VALUES: [i32; 6] = [100, 300, 300, 500, 900, 0];

fn random_position(rng: &mut Rng) -> Position {
    loop {
        let mut board = [None; 64];
        let wk = rng.below(64) as usize;
        let bk = rng.below(64) as usize;
        let (wf, wr, bf, br) = (wk % 8, wk / 8, bk % 8, bk / 8);
        if wf.abs_diff(bf) <= 1 && wr.abs_diff(br) <= 1 {
            continue;
        }
        board[wk] = Some((WHITE, 5));
        board[bk] = Some((BLACK, 5));
        let extra = rng.below(29) as usize; // 0..=28 more pieces -> 2..=30 total, exercises every output bucket
        let mut placed = 0;
        while placed < extra {
            let s = rng.below(64) as usize;
            if board[s].is_some() {
                continue;
            }
            let t = [0, 0, 0, 0, 1, 2, 3, 4][rng.below(8) as usize];
            if t == 0 && (s < 8 || s >= 56) {
                continue;
            }
            board[s] = Some((rng.below(2) as usize, t));
            placed += 1;
        }
        let stm = rng.below(2) as usize;
        return Position { board, stm };
    }
}

fn white_material(p: &Position) -> i32 {
    p.board.iter().flatten().map(|&(c, t)| if c == WHITE { VALUES[t] } else { -VALUES[t] }).sum()
}

fn line(p: &Position) -> String {
    let s = white_material(p);
    let r = if s > 150 {
        "1.0"
    } else if s < -150 {
        "0.0"
    } else {
        "0.5"
    };
    format!("{} | {} | {}", p.to_fen(), s, r)
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tj-e2e-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_dataset(dir: &Path, n: usize, seed: u64) -> (Vec<PathBuf>, Vec<String>) {
    let mut rng = Rng(seed);
    let mut lines = Vec::with_capacity(n);
    let mut files = Vec::new();
    // two shards: one plain, one gzip, to exercise both readers
    for (k, gz) in [(0, false), (1, true)] {
        let path = dir.join(if gz { format!("shard{k}.txt.gz") } else { format!("shard{k}.txt") });
        let mut text = String::new();
        for _ in 0..n / 2 {
            let l = line(&random_position(&mut rng));
            text.push_str(&l);
            text.push('\n');
            lines.push(l);
        }
        if gz {
            let mut e =
                flate2::write::GzEncoder::new(std::fs::File::create(&path).unwrap(), flate2::Compression::fast());
            e.write_all(text.as_bytes()).unwrap();
            e.finish().unwrap();
        } else {
            std::fs::write(&path, text).unwrap();
        }
        files.push(path);
    }
    (files, lines)
}

fn tj_eval(net: &Path, fens: &[String]) -> Vec<i32> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tj-eval"));
    cmd.arg("--net").arg(net);
    for f in fens {
        cmd.arg("--fen").arg(f);
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "tj-eval failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect()
}

#[test]
fn convert_round_trip_and_shuffle() {
    let dir = tmpdir("convert");
    let (_files, mut lines) = write_dataset(&dir, 20_000, 11);
    let plain = dir.join("plain.bin");
    let shuf = dir.join("shuf.bin");
    let bin = env!("CARGO_BIN_EXE_tj-convert");
    let ok = Command::new(bin)
        .args(["--in"])
        .arg(&dir)
        .arg("--out")
        .arg(&plain)
        .args(["--no-shuffle", "--threads", "1"])
        .status()
        .unwrap();
    assert!(ok.success());
    // tiny RAM budget (1 MB for 640 KB of records -> forces the scatter path with several buckets)
    let ok = Command::new(bin)
        .args(["--in"])
        .arg(&dir)
        .arg("--out")
        .arg(&shuf)
        .args(["--threads", "2", "--mem-mb", "1"])
        .status()
        .unwrap();
    assert!(ok.success());
    let ok = Command::new(bin)
        .arg("--shuffle-only")
        .arg("--in")
        .arg(&plain)
        .arg("--out")
        .arg(dir.join("shuf2.bin"))
        .args(["--mem-mb", "1"])
        .status()
        .unwrap();
    assert!(ok.success());

    let decode = |p: &Path| -> Vec<String> {
        let out = Command::new(bin).arg("--decode").arg(p).output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect()
    };
    let d_plain = decode(&plain);
    // single thread, files in sorted order -> identical order to the generated lines
    assert_eq!(d_plain, lines, "decode(convert(x)) == x");
    let mut d_shuf = decode(&shuf);
    let mut d_shuf2 = decode(&dir.join("shuf2.bin"));
    assert_ne!(d_shuf, lines, "shuffled output should be reordered");
    d_shuf.sort();
    d_shuf2.sort();
    lines.sort();
    assert_eq!(d_shuf, lines, "shuffle is a permutation");
    assert_eq!(d_shuf2, lines, "shuffle-only is a permutation");
    // no temp files left behind
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("tj-shuffle"))
        .collect();
    assert!(leftovers.is_empty(), "temp files left: {leftovers:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn train_export_and_compare() {
    let dir = tmpdir("train");
    let (_files, _) = write_dataset(&dir, 200_000, 1234);
    let data = dir.join("train.bin");
    let ok = Command::new(env!("CARGO_BIN_EXE_tj-convert"))
        .arg("--in")
        .arg(&dir)
        .arg("--out")
        .arg(&data)
        .args(["--threads", "2"])
        .status()
        .unwrap();
    assert!(ok.success());

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let cfg = TrainConfig {
        data: vec![data.to_string_lossy().into()],
        out_dir: dir.join("out").to_string_lossy().into(),
        id: "e2e".into(),
        hidden: 128,
        layout: Layout::Kb4,
        ob: 8,
        superbatches: 2,
        batch_size: 4096,
        batches_per_superbatch: 25,
        lr: 0.002,
        final_lr: 0.0005,
        warmup_batches: 10,
        wdl: 0.2,
        final_wdl: 0.2,
        threads,
        save_rate: 1,
        ..TrainConfig::default()
    };
    let mut net = train::build(&cfg);
    net.train();
    let tj = net.export().unwrap();
    let path = train::write_tjnn(&tj, &cfg.out_dir, &cfg.id).unwrap();
    let parsed = Net::load(&path).unwrap();
    assert_eq!(parsed, tj, "TJNN write/parse round trip");
    let expected_len = 36 + 64 + 2 * (4 * 768 * 128 + 128 + 8 * 256 + 8);
    assert_eq!(std::fs::metadata(&path).unwrap().len() as usize, expected_len);

    let mut rng = Rng(99);
    let positions: Vec<Position> = (0..50).map(|_| random_position(&mut rng)).collect();
    let fens: Vec<String> = positions.iter().map(Position::to_fen).collect();

    // (b) tj-eval binary (scalar reference)
    let ref_cp = tj_eval(Path::new(&path), &fens);
    assert_eq!(ref_cp.len(), 50);

    // (a1) bullet's float evaluation of the trained net, before quantisation
    let float_cp: Vec<f32> = fens.iter().map(|f| net.bullet_eval_cp(f)).collect();

    // (a2) bullet's evaluation of the quantised net: dequantised TJNN weights loaded back into the graph
    net.load_tjnn(&parsed);
    let quant_cp: Vec<f32> = fens.iter().map(|f| net.bullet_eval_cp(f)).collect();

    let mut max_q = 0.0f32;
    let mut max_f = 0.0f32;
    let mut spread = 0.0f32;
    println!("{:>8} {:>10} {:>10}  fen", "tj-eval", "bullet-q", "bullet-f");
    for i in 0..50 {
        let dq = (ref_cp[i] as f32 - quant_cp[i]).abs();
        let df = (ref_cp[i] as f32 - float_cp[i]).abs();
        max_q = max_q.max(dq);
        max_f = max_f.max(df);
        spread = spread.max(ref_cp[i].abs() as f32);
        println!("{:>8} {:>10.2} {:>10.2}  {}", ref_cp[i], quant_cp[i], float_cp[i], fens[i]);
        assert!(
            dq <= 2.0,
            "position {i}: tj-eval {} vs bullet (quantised weights) {:.3}: {}",
            ref_cp[i],
            quant_cp[i],
            fens[i]
        );
    }
    println!(
        "max |tj-eval - bullet(quantised)| = {max_q:.3} cp, max |tj-eval - bullet(float)| = {max_f:.3} cp, max |eval| = {spread}"
    );
    // Float (pre-quantisation) net vs quantised net: QB = 64 output quantisation and rounded i16
    // feature weights cost a few cp per position (more on these extreme, saturated random positions).
    // Not a 2 cp check (bullet has no quantised evaluator; the check above is the exact one), but any
    // layout/transpose/perspective bug shows up as hundreds of cp here.
    let mean_f = (0..50).map(|i| (ref_cp[i] as f32 - float_cp[i]).abs()).sum::<f32>() / 50.0;
    println!("mean |tj-eval - bullet(float)| = {mean_f:.3} cp");
    assert!(mean_f <= 40.0 && max_f <= 150.0, "float vs quantised too far apart: mean {mean_f}, max {max_f}");
    assert!(spread > 50.0, "net did not learn anything (all evals tiny)");

    // the net should have learned material roughly: correlation sign check
    let agree = positions
        .iter()
        .zip(&ref_cp)
        .filter(|(p, cp)| {
            let m = white_material(p) * if p.stm == WHITE { 1 } else { -1 };
            m.abs() < 300 || (m > 0) == (**cp > 0)
        })
        .count();
    println!("material sign agreement: {agree}/50");
    assert!(agree >= 40, "net does not track material ({agree}/50)");

    // colour-flip and horizontal-mirror symmetry, exact in the reference implementation
    for p in &positions {
        let e = parsed.eval(p);
        assert_eq!(e, parsed.eval(&p.color_flipped()), "colour flip: {}", p.to_fen());
        assert_eq!(e, parsed.eval(&p.h_mirrored()), "h mirror: {}", p.to_fen());
        assert_eq!(e, parsed.eval(&p.color_flipped().h_mirrored()));
    }
    let flipped: Vec<String> = positions.iter().map(|p| p.color_flipped().to_fen()).collect();
    assert_eq!(tj_eval(Path::new(&path), &flipped), ref_cp, "tj-eval colour-flip symmetry");

    // The engine's own inference (scalar reference and incremental SIMD path) on the same net.
    tianji::init();
    let enet = tianji::nnue::Network::parse(&std::fs::read(&path).unwrap()).expect("engine parses TJNN");
    tianji::nnue::set_network(tianji::nnue::Network::parse(&std::fs::read(&path).unwrap()).unwrap());
    let mut acc = tianji::nnue::AccStack::new(8);
    let mut legal = 0;
    for _ in 0..400 {
        let p = random_position(&mut rng);
        // the engine refuses illegal FENs (side not to move in check etc.)
        let Some(b) = tianji::board::Board::from_fen(&p.to_fen()) else { continue };
        legal += 1;
        let want = parsed.eval(&p);
        assert_eq!(tianji::nnue::evaluate_scratch(&enet, &b), want, "engine scratch eval: {}", p.to_fen());
        acc.reset(&b);
        assert_eq!(acc.evaluate(&b), want, "engine incremental eval: {}", p.to_fen());
    }
    tianji::nnue::clear_network();
    println!("engine == tj-eval on {legal} legal positions");
    assert!(legal >= 100);

    // checkpoint export through the CLI reproduces the same net
    let ckpt = format!("{}/e2e-2", cfg.out_dir);
    assert!(Path::new(&ckpt).join("optimiser_state").exists(), "checkpoint saved");
    let out = Command::new(env!("CARGO_BIN_EXE_tj-train"))
        .args([
            "--export",
            &ckpt,
            "--out-dir",
            &cfg.out_dir,
            "--id",
            "from-ckpt",
            "--hidden",
            "128",
            "--kb-layout",
            "kb4",
            "--ob",
            "8",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "tj-train --export: {}", String::from_utf8_lossy(&out.stderr));
    let re = Net::load(&format!("{}/from-ckpt.tjnn", cfg.out_dir)).unwrap();
    assert_eq!(re, tj, "checkpoint export == in-process export");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cli_train_smoke() {
    // Exercises the tj-train binary end to end on every layout with tiny settings.
    let dir = tmpdir("cli");
    write_dataset(&dir, 20_000, 5);
    let data = dir.join("d.bin");
    assert!(
        Command::new(env!("CARGO_BIN_EXE_tj-convert"))
            .arg("--in")
            .arg(&dir)
            .arg("--out")
            .arg(&data)
            .status()
            .unwrap()
            .success()
    );
    for (layout, ob, sched) in [("none", "1", "step"), ("kb10", "4", "cosine"), ("kb16", "8", "cosine")] {
        let out = Command::new(env!("CARGO_BIN_EXE_tj-train"))
            .arg("--data")
            .arg(&data)
            .arg("--out-dir")
            .arg(dir.join("o"))
            .args(["--id", layout, "--hidden", "64", "--kb-layout", layout, "--ob", ob, "--superbatches", "1"])
            .args([
                "--batch-size",
                "1024",
                "--batches-per-superbatch",
                "4",
                "--lr-schedule",
                sched,
                "--warmup-batches",
                "2",
            ])
            .args(["--wdl", "0.5", "--threads", "2"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "tj-train {layout}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let net = Net::load(&dir.join("o").join(format!("{layout}.tjnn")).to_string_lossy()).unwrap();
        assert_eq!(net.kb, Layout::parse(layout).unwrap().num_buckets());
        assert_eq!(net.ob.to_string(), ob);
        assert_eq!(net.bucket_map, Layout::parse(layout).unwrap().bucket_map());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
