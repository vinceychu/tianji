//! `tj-train --data <bin>... --out-dir <dir> --id <name> [--hidden 256] [--kb-layout none|kb4|kb10|kb16] [--ob 8]
//!           [--superbatches N] [--lr 0.001] [--final-lr X] [--lr-schedule cosine|step] [--lr-step S] [--lr-gamma G]
//!           [--warmup-batches B] [--wdl 0.3] [--final-wdl X] [--batch-size 16384] [--batches-per-superbatch 6104]
//!           [--threads N] [--save-rate S] [--no-factoriser] [--resume <checkpoint dir>] [--start-superbatch K]`
//! `tj-train --export <checkpoint dir> --out-dir <dir> --id <name> <same architecture flags>`
//!
//! Trains with bullet and writes `<out-dir>/<id>.tjnn` (DESIGN.md TJNN v1). Checkpoints go to
//! `<out-dir>/<id>-<superbatch>/` (bullet layout: optimiser_state/, raw.bin, quantised.bin = TJNN body).

use tianji_trainer::{
    args::Args,
    layouts::Layout,
    train::{self, LrKind, TrainConfig},
};

fn main() {
    if let Err(e) = run() {
        eprintln!("tj-train: {e}");
        eprintln!("see the header of src/bin/tj-train.rs or trainer/README.md for usage");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = Args::parse(&["no-factoriser", "help"])?;
    if a.flag("help") {
        return Err("help".into());
    }
    a.check_known(&[
        "data",
        "out-dir",
        "id",
        "hidden",
        "kb-layout",
        "ob",
        "superbatches",
        "lr",
        "final-lr",
        "lr-schedule",
        "lr-step",
        "lr-gamma",
        "warmup-batches",
        "wdl",
        "final-wdl",
        "batch-size",
        "batches-per-superbatch",
        "threads",
        "save-rate",
        "no-factoriser",
        "resume",
        "start-superbatch",
        "export",
        "help",
    ])?;
    let d = TrainConfig::default();
    let superbatches: usize = a.get("superbatches", d.superbatches)?;
    let lr: f32 = a.get("lr", d.lr)?;
    let wdl: f32 = a.get("wdl", d.wdl)?;
    let lr_kind = match a.str("lr-schedule").as_deref().unwrap_or("cosine") {
        "cosine" => LrKind::Cosine,
        "step" => LrKind::Step { step: a.get("lr-step", (superbatches / 4).max(1))?, gamma: a.get("lr-gamma", 0.3)? },
        x => return Err(format!("--lr-schedule '{x}' (cosine, step)")),
    };
    let cfg = TrainConfig {
        data: a.list("data"),
        out_dir: a.require("out-dir")?,
        id: a.require("id")?,
        hidden: a.get("hidden", d.hidden)?,
        layout: Layout::parse(&a.str("kb-layout").unwrap_or_else(|| "none".into()))?,
        ob: a.get("ob", d.ob)?,
        superbatches,
        start_superbatch: a.get("start-superbatch", 1)?,
        batch_size: a.get("batch-size", d.batch_size)?,
        batches_per_superbatch: a.get("batches-per-superbatch", d.batches_per_superbatch)?,
        lr,
        final_lr: a.get("final-lr", lr * 0.3f32.powi(5))?,
        lr_kind,
        warmup_batches: a.get("warmup-batches", 0)?,
        wdl,
        final_wdl: a.get("final-wdl", wdl)?,
        threads: a.get("threads", 4)?,
        save_rate: a.get("save-rate", d.save_rate)?,
        factoriser: !a.flag("no-factoriser"),
        resume: a.str("resume"),
    };
    cfg.validate()?;

    if let Some(ckpt) = a.str("export") {
        let mut net = train::build(&TrainConfig { resume: None, ..cfg.clone() });
        net.load_checkpoint(&ckpt);
        let tj = net.export().map_err(|e| e.to_string())?;
        let path = train::write_tjnn(&tj, &cfg.out_dir, &cfg.id).map_err(|e| e.to_string())?;
        println!("wrote {path}");
        return Ok(());
    }

    if cfg.data.is_empty() {
        return Err("missing --data".into());
    }
    for p in &cfg.data {
        let len = std::fs::metadata(p).map_err(|e| format!("{p}: {e}"))?.len();
        if len == 0 || len % 32 != 0 {
            return Err(format!("{p}: size {len} is not a positive multiple of 32 (bulletformat ChessBoard)"));
        }
    }
    let mut net = train::build(&cfg);
    let t = std::time::Instant::now();
    net.train();
    let secs = t.elapsed().as_secs_f64();
    let positions =
        (superbatches + 1 - cfg.start_superbatch) as f64 * (cfg.batch_size * cfg.batches_per_superbatch) as f64;
    println!("trained {positions:.0} positions in {secs:.1}s ({:.0} pos/s)", positions / secs);
    let tj = net.export().map_err(|e| e.to_string())?;
    let path = train::write_tjnn(&tj, &cfg.out_dir, &cfg.id).map_err(|e| e.to_string())?;
    println!("wrote {path}");
    Ok(())
}
