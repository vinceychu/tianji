//! Training with bullet and export to TJNN.
//!
//! Architecture (DESIGN.md): `(768 * kb -> H) x 2` with horizontal mirroring (bullet
//! `ChessBucketsMirrored`), SCReLU, then `2H -> 1` selected by `MaterialCount<ob>` output buckets.
//! With kb > 1 an unbucketed 768 -> H factoriser is trained alongside and merged into every bucket
//! at export time (standard bullet practice; it does not change the inference format).

use std::io;

use bullet_lib::{
    acyclib::graph::{
        like::GraphLike,
        save::{GraphWeights, SavedFormat},
    },
    game::{
        inputs::ChessBucketsMirrored,
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWOptimiser, AdamWParams},
    },
    trainer::{
        schedule::{TrainingSchedule, TrainingSteps, lr::LrScheduler, wdl::WdlScheduler},
        settings::LocalSettings,
    },
    value::{ValueTrainer, ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};
use bulletformat::ChessBoard;

use crate::{layouts::Layout, tjnn::Net};

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
/// Output weights clipped to this so `QA * |w_q|` (w_q <= round(1.98 * 64) = 127) fits in i16.
pub const OUT_CLIP: f32 = 1.98;
/// Feature weights clip. With a factoriser the bucket and factoriser weights are each clipped to
/// half of this, so the merged weight stays within it.
pub const FT_CLIP: f32 = 1.98;

#[derive(Clone, Debug)]
pub enum LrKind {
    /// Cosine decay from `lr` to `final_lr` over all superbatches.
    Cosine,
    /// Multiply by `gamma` every `step` superbatches.
    Step { step: usize, gamma: f32 },
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub data: Vec<String>,
    pub out_dir: String,
    pub id: String,
    pub hidden: usize,
    pub layout: Layout,
    pub ob: usize,
    pub superbatches: usize,
    pub start_superbatch: usize,
    pub batch_size: usize,
    pub batches_per_superbatch: usize,
    pub lr: f32,
    pub final_lr: f32,
    pub lr_kind: LrKind,
    pub warmup_batches: usize,
    pub wdl: f32,
    pub final_wdl: f32,
    pub threads: usize,
    pub save_rate: usize,
    pub factoriser: bool,
    pub resume: Option<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            data: Vec::new(),
            out_dir: "checkpoints".into(),
            id: "net".into(),
            hidden: 256,
            layout: Layout::None,
            ob: 8,
            superbatches: 400,
            start_superbatch: 1,
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            lr: 0.001,
            final_lr: 0.001 * 0.3f32.powi(5),
            lr_kind: LrKind::Cosine,
            warmup_batches: 0,
            wdl: 0.3,
            final_wdl: 0.3,
            threads: 4,
            save_rate: 20,
            factoriser: true,
            resume: None,
        }
    }
}

impl TrainConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.hidden % 64 != 0 {
            return Err(format!("--hidden {} must be a positive multiple of 64 (DESIGN.md)", self.hidden));
        }
        if !matches!(self.ob, 1 | 2 | 4 | 8 | 16) {
            return Err(format!("--ob {} not supported (1, 2, 4, 8, 16)", self.ob));
        }
        if !(0.0..=1.0).contains(&self.wdl) || !(0.0..=1.0).contains(&self.final_wdl) {
            return Err("--wdl must be in [0, 1]".into());
        }
        if self.superbatches == 0 || self.batch_size == 0 || self.batches_per_superbatch == 0 {
            return Err("superbatches / batch size / batches per superbatch must be > 0".into());
        }
        Ok(())
    }

    fn use_factoriser(&self) -> bool {
        self.factoriser && self.layout.num_buckets() > 1
    }
}

/// LR schedule: cosine or step, with linear warmup over the first `warmup` batches.
#[derive(Clone, Debug)]
pub struct TjLr {
    kind: LrKind,
    lr: f32,
    final_lr: f32,
    end: usize,
    warmup: usize,
}

impl LrScheduler for TjLr {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let base = match self.kind {
            LrKind::Cosine => {
                if superbatch >= self.end {
                    self.final_lr
                } else {
                    let p = (superbatch - 1) as f32 / (self.end - 1).max(1) as f32;
                    self.final_lr + 0.5 * (self.lr - self.final_lr) * (1.0 + (std::f32::consts::PI * p).cos())
                }
            }
            LrKind::Step { step, gamma } => self.lr * gamma.powi(((superbatch - 1) / step.max(1)) as i32),
        };
        if superbatch == 1 && batch < self.warmup { base * (batch + 1) as f32 / self.warmup as f32 } else { base }
    }

    fn colourful(&self) -> String {
        let s = match self.kind {
            LrKind::Cosine => format!("cosine {} -> {} over {} superbatches", self.lr, self.final_lr, self.end),
            LrKind::Step { step, gamma } => format!("step {} x{} every {} superbatches", self.lr, gamma, step),
        };
        if self.warmup > 0 { format!("{s}, linear warmup over {} batches", self.warmup) } else { s }
    }
}

/// WDL proportion: linear from `start` to `end` over training (constant if equal).
#[derive(Clone, Debug)]
pub struct TjWdl {
    start: f32,
    end: f32,
}

impl WdlScheduler for TjWdl {
    fn blend(&self, _batch: usize, superbatch: usize, max: usize) -> f32 {
        let t = (superbatch.saturating_sub(1)) as f32 / (max.saturating_sub(1)).max(1) as f32;
        (self.start + (self.end - self.start) * t.min(1.0)).clamp(0.0, 1.0)
    }

    fn colourful(&self) -> String {
        format!("linear {} -> {}", self.start, self.end)
    }
}

/// A built (possibly trained) network, independent of the compile-time output bucket count.
pub trait Trained {
    fn config(&self) -> &TrainConfig;
    /// Runs the training schedule in `config()`.
    fn train(&mut self);
    /// bullet's own float evaluation of `fen`, in centipawns from the side to move.
    fn bullet_eval_cp(&mut self, fen: &str) -> f32;
    /// Quantises the current weights (bullet `SavedFormat`, rounding, overflow-checked) into TJNN.
    fn export(&self) -> io::Result<Net>;
    /// Loads a TJNN net's dequantised weights back into the bullet graph (factoriser zeroed),
    /// so `bullet_eval_cp` evaluates exactly the quantised net (up to integer truncation).
    fn load_tjnn(&mut self, net: &Net);
    fn load_checkpoint(&mut self, dir: &str);
    fn save_checkpoint(&self, dir: &str);
}

struct Tr<Out: OutputBuckets<ChessBoard>> {
    cfg: TrainConfig,
    t: ValueTrainer<AdamWOptimiser, ChessBucketsMirrored, Out>,
}

fn body_formats(cfg: &TrainConfig) -> Vec<SavedFormat> {
    let kb = cfg.layout.num_buckets();
    let fact = cfg.use_factoriser();
    let mut l0w = SavedFormat::id("l0w");
    if fact {
        l0w = l0w.transform(move |store, w| {
            let f = store.get("l0f").values.repeat(kb);
            w.into_iter().zip(f).map(|(a, b)| a + b).collect()
        });
    }
    vec![
        // [feature][H]: bullet stores l0w (H x 768kb) column-major, i.e. one contiguous column per feature.
        l0w.round().quantise::<i16>(QA as i16),
        SavedFormat::id("l0b").round().quantise::<i16>(QA as i16),
        // l1w is (ob x 2H) column-major; transpose to [ob][2H]. Concat order is (stm, ntm).
        SavedFormat::id("l1w").round().quantise::<i16>(QB as i16).transpose(),
        SavedFormat::id("l1b").round().quantise::<i16>((QA * QB) as i16),
    ]
}

fn i16s(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

impl<Out: OutputBuckets<ChessBoard>> Trained for Tr<Out> {
    fn config(&self) -> &TrainConfig {
        &self.cfg
    }

    fn train(&mut self) {
        let c = &self.cfg;
        let schedule = TrainingSchedule {
            net_id: c.id.clone(),
            eval_scale: SCALE as f32,
            steps: TrainingSteps {
                batch_size: c.batch_size,
                batches_per_superbatch: c.batches_per_superbatch,
                start_superbatch: c.start_superbatch,
                end_superbatch: c.superbatches,
            },
            wdl_scheduler: TjWdl { start: c.wdl, end: c.final_wdl },
            lr_scheduler: TjLr {
                kind: c.lr_kind.clone(),
                lr: c.lr,
                final_lr: c.final_lr,
                end: c.superbatches,
                warmup: c.warmup_batches,
            },
            save_rate: c.save_rate.max(1),
        };
        let settings = LocalSettings {
            threads: c.threads.max(1),
            test_set: None,
            output_directory: &c.out_dir,
            batch_queue_size: 32,
        };
        let paths: Vec<&str> = c.data.iter().map(|s| s.as_str()).collect();
        let loader = DirectSequentialDataLoader::new(&paths);
        self.t.run(&schedule, &settings, &loader);
    }

    fn bullet_eval_cp(&mut self, fen: &str) -> f32 {
        // `ValueTrainer::eval` asserts a single output, but on the CPU backend every worker graph
        // reports one; the first is the primary graph that `eval_raw_output` actually ran.
        self.t.eval_raw_output(fen)[0] * SCALE as f32
    }

    fn export(&self) -> io::Result<Net> {
        let store = GraphWeights::from(self.t.optimiser.graph.primary());
        let mut parts = Vec::new();
        for f in body_formats(&self.cfg) {
            parts.push(i16s(&f.write_to_byte_buffer(&store)?));
        }
        let c = &self.cfg;
        let net = Net {
            kb: c.layout.num_buckets(),
            hidden: c.hidden,
            ob: c.ob,
            qa: QA,
            qb: QB,
            scale: SCALE,
            mirror: true,
            bucket_map: c.layout.bucket_map(),
            ft_w: std::mem::take(&mut parts[0]),
            ft_b: std::mem::take(&mut parts[1]),
            out_w: std::mem::take(&mut parts[2]),
            out_b: std::mem::take(&mut parts[3]),
        };
        assert_eq!(net.ft_w.len(), net.kb * 768 * net.hidden);
        assert_eq!(net.out_w.len(), net.ob * 2 * net.hidden);
        // DESIGN.md / engine invariant: QA * |w_out| must fit in i16.
        if let Some(w) = net.out_w.iter().find(|w| (w.unsigned_abs() as i32) * QA > i16::MAX as i32) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("output weight {w} overflows qa*w in i16")));
        }
        Ok(net)
    }

    fn load_tjnn(&mut self, net: &Net) {
        let c = &self.cfg;
        assert_eq!((net.kb, net.hidden, net.ob), (c.layout.num_buckets(), c.hidden, c.ob), "net shape mismatch");
        let h = net.hidden;
        let ob = net.ob;
        let deq = |v: &[i16], q: i32| v.iter().map(|&x| x as f32 / q as f32).collect::<Vec<f32>>();
        // TJNN out_w [ob][2H] -> bullet column-major (ob x 2H): element (o, j) at j * ob + o.
        let mut l1w = vec![0.0f32; ob * 2 * h];
        for o in 0..ob {
            for j in 0..2 * h {
                l1w[j * ob + o] = net.out_w[o * 2 * h + j] as f32 / QB as f32;
            }
        }
        let mut sets: Vec<(&str, Vec<f32>)> = vec![
            ("l0w", deq(&net.ft_w, QA)),
            ("l0b", deq(&net.ft_b, QA)),
            ("l1w", l1w),
            ("l1b", deq(&net.out_b, QA * QB)),
        ];
        if c.use_factoriser() {
            sets.push(("l0f", vec![0.0; 768 * h]));
        }
        // `eval` runs on the primary graph (on CPU every worker thread has its own copy).
        let g = self.t.optimiser.graph.primary_mut();
        for (id, vals) in &sets {
            let w = g.get_weights(id);
            let mut d = w.dense_mut();
            d.load_from_slice(None, vals).expect("load weights");
        }
    }

    fn load_checkpoint(&mut self, dir: &str) {
        self.t.load_from_checkpoint(dir);
    }

    fn save_checkpoint(&self, dir: &str) {
        self.t.save_to_checkpoint(dir);
    }
}

fn adam(clip: f32) -> AdamWParams {
    AdamWParams { max_weight: clip, min_weight: -clip, ..Default::default() }
}

macro_rules! net_body {
    ($builder:expr, $stm:expr, $ntm:expr, $h:expr, $kb:expr, $fact:expr, $nout:expr) => {{
        let builder = $builder;
        let mut l0 = builder.new_affine("l0", 768 * $kb, $h);
        if $fact {
            let l0f = builder.new_weights("l0f", Shape::new($h, 768), InitSettings::Zeroed);
            l0.weights = l0.weights + l0f.repeat($kb);
        }
        let l1 = builder.new_affine("l1", 2 * $h, $nout);
        let stm_hidden = l0.forward($stm).screlu();
        let ntm_hidden = l0.forward($ntm).screlu();
        l1.forward(stm_hidden.concat(ntm_hidden))
    }};
}

fn finish<Out: OutputBuckets<ChessBoard>>(
    cfg: &TrainConfig,
    mut t: ValueTrainer<AdamWOptimiser, ChessBucketsMirrored, Out>,
) -> Box<dyn Trained> {
    if cfg.use_factoriser() {
        t.optimiser.set_params_for_weight("l0w", adam(FT_CLIP / 2.0));
        t.optimiser.set_params_for_weight("l0f", adam(FT_CLIP / 2.0));
    } else {
        t.optimiser.set_params_for_weight("l0w", adam(FT_CLIP));
    }
    t.optimiser.set_params_for_weight("l1w", adam(OUT_CLIP));
    let mut tr = Tr { cfg: cfg.clone(), t };
    if let Some(dir) = &cfg.resume {
        tr.load_checkpoint(dir);
    }
    Box::new(tr)
}

fn build_with<const N: usize>(cfg: &TrainConfig) -> Box<dyn Trained>
where
    MaterialCount<N>: OutputBuckets<ChessBoard>,
{
    let (h, kb, fact) = (cfg.hidden, cfg.layout.num_buckets(), cfg.use_factoriser());
    let b = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(cfg.layout.half()))
        .output_buckets(MaterialCount::<N>)
        .save_format(&body_formats(cfg))
        .loss_fn(|output, target| output.sigmoid().squared_error(target));
    #[cfg(feature = "cpu")]
    let b = b.use_threads(cfg.threads.max(1));
    let t = b.build(move |builder, stm, ntm, buckets| net_body!(builder, stm, ntm, h, kb, fact, N).select(buckets));
    finish(cfg, t)
}

fn build_single(cfg: &TrainConfig) -> Box<dyn Trained> {
    let (h, kb, fact) = (cfg.hidden, cfg.layout.num_buckets(), cfg.use_factoriser());
    let b = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(cfg.layout.half()))
        .save_format(&body_formats(cfg))
        .loss_fn(|output, target| output.sigmoid().squared_error(target));
    #[cfg(feature = "cpu")]
    let b = b.use_threads(cfg.threads.max(1));
    let t = b.build(move |builder, stm, ntm| net_body!(builder, stm, ntm, h, kb, fact, 1));
    finish(cfg, t)
}

/// Builds the bullet trainer for `cfg` (does not train).
pub fn build(cfg: &TrainConfig) -> Box<dyn Trained> {
    cfg.validate().expect("invalid config");
    match cfg.ob {
        1 => build_single(cfg),
        2 => build_with::<2>(cfg),
        4 => build_with::<4>(cfg),
        8 => build_with::<8>(cfg),
        16 => build_with::<16>(cfg),
        _ => unreachable!(),
    }
}

/// Writes `net` to `<out_dir>/<id>.tjnn` and returns the path.
pub fn write_tjnn(net: &Net, out_dir: &str, id: &str) -> io::Result<String> {
    std::fs::create_dir_all(out_dir)?;
    let path = format!("{out_dir}/{id}.tjnn");
    std::fs::write(&path, net.to_bytes())?;
    Ok(path)
}
