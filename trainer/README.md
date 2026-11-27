# Tianji trainer

The NNUE trainer for Tianji. It is its own Cargo workspace (the root workspace excludes it) because the
engine has zero dependencies. The contract is DESIGN.md: the "Data format" and "Net file format TJNN" sections.

| binary | what it does |
|---|---|
| `tj-convert` | text shards (`<FEN> \| <white cp> \| <white result>`, `.txt` / `.txt.gz`) -> bulletformat `ChessBoard` (32 B/pos), externally shuffled with bounded RAM |
| `tj-train` | bullet training of `(768*kb -> H)x2 -> SCReLU -> 2H -> 1` x `ob` material buckets, then writes `<id>.tjnn` |
| `tj-eval` | plain scalar reference inference from DESIGN.md (`src/tjnn.rs`, std only, no bullet) |

## bullet version

`bullet_lib` is pinned to **`feab6443fc523c9d349427bca2d5bb3c04369420`** (2026-03-12, "Fix wdl scheduler checkpoint
loading (#496)"). It is the last revision with a **CPU backend**. Upstream removed that backend in #488 (2026-04-14),
and newer revisions only have a mock runtime that cannot compute. The CPU backend is what lets `cargo test` train a
real net and check it on a machine without a GPU. The CUDA backend at this revision uses cudarc 0.17.3: kernels go
through NVRTC at runtime (no `nvcc` arch flags, so the PTX JITs for GB10 / sm_121), and the libraries load dynamically.
cudarc 0.17.3 only knows CUDA up to 13.0. `.cargo/config.toml` sets `CUDARC_CUDA_VERSION=13000`, so CUDA 13.0 (GB10)
and 13.3 (x86_64) both build against the 13.0 bindings. Both versions are in the same major release and the driver
API / NVRTC ABI does not change within it.

Features: `cpu` (default, for tests and tiny runs) or `cuda`. They are mutually exclusive.

## Build

### aarch64, NVIDIA GB10 (DGX Spark), CUDA 13.0

```sh
curl -sSf https://sh.rustup.rs | sh -s -- -y        # if Rust is missing; needs Rust >= 1.86
export CUDA_PATH=/usr/local/cuda
export PATH=$CUDA_PATH/bin:$HOME/.cargo/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$LD_LIBRARY_PATH   # libnvrtc.so.13, libcublas.so.13 are loaded at runtime
cd trainer
cargo build --release --no-default-features --features cuda
ls target/release/tj-{convert,train,eval}
```

### x86_64, CUDA 13.3

Same commands. `CUDARC_CUDA_VERSION=13000` comes from `.cargo/config.toml`. If you need to override it, export the
variable before building.

### CPU only (tests)

```sh
cd trainer
cargo test --release        # unit tests + end-to-end train/export/compare on the CPU backend (~5 s on 32 cores)
cargo build --release       # CPU binaries
```

## 1. Convert + shuffle

```sh
# all shards under data/selfplay (recursive, *.txt and *.gz), 16 parsing threads (one file per thread at a time),
# 32 GB RAM budget for the shuffle, temp buckets on a disk with room for one more copy of the output
target/release/tj-convert --in data/selfplay --out data/tj-v1.bin --threads 16 --mem-mb 32768 --tmp-dir /scratch/tj
```

- Output is 32 bytes per position. Temp disk needs another 1x the output size while shuffling.
- The shuffle has two passes: records are scattered at random into `ceil(1.5 * est_size / mem)` temp buckets, then
  each bucket is Fisher-Yates shuffled in RAM and appended. A bucket over budget is split again (recursively), so RAM
  stays bounded for 100+ GB outputs.
- Passing several `--in` paths (or a directory of many generations) mixes them in one go. To re-shuffle or
  interleave existing `.bin` files, concatenate them (`cat a.bin b.bin > all.bin`) and run
  `tj-convert --shuffle-only --in all.bin --out all.shuf.bin --mem-mb 32768 --tmp-dir /scratch/tj`.
- `--no-shuffle` writes the records in input order (single thread = exact file order).
- Check a file: `tj-convert --decode data/tj-v1.bin --limit 5` prints `FEN | white cp | white result` again.
  tj-convert stores the side to move in bulletformat's unused `extra[0]` byte, so decoding is exact. bullet ignores it.
- Lines that fail to parse are skipped and counted. The first 5 per file are printed.

## 2. Train

One superbatch = `batch-size * batches-per-superbatch` = 16384 * 6104 ≈ 100M positions (the defaults).

```sh
# 256 net, no king buckets, 8 output buckets
target/release/tj-train --data data/tj-v1.bin --out-dir runs --id tj256-v1 \
  --hidden 256 --kb-layout none --ob 8 --superbatches 400 \
  --lr 0.001 --final-lr 0.0000024 --lr-schedule cosine --warmup-batches 200 \
  --wdl 0.3 --threads 8 --save-rate 20

# 1536 net, 16 king buckets (mirrored), 8 output buckets
target/release/tj-train --data data/tj-v1.bin --out-dir runs --id tj1536kb16-v1 \
  --hidden 1536 --kb-layout kb16 --ob 8 --superbatches 800 \
  --lr 0.001 --final-lr 0.0000024 --lr-schedule cosine --warmup-batches 400 \
  --wdl 0.3 --final-wdl 0.4 --threads 8 --save-rate 40
```

All flags:

| flag | default | meaning |
|---|---|---|
| `--data <bin>...` | required | one or more bulletformat files (read sequentially, looped) |
| `--out-dir`, `--id` | required | writes `<out-dir>/<id>.tjnn`, checkpoints in `<out-dir>/<id>-<sb>/` |
| `--hidden` | 256 | accumulator width per perspective, multiple of 64 |
| `--kb-layout` | none | `none` (1), `kb4`, `kb10`, `kb16`, see `src/layouts.rs`. All of them, `none` included, use horizontal mirroring (TJNN flag bit0 = 1) |
| `--ob` | 8 | material output buckets: 1, 2, 4, 8, 16 |
| `--superbatches`, `--start-superbatch` | 400, 1 | schedule length / resume point |
| `--batch-size`, `--batches-per-superbatch` | 16384, 6104 | |
| `--lr`, `--final-lr` | 0.001, lr*0.3^5 | |
| `--lr-schedule` | cosine | `cosine` (lr -> final-lr) or `step` (`--lr-step S` superbatches, `--lr-gamma G`, default sb/4 and 0.3) |
| `--warmup-batches` | 0 | linear LR warmup over the first N batches |
| `--wdl`, `--final-wdl` | 0.3, = wdl | target = `(1-wdl)*sigmoid(score/400) + wdl*result`, linear from wdl to final-wdl |
| `--threads` | 4 | data-loading threads (CUDA), or worker threads (CPU backend) |
| `--save-rate` | 20 | checkpoint every N superbatches (and at the end) |
| `--no-factoriser` | off | by default kb>1 trains an extra shared 768->H factoriser, merged into every bucket at export |
| `--resume <ckpt dir>` | | load optimiser state + weights. Combine with `--start-superbatch` |
| `--export <ckpt dir>` | | no training: convert a checkpoint to `<id>.tjnn` (pass the same `--hidden/--kb-layout/--ob`) |

Loss: `(sigmoid(out) - target)^2`. `out*400` is the eval in cp. Optimiser: AdamW. Clipping: output weights
±1.98, feature weights ±1.98 (with a factoriser, ±0.99 each, so the merged weight stays within ±1.98).

Export: QA=255, QB=64, SCALE=400, rounding (bullet `SavedFormat`, overflow-checked). `ft_w` is `[kb*768][H]` (bullet's
column-major `l0w` already is), `ft_b` is `[H]`, `out_w` is `[ob][2H]` (transposed `l1w`, stm half first), and `out_b`
is quantised to QA*QB. Output weights stay within round(1.98*64) = 127, so `255*|w|` fits in i16, which is the
engine's `(v*w) as i16` trick. Checkpoint `quantised.bin` files are the TJNN body (no header) plus bullet's padding.
Use `--export` to get a `.tjnn`.

### Expected throughput

Measured here (CPU backend, x86_64 with 32 threads, 16 worker threads, 131k positions, including startup):

| net | pos/s |
|---|---|
| 256, none, ob8 | ~320k |
| 256, kb4, ob8 | ~260k |
| 1536, kb16, ob8 | ~19k |

GPU throughput has **not been measured**: the build sandbox has no GPU. My expectation (low confidence) is a few
million pos/s for the 256 net and several hundred thousand to ~1M pos/s for 1536 kb16 on a GB10. bullet prints pos/sec
during the first superbatch, so read the real number from there before you schedule a long run. At 1M pos/s,
one 100M superbatch takes ~100 s.

## 3. Check a net

```sh
target/release/tj-eval --net runs/tj256-v1.tjnn --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
target/release/tj-eval --net runs/tj256-v1.tjnn --verbose --fen "<fen1>" --fen "<fen2>"   # bucket + exact value
# the same number from the engine:
printf 'setoption name EvalFile value runs/tj256-v1.tjnn\nposition startpos\neval\nquit\n' | ../target/release/tianji
```

## Verification (in `cargo test --release`)

- `tjnn::tests::feature_index_hand_cases`: 10 hand-computed DESIGN.md feature indices (both perspectives, mirrored
  kings on e-h, kb16 map).
- `convert` tests: byte layout equals bulletformat's in-memory `ChessBoard`. text -> bin -> text round-trips exactly.
  Shuffles are permutations.
- `tests/end_to_end.rs`:
  - `convert_round_trip_and_shuffle`: 20k random positions through the CLI, plain + gzip shards, forced multi-bucket
    shuffle with a 1 MB budget. Checks decode == input, shuffle == permutation, and that no temp files are left.
  - `train_export_and_compare`: 200k random positions with a material-only score. Trains 2 superbatches (H=128, kb4,
    ob8) and exports TJNN. On 50 positions, `tj-eval` must equal bullet's evaluation of the quantised net within 2 cp
    (bullet has no quantised evaluator, so the dequantised TJNN weights are loaded back into the bullet graph; observed
    max ≈ 1 cp, the integer truncation). The float net before quantisation is also compared (observed mean ≈ 14 cp on
    these saturated random positions). That gap is QB=64 rounding, and the check catches layout bugs. Further checks:
    colour-flip and h-mirror symmetry are exact. **The engine's own `evaluate_scratch` and incremental `AccStack`
    equal tj-eval** on every legal position among 400 random ones. `tj-train --export` of the checkpoint reproduces the
    same file.
  - `cli_train_smoke`: `tj-train` CLI on `none`/ob1/step, `kb10`/ob4 and `kb16`/ob8.
