# Task: NNUE trainer for Tianji (`trainer/` crate)

Read `DESIGN.md` first: the "Data format" and "Net file format TJNN" sections are the contract. Do not change the engine (`engine/`).

## Build

Create `trainer/` as its own Cargo workspace (it is excluded from the root workspace; keep it that way).
Use the `bullet` trainer (https://github.com/jw1912/bullet, crate `bullet_lib`) pinned to an exact git rev in `Cargo.toml`.
It must build with CUDA (`--features cuda` or whatever the pinned rev calls it) on Linux aarch64 (NVIDIA GB10, CUDA 13.0 at /usr/local/cuda)
and Linux x86_64 (CUDA 13.3). If the pinned bullet has a CPU backend, also support it for tests.

## Binaries

1. `tj-convert --in <text shards, .txt or .txt.gz, files or dirs> --out <file.bin> [--threads N]`
   Converts `<FEN> | <white cp> | <white result>` lines into bullet's binary training format (bulletformat `ChessBoard`)
   Use bullet's own conversion code if available; otherwise write it and test it round-trips (decode back to FEN/score/result).
   Then shuffle (bullet has an interleave/shuffle util; use it or implement an external shuffle that works for 100+ GB files with bounded RAM).
2. `tj-train --data <bin> --out-dir <dir> --hidden 256 --kb-layout <name> --ob 8 --superbatches N --lr ... --wdl ... --threads N --id <name>`
   - Architecture: inputs 768 × king buckets with horizontal mirroring (bullet `ChessBucketsMirrored`), accumulator `hidden`
     per perspective, SCReLU, output layer `2*hidden -> 1` selected by `ob` material output buckets (bullet `MaterialCount<ob>`).
   - `--kb-layout`: `none` (1 bucket), `kb4`, `kb10`, `kb16` (define the 32-square half-board layouts in code; kb16 = one bucket per
     square on ranks 1-2 files a-d, then coarser further up the board, like modern engines).
   - Quantisation: QA=255, QB=64, SCALE=400, output weights clipped to ±1.98 so `255*|w_q|` fits in i16.
   - Loss: sigmoid(eval/400) vs target `(1-wdl)*sigmoid(score/400) + wdl*result`; LR schedule cosine or step, warmup; all flags.
   - Saves checkpoints and writes the final net as `<id>.tjnn` in the TJNN format from DESIGN.md (header, bucket_map expanded to 64 squares,
     ft_w row-major [feature][hidden], out_w [ob][2*hidden] with stm half first).
3. `tj-eval --net <file.tjnn> --fen "<fen>"` : a plain scalar reference implementation of DESIGN.md's inference (feature indexing,
   mirroring, buckets, SCReLU, output bucket). Prints the centipawn eval from the side to move. No bullet dependency in this binary's module
   (put it in a separate small module so the engine author can compare against it).

## Verification (required, do not skip)

- Unit test: feature index function for 10 hand-picked cases (white/black perspective, king on e-h files mirrors) matches DESIGN.md.
- Integration test (`cargo test` with a tiny dataset generated in the test, e.g. 200k random positions with a material-only score):
  train ~2 superbatches, export, then evaluate 50 positions with (a) bullet's own evaluation of the trained net (quantised if bullet exposes it)
  and (b) `tj-eval`; they must agree within 2 cp on every position. Also check color-flip symmetry: eval(pos) == eval(mirrored pos with colors swapped).
- A `trainer/README.md` with exact commands: build on aarch64 GB10, convert, shuffle, train a 256 net and a 1536 kb16 net, expected throughput.

Commit everything on your branch. Write in the final report: bullet rev used, test output, and any deviation from DESIGN.md (there should be none).
