# Tianji — design

Named after Tian Ji (田忌), the Warring States general whose horse race, planned by Sun Bin,
is the classic Chinese lesson in strategy: you win by measuring honestly and allocating strength well.

Goal: a from-scratch Rust UCI engine that beats Chatarunga (deedy/chess-chatarunga) head-to-head
with statistical significance (SPRT, thousands of games), on its own self-play data.

## What we learned from Chatarunga, and how we differ

| Chatarunga | Tianji |
|---|---|
| Net trained on the public Bullet S2 dataset (other engines' games) | Net trained only on Tianji's own self-play data, bootstrapped from a hand-written eval |
| Strength claims from 60–160 game matches (±45–60 Elo error bars) | Every change gated by SPRT (fastchess, pentanomial, thousands of games); calibration matches of 1000+ games |
| 16×1024 SCReLU, AVX2/NEON only | Larger nets with AVX-512 path on Zen 5 plus AVX2/NEON fallbacks; net size chosen by measured Elo at fixed time, not MSE |
| Lazy SMP with depth-guarded voting (they lost 109 Elo to naive voting) | Lazy SMP where the main thread's move wins unless a helper finished a deeper iteration with a better score |
| SPSA on 25–38 params at 18–28k nodes | SPSA at short TC over hundreds of params across 70+ cores |
| One bug ran long jobs silently (off-by-one cutting nodes) | Verification loops: perft suite, eval symmetry test, bench node-count signature in every commit, tiny "minimum viable" train before every large one |

Lessons we keep: verification loops before long jobs; balanced books (not only UHO) for promotion decisions;
measure on the clock, not at fixed nodes, when net size changes.

## Layout

- `engine/` — the engine, crate `tianji`, zero external dependencies.
- `trainer/` — NNUE trainer (uses the bullet crate; NOT a dependency of the engine).
- `scripts/` — SPRT, datagen orchestration, calibration.
- `nets/` — the release net, embedded in the binary.

## Data format (datagen output, trainer input)

Text shards, one position per line, gzip allowed:

```
<FEN> | <score> | <result>
```

`score`: search score in centipawns from WHITE's point of view (integer). `result`: game result from WHITE's point of view,
`1.0`, `0.5` or `0.0`. This is exactly the text format `bullet-utils convert` accepts.
Filtered at generation time: side to move in check, best move is a capture or promotion, |score| ≥ 20000 (mates), first 8 plies.

## Net file format "TJNN" (version 1), all little-endian

```
magic      [u8;4] = b"TJNN"
version    u32 = 1
kb         u32   number of king buckets (1 = no buckets)
hidden     u32   accumulator width H (per perspective)
ob         u32   output buckets
qa         u32   e.g. 255
qb         u32   e.g. 64
scale      u32   e.g. 400
flags      u32   bit0 = horizontal mirroring (king on files e–h mirrors all squares)
bucket_map [u8;64]  king bucket for each (perspective-relative, already mirrored if flag) king square
ft_w       i16 [kb*768][H]     row per input feature
ft_b       i16 [H]
out_w      i16 [ob][2*H]       first H weights see side-to-move accumulator, next H the opponent's
out_b      i16 [ob]            quantised to qa*qb
```

Feature index for perspective `p` (WHITE/BLACK), piece of colour `c`, type `t` (P,N,B,R,Q,K = 0..5) on square `s` (a1=0..h8=63):

1. `s' = s` for WHITE perspective, `s ^ 56` for BLACK perspective; same transform for own king square `k'`.
2. If mirroring and `k' & 7 >= 4`: `s' ^= 7`, `k' ^= 7`.
3. `feature = bucket_map[k'] * 768 + (c == p ? 0 : 384) + t*64 + s'`.

Activation SCReLU: `v = clamp(acc, 0, qa)`; `out = (Σ v² · w) / qa + out_b`; `eval = out · scale / (qa·qb)` (centipawns, side to move).
Output bucket = `(popcount(occupied) - 2) / ceil(32 / ob)`, clamped to `ob-1` (bullet's `MaterialCount<ob>`).
`hidden` must be a multiple of 64.

## Testing protocol

- `cargo test --release` (perft suite incl. Kiwipete/positions 3–6, legality, eval mirror symmetry).
- `tianji bench` prints `<nodes> nodes <nps> nps`; the node count is the commit's search signature.
- Elo gainers: SPRT `elo0=0 elo1=3`, 8+0.08, 1 thread, Hash 16, UHO book; non-regression `elo0=-3 elo1=1`.
- Net promotions: also 60+0.6 and a balanced 8-move book (Chatarunga's UHO lesson).
- Headline number: head-to-head vs Chatarunga `main` at 10+0.1 and 60+0.6, 1 thread, balanced book, ≥2000 games.
