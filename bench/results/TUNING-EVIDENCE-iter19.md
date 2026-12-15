# TUNING-EVIDENCE iter19 — RDNA3.5 prefill sparse-tile break-even sweep

Plan: `bench/results/TUNING-PLAN-iter19.md`. Implementation:
`TUNING-IMPLEMENT-iter19.md`, commit `2c940ef80886f3a44222cfa97dc249753ac7dc73`
(branch `iter19-fa-sparse-prefill`, on `fca76e14b` = `tools/kld-stream` tool
commit; baseline `89504443d`). Review: `TUNING-VERDICT-iter19.md` (accept for
matrix). Measured worktree `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`.
All runs `gpu-first`/`performance`, `MemoryMax=27G`, q8_0 KV, ROCm0, shipped
gates `GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
`LLAMA_IDX_K_RAW=1`, `BENCH_ALLOW_BUSY` unset.

## 1. Correctness (`test-backend-ops`, ROCm0)

- default (`GGML_CUDA_FA_TILE_PREFILL_RATIO` unset → 9 on RDNA3.5 prefill):
  `FLASH_ATTN_EXT` **4546/4546 passed** (`i19-fa-test-default`).
- control (`GGML_CUDA_FA_TILE_PREFILL_RATIO=4`): **4546/4546 passed**
  (`i19-fa-test-ctrl`).

## 2. 16K traces confirm the selector paths (corrected n_kv labels)

The profile doc's `trace_bins.py` `n_kv` column is shifted by 4 warmup bins;
actual n_kv = `512*(bin-3)` for bins ≥4 (bins 0–3 are the depth-0 prompt). The
selector flip is dense at actual n_kv 8192 → sparse at 8704, i.e. the RDNA3
predicate `n_kv >= 4*n_kv_max` (4×2051 = 8204), not 10.24K→10.75K.

16K traces (`run.py p ... 16384 --pp 2048`, raw tags `i19-prof-16k-{dense,ctrl,cand}`):

| arm | env | kernel counts over trace | steady pp ubatches (bins 36–39, actual n_kv 16896–18432) |
|---|---|---|---|
| dense | ratio=1000 | 400 `flash_attn_ext_f16<256>` only | dense path |
| ctrl | ratio=4 | 200 `flash_attn_ext_f16<256>` (depth fill) + 200 `flash_attn_tile<256>` + 200 combine + 200 mask→indices | sparse path |
| candidate | default 9 | 400 `flash_attn_ext_f16<256>` only (threshold 9×2051=18459) | dense path |

Steady pp flash_attn (ms/ub, bins 36–39): candidate dense 384.8/396.2/406.1/417.1;
ctrl sparse 398.8/406.8/419.3/398.8; single-trace run-to-run drift is large
(~5 %), so only paired e2e (below) decides. The forced-dense trace e2e line was
290.52 t/s, ctrl 293.05, candidate 302.06 — inconsistent with the paired runs,
confirming single-trace noise for a ~1–2 % effect.

## 3. Dense-vs-sparse prefill sweep (`--pp 2048 --tg 0 -r 5`)

Each depth one counterbalanced pair (ctrl ratio=4 sparse vs dense ratio=1000),
raw tags `i19-sweep-d*`:

| depth | ctrl (sparse) t/s | dense t/s | dense − ctrl | order run |
|---:|---:|---:|---:|---|
| 12288 | 301.67 ±0.53 | 314.71 ±0.93 | **+4.32 %** | ctrl → dense |
| 14336 | 301.75 ±0.24 | 319.36 ±0.91 | **+5.84 %** | dense → ctrl |
| 16384 | 299.41 ±0.83 | 293.50 ±2.11 | **−1.97 %** | ctrl → dense |
| 20480 | 289.10 ±4.03 | 272.53 ±3.26 | **−5.73 %** | dense → ctrl |

Dense clears sparse at 12K/14K, but **sparse wins at 16K and 20K**. The
measured crossover lies between d14336 (prompt n_kv 14848–16384) and d16384
(prompt n_kv 16896–18432); it is not the ~19.1K linear extrapolation from the
mislabelled profile (dense growth bends upward / sparse plateau is lower).

## 4. 16K paired same-binary rounds (decisive; Block 2.4)

Three order-reversed rounds, `--pp 2048 --tg 0 -r 5`, ctrl ratio=4 vs candidate
default 9, raw tags `i19-p16-r{1,2,3}-{ctrl,test}`:

| round | order | ctrl (sparse) t/s | test (dense) t/s | test − ctrl |
|---|---|---|---:|---:|---:|
| r1 | ctrl → test | 297.36 ±0.60 | 292.45 ±0.59 | **−1.651 %** |
| r2 | test → ctrl | 294.11 ±0.70 | 292.12 ±0.75 | **−0.677 %** |
| r3 | ctrl → test | 296.52 ±0.92 | 294.40 ±0.56 | **−0.715 %** |
| mean | | | | **−1.014 %** (median −0.715 %) |

All three rounds are negative. The candidate default-9 (dense at 16K) fails the
plan's ≥2 % bar and the direction check (pre-registered 1.5–2 % exception is
also negative, so not applicable). The dense/sparse difference at 16K is within
the ±2–3 % thermal band in magnitude, but paired same-binary order-reversed
rounds are consistently negative (plus sweep −1.97 %), so the measured sign is
sparse faster.

## 5. Outcome — closed no-win at the 16K headline; default change dropped

Per plan "Next if it fails" and stop rule (do not run 64K guard/16K PPL if the
sweep already shows dense not winning at 16K): no Block 2 64K/decode guard and no
Block 3 KLD/PPL matrix were run because there is no candidate to ship.

- **Not accepted / not added** to `patches/series`, `manifest.tsv`, `STACK.md`,
  `suite.json`, or `BENCHMARKS.md`/README. The experiment branch
  `iter19-fa-sparse-prefill` (`2c940ef`) is discarded; worktree restored to
  `tools/kld-stream` (`fca76e14b`, `build/bin` rebuilt).
- **Finding for the record:** the 0→16K `pp2048` depth cliff is **not** a
  too-early sparse-tile switch at 16K. The selector switches at 8.2K n_kv, dense
  is faster at 12K/14K (+4.3 %/+5.8 %) but sparse is faster at 16K (−1.0 %
  paired) and 20K (−5.7 %). A ratio-8 heuristic (threshold 8×2051=16408) would
  recover the 12K/14K gains while keeping sparse at 16K+, but it gives no gain at
  the published 16K headline and is not shipped. The remaining 16K cost is the
  sparse-tile plateau itself (~390 ms tile + ~13–15 ms combine/mask→indices) and
  indexer/top-k growth, not the selector.
- Next-if-fail re-rank lives in `CHECKLIST.md`/`HANDOFF.md`.

Raw runs: `$BENCH_ROOT/results/runs/i19-fa-test-{default,ctrl}`,
`i19-prof-16k-{dense,ctrl,cand}`, `i19-sweep-d{12288,14336,16384,20480}-{ctrl,dense}`,
`i19-p16-r{1,2,3}-{ctrl,test}`.
