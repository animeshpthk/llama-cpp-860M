# TUNING-EVIDENCE — iter22 (Gemma HIP q8_0 decode regression)

Plan: `bench/results/TUNING-PLAN-iter22.md`.

## Stage 1 — isolation (patch 8 reverted only)

Candidate A: `/tmp/opencode/iter22-dist-bisect/bin/llama-bench`
(`iter22-fa-q8-bisect` = `igpu-20261217` `3bbb570ad9` with patch 8
`a9c6bfde9` reverted only, commit `f3802f4d9`; dual HIP+Vulkan build
`rc=0`). Upstream B:
`/var/home/fine/llama-swap/bench/direct/src/llama-upstream-dual/build/bin/llama-bench`
(base `98c03e148c`). Model Gemma-4 E4B QAT Q4_K_XL, ROCm0, q8_0 KV,
`tg128`, `--pp 0 --reps 5`; env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`
(patch 8 gate absent in both arms).

Tester accepted matrix after fixing `bench/run.py` nested `b abs|pair`
subparsers (`4ef514a65`; previously the documented `b pair` invocation
could not parse two binaries). Raw under
`$BENCH_ROOT/results/runs/iter22-bisect-d{64,128}q8/`.

| depth | order | A t/s | B t/s | paired delta |
|---:|---|---:|---:|---:|
| 64K | 1 | 21.57 ± 0.07 | 22.00 ± 0.07 | +1.99 % |
| 64K | 2 | 22.48 ± 0.08 | 21.78 ± 0.29 | −3.11 % |
| 64K | mean | — | — | **−0.56 %** |
| 128K | 1 | 17.22 ± 0.08 | 17.12 ± 0.24 | −0.58 % |
| 128K | 2 | 17.16 ± 0.10 | 17.26 ± 0.02 | +0.58 % |
| 128K | mean | — | — | **+0.00 %** |

Clocks 2943–3000 MHz. Removing patch 8 restores q8_0 parity at both depths
(previously −3.96 %/−9.07 %); f16 was already parity and patch 8 did not
change the f16 loader. Stage-1 verdict: accepted (only patch 8 reverted,
clean dual build).

## Stage 2 — fix candidate (dense loader restored; sparse loader separate)

Branch `iter22-fa-q8-fix`, commit `b7eb02a2a`; reviewer accept
(`TUNING-VERDICT-iter22-stage2.md`); dual build `rc=0` at
`/tmp/opencode/iter22-dist-fix/bin`. Compact verification before the 11:25
cutoff (tester, shipped gates, q8_0, ROCm0, `--reps 5`):

- `FLASH_ATTN_EXT` correctness: **4560/4560 passed** gate 0 and gate 1.
- Gemma q8_0 64K `tg128`: **20.24 ± 0.19 t/s** (sclk 2946/3000 MHz) — still
  far below upstream ~21.5–22.0, so the dense-template restoration alone did
  **not** remove the regression. Gate 1 was on in this run; the remaining
  difference is the patch-8 host predicate/`may_use_sparse`/allocation
  changes or same-TU sparse instantiations shifting dense codegen (plan risk).
- Gemma 128K run was stopped by the hard cutoff at 11:15; no result.
- Stage-1 candidate (patch 8 fully reverted) was parity at both depths; fix
  candidate is **not accepted** and `igpu` is unchanged. Next: isolate host
  predicate vs sparse instantiations (e.g. test gate0 on fixed binary, then
  revert host pieces / separate TU or drop patch 8).

## Stage 2 follow-up — 2026-12-18 (reboot wiped idle binaries; rebuilt)

Same-session 64K q8_0 (`tg128 -r 5`, ROCm0, same env):
- Fixed binary gate0 **21.07 ± 0.06**, gate1 **21.16 ± 0.04**; upstream controls
  **22.54/22.55 ± 0.05**, sclk 2942–2956/3000 MHz. Runtime gate is not the cause.
- Order-reversed pair fixed vs Stage1 (patch-8 reverted):
  fixed **21.15/21.15**, Stage1 **22.52/22.51**, mean **+6.45%** (both orders
  +6.48%/+6.43%). Dense loader source is identical.
- H1 diagnostic (patch-8 host predicate kept, `may_use_sparse` restored to
  upstream FP16-only so dense head-size TUs instantiate no q8 sparse kernel):
  64K gate0 **22.48 ± 0.06** t/s. Isolates the regression to enabling the q8
  sparse kernel instantiation in the same head-size tile TU, not the host
  predicate/allocation changes.

## Stage 3 — split sparse q8 launch into a separate TU (not yet accepted)

Branch `iter22-fa-q8-split` (`fba80afb7`, worktree
`/var/home/fine/gitclones/llama-iter22-split`, dual build `rc=0`):
- `fattn-tile.cuh` keeps upstream FP16-only `may_use_sparse` so all
  `fattn-tile-instance-q8_0-q8_0-dkq*-dv*.cu` dense TUs instantiate no sparse
  kernel; dense loader remains upstream-exact.
- New top-level `fattn-tile-sparse-quant.cu` compiles q8_0 sparse kernels only
  and mirrors the old sparse launch (ncols2/GQA branches, nwarps, nbatch_fa,
  launch_fattn args) for q8 head sizes.
- `fattn-tile.cu` runtime `ggml_cuda_flash_attn_ext_tile_sparse_quant` checks
  gate1 + q8 pair + config fallback + `shall_use_sparse`; dispatch tries
  `can_use_quant` dense path first, then sparse launch.
- Reviewer accept (object-symbol verification: dense q8_0 objects contain only
  `use_sparse=false`; new object contains only q8_0 `use_sparse=true`).
- Probe 2026-12-18 after build: Gemma 64K q8_0 gate0 **22.54 ± 0.05**; gate1
  bracketed **22.52 ± 0.05 / 22.40 ± 0.04** (sclk 2942–2948/3000). An earlier
  single gate1 run (21.86, sclk 2924) was an isolated noisy run; bracketed
  repeats match H1 22.52 and upstream 22.54/22.55.
- Correctness: `FLASH_ATTN_EXT` **4560/4560** both gates (`iter22-split-op-g0/g1`).
- Qwen4 16K decode gate1 vs gate0 (same binary, order g0,g1,g1,g0): gate0
  **22.22 ± 0.04 / 22.49 ± 0.06**, gate1 **22.97 ± 0.17 / 23.06 ± 0.20**;
  paired deltas **+3.38 % / +2.53 %**, mean **+2.95 %**.
- Gemma 128K q8_0 gate1 vs upstream order-reversed pairs:
  - pair 1 (`iter22-split-d128q8`): A **16.67 / 17.52**, B **17.51 / 17.60** t/s;
    paired B-vs-A **+5.04 % / +0.46 %**, mean **+2.75 %**.
  - recheck (`iter22-split-d128q8-r2`): A **17.10 / 17.10**, B **17.21 / 17.51**;
    paired **+0.64 % / +2.40 %**, mean **+1.52 %**; sclk 2978/3000 MHz.
  - First pair failed the mean ≥ −2 % bar and second pair has one order at
    2.40 % deficit (>2 % per-order bar); split candidate does not reliably
    restore 128K parity.
- Qwen 64K gate arms, final KLD/PPL and full 4560-case Gemma KLD gates were
  not run after this rejection.
