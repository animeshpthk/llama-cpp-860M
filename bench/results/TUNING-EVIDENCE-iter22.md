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
