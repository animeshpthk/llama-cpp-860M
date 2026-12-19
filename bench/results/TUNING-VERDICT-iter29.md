# TUNING-VERDICT — iter29

**Verdict: accept** (for Stage-0 measurement only; no production patch). The
diff matched the approved mechanism: host-only, default-off
`GGML_CUDA_FA_RDNA35_D128_CFG` dispatch probe in
`ggml/src/ggml-cuda/fattn.cu` plus removable test-only `iter29_tag` fixture in
`tests/test-backend-ops/attention.cpp`. No kernels, headers, templates,
config rows or build files changed. Gate 0/off reproduced baseline; RDNA3.5
only; arms mapped to existing compiled kernels (`16×4`, `32×2`, direct
`8×8 Q8_0/Q8_0`, `8×4`).

## Findings

**Blocking / should-fix: none.**

Low non-blocking notes:
- Eligibility used `Q->ne[1] > 32 / ncols2_base`; for arms 1/2 the forced
  `ncols2` is smaller, so on small-but-eligible Q the existing `switch_ncols1`
  branches could select narrower kernels than the arm label. No effect on any
  Muse matrix shape (Q=32/512 hits the intended kernels), decode/short Q
  excluded, and every selected kernel is existing/correct. Could be tightened
  later with `Q->ne[1] > 32 / forced_ncols2` if ever reused.
- `run.py op` leaves `note=""` for perf rows and does not record gate env in
  `summary.tsv`; tester preserved per-arm env/argv via unique tags and a
  manifest. Raw logs are auditable under `$BENCH_ROOT/results/runs/iter29-*`.
- Plan text cited 172 baseline `.cu.o`; actual baseline/candidate object set
  is 174/174 and equal (stronger than the stale count).

## Confirmed evidence

- `fattn.cu`: cached parser default off; invalid values `-1`, `999`, `abc`
  warn once and behave as 0. Generic eligibility rejects non-D128,
  unsupported K/V, plain/indexed bias, sinks, `kv_rows`, `n_kv_max`, softcap,
  non-GQA/small-Q, non-WMMA and baseline tile-quant shapes. Arms reach
  `<128,128,16,4>`, `<128,128,32,2>`, `<128,128,8,4>` and the direct tile
  `<128,128,8,8,Q8_0,Q8_0>`; `get_alloc_size` uses the same selector (tile arm
  needs no F16 scratch, MMA arms keep conversion scratch).
- Fixture tags `iter29_tag=1..8` are unique, regex/substring-safe and match
  the plan shapes/types/params.
- Static/off-path evidence adequate: 174/174 object set equal; 0
  metadata/symbol/function-set diffs; target kernel metadata matches
  `MUSE-ISA`; residual object differences are path-length/pc-relative
  artifacts with controlled prefix-map proof (`map == probe` for all four MMA
  targets, candidate `fattn.cu` device `.text` byte-identical to baseline
  after remap).
- Plan accept bars remained sound and pre-registered; Stage-0 failed for all
  arms (see `bench/results/TUNING-EVIDENCE-iter29.md`,
  `bench/results/MUSE-PREFILL-ATTN-2026-12-20.md`), so no KLD/e2e dispatch was
  allowed. Candidate worktree/branch discarded; baseline untouched.

## Next action

Record Stage-0 reject/evidence; re-rank without this D128 width/tile family.
No GPU job active after the tester run.
