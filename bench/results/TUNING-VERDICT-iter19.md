# TUNING-VERDICT iter19 — RDNA3.5 prefill sparse-tile ratio

**Verdict: accept** (implementation matches plan; release to tester for the approved matrix).

Reviewed: plan `bench/results/TUNING-PLAN-iter19.md`, implement note
`bench/results/TUNING-IMPLEMENT-iter19.md`, worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, branch
`iter19-fa-sparse-prefill` at `2c940ef80886f3a44222cfa97dc249753ac7dc73`
(parent `fca76e14b803ab01e98aef2e856bba6f3281bc2c`; base `89504443d`).
No GPU/build/source changes by reviewer.

## Blocking findings

None.

## Should-fix findings

None.

## Minor / notes

1. **Plan boundary wording** (`bench/results/TUNING-PLAN-iter19.md:210`):
   "ratio 9 is dense through 18459" — predicate is
   `ratio*n_kv_max > n_kv ? ... : true`, so at `n_kv == 18459` it is already
   sparse (`dense for n_kv < 18459`). No tested shape hits equality (16K max
   n_kv 18432; 20K min 20992); checker still correct.
2. **Worktree/binary path deviation** (`TUNING-IMPLEMENT-iter19.md:22-29,58-60`):
   plan named fresh `llama-iter19`; binaries are in
   `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`.
   Acceptable: commit ancestry is `89504443d -> fca76e14b (tool-only
   streaming perplexity) -> 2c940ef`, production diff `fca76e14b..HEAD` is
   one file (`fattn.cu +12/-1`), `tools/kld-stream` ref still points at
   `fca76e14b`, and commit message has no upstream `#<n>` refs. Tester must
   substitute `$BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
   (and `$PP="$BIN/llama-perplexity"`) in every plan command and confirm
   `git status --porcelain` clean before starting.
3. **Pre-registered exception is non-standard**
   (`TUNING-PLAN-iter19.md:231-242`, `bench/docs/TUNING-ROLES.md:59-88`):
   default bar is `>= +2.0 % e2e`; the 1.5–2.0 % variant is pre-registered
   with 7 conditions and explicitly notes it is *not* the bit-exact/work-removal
   exception (dense does more FLOPs/bytes). Accept at 1.5–2.0 % only if all 7
   conditions hold and the main/owner explicitly signs off; otherwise the
   2.0 % bar governs.
4. **Env values 0/1 default to 9** (`fattn.cu:399`): only `>=2` overrides;
   `=4` is the exact control and `=1000` forces dense. This matches the plan
   snippet, but there is no "off via 0/1"; document for operators.
5. **Gate scope residual** (`fattn.cu:397`): `Q->ne[1] > 8` is the approved
   prefill-batch heuristic. Single-sequence/spec decode (`Q->ne[1] <= 8`) is
   untouched; a multi-stream/batched decode ubatch with >8 tokens would take
   the ratio-9 path. Not covered by the single-sequence `tg128` guard; note
   for future serving measurements, not blocking this iteration.
6. **Op tests not run by implementer**: plan assigns Block 1 tests to the
   tester; tester must run both `test-backend-ops FLASH_ATTN_EXT` arms first.
7. Uncommitted bench-harness changes (`GttSampler` / `--gtt-trace` / `--hold-s`,
   `run.py --ub`) are separate from this production diff and correctly excluded
   from the reviewed commit.

## Reviewer checks

- **Plan conformance**: `fattn.cu:390-401` matches the plan Change verbatim:
  static-once env read `GGML_CUDA_FA_TILE_PREFILL_RATIO`, default 9 on
  `GGML_CUDA_CC_IS_RDNA3_5(cc) && Q->ne[1] > 8`, `>=2` override, `4`
  otherwise; return expression matches old predicate for ratio 4. `=4`
  reproduces `4*n_kv_max > n_kv ? n_gather <= 4*n_kv : true` exactly;
  `=1000` forces dense (2,051,000 > tested contexts).
- **Typing/precedence/overflow**: `tile_prefill_ratio_env` int -> `ratio`
  int64_t; `ratio*int64_t(n_kv_max)` and `4*n_kv` promote safely; no overflow
  for int env up to INT_MAX with `n_kv_max <= INT_MAX`; ternary precedence
  correct; `n_kv_max <= 0` rejected before the branch.
- **Arch membership**: `common.cuh:93-97` — `GGML_CUDA_CC_IS_RDNA3_5` is
  `[0x1150, 0x1170)`, includes gfx1152 (`0x1152`), excludes RDNA3.0, RDNA4_M,
  RDNA4; `GGML_CUDA_CC_IS_RDNA3` includes RDNA3.5 so the branch is reached.
  RDNA2/RDNA3.0/RDNA4/GCN/CDNA logic unchanged (RDNA2/3.0 execute the static
  env read once but keep ratio 4); non-HIP compiled out (`#ifdef GGML_USE_HIP`
  at `fattn.cu:357,459`).
- **Decode/spec/non-target paths**: `Q->ne[1] <= 8` -> `prefill_rdna35` false
  -> ratio 4; `GGML_CUDA_FA_TILE_DECODE` and `GGML_CUDA_FA_SPARSE_QUANT_KV`
  paths untouched (`fattn.cu:1126-1134`, `fattn-tile.cu:180-223` restricts
  sparse quant to `Q->ne[1] <= 2`).
- **Fallback/correctness**: host-side selector only; no kernel/layout/stride
  change. Dense prefill on Qwen4 falls through to WMMA `MMA_F16`
  (`fattn.cu:1156-1158`); `get_alloc_size` requests f16 K/V for MMA_F16
  (`fattn.cu:1206-1209`), so no unwritten buffer. Tile-quant eligibility
  (`fattn-tile.cu:78-98`, `fattn.cu:1053-1056`) is consistently inverted
  (`!shall_use_sparse`) and the `Q->ne[1]*gqa > 64` guard keeps large prefill
  off the quant tile path. `fattn-tile.cuh:1198-1208` sparse launch remains
  gated by `shall_use_sparse`.
- **Plan evidence correction**: confirmed `qwen4exp.cpp:896,1270` derives
  `n_kv_max = n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1`; with
  `indexer_top_k=2048` (`bench/docs/METHOD.md:23`) and the observed
  `n_kv_max=2051` (`tests/test-backend-ops.cpp:16500`), 4x=8204 (dense 8192,
  sparse 8704) and 9x=18459 (16K max 18432 dense; 20K min 20992 sparse).
  Corrected trace-label reading in the plan is consistent (`n_kv=512*(bin-3)`
  for bins >=4).
- **Measurement contract**: matrix exercises the path — trace pair
  (default/ratio1000/ratio4) with corrected `n_kv` reporting; 12K/14K/16K/20K
  dense-vs-sparse sweep with counterbalanced arms; 3 order-reversed paired 16K
  rounds; 2-round 64K guard; 16K/64K `tg128` decode guards; c512 KLD control;
  12K prefill-switch KLD (`ratio 4` sparse vs `ratio 1000` dense at same
  q8_0/`-ub 512`/config); 16K streaming PPL. All via `bench/run.py`, `--reps 5`,
  same-binary control. KLD shape crosses 8204 and therefore sees the change.
  Accept criteria include the 2.0 % speed bar, the pre-registered 1.5–2.0 %
  variant with 7 conditions (require owner sign-off), and KLD/PPL/tests/generic
  checks.
- **Style/rules**: one production file; no model/layer/shape constants; no
  upstream PR/issue numbers in code comments or commit message; manifest/series
  entry correctly deferred until accept (plan says format-patch after evidence);
  no stray repo files introduced by this diff.

## Release-to-test decision

**Release to tester.** Use `$BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
and `$PP="$BIN/llama-perplexity"` in place of the plan's `llama-iter19` path;
run Block 1 `test-backend-ops` arms before any measurement and confirm the
worktree is clean. No code revisions required.

## Next target

Unchanged from the plan: if the 16K paired result is below bar and the
pre-registered exception is not satisfied, close the patch as no-win and record
the measured dense-vs-sparse curve in `bench/results/` + HISTORY, then re-rank
the remaining 16K sparse-tile plateau / indexer-top-k costs (or serving/memory
tasks per the plan's Next-if-it-fails section).
