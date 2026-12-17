# TUNING-PLAN — iter22

## Target

Isolate and fix the **Gemma-4 E4B QAT Q4_K_XL (`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`) HIP q8_0-KV decode
regression** carried by `igpu-20261217` (`3bbb570ad9`, upstream `98c03e148c` + 9 patches). It is the largest
remaining measured deficit in the rebased release and scales with depth:

- **64K `tg128` q8_0:** ours **20.63 ± 0.07** vs upstream **21.48 ± 0.14 t/s** (**−3.96 %**, 1.92 ms/token).
- **128K `tg128` q8_0:** ours **15.53 ± 0.04** vs upstream **17.08 ± 0.10 t/s** (**−9.07 %**, 5.84 ms/token).
- **f16 KV parity at both depths:** 64K 18.73 vs 18.67 (+0.32 %), 128K 14.14 vs 14.13 (+0.07 %), same clocks (~2947–3000 MHz); same-binary shipped gates off vs on only +0.54 % / −0.51 %. Vulkan/Ours prefill/serving parity. Evidence: `bench/results/IGPU-REBASE-2026-12-17.md`; raw `$BENCH_ROOT/results/runs/gemma-kvdiff-*`.

Gemma is dense, 8 Q / 2 KV heads (GQA 4), head 512 global / 256 SWA, sliding window 512. Head 512 has no
vector kernel; decode uses `BEST_FATTN_KERNEL_TILE` and the dense tile reads q8_0 blocks directly. Qwen4
prefill gains (+76.9 % @64K, +154.7 % @128K) and Vulkan parity must stay.

## Prior art

Checked 2026-12-17 (open upstream PRs/issues, strix-llama.cpp, merged history; no upstream comments/pushes):

- **PR #32741 — "CUDA/HIP: optimize the masking kernel for sparse tile fattn and tune for RDNA3/4 and CDNA1"**
  (IMbackK, open): https://github.com/ggml-org/llama.cpp/pull/32741 — carried as patch 4 (`hip-sparse-tile-rdna`, 9 commits, head `6ab15bcfc`). It supplies the Qwen sparse-prefill gains and carried `flash_attn_combine_results` unroll commits (`64d60c5`, `f0265dd`, `6ab15bc`). Not a q8_0 dense regression fix; reverting/touching it forfeits +76.9 %/+154.7 % prefill. **Verdict:** keep its sparse path; test reverting patch 8 before touching it.
- **Issue #33776 — "CUDA sparse flash attention for quantized K/V (qwen4exp QSA decode runs dense with a q4_0
  cache)"** (open): https://github.com/ggml-org/llama.cpp/issues/33776 — requests the sparse quantized-KV
  decode path patch 8 provides; no implementation PR, no dense q8_0 regression fix.
- **PR #34926** (parallel SET_ROWS F32→Q8_0, open): https://github.com/ggml-org/llama.cpp/pull/34926 —
  unrelated to attention decode; not adopted. Open PR/issue search for Gemma HIP flash attention found no fix.
- **`halo-box/strix-llama.cpp`** (same ISA): recent commits/PRs #378–380 are Vulkan MoE/MMQ/Q5_0 exactness fixes; no RDNA3.5 dense q8_0 tile decode regression fix or alternative q8_0 tile loader to port. Issue #33005 (Vulkan Intel Xe2 quantized-cache decode occupancy/split_k) is another backend but supports the occupancy/parallel-blocks hypothesis.
- **Merged base `98c03e148c`:** no fix; `flash_attn_load_tile_dequant` is the upstream q8_0/q4_0 dense loader
  modified only by our patch 8.

No existing implementation fixes this; the plan is either clean patch-8 revert followed by an isolated
sparse-loader reimplementation, or a targeted bisect of our patch 4. No new kernel is planned.

## Change

Worktree: fresh `/var/home/fine/gitclones/llama-iter22`, branch `iter22-fa-q8-bisect` from tag
`igpu-20261217` (`3bbb570ad9`). Do not touch `/var/home/fine/gitclones/igpu-build` or `$BENCH_SRC/llama-fork-dual`
beyond git worktree creation; build/scratch only under `/tmp/opencode/iter22-*`. No new env gate; existing
`GGML_CUDA_FA_SPARSE_QUANT_KV` stays default 0 (shipped suite sets 1). Gate-off dense code must be
byte-for-byte upstream-equivalent behavior.

**Stage 1 — isolation build (implementer builds, reviewer checks, tester measures).** Candidate **A =
`3bbb570ad9` with patch 8 reverted only** (keep patches 1–7 and 9, including shipped decode gates; patch 8
files: `fattn-common.cuh`, `fattn-tile.cuh`, `fattn-tile.cu`, `fattn.cu`, `tests/test-backend-ops.cpp`).
Implementer reverts the patch-8 commit on the branch and builds dual-backend inside `steambox` (no GPU
measurement by implementer):

```bash
distrobox enter steambox -- bash -lc 'cd /var/home/fine/gitclones/llama-cpp-860M && \
  SRC=/var/home/fine/gitclones/llama-iter22 \
  BUILD=/tmp/opencode/iter22-build-bisect OUT=/tmp/opencode/iter22-dist-bisect \
  SKIP_DEVICE_CHECK=1 bench/build_igpu.sh'
```

Reviewer checks only patch 8 was reversed and the diff/build are clean; tester runs the Stage-1 q8_0 pairs
below. On the predicted result (q8_0 gap gone; f16 untouched by construction because patch 8 only changes
quantized K/V loader/dispatch), planner closes Stage 1 and Stage 2 runs.

**Stage 2 — final fix (only if Stage 1 re-establishes q8_0 parity).** Branch `iter22-fa-q8-fix` from
`3bbb570ad9`; retain all 9 patches and the 5 patch-8 test cases, but **restore the upstream dense loader
unchanged** and put the sparse q8_0 read behind a separate specialization/helper:

- In `fattn-common.cuh`, restore `flash_attn_load_tile_dequant` to the upstream template signature/body:
  `bool KV_indirection` only, no `use_sparse` parameter, original `tmp + l*cpy_ne/cpy_nv` loop expression,
  original `if constexpr (KV_indirection)` branch; dense q8_0 `half2`/`float` instantiations and
  `flash_attn_load_tile_impl` specializations compile exactly as upstream.
- Add a separate sparse-quant loader struct/specialization for `use_sparse=true` q8_0 blocks, preserving the
  current index-list/tail/OOB semantics (`i_sup`, `max(indices[...], 0)`, `-inf`/zero rows), used only when
  `use_sparse` is true.
- Keep the patch-8 host predicate `ggml_cuda_flash_attn_ext_tile_sparse_quant`, its
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1` gate (decode only, q8_0/q8_0, matching launch config), the `need_f16_K/V`
  OR in `get_alloc_size`, extended `may_use_sparse` q8_0 branch, and tests. Do not change sparse kernel
  arithmetic or launch selection. If the final fix still shows the q8_0 gap, do not improvise: return to
  planner and isolate remaining host predicate/`may_use_sparse`/allocation change or patch 4 (Next if it fails).
- Implementer builds `/tmp/opencode/iter22-build-fix`/`iter22-dist-fix` with the same `bench/build_igpu.sh`
  command; reviewer accepts diff before tester runs the final matrix. After acceptance update
  `patches/hip-fa-sparse-quant-kv.patch` from tested branch diff, refresh `manifest.tsv` note and `STACK.md`
  entry (mechanism: sparse-only loader, dense untouched), record in `HISTORY.md`, and update
  `BENCHMARKS.md`/`README.md` per AGENTS rule 9. No upstream comments/pushes without owner approval.

## Expected gain

Arithmetic from published rates (same-session upstream target; `t = 1/rate`):

- **64K q8_0:** ours 48.47 ms/token vs upstream 46.56 ms/token; removing 1.92 ms/token recovers **+4.12 %**
  over ours (closes the 3.96 % gap).
- **128K q8_0:** ours 64.39 ms/token vs upstream 58.55 ms/token; removing 5.84 ms/token recovers **+9.98 %** over ours (closes the 9.07 % gap).
- **Expected measured result:** Gemma HIP q8_0 at upstream parity both depths; f16 unchanged (0 % expected); Qwen4 decode/prefill and patch-8 sparse-quant work/bit-exactness retained. No claim of beating upstream; no memory/capacity claim.

## Test matrix

Tester runs only these through `bench/run.py`; one GPU owner, `gpu-first`, ROCm card1, `MemoryMax=27G`, no
build/CPU work during measurement, `-r 5`; export
`BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` for Gemma and the
Qwen4 model path for Qwen arms. `UP=$BENCH_SRC/llama-upstream-dual/build/bin/llama-bench`. Pair is `A B B A`
(`--pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5` unless noted); tags use `$BENCH_ROOT/results/runs/<tag>/`.

**Stage 1 (candidate A vs upstream; q8_0 only; f16 deferred because patch 8 does not touch f16 loader):**

```bash
bench/run.py b pair iter22-bisect-d64q8 /tmp/opencode/iter22-dist-bisect/bin/llama-bench "$UP" 65536 \
  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1
bench/run.py b pair iter22-bisect-d128q8 /tmp/opencode/iter22-dist-bisect/bin/llama-bench "$UP" 131072 \
  --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1
```

Expected if patch 8 is the cause: both pair means within ±2 % of upstream and both orders recover the
~4 %/~9 % gap; if not, stop and go to Next if it fails.

**Stage 2 (fixed candidate with shipped gates on; pairs against upstream unless noted):**

| arm / tag | cmd shape | depths, KV, reps | purpose |
|---|---|---|---|
| `iter22-fix-d{64,128}q8` | `b pair <BIN> "$UP"` | 64K, 128K; q8_0; 5 | primary parity target |
| `iter22-fix-d16q8` | `b pair` | 16K; q8_0; 5 | shallow q8 guard |
| `iter22-fix-d{64,128}f16` | `b pair` | 64K, 128K; f16; 5 | f16 unchanged control |
| `iter22-fix-pp16k` | `b pair --pp 2048 --tg 0` | 16K; q8_0; 5 | Gemma dense prefill guard |
| `iter22-qwen-g{0,1}-d16/64` | `b abs` same fixed binary, balanced order | 16K, 64K; q8_0; 5 | Qwen sparse-quant gain (`GGML_CUDA_FA_SPARSE_QUANT_KV=0/1`) |
| `iter22-op-g{0,1}` | `op --test FLASH_ATTN_EXT` | both gates | `4560/4560` each |
| `iter22-gemma-dec-kld` | `k --ctx 2048 --chunks 1 --ub 1 --batch 1 --kv q8_0` upstream base vs fixed test | decode-shaped dense q8_0 | KLD control floor; exercises `n_tokens=1` dense tile |
| `iter22-qwen-dec-ppl` | `ppl --ctx 12288 --ub 1 --chunks 1 --kv q8_0` same binary gate 0 and 1 | Qwen4 decode-only sparse q8_0 | PPL identical; path gate |
| `iter22-qwen-kld` | `k --ctx 512 --chunks 4 --kv q8_0` upstream base vs fixed test | routine prefill sanity | control floor unchanged |

Fixed candidate commands carry shipped gates `GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1
LLAMA_IDX_K_RAW=1` (upstream ignores absent gate code); Stage-1 candidate uses the two non-patch-8 gates.
No gate-off speed run is needed because the dense Gemma kernel is identical at gate 0/1; gate behavior is
covered by Qwen same-binary arms.

## Accept criteria

1. **Regression removed (speed bar):** fixed candidate vs upstream, Gemma HIP q8_0 `tg128 -r 5`,
   order-reversed pair mean **≥ −2 % at both 64K and 128K** (both pair orders, no direction materially
   slower; expected ~parity / +4 %/+9 % recovery vs `3bbb570ad9`). A marginal sub-2 % noise difference is not
   a pass if either pair order shows a >2 % deficit.
2. **No collateral regression:** Gemma f16 64K/128K vs upstream within ±2 %; Gemma pp2048 16K within ±2 %;
   Qwen4 decode gate-on not slower than gate-off within noise at 16K/64K; Qwen4 prefill/quality unchanged.
3. **Quality/exactness:** `test-backend-ops FLASH_ATTN_EXT --test` **4560/4560** on both
   `GGML_CUDA_FA_SPARSE_QUANT_KV=0` and `=1`; Gemma decode-shaped KLD (`ctx2048 ub1 chunks1 batch1`, q8_0)
   at control floor (mean ~0.000000, max ~4.3e-5, top-p 100 %); routine Qwen/Gemma `-c512 --chunks4` KLD
   control floor; Qwen4 `ppl --ctx 12288 --ub 1 --chunks 1` gate 0 vs 1 identical (existing decode-path
   exactness, e.g. 4.7690 class).
4. **Pre-registered patch-8 exception retained:** sparse q8_0 loader stays accepted under TUNING-ROLES
   “What counts as an accept” only if (a) **bit-exact** by decode PPL/KLD above, (b) **strictly removes
   work** (sparse decode reads q8_0 rows in-tile; `k_get_rows` + `dequantize_block_q8_0_f16` conversions
   absent, verified by code review and existing ops cases), and (c) **no measured regression** at any tested
   depth; no capacity claim. Its own ~1–1.4 % speed gain is below the 2 % bar and is not re-claimed as a new
   speed bar.
5. **Genericity/contract:** no model/layer shape hardcoding; existing gate default off; gate-off dense path
   upstream-equivalent; both-gate ops and KLD pass; reviewer accepts diff before testing; no docs/BENCHMARKS
   update before acceptance.

## Risks and what would prove the plan wrong

- **Wrong/partial culprit:** patch 8 source change is semantically neutral for `use_sparse=false`; if Stage
  1 does not restore parity (or recovers only part of the gap), patch 8 is exonerated or only one contributor
  and Stage 2 must not ship. Likely alternative is patch 4's `flash_attn_combine_results` HIP unroll commits
  or its RDNA sparse predicate; f16 parity argues against a shared combine-only cost unless
  `parallel_blocks`/occupancy differs between q8 and f16 tile kernels.
- **Refactor still changes codegen:** even with the dense template restored, if new sparse template
  instantiations in the same TU shift dense q8_0 codegen/occupancy, isolate the sparse instantiation into a
  separate source/header unit only after a revised plan; never ship a still-slow arm.
- **Correctness/tail risk:** sparse index-list tail rows, `i_sup`, OOB zeroing, and
  `-DGGML_CUDA_FA_ALL_QUANTS=ON`/float sibling; covered by both-gate `FLASH_ATTN_EXT` tests and KLD/PPL. Any
  mismatch rejects the refactor.
- **Measurement risk:** depth fill dominates (64K/128K pairs are long); never build/parse large traces beside
  a run; verify clocks, `gpu-first`, idle `run.py` busy guard, same-session pair order; a confounded run is
  redone, not interpreted.
- **Prior-art/rebase risk:** patch 4 belongs to PR #32741; do not silently change its heuristic or
  open/comment upstream. Stages 1/2 are temporary diagnostic branches until reviewer acceptance and planner
  decision.
- **What proves this plan wrong:** Stage 1 candidate A still ~−4 %/−9 % vs upstream; or Stage 2 fixed build
  fails Gemma parity, f16/prefill guard, Qwen gate-gain/exactness, or ops/KLD. Then re-rank and rewrite the
  next plan rather than adding knobs.

## Next if it fails

1. **Stage 1 fails (candidate A still shows the q8 gap):** restore patch 8 and build the next bisect arm from
   `3bbb570ad9`: revert patch 4's `flash_attn_combine_results` changes only (commits `64d60c5`, `f0265dd`,
   `6ab15bc`) while keeping its mask/sparse-tile dispatch and patch 8; test the same Gemma 64K/128K q8_0 pair.
   If parity returns, isolate the offending hunk and preserve PR #32741's sparse prefill gains with a minimal
   generic change (compare against PR #32741 head; do not modify its sparse heuristics).
2. **If patch 4 combine-results is not it:** build one diagnostic arm with both patches 4 and 8 reverted
   (patches 1–3, 5–7, 9 only), test 128K q8_0 pair, then add patch 4 / patch 8 back one at a time only if
   needed; eliminate remaining HIP patches against the f16/q8 evidence (patches 2/3/5/7/9 are not q8-specific;
   patch 6 is GQA≥8, not Gemma GQA 4).
3. **Stage 2 final fix fails:** if Gemma q8 parity is not restored with the dense loader restored, re-profile
   and isolate host predicate vs `may_use_sparse`/`get_alloc_size` or patch 4 before changing kernels. If
   Qwen gate-off/on exactness or sparse work removal is lost, reject the refactor and plan a separate
   sparse-loader extraction. Re-rank against `CHECKLIST.md` #3 (shallow Q4_0 `mul_mat_q` ubatch sensitivity) only after this regression is closed or the hypothesis is formally falsified.
