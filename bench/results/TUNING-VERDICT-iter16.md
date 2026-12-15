# TUNING-VERDICT iter16 (A1b) — raw indexer K gather

**Final verdict: accept** (after revise; re-review below). The initial review
verdict was revise -> implement and is kept as the review record below.

Verdict: **revise** (review -> implement). Plan is sound and the production diff matches it;
the required fixes are in the backend-op test's exactness check and test coverage, plus notes.

## Findings (by severity)

### 1. Medium — exactness check is not enforced (tests/test-backend-ops.cpp:2616, harness :1587)
`test_get_rows_raw::max_err()` returns 0.0, but the eval callback compares with
`ud->tc->max_err(ud->backend1)` (line 1587), which resolves to the unoverridden
`test_case::max_err(ggml_backend_t)` -> `max_nmse_err(backend)` = 1e-7 NMSE. The planned
`max_err() = 0.0` bit-exact gate is dead. `tensor_to_float` dequantizes q8_0 outputs, so an
~1-LSB qs mismatch in hundreds of elements still passes 1e-7 NMSE (est. ~300 elements for the
4096x128 case). The logged 8/8 does not prove byte-exact row copy.
Fix: override `double max_nmse_err() override { return 0.0; }` (or
`double max_err(ggml_backend_t) override { return 0.0; }`); optionally override `err()` to
compare raw bytes. Re-run `GET_ROWS_RAW --test --dev ROCm0` so 8/8 proves exactness.
(Same latent pattern exists at test_topk_qsa:9642 and test_top_k_mask:12279; out of scope.)

### 2. Low — CUDA `uint4` (16 B) branch is untested (tests/test-backend-ops.cpp:13538-13545,
### 17391; ggml-cuda/getrows.cu:541-555)
q8_0 n=128 -> row_bytes 136 -> only 8-aligned (uint2); small f16/f32 cases fall below the
128 KiB vec_gate (uint32/uint8). Add one large 16-aligned case, e.g.
`test_get_rows_raw(GGML_TYPE_F16, 128, 2048, 2048, 1, 1, false)` (row_bytes 256, 512 KiB)
so both uint4 and the target uint2 path are exercised. Fix in the same revise (plan list omitted it).

### 3. Low/informational — probe logs "enabled" when inert (src/llama-context.cpp:712-757 with
### src/models/qwen4exp.cpp:1031,1103)
With `LLAMA_IDX_K_RAW=1` and f16/f32 KV, no `LLM_FUSED_OP_IDX_K_RAW` nodes are registered
(`ggml_is_quantized` false), so `resolve()` finds 0 nodes and logs "raw indexer K gather enabled".
Graph is unchanged; harmless, but misleading. Either report "no nodes / not applicable" or note it
in tester expectations.

### 4. Low/informational — enum insertion (ggml/include/ggml.h:370)
Inserting `GGML_OP_GET_ROWS_RAW` after `GGML_OP_GET_ROWS` shifts all later `GGML_OP_*` values.
No persisted format serializes `ggml_op` (GGUF stores tensor types; only the in-process/RPC wire
carries the int), and all libs are rebuilt together, so this is safe here and was in the approved
plan. For upstream rebases prefer appending near the end of the non-unary block (before
`GGML_OP_UNARY`). Not blocking.

### 5. Process — test-run sha (results/runs/i16-*/summary.tsv)
Runs recorded `bb24a6211c9b+dirty`. Ensure committed tip `699cb10cf` has a clean tree and the
tested binary is at that tip (rebuild if the commit changed anything).

## Verified correct (no action)
- ggml.c: constructor asserts (`a->nb[0] == type_size`, I32, dims), result type `a->type`,
  NAME/SYMBOL arrays + static asserts 102, backward/ignore_src cases; `llama-graph.h:58` enum append.
- CPU ref (ggml-cpu/ops.cpp:5583): row size `ggml_row_size(type,ne00)`, source offsets
  `i01*nb01+i11*nb02+i12*nb03` (view-parent stride/offset handled), dst dim mapping/offsets,
  row-index decode and thread split match `get_rows_q`, int64 offsets, bounds assert.
- CUDA (getrows.cu:132-169,483-576): fast_div_modulo decode is a bijection over
  [0,ne11)x[0,ne12) (same as existing kernel); byte strides correct; alignment gate checks base
  pointers + row_bytes + all nb01..03/nb1..3; uint32/uint8 fallback covers unaligned views and
  tails; tail rows for i10>=ne10 return at warp granularity; supports_op handles all alignments
  via fallback, I32 src1, nb0/type; host asserts mirror GET_ROWS; get_op_batch_size returns 0.
- Probe/fallback: Vulkan supports_op default false (log confirms 0/0 not supported);
  graph_reserve split_only=true calls only split_graph (no allocation/execution, no cache copy);
  mismatch sets fused_idx_k_raw=false before the real reserve rebuilds F32 graph; CPU ref
  guarantees build; off path (auto_fikr false) builds no probe and no raw nodes; f16 path never raw.
- Model wiring: kpool_access pooled view offset 136/stride 272 for q8_0 matches the test view;
  `pooled_type()` returns view type; raw only when `fused_idx_k_raw && ggml_is_quantized(...)`;
  score node registered only for quantized raw; no_mem path F32 not registered; gather_key_gate/
  scatter/glm5-next unchanged (still `gather_pooled`).
- Tests: view math exactly models Qwen4 cache (136/272); eval cases cover q8_0 target plain+view,
  r=33 tail, r=1 small, q4_0 r=17, f16, f32, multi-dim be1=2/be2=2; LIGHTNING_INDEXER q8_0
  [128,1,4096] nb=1 (vec) and nb=33 (tile), perf rows unique and unambiguous; run.py case strings match.
- Numerics: CUDA q8_0 vec `dequantize_V_q8_0<float,4>` and old `dequantize_q8_0` both compute
  float d*qs (bit-identical); tile path converts float→half2 identically on old F32 and new raw
  paths; CPU lightning uses the same to_float as CPU get_rows. q8_0 HIP KLD/PPL expected
  bit-identical/control-floor (q4_1/q5_1 half-staging caveat remains as plan notes).

## Tester matrix (after revise is accepted)
- Confirm tip `699cb10cf` clean; re-run GET_ROWS_RAW / GET_ROWS / LIGHTNING_INDEXER `--test`.
- HIP `LLAMA_IDX_K_RAW=1` startup log: "raw indexer K gather enabled". Vulkan `=1` startup log:
  "not supported, set to disabled"; run one Vulkan 16K off/on decode pair (stage-1 fallback):
  identical within noise, no raw kernel, no added copy/split.
- Off-arm 16K trace: no GET_ROWS_RAW node/kernel, no new copies/splits (off graph identical).
  On-arm trace: pooled q8_0 get_rows 20->10, raw gather kernel present, lightning_indexer_kernel_vec
  Q8_0 (decode) / tile Q8_0 (prefill).
- Per plan stop points: `run.py op` perf GET_ROWS_RAW q8_0 and LIGHTNING_INDEXER q8_0 vs f32
  kv=4096 first. `run.py op --test --case` is a `-p` filter; perf `--case` is a substring match
  and refuses >1 row.
- KLD c512 chunks4 q8_0 and PPL ub1 ctx12288: expect exact/control-floor; F16 KV off/on identical.

## Re-review (tip 4245fa2a5)

Verdict: **accept** (review -> test).

Revision `4245fa2a5` touches only `tests/test-backend-ops.cpp` and resolves the blocking findings:
- `test_get_rows_raw::max_nmse_err()` now returns 0.0 (test-backend-ops.cpp:2616-2618), so the
  harness comparison (`max_err(backend)` -> `max_nmse_err(backend)`) enforces exact equality;
  `max_err()` 0.0 kept alongside.
- Added `test_get_rows_raw(F16, 128, 2048, 2048, 1, 1, false)` (:13548): row_bytes 256, 512 KiB
  work above the 128 KiB vec_gate, covering the CUDA `uint4` path in addition to the target
  q8_0 `uint2` path.
- Clean-tree rebuild rc=0; re-runs on sha `4245fa2a508f`: GET_ROWS_RAW 9/9 ROCm0,
  LIGHTNING_INDEXER q8_0 nb=1 1/1 and nb=33 1/1, GET_ROWS 242/242.
Production diff unchanged from the reviewed 699cb10cf scope.

Residual (non-blocking) notes: (a) the probe logs "raw indexer K gather enabled" for
LLAMA_IDX_K_RAW=1 with f16/f32 KV although no raw nodes exist (inert); (b) enum insertion at
ggml.h:370 shifts later op values (safe in-tree, no serialized op; prefer appending before
GGML_OP_UNARY on upstream rebase).

Tester matrix as in the first verdict: HIP op-perf gates first; 3-round interleaved decode at
16K/64K with shipped gates; 8K no-regress; prefill pp2048@16K/64K; F16 KV off/on; KLD c512
chunks4 q8_0 and PPL ub1 ctx12288 (expect exact/control floor); off/on 16K trace check
(no GET_ROWS_RAW/extra copies off; 20->10 pooled get_rows + raw gather + Q8_0 lightning
kernels on); Vulkan stage-1 fallback smoke with LLAMA_IDX_K_RAW=1 (log "not supported, set
to disabled", off/on identical, no raw kernel/copy).
