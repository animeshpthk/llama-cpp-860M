# TUNING-PLAN iter15 — prefill: the IQ4_XS `J = 32` row, then the expert-tile access pattern

Status: CLOSED 2026-12-15 — step 1 candidate B won op-level (2.6x/2.4x) but
step 2 e2e failed the 2-order accept (ub1024 gate1 +5.45 % f / -8.56 % r at
16K; +5.28 % / +1.30 % at 64K); step 3 coalesced loader was 1.78x SLOWER in
the op pre-gate (and gate-0 VGPR 176->232). Prefill closes at `-ub 512`.
Evidence: `TUNING-EVIDENCE-iter15.md`. Original plan text below.

Status: plan only. No code, no build, no GPU. Worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, `fork-dual` at
`bb24a6211` (8-patch series, upstream `330962f16d`). Target: Qwen4-35B-A3B
UD-IQ4_XS, gfx1152, ROCm0, `-fa on -ctk q8_0 -ctv q8_0`.

**Scope is narrowed to one mechanism in step 1; do not fan out into tile
variants.** The task is already narrowed by the traces: the only ubatch-scaling
regression is the `IQ4_XS J = 32` config row. Two candidates for that row are
tested op-level before any model load or code beyond the row/gate. Step 2 runs
only if step 1 wins. Step 3 is the fallback or the next block.

## Target

`pp2048@16K` is **296.3 t/s at `-ub 512`** (3.375 ms/token), 256.8 at `-ub 1024`
(3.894 ms/token) and 241.3 at `-ub 2048` (4.144 ms/token) (`CHECKLIST.md` §2).
The ledger at `-ub 512`: attention 0.85 ms (25 %), other matmuls 1.08 ms (32 %,
~90 % of roof), **expert matmul 0.48 ms (14 %, ~30 % of the 5.8 TF ceiling)**,
GDN 0.25 ms (7 %), rest 0.7 ms. Expert matmul is the largest structural deficit
and the only one whose *shape* gets worse as the ubatch grows.

The ubatch penalty is one config row, re-derived in the current tree:

- MoE `ncols = ceil(n_tokens * top_k / n_experts)` = `512*8/256 = 16`,
  `1024*8/256 = 32`, `2048*8/256 = 64`.
- Model expert shapes from `vulkan-timings-dense.txt`: IQ4_XS gate/up experts
  `m=512, k=2048, n_expert=256`; Q4_K down `m=2048, k=512, n_expert=256`.
  `m=512 % 128 == 0` ⇒ the IQ4_XS row selected is **fallback=false**.
- `ggml_cuda_mmq_get_J_best()` (`ggml/src/ggml-cuda/mmq.cu:142-169`) walks
  `J = 8..128`, picks the first J with the fewest column tiles:
  - `-ub 512`: ncols 16 → J=16;
  - `-ub 1024`: ncols 32 → **J=32**;
  - `-ub 2048`: ncols 64 → J=64.
- The current table is `ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh` (the header
  split from upstream `6b6061a68`/ #34513 left this path intact;
  `ggml_cuda_mmq_get_config_rdna3_5` is included from
  `mmq-config.cuh:136` and dispatched at `mmq-config.cuh:155-158,191-193`).
  For IQ4_XS the relevant rows are lines 235-246:
  - fallback=true: J=16 `128,2,64,16` (line 235), J=32 `128,2,64,32` (236),
    J=64 `256,2,128,64` (237), J=128 `256,2,128,128` (238);
  - fallback=false: J=16 `128,2,64,16` (239), **J=32 `128,2,64,32` (240)**,
    J=48..128 `256,2,128,*` (241-246).
- The `J=32, fallback=false` row is the same 128-thread / I=64 tile as `J=16`,
  but holds twice the columns. From the existing traces
  (`iter13-t512off/...kernel_trace.csv` and `iter13-t1024off/...`):
  `mul_mat_q<(ggml_type)23, 16, false, ...>` has **176 VGPR**, WG 32×4;
  `mul_mat_q<(ggml_type)23, 32, false, ...>` has **248 VGPR**, WG 32×4,
  `Scratch_Size=0`. The accumulator array is
  `sum[J*I/(nwarps*warp_size)]` (`mmq.cuh:490`): 8 floats/thread at J=16,
  16 at J=32. That is the register-pressure cliff.
- Cost from `UBATCH-PENALTY-2026-12-14.md` (paired gate-0 traces, ≈19.5 k
  tokens): `mul_mat_q<IQ4_XS,16>` 3120 calls at 3.12 ms = **0.488 ms/token**;
  `mul_mat_q<IQ4_XS,32>` 1560 calls at 12.50 ms = **1.003 ms/token** — same
  total work, **2× the time per column** (+0.470…+0.515 ms/token). Everything
  else gains 0.211 ms/token at ub 1024.
- The same trace CSV shows the Q4_K down experts (`(ggml_type)12`,
  J=16/32) at **88 / 104 VGPR**, so the register cliff is specific to IQ4_XS,
  not a generic J=32 problem. Do not widen the target to Q4_K unless step 2
  shows a residual that requires a re-plan.

`-ub 512` is the shipping/default ubatch and this change cannot move it: J=16
is already selected there. The question this iteration answers is whether
`-ub 1024`/`-ub 2048` become better than 512, making the row worth carrying for
larger ubatches and future multi-stream work, or whether the ladder
explanation is incomplete and must be re-derived.

## Prior art

Checked before design (2026-12-14):

1. **Upstream PR #34310**, *CUDA: pipeline quantized MoE MMQ* (ynankani, open,
   opened 2026-12-10): https://github.com/ggml-org/llama.cpp/pull/34310.
   Supports Q4_K/Q5_K/IQ4_XS block-`MUL_MAT_ID`, fused gate/up, wider tiles
   chosen from mean tokens per expert (`J_pipe = pad(min(128, max(mean+16,
   1.5*mean)))`), and expert-major `tile_spec`; +6.3–8.4 % prefill on DGX Spark
   Qwen4-35B-A3B UD-Q4_K_M. **Not adopted:** it is a new Blackwell/`sm_12x`
   kernel using `cp.async`, gated by `defined(TURING_MMA_AVAILABLE) &&
   __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL` and compiled only under
   `#ifndef GGML_USE_HIP`; RDNA3.5 has WMMA but no `cp.async`, so it cannot be
   ported as an arm. Its wider-tile result is for a 128-row/256-thread tile on
   NVIDIA and is the prior-art reason candidate A (256/128 at J=32) is worth
   measuring, not assumed.
2. **Upstream PR #26977**, *CUDA: Improve selection of routed MoE MMQ tile
   widths* (anavp-nvidia, open draft):
   https://github.com/ggml-org/llama.cpp/pull/26977. Mean-columns-per-expert
   tile selection, NVIDIA ≥860 gated; not applicable to HIP/RDNA3.5.
   **#24546** (merged 2026-09-07, reverted the same day by **#28551**)
   https://github.com/ggml-org/llama.cpp/pull/24546 and
   https://github.com/ggml-org/llama.cpp/pull/28551 carried the RDNA3 version
   of "size routed MoE N-tiles from typical expert width". Our base already
   implements that idea for the current tile-spec design: `mmq.cu:256-265`
   computes `ncols_opt = ceil(ne12*n_expert_used/ne02)` and feeds it to
   `get_J_best`; tile skipping is in `mmid.cu`/`mmq.cu:331-345`. No port is
   needed.
3. **Upstream commit #28195** (`4dd6dd4b96`, 2026-10-14), *HIP: use 64-row
   MMQ tiles for some quant types on RDNA3.5*:
   https://github.com/ggml-org/llama.cpp/commit/4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9.
   It moved several gfx115x `(type,J)` pairs from the 128-row/256-thread tile
   to the 64-row/128-thread tile because the larger tile does not leave LDS for
   a second workgroup per CU. Evidence **against** blindly making J=32 wider on
   gfx115x; candidate A is still measured because our part is an 8-CU gfx1152
   and the per-thread accumulator count is unchanged, but the expected outcome
   is flat/worse.
4. **Upstream PR #28925**, *CUDA/HIP: retune the RDNA3.5 Q4_K MMQ tile
   configuration* (closed unmerged, 2026-09-15):
   https://github.com/ggml-org/llama.cpp/pull/28925. Moves Q4_K J=64/128 from
   256/128 to 128/64 on 20-CU gfx1151 for occupancy; pooled e2e +1.55 % with a
   CI barely excluding zero, so it did not land. Same direction (smaller/fewer
   rows per block) as candidate B (fewer columns per block).
5. **`halo-box/strix-llama.cpp`** RDNA3.5 table
   (`https://raw.githubusercontent.com/halo-box/strix-llama.cpp/master/ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh`)
   is the same IQ4_XS table as ours (only adds Q4_0_ROCMFP4_FAST); no PR/commit
   found that fixes IQ4_XS J=32. The RDNA3.5 MMQ work there is
   `cuda: per-type MMVQ/MMQ crossover by weight shape on gfx1151` (PR #309),
   which changes dispatch for small dense batches, not the MMQ tile table.
6. **Merged history since the base** touching the RDNA3.5 config: the commits
   API for this path lists only #28195 (Oct 14), the #24546 revert (Sep 7),
   #26199 (Jul 29) and Q2_0 (Jul 30); nothing newer than base changes this row.
   Our own series has no MMQ-config patch.

**Conclusion of prior art:** no existing implementation to adopt; the candidate
space is the two rows below, and the upstream evidence favours the *narrower*
tile (cap at J=16) over the wider 256/128 tile. We still measure both because
the 2× penalty is measured on gfx1152 and the wide row is one line.

## Change

### Step 1 — cheap, op-level, no model load: the `J = 32` config row

Two candidates, one table row and one host selector. Both are math-neutral
(no arithmetic change, only tile width/selection).

**Candidate A — wide row (`256-thread / I=128` at J=32).**
In `ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh`, replace the IQ4_XS J=32 rows
(lines 236 fallback=true and 240 fallback=false):

```text
CASE(GGML_TYPE_IQ4_XS, 128, 2,  64,  32, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, true/false);
  -> CASE(GGML_TYPE_IQ4_XS, 256, 2, 128,  32, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, true/false);
```

- Size/cost from `mmq_get_nbytes_shared` (`mmq-config.cuh:354-359`) for the
  MMA layout (`sram_stride(Q8_0) = 2*32 + 2*32/8 + 4 = 76` ints;
  `block_q8_1_mmq = 144` B):
  - baseline J=32/I=64/128t: `nbs_x = 64*76*4 = 19,456` B, `nbs_y` padded
    `4,608` B, ids 128 B → **24,192 B (23.6 KiB)**;
  - candidate A J=32/I=128/256t: `nbs_x = 128*76*4 = 38,912` B, `nbs_y` padded
    `5,120` B, ids 128 B → **44,160 B (43.1 KiB)**, ~1.83× LDS;
  - per-thread accumulators stay **16 floats** (`32*128/(256) = 16`, same as
    `32*64/128`), so VGPR is not expected to fall from 248; only the tile
    footprint/y-reuse changes.
- The kernel template switch already has `case 32` (`mmq.cuh:1217-1219`);
  `CASE` only asserts `J<=128`, `I%32==0`, `nthreads%32==0`, so the row is
  syntactically valid. `mmq_get_J_best` checks `mmq_get_nbytes_shared <=
  smpbo`; 43.1 KiB must fit the gfx1152 shared-memory limit or the selector
  will silently skip J=32 — verify the kernel name actually appears in the op
  log/trace if this arm looks inert.
- **Build-time switch (A/B):** wrap the two J=32 rows in
  `#ifdef GGML_CUDA_MMQ_RDNA35_IQ4XS_J32_WIDE` (define via HIP/CXX compile
  flags for the experiment) and build a second `test-backend-ops`-only binary
  (`build-wide/`); default-off source is the stock control. A table constant
  is constexpr host+device, so a runtime env gate would require duplicating a
  kernel instantiation; do not add one just for the experiment. If A wins and
  is to be shipped, the gate/upstream form is decided then (and must meet
  STACK's disable requirement or be justified as a config-table change).

**Candidate B — cap J at 16 for IQ4_XS when ncols ≤ 32 (two J=16 launches).**
In `ggml_cuda_mmq_get_J_best()` (`ggml/src/ggml-cuda/mmq.cu:142-169`), add a
host-only env gate, cached once like `ggml_cuda_mmq_get_prec_env()` at
`mmq.cu:95-114`:

- `GGML_CUDA_MMQ_RDNA35_CAP_J16=1` (default 0 = stock, bit-identical selection
  path): when `type == GGML_TYPE_IQ4_XS`, the device is RDNA3.5 (`cc` check via
  `GGML_CUDA_CC_IS_RDNA3_5`, or the RDNA4_M alias that shares this table),
  the call is a routed MoE call (`ids != nullptr` — pass a bool into
  `get_J_best` from `ggml_cuda_mul_mat_q`, or check at its call site
  `mmq.cu:265`), and `ncols_opt <= 32`, skip `J = 32` (cap the loop at
  `J <= 16` or continue past J=32; J=16 is the fallback row at both fallback
  values). Dense `MUL_MAT` and fused MoE are left untouched unless the tester
  finds the fused path needs the same gate (the model trace shows
  `has_fusion=false`; `MUL_MAT_ID_FUSION` can be tested separately).
- Runtime cost: same 128-thread/I=64/J=16 tile already measured at 176 VGPR
  and 22,080 B LDS; each expert's 32 columns become two J=16 tiles, so calls
  per ubatch double and per-column time returns to the 176-VGPR kernel.
- Off path must be identical to today (same selected J, same kernel, same
  timing); the only changed selection is the env-on MoE path.

### Step 2 — e2e (only if step 1 wins)

No source change beyond the winning step-1 gate. Rebuild the full dual
backend with the winning arm; test `-ub 1024` and `-ub 2048` against `-ub 512`
at 16K/64K with `-r 5` and order-reversed arms, then the full `pp2048` depth
matrix for the winning ubatch. The shipped default stays `-ub 512`; this change
can only make larger ubatches preferable, not move 512.

If the winner is the cap (expected), the env gate is the same binary; use
separate `b abs` tags in forward/reverse order because `run.py b pair` passes
one `--env`/`--ub` to both binaries. If candidate A wins, point the two tags
at the stock and wide binaries with the same `--env` (none).

### Step 3 — expert-tile access pattern (§3a), only after step 1–2 or as fallback

Files: `ggml/src/ggml-cuda/mmq-load-tiles.cuh`,
`ggml_cuda_mmq_load_tiles_iq4_xs()` (lines 1474-1539), with the tile geometry
in `mmq.cuh` (`I=64` at `-ub512`, 4 warps × 16 rows; 16-row write-back tile
`rows_per_warp=16` in `mmq-config.cuh:90-96`). Mechanism: load a **16-row
expert slice in one coalesced sweep** (vector loads into LDS staging, then
unpack the `block_iq4_xs` nibble/scale data from LDS) instead of the current
per-row strided walks where each warp issues row-strided pointer reads for
a few rows at a time. Pure code, **math-neutral and bit-identical** (same
`get_int_from_table_16` values and same K accumulation order). It targets the
0.48 ms/token IQ4_XS expert time at `-ub 512`; ceiling at `-ub 512` is
0.48 → 0.16 ms/token = **+9 % e2e** if the access pattern is the binding
cost. Gate it with an env switch (e.g. `GGML_CUDA_MMQ_IQ4XS_ACCESS=1`, off
path identical) and pre-gate op-level: `MUL_MAT_ID` ncols 16 must improve
≥1.5× before an e2e arm is worth running; if it does not, the layout is not
binding and stop at step (b)/(c) of CHECKLIST §3 without touching the model
file. Do not run this step until step 1/2 has either passed or been rejected
(the "if it fails" branch below).

## Expected gain

Arithmetic from the profile, not from the inventory:

- At `-ub 512` IQ4_XS is 0.488 ms/token of 3.375 ms/token = 14.5 %. At
  `-ub 1024` it is 1.003 ms/token (same tokens, same work, 2× per column).
  Removing the `J=32` penalty returns IQ4_XS to ≈0.488 ms/token, saving
  **≈0.47–0.52 ms/token** of the 3.894 ms/token at `-ub 1024` (12–13 % of the
  ub1024 token).
- On the trace ledger, everything else gains 0.211 ms/token at ub1024:
  ub1024 trace `3.712 - 0.515 = 3.197 ms/token` vs ub512 `3.408` →
  **+6.2 % faster** (prediction to falsify). The arithmetic from e2e is less
  generous: e2e ub1024 `3.894 - 0.515 = 3.379 ms/token` is parity with ub512
  `3.375`, because the e2e ub1024 gap (3.894−3.375 = +0.519 ms/token) is
  0.215 ms/token larger than the trace net (+0.304). If that residual does
  not shrink, the row fix alone lands near parity, not +6 %; that is exactly
  the falsifier below, and why the e2e accept is stated independently of the
  trace prediction.
- Candidate A (256/128 J=32) has the same 16 accumulators/thread (VGPR expected
  ≈248) and 1.83× LDS, so its expected op gain is modest (~1.0–1.2×), below the
  1.8× bar; prior art #28195/#28925 says the wider tile costs occupancy on
  gfx115x. Candidate B (cap J=16) uses the measured 176-VGPR kernel; its
  op-level speedup should approach the kernel ratio (≈1.8–2.0× at ncols 32).
- Step 2 accepted target: ub1024 or ub2048 **≥2 % faster than ub512** at 16K
  in both order-reversed rounds (≥302.4 t/s if ub512 is 296.3), confirmed in
  direction at 64K; if only parity is reached, the row is not carried.
- Step 3: expert matmul 0.48 → 0.16 ms/token is 0.32 ms/token saved of 3.375 =
  **+9.5 % ceiling at `-ub 512`**, only if the op-level gate passes.

## Test matrix

Paths: `TEST=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
(implemented arm, cap gate compiled in); `TEST_WIDE=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build-wide/bin`
(candidate A, macro on, test-backend-ops only). All commands are literal
`bench/run.py` invocations from the repo root; no ad-hoc drivers. Op cases use
existing `tests/test-backend-ops.cpp` shapes (qwen3-like `n_mats=128,n_used=8,
m=768,k=2048` and qwen4-like `n_mats=32,n_used=4,m=1792,k=2048`), whose
`ncols_opt` are 16/32/64. `n=256` with 32/4 is ncols 32; `n=512` is ncols 64;
`n=128` is ncols 16.

### Step 1 — op-level (`test-backend-ops perf`, no model load)

Run each arm **three times interleaved**; record `us/run` from `summary.tsv`.
The first comparison is the ncols-32 control vs cap vs wide; the ncols-16 and
ncols-64 rows are regression guards.

```bash
# ncols 16 control (should be identical to cap; wide row should not be selected)
bench/run.py op iter15-op-n16-ctl $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py op iter15-op-n16-cap $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py op iter15-op-n16-wide $TEST_WIDE/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0

# ncols 32 control / cap / wide (decisive; order alternated across 3 rounds)
bench/run.py op iter15-op-n32-ctl $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=256,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py op iter15-op-n32-cap $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=256,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py op iter15-op-n32-wide $TEST_WIDE/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=256,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0

# ncols 32 cross-shape (qwen3-30b-like: n_mats=128,n_used=8,n=512)
bench/run.py op iter15-op-n32q3-ctl $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py op iter15-op-n32q3-cap $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1

# ncols 64 guard (unchanged J=64 row)
bench/run.py op iter15-op-n64-ctl $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py op iter15-op-n64-cap $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
```

Correctness (math-neutral gate; expected bit-identical / NMSE vs CPU):

```bash
bench/run.py op iter15-op-test-cap   $TEST/test-backend-ops MUL_MAT_ID --test --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py op iter15-op-test-ctl   $TEST/test-backend-ops MUL_MAT_ID --test --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py op iter15-op-test-wide  $TEST_WIDE/test-backend-ops MUL_MAT_ID --test --dev ROCm0
bench/run.py op iter15-op-test-fusion $TEST_WIDE/test-backend-ops MUL_MAT_ID_FUSION --test --dev ROCm0
```

`test-backend-ops` prints one row per case; `run.py op --test` runs the full
`MUL_MAT_ID` set and reports pass count. For candidate A also check
`MUL_MAT` (dense control) because the row is global; for candidate B the cap
is routed-MoE-scoped, so dense `MUL_MAT` is unchanged.

### Step 2 — e2e (only after a step-1 arm is ≥1.8× at ncols 32)

Same binary with the cap gate, `-r 5`, `pp2048`, q8_0 KV, ROCm0. Run the
forward list, then the reverse list (tags `-f`/`-r`) for every depth. For the
wide winner substitute `$TEST_WIDE/llama-bench` / no gate env for the candidate
tags.

16K forward list (reverse every line in reverse order with `-r` tags):

```bash
bench/run.py b abs iter15-16k-u512g0-f  $TEST/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-16k-u1024g0-f $TEST/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-16k-u1024g1-f $TEST/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py b abs iter15-16k-u2048g1-f $TEST/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py b abs iter15-16k-u2048g0-f $TEST/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-16k-u512g1-f  $TEST/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
# then the same six in reverse order with tags -r (u512g1-r ... u512g0-r)
```

64K forward list (same six tags with `65536`; reverse list with `-r`):

```bash
bench/run.py b abs iter15-64k-u512g0-f  $TEST/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-64k-u1024g0-f $TEST/llama-bench 65536 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-64k-u1024g1-f $TEST/llama-bench 65536 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py b abs iter15-64k-u2048g1-f $TEST/llama-bench 65536 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py b abs iter15-64k-u2048g0-f $TEST/llama-bench 65536 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-64k-u512g1-f  $TEST/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
# then the same six in reverse order with -r
```

After the 16K/64K pair passes, run the full `pp2048` depth matrix for the
winning ubatch vs 512: depth 0 (cheap, both orders) and depth 131072 (last,
both orders; ~10–15 min/arm; no trace at 128K). Use the same command shape:

```bash
bench/run.py b abs iter15-0-u512g0-f   $TEST/llama-bench 0      --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-0-u1024g1-f  $TEST/llama-bench 0      --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
bench/run.py b abs iter15-128k-u512g0-f  $TEST/llama-bench 131072 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-128k-u1024g1-f $TEST/llama-bench 131072 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
# reverse both pairs with -r
```

Decode guard (the change must not touch `tg128`):

```bash
bench/run.py b abs iter15-tg16-g0 $TEST/llama-bench 16384 --pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py b abs iter15-tg16-g1 $TEST/llama-bench 16384 --pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
```

Trace confirmation / VGPR-LDS read (16K max depth, one trace at a time, no
parsing concurrently):

```bash
bench/run.py p iter15-tr-512-g0  $TEST/llama-bench 16384 --pp 2048 --ub 512  --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py p iter15-tr-1024-g0 $TEST/llama-bench 16384 --pp 2048 --ub 1024 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py p iter15-tr-1024-g1 $TEST/llama-bench 16384 --pp 2048 --ub 1024 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
```

Read the trace CSV `results/runs/<tag>/trace-pp2048@d16384_kernel_trace.csv`
(header row 1: `Kernel_Name, ..., LDS_Block_Size, Scratch_Size, VGPR_Count,
Accum_VGPR_Count, SGPR_Count, Workgroup_Size_X/Y/Z, Grid_Size_X/Y/Z`). Filter
rows whose `Kernel_Name` contains `mul_mat_q<(ggml_type)23, 32` and
`mul_mat_q<(ggml_type)23, 16`, and report calls per ubatch, `VGPR_Count`,
`Scratch_Size`, workgroup/grid, and per-call ms. Dynamic LDS is reported as 0
in this CSV for MMQ, so compute it from the config:
`I*76*4 + PAD(J*144, nthreads*4) + J*4` (baseline J=32/I=64/128t = 24,192 B;
cap J=16/I=64/128t = 22,080 B; wide J=32/I=128/256t = 44,160 B). Expect
`<...23, 32>` with VGPR 248 to be absent under cap gate 1 and two
`<...23, 16>` VGPR-176 calls per ubatch instead; if the wide row wins, check
its VGPR count and that `Scratch_Size=0`.

### Step 3 — fallback/next, only if reached

Op-level before building the access-pattern arm (ncols 16, same existing
case; control vs env-gated access binary):

```bash
bench/run.py op iter15-op-acc-ctl $TEST/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0
bench/run.py op iter15-op-acc-new $TEST_ACCESS/test-backend-ops MUL_MAT_ID \
  --case "type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0" \
  --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

If op-level ≥1.5×, then e2e at the shipped `-ub 512`, 16K/64K, order-reversed
same-binary gate 0/1 with `run.py b abs` (same command shape as step 2 at
`--ub 512`), plus `test-backend-ops MUL_MAT_ID --test` and a bit-identical
`ppl --ub 512` equality.

Numerics for both step 1 and step 3: **no KLD floor applies** — a config
row/tile/access change is math-neutral and expected bit-identical. Gate at
`test-backend-ops --test MUL_MAT_ID` (both env states for the cap; wide/access
binary vs stock), and if a patch ships, PPL equality at the same config that
exercises the changed path. Do **not** use the standard `-c 512 --chunks 4`
KLD as the only gate: at `-ub 512` ncols=16, so a J=32 bug/changed path is
invisible. The exercising PPL command is `--ctx 2048 --chunks 1 --ub 1024` on
both gate states:

```bash
bench/run.py ppl iter15-ppl-u1024-g0 $TEST/llama-perplexity --ctx 2048 --chunks 1 --ub 1024 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=0
bench/run.py ppl iter15-ppl-u1024-g1 $TEST/llama-perplexity --ctx 2048 --chunks 1 --ub 1024 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_RDNA35_CAP_J16=1
```
Expected identical final PPL and per-chunk values (bit-identical); report the
digits. Do not run perplexity at `-ub 2048` (README hard limit: the packed
4-sequence batch OOMed the host on 2026-12-14).

## Accept criteria

- **Step 1 gate:** one candidate must reach **≥1.8× at ncols 32** (median of 3
  interleaved op runs, both qwen4-like and qwen3-like shapes) with **no loss at
  ncols 16** (within ±2 % of control) and no loss at ncols 64; **below 1.5×
  drop that arm outright**. `test-backend-ops --test MUL_MAT_ID` passes for
  both gate states / both binaries; dense/fusion guards pass if touched.
- **Step 2 gate:** at 16K, `-ub 1024` or `-ub 2048` must be **≥2 % faster than
  `-ub 512`** in **both order-reversed rounds** (≥302.4 t/s if ub512 = 296.3),
  with the same direction at 64K and the gate-0 ub1024 arm reproducing the
  current ~256.8 baseline. The gate-off/gate-on arms at ub512 must be null
  (≤1 %, since J=16 is already selected), and `tg128@16K` unchanged. The
  shipping default stays `-ub 512`: if no larger ubatch beats 512 by 2 %,
  reject the patch (it cannot move the default and buys no shipped speed); if
  a larger ubatch wins, record it as the supported larger-ubatch setting and
  leave the default decision to the harness/refresh, not this patch. If
  ub2048 stays between ub512 and ub1024, treat the J-ladder prediction as
  incomplete and **return to the planner before step 3**.
- **Numerics:** no KLD floor to beat; `test-backend-ops --test MUL_MAT_ID`
  (NMSE vs CPU reference) must pass with the gate on and off, and the
  exercising PPL at `--ctx 2048 --chunks 1 --ub 1024` must be identical between
  gate states (bit-identical digits; report per-chunk values). A changed PPL
  rejects the row.
- **Trace confirmation:** cap gate 1 must remove `mul_mat_q<IQ4_XS,32>` (VGPR
  248) and show the expected J=16 (176 VGPR, `Scratch_Size=0`) calls; if a
  candidate row is silently skipped by the shared-memory check, it has not
  been tested and is a failed arm, not a win.
- **Step 3 gate (if reached):** op-level `MUL_MAT_ID` ncols16 ≥1.5× before
  e2e; then ≥2 % e2e at `-ub 512` in both orders at 16K (ceiling +9 %),
  `test-backend-ops --test MUL_MAT_ID` pass, bit-identical `ppl --ub 512`.

## Risks

1. **The J-ladder explanation could be wrong or incomplete.** The e2e ub1024
   penalty is 0.519 ms/token while the trace net is 0.304 ms/token; fixing the
   IQ4_XS row saves 0.47–0.52 ms/token, which from the e2e baseline can land at
   parity rather than +6 %. Also `-ub 2048` has **no trace** and its J=64 row
   is a different 256/128 tile with 32 accumulators/thread; if ub2048 stays
   between 512 and 1024 (or ub1024 fails to beat 512), stop and re-derive
   before step 3. Do not assume the J=16→J=32 mechanism explains J=64.
2. **The row may help ncols 32 but hurt another IQ4_XS shape.** Candidate A
   changes the global table row, affecting dense `MUL_MAT`, fallback=true, and
   fused paths; guard ncols16/64 and `MUL_MAT`/`MUL_MAT_ID_FUSION`. Candidate B
   is scoped to routed MoE and off-path identical; dense IQ4_XS stays stock.
3. **The MUL_MAT_ID op includes quantize + ids helper overhead**, so the
   op-level ratio can be slightly below the kernel 2×; the 1.8× target is a
   kernel proxy, and the acceptance should use the same `us/run` arithmetic
   plus the trace's per-call ms. Conversely, a shape where ncols_opt is
   computed from *average* tokens per expert while some experts have more
   columns can show a different ratio than the kernel microbenchmark; both
   existing qwen3/qwen4 shapes are included.
4. **Q4_K down experts share the ubatch shape** (`m=2048,k=512`): its trace
   VGPR at J=16/32 is 88/104, not 176/248, so it is not the target, but if
   step 2 shows a residual penalty at ub1024, check its J=32 per-call time
   before proposing a second row — that is a new re-plan, not scope creep.
5. **Ub-crossing paths must not change.** `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`
   (`fattn.cu:358-447`) and the MMA f16 sparse selector (`fattn.cu:450-478`)
   depend on `Q->ne[1]`/`ncols1` and `n_kv_max`, so changing `-ub` changes
   which FA path is selected even with our MMQ change. Do not touch `fattn*`;
   compile/compare with the same ub on both sides and verify from traces that
   gate0 vs gate1 at the same ub have identical FA/mask kernel call counts.
   Depths 16K/64K are above the 12K sparse gate threshold with default ratio
   (12,288), so they exercise the sparse path; 0K exercises dense; any gate0/
   gate1 difference in FA launches means an arm is confounded, not a win.
6. **Memory at `-ub 2048`.** The compute buffer grows from 509.95 MiB at
   `-ub 512` to 2038.96 MiB at `-ub 2048` (log in
   `MMPROJ-PROBE-2026-12-14.md`; weights ~19.1 GiB, GTT 22.35 GiB). `run.py`
   runs under `MemoryMax=27G` and `MemorySwapMax=0`; 64K/128K at ub2048 can
   hit GTT/guard limits. `llama-bench` 16K at ub2048 completed in iter13, but
   record `n_ubatch` and compute-buffer size from each log; never run PPL at
   -ub2048 (host OOM on 2026-12-14). An OOM/guard failure is recorded, not
   retried.
7. **Candidate A's 43.1 KiB LDS / expected ~248 VGPR** matches the
   upstream #28195/#28925 evidence that wider tiles lose occupancy on gfx115x;
   if `mmq_get_nbytes_shared > smpbo` it is skipped by `get_J_best` and must be
   treated as not tested. Candidate B's 2× tile count per expert also doubles
   `tile_spec`/ids work; that overhead is in the op-level timing, not hidden.
8. **Harness/measurement traps:** no CPU build or compactor while measuring
   (`run.py` kills on package hog); `-r 5` (not 3); same-batch pairing;
   `run.py p` traces only ≤16K and must be parsed only after the trace ends;
   keep the same KV q8_0; state the `gpu-first` profile; never touch the GPU
   from the planner/implementer.

## Next if it fails

1. **Step 1 both candidates below 1.5× at ncols 32** (or ncols 16 loss): do
   not ship a row/gate and do not run step 2. Go to **step 3**, the expert-tile
   access pattern at the shipped `-ub 512`, which is the remaining structural
   deficit (ceiling +9 %). Pre-gate it at op-level as above; if its op-level is
   <1.5×, stop: **prefill is done at `-ub 512`** — there is no remaining ≥2 %
   prefill item in this trace; the night moves to harness §7 and the bench
   refresh §4/§5, not another arbitrary tile variant.
2. **Step 1 wins, step 2 fails the 2 % accept** (ub1024/2048 only tie or lose
   to ub512): keep the default `-ub 512`; record the clause that `-ub 1024/2048`
   now recover toward 512 but not past it; if ub2048 is between 512 and 1024,
   re-derive before step 3. Then fall back to step 3 at `-ub 512`; do not
   change the ubatch default to chase a parity result.
3. **Step 1 wins and step 2 passes ≥2 % above 512:** ship the winning arm with
   its gate, run the exercising PPL equality (`--ctx 2048 --chunks 1 --ub 1024`)
   and `test-backend-ops MUL_MAT_ID` pass, record the trace VGPR/LDS and the
   full 0/16K/64K/128K `pp2048` matrix, then proceed to step 3 only if it is
   still the largest remaining block (its ceiling is independent at `-ub 512`).
4. **Q4_K J=32 shows the same per-column cliff after the IQ4_XS row is fixed:**
   record the trace numbers and return to the planner; that would be a second
   row/gate and is not improvised inside this iteration.
