# TUNING-PLAN iter15 step 3 — IQ4_XS expert-tile access pattern at `-ub 512`

Status: plan only. No code, no build, no GPU. Worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, clean at
`fork-dual` = `bb24a6211` (8 patches, upstream `330962f16d`). Target:
Qwen4-35B-A3B UD-IQ4_XS, gfx1152, ROCm0, `-fa on -ctk q8_0 -ctv q8_0`.

Step 1 (wide `J=32` row) and step 2 (cap `J` at 16) are closed:
`TUNING-EVIDENCE-iter15.md` — candidate A 1.06× (dropped), candidate B rejected
in e2e (no larger ubatch beats `-ub 512` by 2 % in both orders). This is the
fallback and the last structural prefill item. **Scope is one mechanism; do not
fan out into tile variants.**

## Target

At the shipped `-ub 512`, `pp2048@16K` is **296.3 t/s = 3.375 ms/token**
(`CHECKLIST.md` §2). The ledger (`UBATCH-PENALTY-2026-12-14.md`,
`CONCAT-TILE-2026-12-14.md` corrected table):

| block | ms/token | share |
|---|---:|---:|
| attention | 0.85 | 25 % |
| other (dense) matmuls | 1.08 | 32 % (~90 % of roof) |
| **IQ4_XS routed-MoE expert matmul** | **0.48** | **14 % (~30 % of 5.8 TF)** |
| GDN | 0.25 | 7 % |
| rest | 0.70 | 21 % |

The expert matmul is the only block at ~30 % of its roofline and is the largest
absolute recoverable deficit: 0.48 → 0.16 ms/token removes 0.32 ms/token
(9.5 % of token time, **+10.5 % e2e ceiling**). Its trace row is
`mul_mat_q<(ggml_type)23, 16, false>`: 3120 calls at 3.18 ms/call, 176 VGPR,
`Scratch_Size=0`, WG 32×4, Grid 256/2048 at `-ub 512`.

### Current code path (re-derived on `bb24a6211`, not old line numbers)

- Host: `ggml/src/ggml-cuda/mmq.cu:256-266` computes
  `ncols_opt = ceil(ne12*n_expert_used/ne02)` = `512*8/256 = 16`, calls
  `ggml_cuda_mmq_get_J_best` (`mmq.cu:142-169`) → `J=16`, fallback=false
  (`m=512, k=2048`, `ne01 % 128 == 0`), `nthreads=128`.
- Config table: `mmq-config-rdna3-5.cuh:239`
  `CASE(GGML_TYPE_IQ4_XS, 128, 2, 64, 16, SRAM_LAYOUT_Q8_0, MMQ_ITER_K, false, false)`
  → `I=64`, `J=16`, `nthreads=128`, `occupancy=2`, `K_vram=MMQ_ITER_K=256`.
  gfx1152 wave size is 32 (`WG X=32` in the trace) → **nwarps=4**, warp y owns
  rows `i ≡ y (mod 4)` in the current loader; `rows_per_warp()` in
  `mmq-config.cuh:90-96` returns 16 for the RDNA WMMA layout.
- Kernel: `mul_mat_q<GGML_TYPE_IQ4_XS, 16, false>` in `mmq.cuh:582`; there is
  no `has_fusion` on HIP (`fusion_available=false`, `mmq.cuh:594-598`), the
  model's trace has `has_fusion=false`, and the `m=512/1792` row tiles are
  fallback=false (`mmq.cuh:244`).
- Tile loop: `mul_mat_q_process_tile` (`mmq.cuh:456-550`). For each `kb0`
  (step `blocks_per_iter = ITER_K/qk = 256/256 = 1` IQ4_XS block; `k=2048`
  = 8 iterations) it calls `load_tiles(...)`
  (`mmq-load-tiles.cuh:1474-1539`, `ggml_cuda_mmq_load_tiles_iq4_xs`), loads
  `tile_y`, `__syncthreads()`, `vec_dot`, `__syncthreads()`, then the second
  half-K `tile_y`/`vec_dot`.
- `ids` lookup: `ids_dst` (`int32_t`) is *write-back* ids. For a routed tile
  `tile_spec[jt]` (`ggml_cuda_mm_id_tile_spec`) gives `expert`, `col_low`,
  `col_high` (`mmq.cuh:667-693`); `ids_dst_shared[j] = ids_dst[col_low+j]`
  fills the first `J=16` ints of dynamic LDS, and `dst[ids_dst[j]*stride+i]`
  in `write_back_mma` (`mmq.cuh:131`) scatters. `x` is indexed at
  `offset_x = ... + it*I*stride_row_x` (`mmq.cuh:703`); `stride_row_x` is
  `src0->nb[1]/ts_src0 = 2048/256 = 8` IQ4_XS blocks per row (`mmq.cu:237`).
  So the tile is **64 rows × one 136-byte block each, at 1088 B row stride**:
  there is no way to coalesce *across* rows (the contiguous run per row is
  136 B); the current loader does a serial per-row walk.
- Loader geometry (`mmq-load-tiles.cuh:1490-1538`):
  `QK_K=256`, `QR4_XS=2`, `QI4_XS=32`, `MMQ_ITER_K=256`;
  `threads_per_row = 256/(4*2) = 32`, `nrows = 32/32 = 1`.
  `sizeof(block_iq4_xs) = 2 (d) + 2 (scales_h) + 4 (scales_l[QK_K/64]) + 128 (qs) = 136 B`
  (`ggml-common.h:466-472`), 8-byte aligned, `d`/scales at offset 0, `qs` at
  offset 8.
  1. `qs` loop (`1494-1515`): `i0 += nwarps*nrows = 4`, 16 iterations; each
     warp reads **one row per iteration**: `get_int_b4(bxi->qs, kqsx)` — 32
     lanes × 4 B = 128 contiguous bytes from that row (coalesced *within* a
     row, but 16 dependent row-strided walks per warp, and each 128-B `qs`
     read starts at offset 8/72 mod 128 because 136 B blocks and 1088 B rows
     are not 128-B aligned, so it always touches two cache lines). Then
     `get_int_from_table_16` (HIP: 6 `ggml_hip_perm`/mask ops) and 2 LDS
     stores into `x_qs`.
  2. scale loop (`1517-1538`): `rows_per_warp = 32/8 = 4`; `i0 += nwarps*4 =
     16`, 4 iterations. 8 lanes per row redundantly load `bxi->d` (2 B),
     `bxi->scales_h` and two `scales_l` bytes; store `x_df = d*(ls-32)`.
  Per thread per `kb0`: 16 global 4-B loads + 4×(1 half + 2 byte) loads
  (≈ **28 global loads/thread**, several redundant and scalar), ~16×6 perm
  ops, 32+4 LDS stores. The loader is repeated for every `kb0`; the data is
  re-read once per row walk (hardware L2/L0 at least coalesces within a line).

Dynamic LDS for this config (`mmq_get_nbytes_shared`, `mmq-config.cuh:354-359`,
MMA layout `sram_stride(Q8_0) = 2*32 + 2*32/8 + 4 = 76` ints):
`J*4 = 64` (ids) + `I*76*4 = 19,456` (`tile_x`) + `PAD(16*144=2304, 128*4=512) = 2,560`
(`tile_y`) = **22,080 B** (`smpbo` = 64 KiB = 65,536 B on gfx1152).

## Prior art

Time-boxed check 2026-12-15 (GitHub API search issues/PRs/commits; prior-art
list from `TUNING-PLAN-iter15.md` re-used for the tile-config items):

1. **Upstream #34310**, *CUDA: pipeline quantized MoE MMQ* (open, ynankani):
   https://github.com/ggml-org/llama.cpp/pull/34310 — Q4_K/Q5_K/IQ4_XS
   `MUL_MAT_ID`, expert-order tiles, wider tiles, two-stage `cp.async`. Already
   assessed in iter15: Blackwell/`sm_12x`, `#ifndef GGML_USE_HIP`; RDNA3.5 has
   no `cp.async`. Not portable. Its expert-major L2 idea is orthogonal and
   already partly present (`rows_innermost` for MoE at `mmq.cuh:1044`); it does
   not change the per-row block load.
2. **Upstream #34534**, *HIP: use packed table lookups for IQ4 and MXFP4
   dequantization* (open draft, thelittlefireman):
   https://github.com/ggml-org/llama.cpp/pull/34534 — moves `get_int_from_table_16`
   into the standalone `Convert`/`GET_ROWS` kernels (gfx906 instruction count
   table). **MMQ and MMVQ already use table16** here
   (`mmq-load-tiles.cuh:1505`), so there is nothing to port for this path.
3. **Upstream #31751**, *CUDA: avoid J=32 MMQ register spills on RDNA3* (open,
   ravel7524): https://github.com/ggml-org/llama.cpp/pull/31751 — `#pragma
   unroll 1` on the inner K loop removes J=32 spills on gfx1100. Relevant to
   the rejected step-1/2 row, **not** to the J=16 access pattern; no bearing at
   `-ub 512` where J=16 has 176 VGPR and no scratch.
4. **Upstream #34719**, *CUDA: fused gate/up MMQ writes the quantized src1 of
   the down projection* (open, am17an):
   https://github.com/ggml-org/llama.cpp/pull/34719 — removes the down-proj
   quantize/gather (a different cost, MB-scale activations, not the weight-tile
   load); Qwen4 MoE gain reported +0.5–0.9 % on GB10. Not this mechanism.
5. **Merged history since `330962f16d`**: only `6b6061a68` (#34513, 2026-12-14),
   *ggml-cuda: reduce kernel instantiations and header dependencies* — moved
   `mul_mat_q`/config/loader into the split headers, no load-tile logic change.
   `mmq-load-tiles.cuh` has no other commit since.
6. **`halo-box/strix-llama.cpp`**: recent commits (through 2026-12-14, merge
   #351 UMA ring, #333/#330 Vulkan Inkling, #353 MTP norm) contain no RDNA3.5
   MMQ IQ4_XS load-tile change; its RDNA3.5 config table is the same as ours
   (iter15 prior-art item 5; only adds Q4_0_ROCMFP4_FAST and MMVQ/MMQ crossover
   PR #309, which is dispatch, not loader).
7. Earlier prior art already checked in `TUNING-PLAN-iter15.md` (#26977,
   #24546/#28551, #28195, #28925) is tile-selection/occupancy, not weight-load
   coalescing.

**Verdict:** no existing implementation to adopt or port. The homegrown
coalesced loader exists because (a) the current IQ4_XS loader is a 16-iteration
per-row scalar/4-B walk, (b) no upstream or strix commit loads the full
`block_iq4_xs` in a cooperative vector sweep + LDS staging, and (c) the
portable alternative (#34310) needs `cp.async`. It must prove itself at the
op gate below.

## Change

One mechanism, one env gate. **Bit-identical by construction**: same
`aux_q4` per `(row, kqsx)`, same `get_int_from_table_16(aux_q4, kvalues_iq4nl)`
values written to the same `x_tile` slots, same `d*(ls-32)` into `x_df`, and
`vec_dot` / K accumulation order untouched.

### Mechanism — 16-row-per-warp staging of the 136-B block, then unpack from LDS

For `I=64`, `nwarps=4`, each warp owns the **16 consecutive rows**
`r = warp*16 + 0..15`. Instead of walking one row per iteration:

1. **Coalesced staging sweep.** Stage the 16 rows' full `block_iq4_xs`
   (including `d`, `scales_h`, `scales_l`, `qs`) into a warp-private LDS region
   `x_stage` with 8-byte `uint2` loads. 136 B = 17 × 8 B, and block offsets are
   8-byte aligned (136 % 8 == 0; src0 base 256-B aligned), so **17 uint2 per
   row**, `16*17 = 272` uint2 per warp = **9 waves of 32 lanes** (last wave
   half-active): `t = c*32 + lane` (`c=0..8`, `t<272`), `row = t/17`,
   `off = t%17`, global `uint2` at
   `const uint2*)(x_row(row) + kbx0) + off` where
   `x_row = ggml_cuda_mmq_x_row<block_iq4_xs, has_fusion>(x, x_gate, kbx0,
   min(i0+row, i_max if fallback), stride)` — the existing helper preserves the
   fused gate/up row mapping and the fallback clamp. Store to
   `x_stage[(warp*16 + row)*136 + off*8]`. Byte-for-byte copy, no arithmetic.
   Per thread this is **9 global 8-B loads** instead of 16 global 4-B + 12
   scalar loads, and each block is read exactly once (all 136 B, no second
   walk for scales). Adjacent lanes cover consecutive 8-B chunks of the same
   row, so the memory transaction count per row is unchanged (still 136 B at
   1088 B stride), but the load instruction count and the number of serial
   row-pointer iterations drop ~3×.
2. `__syncwarp()` (LDS region is warp-private; no block-wide barrier is added
   beyond the existing tile barriers).
3. **Unpack from LDS, same mapping as today.** `qs` loop: lane `kqsx`
   (`threadIdx.x % 32`, `kqsx==lane`) reads its 4-B `aux_q4` from
   `x_stage[(warp*16 + row)*136 + 8 + 4*kqsx]` (32 lanes read 128 contiguous
   bytes inside LDS → banks 0..31, **no bank conflict**, independent of the
   136 B row pitch: bank = `(row*34 + 2 + lane) mod 32`), then
   `get_int_from_table_16` and the same two `x_qs` stores. Scale loop: reads
   `d`, `scales_h`, `scales_l` from `x_stage` instead of global; the same
   expression `d * (ls - 32)` is computed (LDS broadcast for the 8 lanes
   sharing a row; row pitch 8 B mod 128 gives a small, non-wrapping bank
   shift).
   Both loops still iterate 16 / 4 times per thread; only the source of the
   bytes changes from global to LDS.

### LDS budget and geometry

- Staging size: `I * sizeof(block_iq4_xs) = 64 * 136 = 8,704 B` (tight packing,
  no padding needed: 136 B is 8-B aligned and the 4-B unpack read is
  conflict-free by construction above).
- New total: `22,080 + 8,704 = 30,784 B`. `smpbo` = 65,536 B. With the config's
  `occupancy = 2`, 2 × 30,784 = **61,568 B**, which fits the 64 KiB LDS per CU
  (128 KiB per WGP, `HARDWARE-gfx1152.md`) — occupancy 2 is preserved. This
  is tight: **only enable the new path when the host-computed total is
  ≤ 32,768 B and ≤ `smpbo`**, i.e. on gfx1152 exactly `J=16/I=64`
  (`J=32/I=64` would be 24,192 + 8,704 = 32,896 B, which would drop to
  1 block/CU; `J=64/128` use I=128 and are far larger). The implementer must
  encode this host condition; it is not optional.
- No LDS bank-conflict padding is planned; if the trace/benchmark shows a
  conflict penalty, the fallback is a 144-B row pitch (+512 B, total 31,296 B,
  2 blocks = 62,592 B ≤ 64 KiB), not a new mechanism.

### Exact edits (files, functions, data flow)

All in `ggml/src/ggml-cuda/` (paths verified in this tree after #34513):

1. `mmq.cu`: add a cached host gate next to `ggml_cuda_mmq_get_prec_env()`
   (`mmq.cu:95-120`):
   `static bool ggml_cuda_mmq_iq4xs_access_env()` reading
   `getenv("GGML_CUDA_MMQ_IQ4XS_ACCESS")` once (`static const bool`),
   true only for `"1"`. **Default 0 → byte-identical current path.**
2. `mmq-config.cuh`: add `bool iq4xs_access = false;` to `mmq_args` (`mmq-config.cuh:343-352`), or set it at both `mmq_args` constructions in
   `mmq.cu:309-315` and `mmq.cu:390-396`.
3. `mmq.cu` in `ggml_cuda_mul_mat_q` (`mmq.cu:244-266`, after `J_best` is
   known and `fallback` is known): compute
   `const bool iq4xs_access = ggml_cuda_mmq_iq4xs_access_env() && ids != nullptr && src0->type == GGML_TYPE_IQ4_XS && config.J == 16 && config.I == 64` (plus the LDS check above; hardened after review to RDNA3.5/RDNA4_M 128-thread MMA data layout, unfused, `src0->data % 8 == 0` so CDNA/Pascal untested configs cannot enable it). **Decision: routed-MoE only (`ids != nullptr`).** Rationale: the target is the routed-MoE block; dense IQ4_XS `MUL_MAT` then runs the stock path even at gate 1, which makes the dense guard a true zero-change control and removes dense-shape regression risk. If accepted, extending to dense is a separate measurement decision, not part of this patch.
4. `mmq.cuh`: pass `args.iq4xs_access` as a new `const bool iq4xs_access` kernel argument of `mul_mat_q` (`mmq.cuh:582-592`) and through `mul_mat_q_process_tile` (`mmq.cuh:456-463`); update the three launch sites in `launch_mul_mat_q_impl` (`1064-1070`, `1094-1100`, `1151-1157`). In the `kb0` loop (`mmq.cuh:494-495`), for
   `if constexpr (type == GGML_TYPE_IQ4_XS)` branch to the new loader when
   `iq4xs_access` is true, else keep the exact current `load_tiles(...)` call.
   Staging base pointer: `reinterpret_cast<char*>(tile_x + I*sram_stride)`
   (after the `tile_x` region in the same dynamic shared allocation; no overlap
   with `tile_x`/`tile_y`/ids).
5. `mmq.cuh` `launch_mul_mat_q_impl` (`mmq.cuh:1031`): allocate
   `nbytes_shared = mmq_get_nbytes_shared(config, cc) + (type == GGML_TYPE_IQ4_XS && args.iq4xs_access ? config.I * (int)sizeof(block_iq4_xs) : 0)`. Gate-off allocation is exactly 22,080 B as today; `CUDA_SET_SHARED_MEMORY_LIMIT` uses the same value (all three sites).
6. `mmq-load-tiles.cuh` (after `ggml_cuda_mmq_load_tiles_iq4_xs`,
   lines 1474-1539): add
   `ggml_cuda_mmq_load_tiles_iq4_xs_coalesced<type, J, fallback, has_fusion>(x, x_gate, x_tile, x_stage, kbx0, i_max, stride)`
   implementing the staging sweep + LDS unpack above. It must handle
   `fallback=true` by clamping the staged source row to `i_max` exactly as the
   old loop does (both loops already use `min(i, i_max)`), so the op test's
   fallback cases remain correct. `x_qs`/`x_df` addresses and the `sram_stride`
   layout are unchanged.
7. No change to `mmq-vec-dot.cuh`, `quantize-types.cuh`, `block_iq4_xs`, the
   selector/config table, or `ggml-cuda.cu`. No kernel name change (same
   `mul_mat_q<IQ4_XS, J, ...>` template; trace only shows the kernel name, so
   the gate-off/on distinction is established by op perf + gate env, not name).

Compile-time note: `if constexpr (type == GGML_TYPE_IQ4_XS)` keeps the new
loader out of every non-IQ4_XS instantiation; IQ4_XS J=16/32/... fallback/
tiling instantiations still compile it, a modest add (one loader, no new
kernel template parameter).

## Expected gain

Arithmetic from the profile, not the inventory:

- Op-level expectation: per thread per `kb0` block, global load instructions
  drop from ~28 (16×4 B `qs` + 4×{1 half `d` + 2 byte scales}, with 8-lane
  redundancy on `d`) to ~9 (`uint2`), and the 16-iteration row-pointer walk
  becomes a 9-wave linear index; global bytes requested are already ~8,700 B
  per 64-row tile and stay the same (staging adds the scales into the same
  sweep). If the loader's issue/latency is a significant fraction of the
  kernel, the kernel can approach the `vec_dot`/LDS floor; the theoretical
  ceiling is the full 0.48 → 0.16 ms/token, but this plan does **not** assume
  that fraction — the op-level gate decides.
- E2e ceiling: 0.48 − 0.16 = **0.32 ms/token of 3.375 = +10.5 %** (296.3 →
  ~327 t/s) if the access pattern is wholly binding. The accept bar is only
  **≥2 %** (≥0.068 ms/token, ~14 % of the expert block), i.e. a visibly
  binding access cost.
- If the op-level result is <1.5×, the loader is not the binding cost:
  **stop at this pre-gate; do not build an e2e arm, do not proceed to
  model-file repack (b)/(c).**

## Test matrix

`TEST=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
(implementer adds the gate, builds the normal `build/`; one binary, both gate
values). Run under `tuned-adm active = gpu-first`, no busy jobs, `-r 5` for
e2e, ROCm0, q8_0 KV. `run.py op`/`p`/`b` as in `bench/README.md`.

### Pre-gate — op-level, no model load (`MUL_MAT_ID`, ncols 16 decisive)

The existing shape `type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0`
gives `ncols = ceil(128*4/32) = 16`, J=16/I=64/128t. Three rotated rounds
(1: ctl→acc, 2: acc→ctl, 3: ctl→acc); record `us/run` from `summary.tsv`.
Control is gate 0, access is gate 1 on the **same** binary:

```bash
CASE16="type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=128,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0"
# round 1
bench/run.py op iter15-s3-op-n16-ctl-r1 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-n16-acc-r1 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
# round 2 (reversed order)
bench/run.py op iter15-s3-op-n16-acc-r2 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py op iter15-s3-op-n16-ctl-r2 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
# round 3
bench/run.py op iter15-s3-op-n16-ctl-r3 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-n16-acc-r3 $TEST/test-backend-ops MUL_MAT_ID --case "$CASE16" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

Guards (same command shape; ncols 32 is `n=256`, ncols 64 is `n=512`; the
gate is J=16/I=64-scoped, so these must be ~1.0× and dense must be exactly
child-of-gate-0 because `ids == nullptr`):

```bash
CASE32="type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=256,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0"
CASE64="type_a=iq4_xs,type_b=f32,n_mats=32,n_used=4,b=0,m=1792,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0"
bench/run.py op iter15-s3-op-n32-ctl $TEST/test-backend-ops MUL_MAT_ID --case "$CASE32" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-n32-acc $TEST/test-backend-ops MUL_MAT_ID --case "$CASE32" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py op iter15-s3-op-n64-ctl $TEST/test-backend-ops MUL_MAT_ID --case "$CASE64" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-n64-acc $TEST/test-backend-ops MUL_MAT_ID --case "$CASE64" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
# existing dense IQ4_XS case (tests/test-backend-ops.cpp:14889-14891): m=2048 fallback=false, n=1 -> J=16/I=64; filters the single perf row
bench/run.py op iter15-s3-op-dense-ctl $TEST/test-backend-ops MUL_MAT --case "type_a=iq4_xs,type_b=f32,m=2048,n=1,k=2048" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-dense-acc $TEST/test-backend-ops MUL_MAT --case "type_a=iq4_xs,type_b=f32,m=2048,n=1,k=2048" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

Correctness (both gate states; the path must be bit-identical math — `--test`
checks NMSE vs CPU, plus the PPL equality below):

```bash
bench/run.py op iter15-s3-op-test-g0 $TEST/test-backend-ops MUL_MAT_ID --test --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py op iter15-s3-op-test-g1 $TEST/test-backend-ops MUL_MAT_ID --test --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py op iter15-s3-op-test-dense-g1 $TEST/test-backend-ops MUL_MAT --test --case "type_a=iq4_xs" --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1  # 72 IQ4_XS rows, not the full dense list
```

Trace confirmation (16K max depth for `run.py p`; parse the CSV only after the
trace finishes; one trace at a time):

```bash
bench/run.py p iter15-s3-tr-512-g0 $TEST/llama-bench 16384 --pp 2048 --ub 512 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py p iter15-s3-tr-512-g1 $TEST/llama-bench 16384 --pp 2048 --ub 512 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

Filter `results/runs/<tag>/trace-pp2048@d16384_kernel_trace.csv` for
`mul_mat_q<(ggml_type)23, 16` (and confirm `<(ggml_type)23, 32`/`64` absent at
`-ub 512`). Expect: same call count (3120 per trace at 16K), same WG 32/4/1,
`Scratch_Size=0`, **VGPR not materially above 176** (record exact number; the added
`bool` kernel arg changes the demangled trace name suffix to `..., ggml_type, bool)`;
the substring filter still matches; do not compare exact names to the old CSV;
spills or a jump toward 248 falsifies the register-pressure premise), and
**lower per-call ms under gate 1** (the op delta must correspond). Dynamic LDS
is not in the CSV: compute 22,080 B (gate 0) vs 30,784 B (gate 1) from the
config; there is no occupancy column in the CSV: check VGPR/Scratch + the computed
30,784 B (2 x 30,784 = 61,568 <= 65,536 so 2 blocks/CU fits) + per-call ms
lower (a silent occupancy drop would show as per-call regression, not gain). Also check that the `mul_mat_q<IQ4_XS, 16>` grid is
unchanged and no other kernel count changes.

### E2e — only after the pre-gate passes

16K and 64K at `--ub 512`, `-r 5`, `pp2048`, same binary gate 0/1 in **both
orders** (`-f`/`-r` tags), then decode guard, then depth matrix if accepted.
Start from a clean tree after the pre-gate; use the current `bb24a6211` build
as the same-binary control (gate 0):

```bash
# 16K forward (reverse this list with -r tags after the forward set)
bench/run.py b abs iter15-s3-16k-g0-f $TEST/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py b abs iter15-s3-16k-g1-f $TEST/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
# 16K reverse (both orders)
bench/run.py b abs iter15-s3-16k-g1-r $TEST/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py b abs iter15-s3-16k-g0-r $TEST/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
# 64K same four
bench/run.py b abs iter15-s3-64k-g0-f $TEST/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py b abs iter15-s3-64k-g1-f $TEST/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py b abs iter15-s3-64k-g1-r $TEST/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py b abs iter15-s3-64k-g0-r $TEST/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
# decode guard (must not touch tg128)
bench/run.py b abs iter15-s3-tg16-g0 $TEST/llama-bench 16384 --pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py b abs iter15-s3-tg16-g1 $TEST/llama-bench 16384 --pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

Bit-identical PPL **that exercises the J=16/I=64 routed-MoE path**: at
`--ub 512`, every prefill step has `ncols=16` → J=16/I=64, so
`--ctx 2048 --chunks 1 --ub 512` (q8_0 KV) runs the changed loader in every
expert matmul. Both gate states must report **identical final and per-chunk
digits** (this is an equality gate, not a KLD floor; no `-c 512 --chunks 4` is
needed, though it also exercises J=16 and may be run as a second check):

```bash
bench/run.py ppl iter15-s3-ppl-u512-g0 $TEST/llama-perplexity --ctx 2048 --chunks 1 --ub 512 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py ppl iter15-s3-ppl-u512-g1 $TEST/llama-perplexity --ctx 2048 --chunks 1 --ub 512 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
```

If accepted, finish the full `pp2048` depth matrix at `--ub 512` for both
gates, both orders, `-r 5`: depth 0 and depth 131072 (16K/64K already done;
128K is ~10–15 min/arm, no trace at 128K):

```bash
bench/run.py b abs iter15-s3-0-g0-f    $TEST/llama-bench 0      --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py b abs iter15-s3-0-g1-f    $TEST/llama-bench 0      --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
bench/run.py b abs iter15-s3-128k-g0-f $TEST/llama-bench 131072 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=0
bench/run.py b abs iter15-s3-128k-g1-f $TEST/llama-bench 131072 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMQ_IQ4XS_ACCESS=1
# reverse both pairs with -r tags
```

Reference to compare against: the same-binary gate-0 arm in the same session
(and the shipped `bb24a6211` 296.3 t/s @16K / ~265.9 t/s @64K as sanity, not
as the gate). Report per-arm mean ± sd and the sclk max; never a cross-session
delta.

## Accept criteria

- **Pre-gate (decisive):** median `us/run` of the 3 rotated `ncols=16`
  control/access pairs must show **≥1.5× speedup** for gate 1 (task bar;
  per-round direction and median; a raw ratio below 1.5× = stop). **Below
  1.5×: prefill is done at `-ub 512`** — do not proceed to e2e or to (b)/(c)
  model repack.
- **Guards:** ncols 32 and ncols 64 op ratios within ±2 % of control (the gate
  is J=16-scoped, so they should be ~1.00×; any regression is a failed arm);
  dense `MUL_MAT` gate 1 identical to gate 0 (scope is `ids != nullptr`).
- **Correctness:** `test-backend-ops MUL_MAT_ID --test` passes both gate states
  (and dense `MUL_MAT --test` gate 1); PPL `--ctx 2048 --chunks 1 --ub 512`
  q8_0 is **digit-identical** between gate 0 and gate 1 (expected bit-exact,
  no KLD floor). Any differing digit rejects the change.
- **E2e (only if pre-gate passes):** ≥**2 %** e2e prefill win at 16K `pp2048
  -ub 512` (≥302.2 t/s if control = 296.3) in **both order-reversed rounds**,
  same direction (positive) at 64K; no decode loss (`tg128@16K` within ±1 %);
  full 0/64K/128K matrix consistent if accepted. Gate-off path must reproduce
  the control (null gate-off/on check is the same-binary g0 arm).
- **Trace:** same kernel call counts; `Scratch_Size=0`; VGPR not materially
  above 176; per-call ms lower on gate 1; occupancy 2 preserved from the
  30,784 B LDS (a silent occupancy drop is a failed arm, not a win).
- **If accepted, workflow:** add as **patch 10** in the series / manifest /
  STACK workflow (new `patches/hip-mmq-iq4xs-access-rnd*.patch`, one
  `patches/manifest.tsv` row with `no-pr` + note, `STACK.md` entry with gate
  `GGML_CUDA_MMQ_IQ4XS_ACCESS` default off and "ours" attribution, plus
  `BENCHMARKS.md`/README/HANDOFF update in the same session per AGENTS rule
  9). It **stays a gate-off patch** (default 0, byte-identical current path);
  flipping the default on is a separate decision after a full-suite/review. No
  upstream PR is opened by this iteration (add the `no-pr` justification; the
  mechanism is generic and could later be proposed as an RDNA3.5-gated MR
  after it ships, pending a second part).

## Risks and falsifiers

1. **Access pattern is not binding.** The 136-B-per-row gather has no
   cross-row coalescing room; if the kernel is `vec_dot`/LDS-store bound, the
   ~3× reduction in global load instructions may barely move time.
   **Falsifier:** pre-gate <1.5× (then stop — do not repack the model file).
2. **LDS / occupancy pressure.** +8,704 B takes the kernel from 22,080 to
   30,784 B; two blocks/CU is 61,568 B, only ~4 KiB under the 64 KiB/CU budget.
   If the driver/hardware charges more (or occupancy computes differently),
   occupancy 2→1 could cost more than the load gain. **Falsifier:** trace shows
   occupancy drop or VGPR spike; the fallback is the 144-B-pitch/half-slice
   variant (not a new mechanism), and if that fails, reject.
3. **Bank conflicts / LDS latency.** The unpack reads are 4-B contiguous across
   32 lanes (no conflicts); the scale loop reads 2/4-B with 8-lane broadcast,
   row pitch 8 B mod 128. If LDS bank conflicts or extra `__syncwarp` cost
   dominate, per-call time will not improve. **Falsifier:** op-level <1.5× or
   trace per-call regression despite lower global load count.
4. **Correctness.** Any indexing/fallback/fusion error breaks bit-identity.
   **Falsifier:** `MUL_MAT_ID --test` failure or any PPL digit change; both
   reject immediately. The route is designed to avoid it: same helper
   `ggml_cuda_mmq_x_row`, same `min(i, i_max)` clamp, same table lookup and
   same K order.
5. **Register/VGPR and compile-time.** The staging sweep needs a few index/
   pointer registers and a second code path in the J=16/32/... IQ4_XS
   instantiations; if VGPR approaches 248 or spills appear, the 176-VGPR
   advantage is lost; if compile time grows materially, the `if constexpr`
   gate must keep it to IQ4_XS only. **Falsifier:** trace `Scratch_Size != 0`
   or VGPR materially >176.
6. **Gate-off path identity.** Host must allocate exactly 22,080 B when the
   gate is off; any extra LDS or changed selector/args would invalidate the
   control. **Falsifier:** gate-0 op timestamp differs from a stock rebuild,
   or trace shows changed launch geometry.
7. **Other IQ4_XS shapes.** Dense `MUL_MAT` is deliberately out of scope
   (`ids==nullptr` keeps the old loader); ncols 32/64 routed shapes are
   deliberately kept on the old loader by the J=16/I=64 + ≤32 KiB condition.
   **Falsifier:** any regression in the ncols 32/64 or dense guards.
8. **Measurement traps.** No build/compactor during measurement
   (`run.py` package-busy guard), `-r 5` for e2e, same-batch pairing, same KV
   q8_0, traces only ≤16K and parsed after completion, `gpu-first` profile,
   never touch the GPU from planner/implementer. `pp2048` headline, not
   `pp512`.

## Next if it fails

1. **Pre-gate <1.5× (or LDS/occupancy fails):** do not build e2e, do not ship
   a gate, and do not touch the model file with (b)/(c) load-time/on-disk
   repack. **Prefill is closed at `-ub 512`** — the remaining blocks have no
   ≥2 % single item (`CONCAT-TILE-2026-12-14.md` corrected attribution).
   Move to the overnight order: harness §7 (server-mode entry, `mmproj.py`
   `package_busy`, `run.py p` indexer fallback, `-r` default), then bench
   refresh §5 (both builds at `330962f16d`, 128K decode row).
2. **Pre-gate passes but e2e <2 % in either order:** reject the patch (keep
   default off; if kept as an experimental gate-off patch, record the null e2e
   and do not add to the series); record the op/e2e delta in
   `TUNING-EVIDENCE-iter15.md`; close prefill at `-ub 512` and move to §7/§5.
3. **Op passes, guards fail:** treat as a failed mechanism; narrow the scope
   only if the guard failure is clearly a guard/condition bug (J=16/I=64
   condition too broad), otherwise reject; do not improvise a second variant
   (the next step would be a new planner re-rank, not a patch).
4. **Q4_K down-projection or another block becomes the largest deficit after a
   win:** return to the planner for re-ranking; do not expand this patch to
   Q4_K or to model-file repack inside iter15.
