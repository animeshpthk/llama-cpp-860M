# TUNING-PLAN — iter31

Status: **planned, GPU not yet run.** Active checklist item
`q4-mulmat-ubatch` (medium/ongoing). This iteration is narrowed to **one
mechanism**: decide whether the measured Q4_0 `mul_mat_q` ubatch/grid-X
penalty is a real, generic, exact dense-MMQ scheduling/grid effect, and only
if a source-grounded candidate clears a pre-registered exact bar, propose the
dense row-innermost grid-order arm as a default-off probe. No production
patch is planned before Stage-0. No approximate work reduction, model/layer/
shape hardcoding, precision change, or new compute path is allowed.

Baseline source worktree `/var/home/fine/gitclones/igpu-build` HEAD
`d830ee1d3` (upstream `075e6c75d9` + 6 patches) and binaries in
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` are untouched by
this plan.

## Target

**Gemma-4 E4B Q4_0 dense `mul_mat_q<GGML_TYPE_Q4_0, J=128, fallback=false,
GGML_PREC_Q8, false, ...>` on HIP/gfx1152: whether the 4.9–5.2 % per-2048-token
slowdown from `-ub 256` to `-ub 2048` is a fixable generic scheduling/grid/L2
effect or a falsified hypothesis.**

Measured evidence from the existing profile/trace set:

- `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md` (Gemma-4 E4B QAT
  Q4_K_XL, q8_0 KV, shipped gates, production `-ub 512`, pp2048):
  total `2122.3 ms` at d0; `mul_mat_q<Q4_0,128,...>` `1562.7 ms = 73.6 %`
  (868 calls per 2048 tokens), flat across depth (`1574.9 ms` at 128K).
  `quantize_mmq_q8_1` is only `73–78 ms` (3.4 %), so the target is the MMQ
  kernel body/launch, not activation quantization.
- `bench/results/GEMMA4-SWA-UB-2026-12-16.md` (d0 pp2048 `-r 3`, q8_0 KV,
  same model):
  `-ub 256 / 512 / 2048`: Q4_0 total `1533.5 / 1565.0 / 1612.5 ms` per 2048
  tokens (`+2.1 % / +5.2 %`), llama-bench `957.09 / 940.87 / 906.28 t/s`,
  total `2099.0 / 2146.3 / 2203.9 ms`.
- `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md` trace check: same kernel,
  same VGPR 232, WG 32, same per-ubatch call count scaling; calls
  `6944 / 3472 / 868` over four 2048-token reps (1736/868/217 per 2048
  batch); selected per-call time `2.164 / 4.436 / 18.308 ms` (superlinear:
  2× tokens → 2.05× time; 8× → 8.46×). The report labels grid X as
  `64 / 128 / 512`, which is `32 × ntj` (workgroup-x 32 times the column-tile
  count), not `gridDim.x`; source-derived grid is below.
- `MODEL-ISA-AUDIT-2026-12-19.md` / `RDNA35-ISA-ROOFLINE-2026-12-18.md`:
  `mul_mat_q<Q4_0,128,...>` is spill-free (229 VGPR / 40 SGPR, 0 spills,
  0 B private, ~40.4 KiB dynamic LDS, 2,482 static instr, 32 WMMA). The
  audit already rules out spills; this is a scheduling/L2/grid question.
- Gemma-4 E4B model shapes (Gemma4 E4B GGUF/config: 42 layers, `n_embd`
  2560, MLP `intermediate_size` 10240, 8 Q / 2 KV heads, sliding
  `head_dim=256`, global `head_dim=512`; all linear weights Q4_0):
  dominant dense Q4_0 MUL_MATs are `ffn_gate/up`
  (`k=2560, m=10240`), `ffn_down` (`k=10240, m=2560`), global attention
  `attn_q` (`k=2560, m=4096`), `attn_output` (`k=4096, m=2560`), sliding
  `attn_q` (`k=2560, m=2048`), `attn_output` (`k=2048, m=2560`), and
  `attn_k/v` (`m=512` sliding / `m=1024` global, `k=2560`).

### Current Q4_0 `mul_mat_q` path in baseline source (re-derived)

These are the actual conditions the arm must be written against; Tier 0 must
re-verify in the worktree before any build:

- `ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh`
  `ggml_cuda_mmq_get_config_rdna3_5()`: every Q4_0 `CASE` has
  **`stream_k=false`**. For `J=128, fallback=false` the selected row is
  `CASE(GGML_TYPE_Q4_0, 128, 2, 64, 128, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0,
  MMQ_ITER_K, false, false)` (`nthreads=128`, occupancy target 2, `I=64`,
  `J=128`, `K_vram=256`, `stream_k=false`). `fallback=true` J=128 is
  `nthreads=128, occ=2, I=64, J=128, stream_k=false, fallback=true`.
- `ggml/src/ggml-cuda/mmq.cu`
  `ggml_cuda_mmq_get_J_best()` walks `J=8..128` and keeps the smallest
  `ceil(ncols/J)`: for dense `ne11 = 256 / 512 / 1024 / 2048` this selects
  **J=128** in every case (`ntj = 2 / 4 / 8 / 16`; Q4_0 has J=128 config for
  both fallback values). `ggml_cuda_mul_mat_q()` sets
  `fallback = ggml_cuda_mmq_needs_fallback(ne01)` (false for the E4B shapes,
  whose `m` is divisible by 64), computes `ntj = ceil(ne1/J_best)`,
  quantizes src1 with `quantize_mmq_q8_1_cuda`, builds `mmq_args`, and calls
  `mul_mat_q_case<Q4_0, GGML_PREC_Q8>`. On RDNA3.5 Q4_0,
  `ggml_cuda_should_use_mmq()` returns true through the `amd_wmma_available`
  RDNA3 branch default case; Q4_0 has no `ne11` cutoff (unlike Q6_K).
- `ggml/src/ggml-cuda/mmq.cuh`, `launch_mul_mat_q_impl()`:
  `config = ggml_cuda_mmq_get_config(type,J,fallback,cc,prec_src1)`;
  `I_dst = has_fusion ? config.I/2 : config.I`; `nti = ceil(nrows_x/I_dst)`;
  `ntzw = nchannels_y * nsamples_y`. Under `GGML_USE_HIP`,
  `rows_innermost = (args.ids_dst != nullptr)`, i.e. **only MoE uses
  row-tiles-innermost**; dense uses
  `block_nums_xy_tiling = dim3(args.ntj, nti, ntzw)` = column tiles in
  `gridDim.x`. Because `config.stream_k == false`, the kernel takes the
  native tiling branch (`if (has_fusion || force_tiling || !stream_k)`):
  for dense HIP, `jt = blockIdx.x`, `it = blockIdx.y`. Thus for the E4B
  dense Q4_0 cases, **gridDim.x = ntj = ceil(n_tokens/128) = 2/4/8/16 and
  gridDim.y = nti = ceil(m/64)** (e.g. `nti=160` for `m=10240`, `40` for
  `m=2560`, `64` for `m=4096`, `32` for `m=2048`), block = 128 threads
  (WG 32×4, 4 warps). The trace doc's `grid X 64/128/512` is consistent with
  `32×ntj` (global work-item x or workgroup-x product), not block count;
  Tier 0 reconciles the raw CSV columns before quoting "grid X".
- `mul_mat_q()` template uses `MMQ_ITER_ORDER_IWZJ` (default); the alternative
  `MMQ_ITER_ORDER_JIWZ` is guarded by
  `#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10` and emits `NO_DEVICE_CODE` on AMD,
  so iter-order is **not** an existing AMD arm. Stream-K is compiled on
  other architectures (`ggml-cuda` configs on CDNA/Ampere set
  `stream_k=true`) but **all RDNA3.5 Q4_0 rows set it false**, so stream-K is
  not an existing RDNA3.5 path; forcing it would require a config-row/kernel
  change plus fixup allocation and is out of scope.

## Prior art

Checked at planning time against upstream PR/issue search, merged history
(links + diffs/patches read), and `halo-box/strix-llama.cpp` README/commits/
PRs. Upstream baseline is `075e6c75d9`; the 6 carried patches (per
`bench/docs/STACK.md`) touch `dsv4-hc.cu`, `fusion.cu`,
`gated-delta-net*.cu*`, `fattn.cu`, `mmvq*.cu*`, and `getrows/llama` files —
**none touches `mmq.cu`, `mmq.cuh`, `mmq-config.cuh` or
`mmq-config-rdna3-5.cuh`**, so the upstream source above is the baseline
source for this path. Tier 0 still re-checks this and ancestry with
`git merge-base --is-ancestor`.

1. **PR #32344, merged `05db09a4d3c3c1caa7cda31f98eca6ae28d92eb5`** —
   https://github.com/ggml-org/llama.cpp/pull/32344 — “ggml-cuda: fix MoE
   regression on HIP with #29948”, fixing issue #31599. Source/diff read:
   on `GGML_USE_HIP` it sets `rows_innermost = args.ids_dst != nullptr`
   (MoE only; dense keeps column-innermost) and maps `jt/it` from
   `blockIdx.y/x` when `ids_dst`. Reported gfx906 gains `+2.3–6.1 %`
   (gpt-oss-20b/Qwen3.5-35B-A3B pp512/pp4096), **gfx1150 report in #31599
   +6–10 % pp512/pp4096** (Qwen3.6-35B-A3B UD-Q4_K_XL, 3–6 % pp4096,
   tg128 unchanged), dense control Qwen3-14B Q8_K_XL `-0.1 to -0.2 %`
   (column-innermost preserved for dense). **Already in baseline** (source
   shows the exact #32344 logic); this is the MoE half of the policy, not a
   new arm.
2. **`halo-box/strix-llama.cpp` commit
   `6db0c53885e17307099989a8622ff36a7d0cc09f`** (2026-11-15) —
   https://github.com/halo-box/strix-llama.cpp/commit/6db0c53885e17307099989a8622ff36a7d0cc09f
   — “ggml-hip : MMQ tiling keeps row tiles innermost”. It is **direct prior
   art for extending the same grid-order fix from MoE to all HIP dense
   MMQ**: a single `ggml_cuda_mmq_col_tiles_inner = false` under
   `GGML_USE_HIP` and swapped `jt/it`/grid dims. Measured on gfx1151:
   `mul_mat_q` at pp2048 (qwen35moe Q5_K) **206 vs 170 ms per run
   (column-innermost ~21 % slower, same VGPRs)**, pp2048 d0 **3.9 % slower**
   for column-innermost; llama-bench 3 alternating rounds: qwen35moe
   `3099 vs 3152 t/s` (`+1.7 %` row-innermost) and dense qwen3 8B
   `1324 vs 1329 t/s` (`+0.4 %`, near noise). **Adopt/test as the arm**,
   scoped narrowly to dense Q4_0 in this iteration (see Change); do not
   assume the 21 % MoE number transfers to dense Q4_0 E4B.
3. **Issue #31599** —
   https://github.com/ggml-org/llama.cpp/issues/31599 — “HIP/gfx906 MoE
   prompt processing 15–50 % slower since #29948”; dossier includes the
   gfx1010 duplicate and the gfx1150 (RDNA3.5) comment above. Documents
   the mechanism: #29948 made column tiles innermost for L2 reuse of `x` on
   NVIDIA, while on AMD row-tiles-innermost was much faster for MoE (work
   imbalance / L2). Dense was reported “unaffected” on gfx906; Qwen3.6
   dense before/after was slightly faster after #29948 on gfx906, so dense
   prior evidence is neutral-to-small, not strongly positive.
4. **PR #29948, merged `c49edf0963a76d5e78b2a7278c9bd5b71d26c84f`** —
   https://github.com/ggml-org/llama.cpp/pull/29948 — introduced the
   column-tiles-innermost plain tiling grid for L2 `x` reuse (plus NVIDIA
   gate/up MMQ fusion). In baseline; Tier 0 checks ancestry. Its fusion is
   NVIDIA-only on HIP; only the grid-order change affects our dense path.
5. **PR #28195, merged `4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9`** —
   https://github.com/ggml-org/llama.cpp/pull/28195 — RDNA3.5 64-row/128-
   thread MMQ tile selection for J=48..128 (`I=64`), measured +2–20 % on
   gfx1151 Q4_0/Q4_K/Q5_K; current baseline table already has Q4_0 J=128
   `128 threads, I=64` in both fallback rows. Adopted in base; no further
   row retune in this iteration.
6. **PR #28925, closed unmerged** —
   https://github.com/ggml-org/llama.cpp/pull/28925 — RDNA3.5 Q4_K tile
   retune (256/128 -> 128/64) pooled +1.55 % CI barely excluding zero; not
   Q4_0 and rejected as not robust. Confirms config-table retunes are
   already contested; not an arm here.
7. **Stream-K / iter-order prior art, not applicable on RDNA3.5:**
   - PR #32921, merged `...` — https://github.com/ggml-org/llama.cpp/pull/32921
     — stream-k column-tile order for GB10 `sm_121a` J=128 only; reports
     Q4_0 dense `n=512` +7.6–9.1 % on GB10. All RDNA3.5 Q4_0 configs have
     `stream_k=false`, and JIWZ is `GB10`-only (`NO_DEVICE_CODE` on AMD);
     **not portable / not an existing path**, do not emulate it here.
   - PR #32837, merged — https://github.com/ggml-org/llama.cpp/pull/32837 —
     CDNA1 no-stream-k recovered 1.3× on some models; RDNA3.5 already lacks
     stream-K, so nothing to port.
   - PR #33351, open — https://github.com/ggml-org/llama.cpp/pull/33351 —
     NVIDIA MoE `force_tiling`; dense RDNA3.5 is already tiled.
   - PR #34424/#35075/#… only test-split/other backends; no Q4_0 RDNA3.5
     scheduling fix.
8. **RDNA3.5 dispatch / crossover prior art already in base:** #18666
   (`d2ff4e23...`, RDNA3.5 MMQ thresholds; Q4_0 defaults to MMQ), #18537
   (`9689295...`, RDNA4 MMQ always faster), #32224
   (`8d19519...`, few-row WMMA MMQ for ≤16 cols, irrelevant at n≥256).
   Verify ancestry at Tier 0; none changes the J=128 dense path here.
9. **Other recent PRs checked and rejected:** #35247 (A100 cuBLAS vs MMQ at
   `ne11>=256`; NVIDIA-specific, not AMD; no exact AMD measurement);
   #34719 (fused gate/up MMQ writes q8_1 scratch, NVIDIA/Blackwell-focused,
   an approximation of work not relevant to exact grid scheduling); #33651
   (Vulkan cm1 MMQ magic bias on RDNA3 RADV, different backend);
   `halo-box/strix-llama.cpp` README/other commits: Q4_0_ROCMFP4_FAST,
   compact routed MoE tiles, MMVQ/MMQ crossover — no dense Q4_0 ubatch/grid
   fix beyond commit `6db0c538`.

**Verdict:** one concrete, source-grounded candidate arm exists — dense
row-innermost grid order on HIP (port/test of `6db0c538`, extending the
already-in-baseline #32344 MoE-only policy to dense Q4_0). No upstream open
PR or strix commit fixes Q4_0 dense ubatch sensitivity by another mechanism.
The first step is still a baseline diagnostic sweep to determine whether
the single-op Q4_0 kernel even reproduces the ubatch penalty before asking
whether the grid-order arm moves it.

## Change

**No production source change before Stage-0.** This iteration has two
bounded stages:

### Stage-0a — baseline single-op diagnostic (no production code)

Goal: measure whether isolated dense `MUL_MAT q4_0` has the same per-token
slowdown with `n_tokens` 256→2048, and whether it follows the tile-grid size
(`ntj`, total blocks) or work per launch.

- **Prefer the baseline binary** `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/test-backend-ops`
  only if Tier-0 inspection of
  `tests/test-backend-ops/gemm.cpp::add_perf_cases_gemm()` finds exact
  existing `q4_0` perf cases for all four `n=256/512/1024/2048` (and the
  chosen E4B shapes). If not — likely, because upstream perf cases are a
  small fixed list — build **one fresh probe worktree** containing both
  the **test-only fixture** and the default-off Stage-0b grid-order arm, so
  gate 0 is baseline-equivalent for Stage-0a and gate 1 is ready without a
  second rebuild if D1 triggers:
  - Worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter31`,
    branch `iter31-q4-dense-grid`, created from
    `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`. Never modify
    `igpu-build` or `build-igpu/bin`.
  - Add a removable `test_mul_mat` subclass/fixture in
    `tests/test-backend-ops/gemm.cpp` (or the current split location) whose
    `vars()` appends a unique, regex-safe tag `iter31_tag=<N>`; register
    perf cases for the exact Q4_0 shapes below in `add_perf_cases_gemm()`
    and at least eval siblings in `add_eval_cases_gemm()` (choose small
    equivalent `m=128/129/k=256` shapes for eval speed, with `n=256/300/
    512/1024/2048` and one fallback `m=129` control; do not substitute
    `n<256` for the perf cases). The probe arm in the same worktree is
    default-off (`GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` unset/`0`), so
    Stage-0a measures exact baseline behavior through `gate=0`; no source
    arm is required if the baseline binary already has all perf cases and
    Stage-0a returns D2.
  - Theme: Q4_0 `type_b=f32`, contiguous 2D, `bs=[1,1], nr=[1,1],
    per=[0,1,2,3]`, `k_v=0, o=1, src_overlap=0, m_v=0, pad=0, offset_a=0,
    scale_gran=0, scale_view=0` (verify the exact printed
    `MUL_MAT(type_a=q4_0,...)` row for 075e6c75d9 before timing; the
    `vars()` fields in this split differ from older `v=0` rows).
  - Shapes (Gemma-4 E4B Q4_0 weight shapes; at least FFN up/down are
    decisive, attention Q is guard):
    1. `m=10240, k=2560` (ffn_gate/up; `nti=160`)
    2. `m=2560, k=10240` (ffn_down; `nti=40`)
    3. `m=4096, k=2560` (global attn q; `nti=64`) — guard/confirmation
    For each shape, `n=256, 512, 1024, 2048`.
  - Stage-0a uses `gate=0` only (probe binary with env unset/`0`, or
    baseline binary). Exact per-tag invocation pattern:
    `bench/run.py op iter31-s0a-<shape>-n<N>-o<K> "$B/test-backend-ops" MUL_MAT --dev ROCm0 --case "iter31_tag=<N>" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1`
    (unique tag per N/order; verify one printed row per run, `us/run`, and
    `TFLOPS`). Use interleaved N order `256,512,1024,2048,2048,1024,512,256`
    per shape; add one more reversed cycle if controls/CI drift >1 %.
    `run.py op` perf rows do not record env/sclk; keep a manifest per tag
    and record sampled sysfs sclk if available; no busy CPU/GPU jobs.
  - **Stage-0a decision rules (pre-registered):**
    Compute per-token `us/N`, effective TF/s (`2*m*n*k/us/1e6`), and the
    `N=2048/N=256` per-token ratio on both FFN shapes in both directions.
    * **D1 — isolated op effect confirmed:** both FFN shapes show
      `N=2048` per-token time ≥ **1.5 %** worse than `N=256` in the same
      direction in both interleaved blocks (or paired mean ≥1.5 % with CI
      <0.5× effect), and `N=512` is ≥0.8 % worse than `N=256` (matching the
      trace direction). Then proceed to Stage-0b (grid-order arm). If
      `N=2048` is faster or the spread is ≤1.5 % in both shapes, go to D2.
    * **D2 — not reproduced at op level:** per-token spread across
      `256..2048` is ≤1.5 % or direction is opposite/inconsistent. **Stop
      with no production code/arm**: the trace's Q4_0 total delta is then
      attributed to cross-layer/L2 state (or a measurement/trace artifact),
      not a single-op grid/work ubatch defect. Record evidence, mark
      hypothesis falsified, re-rank. Near the 1.5 % boundary, run one extra
      interleaved cycle; if still within ±1 %, take D2.
    * A "loss follows grid X or work per launch" split is tested by
      comparing the two FFN shapes at the same N (same ntj=2/4/8/16, different
      nti=160 vs 40; if the per-token penalty scales with ntj and not nti,
      grid/L2 ordering is implicated; if it appears equally at fixed N across
      m, block/tail or work-per-launch is implicated). Record both.

### Stage-0b — candidate arm A: dense row-innermost grid order (only if D1)

This is a default-off, exact scheduling probe, porting the `6db0c538`
mechanism to dense Q4_0 while preserving the off path. It is a scheduling
variant of the existing MMQ tiling kernel; **no new arithmetic, no new
tile/split-K/reduction**. If the probe worktree was built for Stage-0a, this
arm is built in the same worktree/binary and measured only after D1; if the
baseline binary covered Stage-0a, create the worktree now.

- **Worktree/branch:** fresh probe worktree
  `/var/home/fine/llama-swap/bench/direct/src/llama-iter31`, branch
  `iter31-q4-dense-grid`, based on `d830ee1d3`.
- **Env gate:** cached host-only env `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER`,
  default unset/`0` = exact baseline; `1` = enable eligible dense row-innermost
  arm; invalid value warns once and behaves off (style of
  `GGML_CUDA_MMQ_PREC`/`GGML_CUDA_FA_RDNA35_D128_CFG`).
- **Files (probe only):**
  - `ggml/src/ggml-cuda/mmq.cuh`:
    - The tiling kernel needs to know the grid mapping without perturbing
      the off-path kernel codegen. Implement either (a) a new template
      parameter `bool dense_rowinnermost` on `mul_mat_q` /
      `mul_mat_q_process_tile`? **Do not add a runtime branch to the existing
      hot kernel** (HANDOFF trap: default-off runtime branches can change
      codegen even when off). Preferred minimal probe: add a compile-time
      template variant used only by the gate, instantiating it **only for
      Q4_0 J=128** (and only `fallback=false` if sufficient for the matrix;
      add `fallback=true` only if Tier 0 finds an eligible correctness shape
      requires it), leaving the existing
      `mul_mat_q<Q4_0,128,false,Q8,false,...>` symbol/codegen untouched.
      In that variant, tiling mapping is `jt=blockIdx.y`, `it=blockIdx.x`
      (row tiles innermost, `gridDim.x=nti`, `gridDim.y=ntj`) by
      mirroring strix `6db0c538`/`#32344`; no other arithmetic changes.
    - `launch_mul_mat_q_impl()` / `mul_mat_q_case()` dispatch: under the
      env gate and eligibility, choose
      `block_nums_xy_tiling = dim3(nti, args.ntj, ntzw)` (rows innermost)
      and launch the row-innermost variant; otherwise the exact baseline
      branch (`dim3(args.ntj, nti, ntzw)`, existing symbol) is selected.
      Add the appropriate `gridDim.y` assert (`args.ntj <= 65535` for the
      kept-rows mapping).
    - **Eligibility (generic, no model/layer/shape constants):** only
      `GGML_USE_HIP`; RDNA3.5 predicate (`GGML_CUDA_CC_IS_RDNA3_5(cc)` or
      the tree's actual gfx115x predicate); `src0->type == GGML_TYPE_Q4_0`;
      dense `args.ids_dst == nullptr`; `!has_fusion`; `J == 128`;
      `!config.stream_k`; `fallback == false` (unless expanded); non-eligible
      calls (MoE/MUL_MAT_ID, Q4_K/Q8_0/other types, other J, fallback,
      stream-K, non-RDNA3.5) execute exact baseline. No model names, no layer
      or m/k constants.
  - `ggml/src/ggml-cuda/mmq.cu`: only the cached env parser/helper if kept
    there; no change to `get_J_best`, `should_use_mmq`, dispatch thresholds,
    quantization, or args for gate off.
  - Do not modify `mmq-config*.cuh` config tables, `mmq-load-tiles.cuh`,
    `mmq-vec-dot.cuh`, `quantize*`, or any other file.
- **Off-path contract:** gate unset/0 must be byte-identical in behavior and
  preserve every baseline device object’s existing kernel metadata and
  disassembly; the new gate-on variant may add only the scoped kernel
  symbol(s) in the Q4_0 instance object. Any changed existing kernel
  metadata/disassembly, unintended new instantiation, or object/codegen
  drift is a Tier-0 stop/replan.
- **Tier 0 static/codegen proof (implementer + reviewer, no GPU timing):**
  - Worktree from `d830ee1d3`; verify ancestry in that worktree:
    `git merge-base --is-ancestor 05db09a4d3c3c1caa7cda31f98eca6ae28d92eb5 HEAD` (#32344),
    `... c49edf0963a76d5e78b2a7278c9bd5b71d26c84f HEAD` (#29948),
    `... 4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9 HEAD` (#28195),
    `... d2ff4e23acd0724b44e0af72fd7e37fed4c1a6a6 HEAD` (#18666),
    `... 968929528c6a05e10249366fbe5f0330ad9af678 HEAD` (#18537),
    `... 8d19519d4a956485a4bc8b513d724b735ca7546e HEAD` (#32224).
    If any claimed-present check is false or source differs from the
    conditions above, stop and return to planner.
  - Inspect baseline `tests/test-backend-ops/gemm.cpp` perf/eval lists and
    record exact existing `q4_0` rows; add the removable fixture as above.
  - Build canonical dual Vulkan+HIP via `bench/build_igpu.sh` in `steambox`
    (`SKIP_DEVICE_CHECK=1`, `JOBS=nproc`; e.g. `SRC=<worktree> BUILD=/tmp/opencode/iter31-build
    OUT=/tmp/opencode/iter31-dist`); report rc, object count, binary SHA-256.
  - Compare all baseline device objects/kernels (same method as iter29/30):
    object set/count equal (174/174 or current), every existing object's
    kernel metadata (VGPR/SGPR/spills/private/LDS/static instr/WMMA) and
    normalized `.text` identical, controlled `-fmacro-prefix-map` proof for
    any path-string artifacts, `non_path_disasm_diffs=0`; the only new symbol
    is the gate-on Q4_0 dense variant in `mmq-instance-q4_0.cu.o`. Record
    candidate SHA and target kernel metadata (expect 229 VGPR/40 SGPR, 0
    spills, 0 B private, same LDS/instr count as baseline if only grid
    mapping changes; any VGPR/spill/LDS change is a review stop).
  - Verify gate parsing default/off/invalid warning-once semantics and that
    gate-off launches the exact baseline grid/symbol for an op smoke.

## Expected gain

Arithmetic from the measured profile, not the inventory:

- At production `-ub 512`, Q4_0 MMQ is `1565.0 ms / 2146.3 ms = 72.9 %`
  of d0 prefill (profile `1562.7 / 2122.3 = 73.6 %`); at 16K it is
  `1589.1 / 3534.4 = 45.0 %`, at 64K `1574.6 / 7453.6 = 21.1 %`.
- Maximum recovery if the only effect is restoring the `-ub 256` Q4_0 rate:
  - production ub512: `1 - 1533.5/1565.0 = 2.01 %` of Q4_0 →
    **≤1.47 % e2e at d0** (`31.5/2146.3`), below the +2 % bar;
  - ub2048: `1 - 1533.5/1612.5 = 5.15 %` → **≤3.58 % of total** at ub2048;
  - at 16K, the same 2 % Q4_0 recovery is only `~0.9 %` e2e.
- Therefore, for a production patch to clear the project **≥ +2 % d0 e2e**
  bar at `-ub 512`, the arm must deliver an **absolute** Q4_0 op speedup
  `r ≥ 1.028×` at n=512 (solve `0.736*(1 - 1/r) ≥ 0.02`), not merely recover
  the 2 % ub512-vs-ub256 delta. At r=1.03: `+2.2 %` d0, `+1.3 %` 16K,
  `+0.6 %` 64K; at r=1.08: `+5.5 %` d0, `+3.3 %` 16K, `+1.6 %` 64K.
- The prior-art direction is **bimodal**: strix measured 21 % Q5_K MoE
  `mul_mat_q` time improvement from row-innermost on gfx1151, but dense
  qwen3 8B only +0.4 % e2e (near noise); #32344's dense control was -0.2 %
  when column-innermost was kept. A dense Q4_0 E4B shape has a much larger
  `m` (`nti` 40–160) and y-tile working set than qwen3's single case, so a
  larger effect is plausible but not assumed. Confidence: low-to-moderate;
  Stage-0a/0b are designed to reject cheaply if falsified.
- **Pre-registered Stage-0 bar (see Accept criteria):** because a pure
  ubatch recovery has a measured 1.051× ceiling on the aggregate Q4_0 time
  and cannot clear d0 e2e, we use the arithmetic op bar **≥1.03× faster
  at production n=512 on both decisive E4B FFN op shapes** (the exact op
  speedup needed to clear +2 % d0 e2e at 73.6 % share), plus reduction of
  the n=2048/n=256 penalty to ≤1 % and no n=256 regression; the nominal
  ≥1.08× general-op bar is noted as the standard target for a general
  speedup claim, but is not applied to a ubatch-only recovery whose ceiling
  is 1.051×. No below-bar exception is pre-registered.

## Test matrix

All GPU work: **tester subagent only** (one GPU owner), `bench/run.py` only,
`gpu-first` active (`tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), `MemoryMax=27G`/
`MemorySwapMax=0` enforced by `run.py`, no build/compiler/quantizer/CPU-heavy
job during any arm, no `BENCH_ALLOW_BUSY`, no stale GPU process. Record
binary SHA, sclk mean/max where available, exit status, raw tags under
`$BENCH_ROOT/results/runs/iter31-*`. `run.py op` perf rows have no env/sclk
in `summary.tsv`; use unique tags for every shape/N/order/gate and keep a
manifest. Gate held fixed on op arms:
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (do not add dropped sparse gates).
Model override for e2e/KLD:
`GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
(`export BENCH_MODEL="$GEM"` for `k`/`ppl`; `--model "$GEM"` for `p`; `b`
uses `BENCH_MODEL`). KV fixed **q8_0/q8_0** in all model arms.

### Tier 0 — precondition/build/static (implementer + reviewer; no GPU timing)

- Fresh worktree `$BENCH_SRC/llama-iter31` from `d830ee1d3`; ancestry checks
  above; re-read source conditions in `mmq.cu`, `mmq.cuh`,
  `mmq-config.cu(h)`, `mmq-config-rdna3-5.cuh`; inspect
  `tests/test-backend-ops/gemm.cpp` `add_perf_cases_gemm`/`add_eval_cases_gemm`
  for existing Q4_0 cases; add removable Stage-0a fixture if needed.
- **Reconcile the raw trace grid label:** read
  `$BENCH_ROOT/results/runs/gemma4-ub{256,512,2048}-d0/` trace CSV/aggregate
  and record actual grid/block columns vs source gridDim
  `(ntj, nti, 1)`; confirm whether `64/128/512` is `32×ntj` (global work
  item x) or another tool column. Record exact per-shape trace calls
  (E4B Q4_0 shapes) for the Stage-0a shapes.
- If Stage-0b arm is built: canonical dual build in `steambox` via
  `bench/build_igpu.sh`; report rc, object count, candidate binary SHA;
  static off-path proof (174/174 object set, existing device metadata/.text
  identical, path-map controlled diff, `non_path_disasm_diffs=0`, only the
  scoped new Q4_0 J128 variant symbol added; no new objects; gate-off
  smoke). Confirm exact printed fixture rows and one-row filters before
  timing. Any off-path codegen/symbol difference is a stop.

### Tier 1 — correctness (tester; stop on failure)

- Baseline/control and gate 1 (if built):
  - `bench/run.py op iter31-t1-mulmat-q4-g<g> "$B/test-backend-ops" MUL_MAT --test --dev ROCm0 --case "type_a=q4_0" --env ...` (or probe env `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=$g`), expecting identical pass counts on gate 0/1, 3/3 backends, no `FAIL`/`ERROR`/trap/`NO_DEVICE_CODE`/fallback. Record baseline pass count on the probe binary gate0.
  - Targeted new eval siblings (if fixture added): `q4_0` with `n=256, 300, 512, 1024, 2048` (at least one non-multiple-of-128 n), `m=128` fallback=false and `m=129` fallback=true, plus one `m=64,n=256,k=256` small; both gates equal pass counts.
  - `MUL_MAT` Q8_0/Q4_K case (`--case "type_a=q8_0"` / `type_a=q4_K`) and `MUL_MAT_ID --case "type_a=q4_0"` gates 0/1: pass and dispatch-invariant (gate must not touch non-Q4_0/MoE).
  - Invalid gate values `-1`, `999`, `abc`: warn once, behave off, same pass counts.
  - If Stage-0a uses baseline binary only (no source), run its existing `MUL_MAT --test --case "type_a=q4_0"` once as a sanity reference and record count; do not run gate-specific tests that do not exist.

### Tier 2 — Stage-0 sweep

- **Stage-0a baseline diagnostic (baseline or probe gate0):** all shapes/N
  from Stage-0a (`m=10240,k=2560`; `m=2560,k=10240`; `m=4096,k=2560`;
  `n=256,512,1024,2048`), interleaved order `256,512,1024,2048,2048,1024,512,256`,
  each invocation via `bench/run.py op`, unique tags
  `iter31-s0a-<shape>-n<N>-o<K>`; one row verification; record `us/run`,
  TFLOPS, per-token us, `ntj`, `nti`, total blocks. Apply D1/D2 rule above.
- **Stage-0b decisive op A/B (only after D1 and arm built):** same shapes
  (FFN up/down decisive; attention Q guard), same N, gate 0 vs gate 1 same
  binary, interleaved `0,1,1,0` per shape/N (4 samples; add a reversed cycle
  if near bar or drift >1 %). Tags `iter31-s0b-<shape>-n<N>-o<K>-g<g>`.
  Record ratios both directions, gate0 drift, and the n=2048/n=256 penalty
  before/after. **Stop gate:** proceed to Tier 3/4 only if gate1 is
  **≥1.03× faster than gate0 at n=512 on both FFN shapes in both
  directions** (or paired mean ≥1.03× with CI <0.5× effect), **no >1 %
  regression at n=256** on either FFN shape, and the n=2048/n=256 per-token
  penalty is reduced to ≤1 % (or gate1 is ≥1.05× at n=2048 both directions);
  attention Q guard no >1 % regression. If only n=2048 improves and n=512
  <1.03×, stop/no production patch and record the result.

### Tier 3 — quality hard gate (same binary, gate 0 vs gate 1, only after Stage-0b passes)

Because grid order reorders independent output tiles (each tile still
accumulates its full K range in the same order; no cross-block split-K on
RDNA3.5), the result must be **numerically identical**, not merely within the
re-batching floor. Required same-binary control-floor checks (q8_0 KV fixed,
`--ctk q8_0 --ctv q8_0`, shipped gates fixed):

```bash
PP="$B/llama-perplexity"
# base gate0, test gate1, same config/KV; base logits saved once per base arm
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1"
bench/run.py k iter31-kld512 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter31-kld1536 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 1536 --chunks 1 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter31-kld4096 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE $TEST
# null same-binary control (gate 0 both sides):
bench/run.py k iter31-kld-null "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
```

  - `-c512 --chunks4 --batch512 --ub512` exercises 512-token Q4_0 dense
    MMQ batches (J=128) at production ub; `-c1536`/`-c4096 --chunks1` are the
    deeper KV accumulation shapes; Gemma vocab ~262K, ctx4096 logits reserve
    ~4.1 GiB, E4B model 4.2 GB fits 27G (stock cap safe; do not use 12K on
    Gemma). If `-c4096` refuses/OOMs, report it; do not substitute shapes.
  - Optional generic second model: established Gemma4-26B-A4B QAT
    Q4_K_XL control `-c512 --chunks4 --batch512 --ub512`, q8_0 KV, same
    gate0/gate1 (known control PPL 2409.2726, mean KLD -0.000000, max
    0.000038, top-p 100 %); if budget allows, confirms grid reorder is
    generic and not E4B-specific.
  - Decode guard: E4B `run.py ppl --ctx 4096 --chunks 1 --ub 1 --ctk q8_0
    --ctv q8_0 --dev ROCm0 --env ...ROWINNER=0/1` (safe 4096-ctx stock cap;
    prior E4B control 45.9449 both arms); expect identical PPL and no OOM.
  - Acceptance: gate0-vs-gate0 null and gate1-vs-gate0 must match the
    **same-binary control floor**: mean KLD **0.000000** (to printed
    rounding), max **≤~4.3e-5** (local ≤5e-5), top-p **100 %**, identical
    PPL on every shape. Any drift above control is a hard numeric reject; no
    retune, no 0.0114 re-batching substitute.

### Tier 4 — e2e, trace, mechanism (same binary, only after Tier 3 passes)

- Headline prefill `pp2048` at depths **0, 16384, 65536** (128K optional if
  budget; check GTT headroom ~14.97 GiB E4B baseline), q8_0 KV,
  `--pp 2048 --tg 0 --batch 2048 --ub 512 --dev ROCm0 --reps 5`, model
  `BENCH_MODEL="$GEM"`, shipped gates fixed, gate set per arm. Order-reversed
  `off1,on1,on2,off2` via `bench/run.py b abs`; add a third reversed round at
  d0/16K if near +2 % bar or CI >1 %. Record sclk max/mean, raw tags
  `iter31-pp-d<D>-<arm>`.
- Decode no-regression guard: `tg128` order-reversed `off1,on1,on2,off2` at
  the same depths (`--pp 0 --tg 128 --reps 5 --batch 2048 --ub 512`, q8_0
  KV); paired mean ≥ **-1.0 %**, not both directions losing.
- Mechanism trace: paired `bench/run.py p` at d0 and d16K:
  `--model "$GEM" --pp 2048 --tg 0 --batch 2048 --ub 512 -r 3 --marker
  softcap_f32` gate0/gate1; parse with `trace_bins.py` (marker) and verify:
  same `mul_mat_q<Q4_0,128,false,...>` call count (217 per ubatch / 868 per
  2048 batch; no other Q4_0 kernel swap), same total calls per shape,
  gate1 grid changed to `gridDim.x=nti, gridDim.y=ntj` (record exact
  grid/block columns), Q4_0 time reduction consistent with Stage-0b and
  e2e share, other kernels (FA/quant/elemwise) unchanged, no new/fallback/
  trap kernel. Also report the existing `gemma4-ub{256,512,2048}-d0` trace
  reconciliation from Tier 0.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Decision gate Stage-0a (diagnostic, before source arm):** if isolated
   dense Q4_0 op does not reproduce the ubatch penalty (D2: per-token spread
   ≤1.5 % / opposite direction in both FFN shapes), **reject/falsify with no
   production patch**. Do not build or ship an arm merely to chase a
   non-reproduced model-trace delta.
2. **Correctness (hard, only if Stage-0b runs):** targeted Q4_0 `MUL_MAT
   --test` gate0/1 equal pass counts including new n=256..2048 eval levels,
   partial-n/fallback/multiple-K; Q8_0/Q4_K dense and Q4_0 `MUL_MAT_ID`
   controls pass and dispatch-invariant; invalid env warns once/stays off;
   no trap/`NO_DEVICE_CODE`/fallback.
3. **Quality (hard, only after Stage-0b passes):** same-binary KLD/PPL at
   `-c512 --chunks4 --batch512 --ub512`, `-c1536 --chunks1`, `-c4096
   --chunks1`, q8_0 KV fixed, shipped gates fixed: **control floor** mean
   0.000000, max ≤~4.3e-5, top-p 100 %, identical PPL; gate0 null and E4B
   decode PPL (`--ctx 4096 --ub 1 --chunks 1`) identical; optional 26B
   generic control at the established floor. No numerical exception is
   pre-registered; any drift rejects.
4. **Speed — Stage-0b decisive op:** gate1 **≥1.03× faster than gate0 at
   n=512 on both decisive FFN shapes** in both interleaved directions (or
   paired mean ≥1.03× with CI <0.5× effect), **no >1 % regression at n=256**,
   and the n=2048/n=256 per-token penalty reduced to **≤1 %** (or gate1
   ≥1.05× at n=2048 in both directions); attention shape no >1 %
   regression. Rationale: at 73.6 % Q4_0 share r=1.03 is the op-level
   equivalent of +2 % d0 e2e; pure ubatch recovery at production ub512 is
   capped at 1.021× (1.5 % e2e), so a ubatch-only win at n=2048 with flat
   n=512 is rejected/no-ship (record diagnosis only). The nominal ≥1.08×
   general-op bar is not applicable to a pure 1.051×-ceiling ubatch recovery;
   all other speed bars remain project-standard. No below-bar exception is
   pre-registered.
5. **Speed — e2e project bar (only after op + quality):** same-binary
   order-reversed `pp2048` `-r 5`: paired mean **≥ +2.0 % at d0** (primary
   shallow target, both paired directions positive; third reversed round if
   near bar/CI >1 %); **≥ -1.0 % at 16K and 64K** (not both directions
   losing; record exact gains), because Q4_0 share falls from 73.6 % at d0
   to 45 %/21 %. `tg128` paired mean ≤ **-1.0 %** (not both directions
   losing) at 0/16K/64K. GTT no regression (report base/peak/tail; E4B
   baseline ~14.97 GiB peak). No capacity/below-bar waiver.
6. **Generic gate/off-path/static contract:** env
   `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` default off; invalid warns once;
   only HIP RDNA3.5 dense Q4_0 J=128 !fusion !stream_k eligible; no
   model/layer/m/k constants; off path byte-identical existing kernels/
   symbols/launch grid; only the scoped new Q4_0 variant symbol; gate1 reuses
   the same tile/arithmetic (bit-exact expected).
7. **Mechanism/delivery:** trace confirms the row-innermost grid change and
   unchanged kernel topology/counts; no new/fallback kernel; reviewer
   accepts diff/evidence. If accepted, commit on iteration branch, add patch
   at next series position (7; current 6) with manifest `no-pr` + measured
   reason/credit to #32344/#31599/strix in docs (no upstream PR/issue numbers
   in commit messages), update STACK/HISTORY/BENCHMARKS/README same session,
   run `check_docs.py` and `uvx ruff` if Python changed. On reject, delete
   worktree/branch, reproduce baseline exact, retain raw runs.

## Risks and what would prove the plan wrong

- **Main falsifier — op-level effect absent:** Stage-0a D2 (per-token spread
  ≤1.5 % across `n=256..2048` on both FFN shapes, or opposite direction).
  Then the single-op Q4_0 ubatch hypothesis is falsified; the model-trace
  delta likely comes from cross-layer/weight-eviction state or trace
  composition, not a fixable `mul_mat_q` grid/config bug. Stop before any
  production patch.
- **Grid-order arm is neutral/slower on dense Q4_0:** prior dense evidence is
  only +0.4 % e2e (strix qwen3 8B, column vs row inner) and #32344 dense
  control -0.2 %; if Stage-0b gate1 is <1.03× at n=512 or regresses n=256,
  the dense row-innermost hypothesis is falsified (or only MoE benefits);
  reject/no-ship and re-rank. Do not retune J/tile/config in this branch.
- **Wrong trace interpretation:** the report's "grid X 64/128/512" is not
  source `gridDim.x`; Tier 0 must reconcile raw CSV before claiming the loss
  follows grid X. If the raw trace shows a different grid ordering/grid
  dimension than the source derivation, stop and return to planner before
  interpreting the sweep.
- **Numerical leakage:** although grid reorder should be bit-exact,
  accidentally changing `jt/it`, tile skips, stream-K/fixup, or fallback
  bounds would fail `MUL_MAT --test` or KLD/PPL control floor. Any KLD >control
  or test failure is immediate reject.
- **Off-path codegen leakage / new instantiation blowup:** adding a template
  variant could alter existing Q4_0 kernel codegen or instantiate unintended
  J/fallback variants; Tier 0 metadata/`.text` proof catches it; stop/revise
  before GPU work. Build time/binary growth must remain modest (one scoped
  variant).
- **Measurement noise / host:** ±2–3 % thermal/clock drift and shared 65 W
  package; use interleaved order-reversed same-binary arms, `-r5` for e2e,
  sclk max, no busy CPU/GPU jobs; discard/rerun anomalous clocks/controls.
  `run.py op` does not record sclk/env; use unique tags/manifest.
- **Scope creep:** Q4_K Muse (Q4_K MMQ 89.8 % d0/61.4 % d64K flat 18.1 s)
  is the same type-generic grid-order mechanism, but this iteration does
  **not** change Q4_K/MoE/other types. If Q4_0 arm is accepted, a separate
  re-plan may extend the generic dense grid order to Q4_K with its own
  Muse gates; if Q4_0 fails, do not expand scope into Q4_K without a new
  plan.
- **Stated gain ceiling:** a pure ubatch recovery at production ub512 is
  ≤1.5 % d0 e2e and cannot clear the +2 % e2e bar; the plan rejects rather
  than shipping a sub-bar neutral ordering.

## Next if it fails

Return raw evidence to the planner; **do not improvise a new kernel, tile/J
config, stream-K/iter-order path, cache hint, or shape special-case in this
branch.** Delete the probe worktree/branch on rejection and retain raw runs.
Write `bench/results/TUNING-EVIDENCE-iter31.md` (raw commands, `summary.tsv`,
us/run/TFLOPS/per-token table, static proof, clocks, binary SHAs, traces),
`bench/results/TUNING-VERDICT-iter31.md` (accept/reject/revise, evidence,
next target), and a finding doc if a finding exists, e.g.
`bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md` (falsification or accepted
grid-order result with numbers). Update `bench/HANDOFF.md`/`HISTORY.md`
only per role rules after verdict.

1. **Stage-0a D2 (op effect not reproduced):** record falsification;
   `q4-mulmat-ubatch` becomes a no-source finding; re-rank per
   `CHECKLIST.md`/`HANDOFF.md`:
   - `muse-adaptive-draft-length` is a separate queued checklist item — do
     not expand it in this iteration; note it as the next separate target.
   - other active/medium backlog: `next-igpu-release` / `gate-on-kld-table`,
     `qwen-config-smoke`, `muse-image-384k-smoke`,
     `llamaswap-timeslice-smoke`, `wmma-d256-spill-probe` (other D256 model
     classes; not Muse D128), `gemma-e4b-audio-role`; low/parked items per
     CHECKLIST.
   - if a new model-trace hypothesis is wanted (cross-layer weight eviction),
     that is a new plan with new trace evidence, not a production grid patch.
2. **Stage-0b fails (<1.03× at n=512 / n=256 regression / attention
   regression even if n=2048 improves):** record grid-order arm result;
   reject/no-ship; delete worktree/branch; re-rank above. If it improves only
   n=2048, park as a diagnostic finding with the measured ceiling (≤1.5 %
   d0 at production ub512) and no production patch; do not resurrect without
   a bundle/owner exception.
3. **Quality gate fails (KLD/PPL beyond control floor) or correctness fails:**
   hard reject; no retune/substitute floor; restore exact baseline off path,
   delete branch, re-rank.
4. **Static off-path proof fails / unexpected kernel change / build failure:**
   stop before GPU; return to planner/implementer; do not measure an
   unverified binary; baseline `igpu-build` and `build-igpu/bin` remain
   untouched.
5. **Host/precondition failure (missing ancestry, wrong TuneD, busy package,
   OOM, timeout):** stop and report prerequisite failure; do not silently run
   under different profile or shape; fix and rerun Tier 0 before any matrix.
   If all tiers pass and reviewer accepts, proceed to delivery (new patch at
   position 7, docs/BENCHMARKS/README updates in same session, `check_docs.py`,
   `uvx ruff`, no upstream comments without owner approval).

## Stage-0a result and decision (2026-12-20)

Reviewed `TUNING-EVIDENCE-iter31.md` (24 invocations, rc=0, one matching
`MUL_MAT` row each, no warnings/failures, binary SHA-256
`f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9`, gate0
`GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0`) and `TUNING-VERDICT-iter31.md`.
No GPU/source/doc other than this section is changed by this review.

### 1. Strict classification: partial outcome, neither D1 nor D2

Recomputed per-token ratios from the evidence (two order blocks per N, no
confidence interval; both N=2048/N=1024 directions agree, N=512 differs by
shape):

| shape | N512 mean vs N256 | N512 blocks | N1024 mean vs N256 | N1024 blocks | N2048 mean vs N256 | N2048 blocks |
|---|---:|---|---:|---|---:|---|
| ffnup (10240x2560) | **+0.009 %** (flat) | +0.001 % / +0.019 % | **+4.84 %** | +4.70 % / +4.97 % | **+3.27 %** | +4.00 % / +2.54 % |
| ffndown (2560x10240) | **+1.05 %** | +1.05 % / +1.05 % | **+2.65 %** | +2.24 % / +3.06 % | **+2.28 %** | +2.36 % / +2.19 % |
| attnq guard (4096x2560) | +0.80 % | +0.81 % / +0.79 % | +5.01 % | +4.85 % / +4.91 % | +8.15 % | +7.81 % / +8.46 % |

- **Strict D1 fails:** the conjunctive clause requires `N=512` ≥0.8 % worse
  than `N=256` on both FFN shapes; ffnup is flat (+0.009 %, both blocks
  ≈0.0 %), while ffndown meets it (+1.05 %, both blocks).
- **Strict D2 fails:** D2 requires per-token spread ≤1.5 % or opposite/
  inconsistent direction; both FFN shapes show >1.5 % slower per token at
  N=1024 and N=2048, in the same direction in both order blocks. The N=2048
  clause of D1 is strongly satisfied on both FFN shapes (ffnup +3.27 %,
  ffndown +2.28 %) and on the guard shape (+8.15 %).
- **Classification:** unanticipated **partial** outcome requiring an explicit
  plan amendment: op-level ubatch penalty is decisively present at N≥1024,
  while N=512 is shape-dependent (ffndown +1.05 %, ffnup flat). This is not
  evidence that the hypothesis is falsified, and it is not the exact D1
  conjunction.

### 2. Decision: amend Stage-0a proceed rule; proceed to Stage-0b without lowering any accept bar

- **Amendment (proceeding rule only):** when the N=2048 condition of D1 holds
  on both FFN shapes in both directions but N=512 misses on one shape, the
  outcome is **D1-partial** and Stage-0b may proceed. This resolves the exact
  unanticipated subcase; it does not alter D2's falsification rule and does
  not weaken any Stage-0b or later speed/quality bar.
- **Why proceeding is permitted:** the measured N≥1024 op-level effect is
  real and consistent (ffnup/ffndown +3.3 %/+2.3 % at N=2048, +4.8 %/+2.7 %
  at N=1024), and the existing Stage-0b accept bar already requires an
  **absolute** `≥1.03×` speedup at N=512 on both FFN shapes (the arithmetic
  needed for +2 % d0 e2e at 73.6 % share), not merely recovery of a trace
  ubatch delta. On the flat ffnup N=512 shape that bar requires a genuine
  absolute speedup; the amended rationale is explicit that a N=512 win on
  ffnup is a new-speedup claim, not penalty recovery. If gate1 only restores
  N=2048 and is <1.03× at N=512, Stage-0b still rejects/no-ships.
- **Why stopping as D2 would be wrong:** the pre-registered D2 condition
  ("spread ≤1.5 % or opposite/inconsistent") is factually false, and the
  N=2048 condition is strong in both shapes/directions. The probe arm is
  already built, reviewed and statically equal off-path (`TUNING-VERDICT-iter31.md`),
  so the bounded Stage-0b op screen costs little and directly answers whether
  grid ordering removes the N≥1024 penalty or gives an absolute N=512 win.
- **No extra Stage-0a cycle is required before deciding.** The ffnup N=512
  miss is decisive (+0.009 % vs +0.8 % threshold, both order blocks flat),
  not a boundary ambiguity; N=2048/N=1024 are well beyond their thresholds.
  The ~0.7 % common-mode absolute drift between the first and second order
  blocks (ffnup N256 2185.78 vs 2200.75 us; N512 4371.49 vs 4402.31 us) is
  addressed by the added Stage-0b cycles below, not by re-running Stage-0a.

**Updated Stage-0b matrix and stop gate (superseding only the sample-count
detail when proceeding):**

- Same shapes and fixture tags as Stage-0a:
  - ffnup `m=10240,k=2560`: `--case iter31_tag=ffnup_n<N>`
  - ffndown `m=2560,k=10240`: `--case iter31_tag=ffndown_n<N>`
  - attnq `m=4096,k=2560`: `--case iter31_tag=attnq_n<N>`
  for `N = 256, 512, 1024, 2048`, same binary `/tmp/opencode/iter31-dist/bin/test-backend-ops`.
- Every invocation via `bench/run.py op`, fixed env
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, gate env
  `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0|1`; unique run tag
  `iter31-s0b-<shape>-n<N>-g<g>-c<cycle>`; one printed row check; record
  `us/run`, per-token `us/N`, printed TFLOPS, log/summary paths.
- **Cycle 1 (all points):** 3 shapes × 4 N, order `g=0,1,1,0` = 48
  invocations, tags `iter31-s0b-<shape>-n<N>-g<g>-c1`.
- **Cycle 2 (mandatory at decisive points):** ffnup and ffndown at `N=512`
  and `N=2048`, order `0,1,1,0` = 16 invocations, tags
  `...-c2`. This gives four samples per gate at the decisive points and
  reduces the two-block spread seen on ffnup N2048. Add cycle 2 for `N=256`
  and/or attnq only if gate0 drift >1 % or a ratio is within ±1.5 % of a bar.
- **Cycle 3 (conditional):** repeat order `0,1,1,0` at any point whose paired
  mean is within 1.5 % of its bar (e.g. N512 ratio 1.015–1.045 or N2048
  ratio 1.035–1.065) or whose gate0 cycle means drift >1 %. Do not silently
  discard anomalous cycles; record and rerun if clock/thermal anomaly is
  evidenced.
- **Clock/short-run guardrail:** `run.py op` does not record per-run sclk;
  record `/sys/class/drm/card1/device/pp_dpm_sclk` before/after each
  invocation or cycle (note idle may show 650 MHz; under-load state is what
  matters) and binary SHA; each `us/run` is the binary's internal average
  (e.g. 464 runs at N256 vs 55 runs at N2048, ~1 s timed) so run counts are
  normalized, not equal; use order reversal and repeated cycles as the
  drift control. No `BENCH_ALLOW_BUSY`, `gpu-first`/`performance`, no busy
  CPU/GPU jobs.
- **Unchanged Stage-0b stop gate (applied to combined cycles, both FFN
  shapes unless stated):**
  1. gate1 **≥1.03× faster than gate0 at N=512 on BOTH ffnup and ffndown**
     in both paired directions (or paired mean ≥1.03× with CI <0.5× effect).
     On ffnup this is explicitly an absolute speedup requirement, not
     penalty recovery.
  2. **No >1 % regression at N=256** on either FFN shape (paired mean
     ≥-1 %, not both directions losing).
  3. **N=2048/N=256 per-token penalty reduced to ≤1 % on both FFN shapes,
     or gate1 ≥1.05× at N=2048 on both FFN shapes in both directions.**
  4. **attnq guard:** no >1 % regression at any N.
  5. If only N=2048 improves and N=512 is <1.03× on either FFN shape: stop,
     no production patch; record the partial ubatch result and re-rank.
- If Stage-0b passes, proceed to Tier 1 correctness and Tier 3 quality /
  Tier 4 e2e per the unchanged plan; `TUNING-VERDICT-iter31.md` already
  accepted the diff and static proof, so no re-review is needed unless the
  tester finds a precondition defect.

### 3. Residual measurement risks (sclk, short runs, two samples)

- No per-run sclk was sampled (harness `op` limitation; only end-of-session
  650 MHz idle reading). Absolute TFLOPS were high and stable at N256
  (6.10–6.14 TF; ffnup 6.14/6.10, ffndown 6.03/6.03), and order-reversed
  blocks moved together (+0.68 % ffnup N256/N512 common-mode), so the
  `N≥1024` direction is unlikely to be clock drift; nevertheless Stage-0b
  adds a second order-reversed cycle at decisive points and records sysfs
  sclk around runs.
- Only two observations per N in Stage-0a (no CI); N2048 ffnup block ratios
  are +4.00 % / +2.54 % (1.46 pp spread) while ffndown is +2.36 % / +2.19 %.
  The paired mean (3.27 %) is well over the 1.5 % D1 threshold and N1024 is
  +4.70 %/+4.97 %, so classification is robust; the extra Stage-0b cycle
  addresses the N2048 spread before any accept/reject decision.
- Short op runs (~1.8–2.7 s wall, ~1 s timed per invocation) are acceptable
  for an internal-average op screen; e2e/KLD still require the full Tier 3/4
  matrix. No extra Stage-0a cycle is requested; if Stage-0b later shows
  unexplained gate0 drift >1 % or a near-bar ratio, use the conditional
  cycle-3 tags above and report the rerun.

## Stage-0b result and decision (2026-12-20)

Reviewed the Phase A Tier-1 and Phase B Stage-0b sections of
`bench/results/TUNING-EVIDENCE-iter31.md` (binary SHA-256
`f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9`, gate0
`GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0`, gate1 `=1`, 64/64 Stage-0b
invocations rc=0 with one valid printed row each, no retries) and
`TUNING-VERDICT-iter31.md`. No source, GPU, evidence, or verdict file was
modified by this review.

### 1. Exact paired calculations

Pairing convention pre-registered in the amended plan: each cycle used arm
order `s0=g0, s1=g1, s2=g1, s3=g0`; the two paired directions are

- forward pair `s0 → s1`: `r_fwd = t_g0(s0) / t_g1(s1)` (`r>1` = gate1 faster),
- reverse pair `s2 → s3`: `r_rev = t_g0(s3) / t_g1(s2)`,
- cycle/combined ratio `r_mean = mean(t_g0) / mean(t_g1)` over all sampled
  gate0/g1 invocations at that shape/N (cycle1 2+2, combined cycles 4+4).

All values are `us/run`; percentages below are speed ratios (`r-1`), not
time deltas. Negative % means gate1 slower. Cycle1/cycle2/combined results:

| shape | N | cycle | gate0 samples (s0,s3) | gate1 samples (s1,s2) | r_fwd | r_rev | r_mean (speed) |
|---|---:|---|---|---|---:|---:|---:|
| ffnup | 256 | c1 | 2196.12, 2213.28 → mean 2204.70 | 2243.98, 2241.42 → mean 2242.70 | 0.9787 | 0.9875 | **0.9831 (−1.69 %)** |
| ffndown | 256 | c1 | 2187.72, 2200.31 → mean 2194.02 | 2204.02, 2242.47 → mean 2223.25 | 0.9926 | 0.9812 | **0.9869 (−1.31 %)** |
| ffnup | 512 | c1 | 4372.25, 4384.94 → mean 4378.60 | 4358.37, 4449.86 → mean 4404.12 | 1.0032 | 0.9854 | 0.9942 (−0.58 %) |
| ffnup | 512 | c2 | 4433.66, 4528.46 → mean 4481.06 | 4483.42, 4406.75 → mean 4445.09 | 0.9889 | 1.0276 | 1.0081 (+0.81 %) |
| **ffnup** | **512** | **combined** | mean **4429.83** | mean **4424.60** | 4 pairs 0.985–1.028 | mixed | **1.0012 (+0.12 %)** |
| ffndown | 512 | c1 | 4516.66, 4489.12 → mean 4502.89 | 4525.25, 4546.08 → mean 4535.67 | 0.9981 | 0.9875 | 0.9928 (−0.72 %) |
| ffndown | 512 | c2 | 4497.39, 4469.12 → mean 4483.26 | 4495.00, 4517.56 → mean 4506.28 | 1.0005 | 0.9893 | 0.9949 (−0.51 %) |
| **ffndown** | **512** | **combined** | mean **4493.07** | mean **4520.97** | 4 pairs 0.987–1.001 | mostly <1 | **0.9938 (−0.62 %)** |
| ffnup | 1024 | c1 | 9193.40, 9259.59 → mean 9226.50 | 8725.36, 8805.47 → mean 8765.42 | 1.0536 | 1.0516 | **1.0526 (+5.26 %)** |
| ffndown | 1024 | c1 | 9134.75, 9136.35 → mean 9135.55 | 9056.68, 9013.35 → mean 9035.02 | 1.0086 | 1.0136 | **1.0111 (+1.11 %)** |
| ffnup | 2048 | c1 | 17970.34, 18370.89 → mean 18170.62 | 17426.09, 17443.98 → mean 17435.04 | 1.0312 | 1.0531 | 1.0422 (+4.22 %) |
| ffnup | 2048 | c2 | 18572.78, 18380.85 → mean 18476.82 | 17486.21, 17470.12 → mean 17478.17 | 1.0621 | 1.0521 | 1.0571 (+5.71 %) |
| **ffnup** | **2048** | **combined** | mean **18323.72** | mean **17456.60** | 4 pairs 1.031–1.062 | all >1.03 | **1.0497 (+4.97 %)** |
| ffndown | 2048 | c1 | 18200.69, 18176.38 → mean 18188.54 | 17967.34, 18096.88 → mean 18032.11 | 1.0130 | 1.0044 | 1.0087 (+0.87 %) |
| ffndown | 2048 | c2 | 18186.53, 18242.42 → mean 18214.48 | 18083.75, 18065.04 → mean 18074.40 | 1.0057 | 1.0098 | 1.0078 (+0.78 %) |
| **ffndown** | **2048** | **combined** | mean **18201.51** | mean **18053.25** | 4 pairs 1.004–1.013 | all >1.00 | **1.0082 (+0.82 %)** |
| attnq | 256 | c1 | 876.49, 877.36 → mean 876.93 | 898.45, 898.91 → mean 898.68 | 0.9756 | 0.9760 | **0.9758 (−2.42 %)** |
| attnq | 512 | c1 | 1765.72, 1814.37 → mean 1790.05 | 1799.13, 1744.92 → mean 1772.03 | 0.9814 | 1.0398 | 1.0102 (+1.02 %), directions opposite |
| attnq | 1024 | c1 | 3700.40, 3877.78 → mean 3789.09 | 3641.07, 3616.18 → mean 3628.63 | 1.0163 | 1.0723 | 1.0442 (+4.42 %) |
| attnq | 2048 | c1 | 7580.25, 7548.32 → mean 7564.29 | 7253.65, 7172.27 → mean 7212.96 | 1.0450 | 1.0524 | 1.0487 (+4.87 %) |

Per-token `N=2048/N=256` penalties (gate1 vs gate1):

- ffnup: gate1 N256 mean `2242.70/256 = 8.7605 us/N`; gate1 N2048 mean
  `17456.60/2048 = 8.5237 us/N` → ratio **0.973** (−2.7 %, no penalty;
  gate1 N2048 is actually faster per token than gate1 N256). Gate0 baseline
  ratio was `8.9471/8.6121 = 1.039` (+3.9 %, consistent with Stage-0a).
- ffndown: gate1 N256 mean `2223.25/256 = 8.6846 us/N`; gate1 N2048 mean
  `18053.25/2048 = 8.8151 us/N` → ratio **1.0150** (+1.50 % penalty still
  present; gate0 baseline `8.8875/8.5704 = 1.037`).
- Clock caveat: the clock appendix shows the short (~1–2 s) op runs were
  sampled during variable sclk (600–2465 MHz; `run.py op` has no in-band
  sclk). The paired `0,1,1,0` order shows visible pair-to-pair scatter (e.g.
  ffnup N512 c1 `1.0032/0.9854` vs c2 `0.9889/1.0276`), so small ratios are
  noisy; however the decisive failures below are either far from threshold
  (N512 ~1.00×/0.99× vs 1.03×, N256 −1.7 %/−1.3 %, attnq N256 −2.4 %) or
  repeated in both directions/blocks. No retries were performed; no cycle 3
  was run, and none is required to decide because multiple gates fail
  decisively (the near-1.05 ffnup N2048 point cannot rescue other failed
  gates and the alternative requires both FFN shapes).

### 2. Stage-0b stop-gate pass/fail and final decision

Applying the pre-registered amended Stage-0b stop gate strictly:

1. **Gate1 ≥1.03× at N=512 on BOTH FFN shapes, both paired directions
   (combined cycles): FAIL.**
   - ffnup combined mean ratio **1.0012× (+0.12 %)**, far below 1.03×;
     directions are mixed across cycles (`1.0032`, `0.9854`, `0.9889`,
     `1.0276`). This is the flat shape where a win had to be an absolute
     speedup; it is flat/noise.
   - ffndown combined mean ratio **0.9938× (−0.62 %, slower)**, both cycle
     means slower (0.9928×, 0.9949×) and most pairs <1.
   - Stop condition 5 ("if only N=2048 improves and N=512 <1.03× on either
     FFN shape: stop") is triggered by both shapes.
2. **No >1 % regression at N=256 on either FFN shape: FAIL.**
   - ffnup gate1 mean `2242.70` vs gate0 `2204.70` = **0.9831× (−1.69 %)**
     in both paired directions (0.9787, 0.9875), beyond the −1 % bar.
   - ffndown gate1 mean `2223.25` vs gate0 `2194.02` = **0.9869× (−1.31 %)**
     with both directions slower (0.9926, 0.9812), also beyond −1 %.
3. **N=2048/N=256 penalty ≤1 % on both FFN shapes, OR gate1 ≥1.05× at
   N=2048 on both FFN shapes in both directions: FAIL.** ffnup penalty is
   gone (−2.7 %) and combined N2048 speedup is 1.0497×, but ffndown penalty
   remains **+1.50 %** and ffndown N2048 speedup is only **1.0082×**; the
   alternative fails on ffndown (and ffnup combined mean 1.0497 <1.05 with
   one pair at 1.031).
4. **attnq guard no >1 % regression at any N: FAIL.** attnq N=256 gate1 is
   **0.9758× (−2.42 % speed)**, both paired directions −2.4 %
   (0.9756, 0.9760). (N=512/1024/2048 are +1.0/+4.4/+4.9 %, but N256
   fails the guard.)
5. **Tier-1 correctness:** Phase A passed all 33 invocations (full Q4_0
   134/134 both gates, all 22 eval siblings 1/1, Q8_0 129/129, Q4_K
   159/159, MUL_MAT_ID 146/146, invalid env warn-once/behave-off, 3/3
   backends, no markers). Correctness is **not** the failure; the
   pre-registered Stage-0b speed/guard stop gate failed.

**Final decision: REJECT / stop at Stage-0b (no production patch, no
KLD/PPL/Tier 3, no e2e/trace Tier 4).** The dense row-innermost grid-order
arm is rejected/falsified as a production candidate for this iteration. The
data support a narrow conclusion only: for large N, ffnup N=2048 benefits
(+4.97 % combined, +5.26 % at N=1024) and attnq N=2048 benefits (+4.9 %),
while ffndown N=2048 is only +0.8 %; at production N=512 ffnup is flat
(1.001×) and ffndown is slightly slower (0.994×), N=256 regresses on both
FFN shapes (−1.7 %/−1.3 %) and attnq (−2.4 %), exactly the plan's "only
N=2048 improves and N=512 <1.03×" stop condition. This is a probe-only
result; do **not** propose an ad-hoc retune, follow-up arm, shape exception,
or production patch in this branch.

### 3. Cleanup, docs, and re-rank

- **Probe cleanup (main/implementer):** delete probe worktree
  `$BENCH_SRC/llama-iter31` and branch `iter31-q4-dense-grid`; delete
  candidate build/dist scratch (`/tmp/opencode/iter31-build`,
  `/tmp/opencode/iter31-dist`, and any iteration-only generator/remap
  scratch) **after** preserving evidence needed for audit; retain raw runs
  under `$BENCH_ROOT/results/runs/iter31-*` (Stage-0a, Stage-0b, Phase A).
  Confirm `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3` and
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` are unchanged;
  no `patches/`, `patches/manifest.tsv`, or `STACK.md` changes (no patch).
- **Docs/updates needed by main:**
  - Keep `bench/results/TUNING-EVIDENCE-iter31.md` as the raw evidence record
    and `bench/results/TUNING-VERDICT-iter31.md` with reviewer accept of the
    probe/static work; ensure the final verdict/record states the Stage-0b
    reject/no-ship (reviewer/main addendum, no new plan).
  - Create a result finding doc, e.g.
    `bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`, recording the question,
    Stage-0a D1-partial, Stage-0b paired table/stop-gate failures, clock
    caveat, and verdict (rejected, no production patch, probe-only), linking
    `GEMMA4-Q4_0-MMQ-UB-2026-12-17.md` and `TUNING-PLAN-iter31.md`.
  - Update `bench/docs/HISTORY.md` with the iter31 Stage-0b result (no
    production patch; dense row-innermost rejected: N2048 ffnup improves
    ~1.05× but N512 flat/slower and N256 regresses; Tier-1 correctness
    passed; probe deleted).
  - Update `bench/HANDOFF.md` live state / compaction: no active tuning
    iteration or GPU job; baseline remains `d830ee1d3`; remove the
    `q4-mulmat-ubatch` active item after recording the no-ship finding;
    next ranked target is the separately queued
    `muse-adaptive-draft-length` (do not expand it here), plus the existing
    CHECKLIST/HANDOFF medium/backlog items.
  - Remove checklist item `q4-mulmat-ubatch` via the checklist source
    (`bench/checklist.json` / checklist tooling) and regenerate
    `CHECKLIST.md`; do not edit the generated checklist by hand if the
    generator is available.
  - **No `BENCHMARKS.md` or `README.md` headline changes** (no accepted
    patch/new published row); no `BENCHMARKS`/README update for rejected
    probe numbers. Run `python3 bench/tools/check_docs.py` if docs/checklist
    changed; no Python/ruff impact unless harness scripts were touched.
- **Re-rank:** return to `CHECKLIST.md`/`bench/HANDOFF.md` order; the next
  independent target is `muse-adaptive-draft-length` (queued separately),
  then the open medium/backlog items (`next-igpu-release` /
  `gate-on-kld-table`, `qwen-config-smoke`, `muse-image-384k-smoke`,
  `llamaswap-timeslice-smoke`, `wmma-d256-spill-probe`,
  `gemma-e4b-audio-role`, etc.) — do not reopen dense row-innermost or
  Q4_0 ubatch grid tuning without a new mechanism/measurement plan.
