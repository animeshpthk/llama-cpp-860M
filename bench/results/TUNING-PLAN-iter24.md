# TUNING-PLAN — iter24

## Target

**Gemma-4 E4B deep prefill on HIP: the direct Q8_0 `head_dim=512`, GQA 4
full-attention tile (`flash_attn_tile<512,512,8,4,Q8_0,Q8_0>`).** Generic
kernel-config/dispatch only; exact attention (no approximate work reduction,
no model/layer/expert/shape constants beyond the kernel's own config table),
prior art first, env-gated and default-off.

Measured driver (old build `fca76e14b`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`;
per 2048-token pp2048, production `-ub 512`, Gemma-4 E4B QAT Q4_K_XL, q8_0 KV,
4 full-attention layers + 20 SWA layers):

| depth | pp2048 t/s | total ms | full `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` ms | share | SWA `flash_attn_ext_f16<256,256,16,4>` ms | matmul ms |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 955.2 | 2122.3 | 127.5 | 6.0 % | 124–127 | 1562.7 |
| 16K | 575.7 | 3534.4 | 1489 | **42.1 %** | ~127 | 1589.1 |
| 32K | 419.1 | 4862.7 | 2822 | 58.0 % | ~127 | 1582.7 |
| 64K | 273.8 | 7453.6 | 5417 | **72.7 %** | ~127 | 1574.6 |
| 128K | 162.2 | 12592.7 | 10547 | **83.8 %** | ~127 | 1574.9 |

The full-attention tile is the largest remaining deficit: at 128K it is 10.55 s
of 12.59 s and grows linearly (~80 ms per 1K depth: 4 layers × 4 ubatches × 16
calls per 2048 tokens), while matmul, SWA, elemwise and quant are flat. Its
dense-equivalent rate is **~1.66 TF** (17.8 TFLOP over 10.547 s; the decisive
single-op `kv=33280,nb=512`, D=512, GQA 4, q8_0 case measures 170.67 ms =
**1.63 TF**, iter21), against the measured practical roofs of **4.3 TF FP16**
and **5.5–5.8 TF q8_0 MMQ**, and the vendor FP16 bound of 12.29 TF. Vulkan
runs the same model **+23.1 % e2e at 128K** (198.5 vs 161.2 t/s; +17.5 % at
16K, +21.8 % at 64K, `BENCHMARKS.md`/`IGPU-REBASE-2026-12-17.md`).

## Prior art (checked 2026-12-18, read source/diffs; no upstream comments/pushes)

1. **Issue #30838** —
   https://github.com/ggml-org/llama.cpp/issues/30838 — the direct RDNA4
   Gemma-4 D=512 head-size report. It measured the existing q8_0/f16 tile
   (86.5 / 91.2 ms at `kv=32768`; 276.6 / 281.8 ms at `kv=98304` on gfx1201,
   32 Q / 4 KV) and tested enabling the existing RDNA 512/512 WMMA config rows:
   **slower** (103.5 ms at 32K, 310.6 ms at 98K; +12–20 % over tile). No
   dedicated 512 q8_0 tile config or loader was proposed; the issue asks for
   dedicated 512 configs/split accumulator. It says KV type has no effect on
   RDNA4 (f16 as slow as q8_0), i.e. matrix-core configuration is the gap
   there, not bytes.
2. **PR #31234, merged `fe1563f36`** —
   https://github.com/ggml-org/llama.cpp/pull/31234 — "CUDA: use q4_0 and q8_0
   K/V in the tile kernel": this is the current control path. It added
   in-tile block dequantization (`flash_attn_load_tile_dequant`,
   `dequantize_V_q8_0`) and RDNA config rows for q4_0/q8_0 **only up to
   DKQ/DV=256**; its text says it selects tuned GQA shapes for head sizes
   64/128/256. `generate_cu_files.py` still generates the q8_0 dkq512/dv512
   template instance, so D=512 q8_0 reaches the tile kernel through the
   fallback and silently uses the **F16 512 config row**. There is no earlier
   q8_0-512 config tuning to adopt.
3. **PR #34072, merged** —
   https://github.com/ggml-org/llama.cpp/pull/34072 — Vulkan: turn off
   `q_in_regs` in coopmat1 on discrete RDNA3 above head size 64: +36–74 % in
   `test-backend-ops` for head sizes 256/512/576, and +10 % pp64K on RX 7900 XT.
   This is Vulkan, not HIP, but it establishes that **head-size-512 FA is
   register/LDS/occupancy-sensitive** and config-level knobs move it materially.
4. **PRs #31323 / #33683 (Vulkan coopmat1 tuning)** —
   https://github.com/ggml-org/llama.cpp/pull/31323 and
   https://github.com/ggml-org/llama.cpp/pull/33683 — double `block_rows` on
   UMA RDNA3/4 prefill, `q_in_regs`, row-split, Q/K/V staging, and flip direct
   vs staged. These describe the faster Vulkan path but are Vulkan coopmat1
   code, not a HIP kernel and not a port target for this iteration.
5. **Open PRs checked, not applicable / not beating tile:**
   - #34629 (HIP MMA for masked attention without GQA, head sizes ≤128/256) —
     https://github.com/ggml-org/llama.cpp/pull/34629 — no D=512/GQA4.
   - #34607 (skip fully masked KV tiles in the CUDA **vector** FA kernel) —
     https://github.com/ggml-org/llama.cpp/pull/34607 — not the tile kernel;
     also dense deep-context full attention has almost no all-`-inf` blocks.
   - #32741 (sparse tile FA, carried as series entry 3) —
     https://github.com/ggml-org/llama.cpp/pull/32741 — Gemma has no indexer
     and uses dense attention; not applicable.
   - #33761 / #30884 — HIP MMA GQA1 fault and long-context numerical tickets;
     not a D=512 dense tile config.
6. **`halo-box/strix-llama.cpp`** — README carry list for "HIP flash attention
   on RDNA 3.5" is "WMMA path for D=256 prefill at depth, Q8_0 KV tile kernel
   for decode". Its HIP FA dispatch limits WMMA to `DKQ <= 128 || DKQ == 256`;
   there is no D=512 q8_0 tile config to port. Its open gfx115x FA PRs (#335,
   #338) are the separate HRX backend (Loom kernels), not upstream HIP; #345
   is Qwen QSA. No applicable implementation.
7. **Our evidence/history:** iter21 already tested the existing HIP WMMA D=512
   route and rejected it (`TUNING-EVIDENCE-iter21.md`: decisive op `kv=33280,
   nb=512`, gate-on 313,866 us vs gate-off 170,670 us, **1.839× slower**;
   correctness passed but no speed). `FA-BACKEND-GAP-2026-12-12.md` ruled out
   byte traffic as the FA limit on both backends for dense D=256 (Vulkan q8_0
   in place vs f16 4.73 vs 4.61 TF; HIP f16 KV parity), and
   `ROOFLINE.md`/`BENCHMARKS.md` give the practical 4.3 TF FP16 / 5.5–5.8 TF
   q8_0 roofs. Our first check finds **no existing/merged better D=512 q8_0
   tile implementation**; this plan is a bounded config-sensitivity recon
   before any production change, and does not retry the iter21 WMMA route.

## Change

### What the current production path actually is (recon, source at `c000059b` + 7 patches)

- **Dispatch.** On gfx1152 HIP, `ggml_cuda_get_best_fattn_kernel()`
  (`ggml/src/ggml-cuda/fattn.cu`) excludes D=512 from WMMA
  (`amd_wmma_available && Q->ne[0] <= 256`), has no MFMA/CDNA path, and falls
  through to `BEST_FATTN_KERNEL_TILE` for the D=512 GQA4 masked shape.
  `ggml_cuda_flash_attn_ext_tile()` (`fattn-tile.cu`) sees Q8_0/Q8_0 as a
  compiled quant tile pair (`tile_can_use_quant` true; sparse false because
  Gemma has no indexer and `n_kv_max=0`) and dispatches the Q8_0 template
  directly (no host q8_0→f16 scratch; `need_f16_K/V=false`). The profile kernel
  name confirms `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>`.
- **Launch configuration (Gemma pp2048 prefill, `-ub 512`).** Profile template
  args give `ncols1=8`, `ncols2=4`, total `ncols=32` (8 tokens × GQA 4 heads).
  The Q8_0 Q8_0 D=512 table has no row; `ggml_cuda_fattn_tile_get_config()`
  falls back to the RDNA F16 row
  `GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16,F16,512,512,32, 256, 2, 128, 64)`:
  **nthreads=256, occupancy hint=2, nbatch_fa=128, nbatch_K=64**.
  Derived layout: `nwarps=8`, `cpw=4`, `np=1`; each thread accumulates
  `KQ_acc[4 rows × 4 cols]` f32, loads `K_k[4][4]` / `Q_k[4][4]` half2, and
  holds `VKQ[4 × 8]` = 32 half2 register accumulators (`DVp=512`, warp 32).
  Shared memory per block: `Q_tmp` 32×512/2 half2 = **32 KiB**,
  `KV_tmp` 128×(64/2+4) half2 = **18 KiB**, `KQ` 32×128 half = **8 KiB** →
  **58 KiB/block**. `__launch_bounds__(256,2)`.
- **Grid/occupancy.** `ntiles_x=ceil(512/8)=64`, `ntiles_z_gqa=ceil(4/4)=1`,
  `K->ne[2]=2` KV heads → 128 token/KV-head tiles; `launch_fattn` chooses
  `parallel_blocks` and wave efficiency from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
  (combine kernel when >1). `scan_mask` is **false** (`Q->ne[1]=512 < 1024`,
  one sequence, not `kv_rows`), so every KV block is scanned. With 58 KiB
  LDS/block against 128 KiB LDS per WGP, at most **2 blocks/WGP** fit;
  `nsm=4` (HIP reports 4 for the 8-CU APU), so ≤8 concurrent blocks, **4
  waves/SIMD**. gfx1152 has 1024 VGPRs per SIMD lane (documented for
  gfx1150/gfx1152 in strix HRX PR #335; 4 waves at ~247–255 VGPR), so the
  occupancy-2 hint sits at the 4-wave/VGPR ceiling. The probe build must
  report actual VGPR/scratch; do not assume spill before measuring.
- **Math/data path.** Q is F32 input, scaled and converted into half2 `Q_tmp`
  shared. K/V q8_0 blocks are dequantized **inside every tile** by
  `flash_attn_load_tile_dequant`/`dequantize_V_q8_0` (8 values per 16 B slot:
  four 2-byte `qs` loads + scale `d` + half2 multiplies), stored to LDS, then
  KQ uses `ggml_cuda_mad` = `v_dot2_f32_f16` (2 MACs/lane/instr, f32 acc) and
  VKQ uses half2 FMA in `VKQ` registers. No matrix cores.
- **Arithmetic/roofline.** At 128K the kernel does ~17.8 TFLOP over 10.55 s
  (~1.66 TF; 1.63 TF at the decisive op). Logical K/V reads are ~292 GB per
  2048-token prefill (~28 GB/s effective; L2 sharing among same-KV-head blocks
  reduces DRAM further), far below the 102 GB/s DRAM roof; bytes are not the
  limit (also `FA-BACKEND-GAP-2026-12-12.md`). The 1.66 TF is ~38 % of the
  4.3 TF FP16 practical roof and ~29 % of 5.5–5.8 TF q8_0 MMQ, i.e.
  compute/issue/occupancy/register-LDS co-limited, with dequant instructions
  and 58 KiB shared/LDS banking as candidates that a config row can change
  (register pressure, LDS footprint, waves/SIMD, loop/KV tile sizes) — but the
  exact split is what Stage 0 measures rather than assumes.
- **Vulkan contrast.** RADV gfx1152 is `KHR_coopmat` only (no coopmat2), so
  D=512 goes through `get_fa_tuning_params_coopmat1` (non-flip: flip requires
  `hsk<=256`; `q_in_regs` false for `block_rows=32`/discrete RDNA3>64; UMA
  prefill doubles `block_rows` to 32): `block_rows=32`, `block_cols=64`,
  `row_split=4`, `workgroup_size=4×subgroup` (RADV reports subgroup 64 → 256
  invocations), `d_split=8`, `shmem_staging=0`, no flip, no occupancy limiter
  at head 512. Gemma q8_0 prefill (`n_q>=64`) enables Vulkan's `use_dequant_kv`,
  so it converts the cache to an f16 copy once per FA call via the existing
  fast q8_0 dequant+transpose path, then runs **KHR_coopmat 16×16×16 matrix
  ops** (f32-acc variant) with direct f16 `coopMatLoad`s. The conversion is
  ~0.13 s per 2048-token prefill at 128K (~1.2 % of tile time), not the gap.
  Accounting for the d0 +8.5 % non-FA Vulkan advantage (~1.90 s non-FA HIP →
  ~1.77 s Vulkan), the observed 128K totals 12.70 s HIP / 10.32 s Vulkan imply
  Vulkan full+SWA FA is only **~1.25–1.28×** faster than HIP tile (8.55 vs
  10.69 s), not 2×. Closing the whole Vulkan FA gap would buy ~+10 % e2e @16K,
  +16 % @64K, +18 % @128K (with the rest of the +23 % being non-FA); a partial
  config win is proportionally smaller. This is a different ISA path
  (coopmat1 non-flip), not a drop-in HIP port; iter21's existing HIP WMMA D512
  config was 1.84× slower and stays closed.

### Proposed work

This is narrowed to **one mechanism — D=512 q8_0 tile config/occupancy** — so
no new kernel, no WMMA retry, no approximate work reduction, and no
model-specific dispatch.

**Stage 0a — fresh baseline refresh (no code; tester only, `bench/run.py`
only, fresh `build-igpu/bin` after `current-base-rebuild` completes).**
Verify the binary SHA/base and that the current 7-patch base still shows the
same kernel and deficit; refresh pp2048 at 0/16K/64K/128K and a decode/shallow
sanity arm, plus one 16K and one 64K trace with Gemma's marker
(`softcap_f32`) to confirm kernel name, 16 calls/2048 tokens, share and
effective TF. Compare against the old profile above and the published
matrix; if the fresh base no longer matches (different kernel/config/share or
>10 % unexplained tile-time shift), **stop before any implementation** and
re-plan.

**Stage 0b — decisive single-op + config-sensitivity probe (test-only, one
probe binary).** Implementer creates a fresh probe worktree from the verified
baseline SHA with a **test-only** commit (not shipped) that:
  - adds unique D=512 GQA4 perf/eval cases for `test-backend-ops/attention.cpp`:
    q8_0 and F16 `test_flash_attn_ext(512, 512, 2, {4,1}, 33280, 512, true,
    false, 0, 0, GGML_PREC_F32, <type>, <type>, {0,1,2,3}, true)` (the
    production KV-cache view shape) and an eval-sized sibling for targeted
    `--test`; uses unique `kv=33280,nb=512` so `--case
    "kv=33280,nb=512,type_K=q8_0,type_V=q8_0"` is unambiguous;
  - adds a **test-only** env `GGML_CUDA_FA_TILE_512_CFG` (0–3) selecting
    compiled config variants for the existing Q8_0/Q8_0 DKQ=512/DV=512,
    ncols1=8/ncols2=4 template only (config dimensions are constexpr, so the
    variant is a template/launch parameter; value 0 is the unchanged control
    fallback, off path identical):
    - **cfg0 control:** F16 fallback row `(nthreads=256, occupancy=2,
      nbatch_fa=128, nbatch_K=64)`, 58 KiB LDS.
    - **cfg1:** `(256, 2, 64, 64)` — halves `nbatch_fa` (8 f32 KQ acc/thread,
      fewer K loads/iterations), 45 KiB LDS; occupancy still capped at 2 by
      `Q_tmp` 32 KiB, tests register-pressure/spill relief and loop overhead.
    - **cfg2:** `(256, 2, 64, 32)` — also halves `nbatch_K` (2 q8 blocks per
      row/chunk), **41 KiB** LDS; `floor(128/41)=3` blocks/WGP possible if
      register usage permits without forcing it.
    - **cfg3:** `(256, 3, 64, 32)` — same footprint with occupancy hint 3,
      forcing the compiler toward ≤~170 VGPR / 3 blocks/WGP (6 waves/SIMD);
      explicitly tests whether raising waves/SIMD beats spills.
    - Optional only if cfg1–3 all fail but the op shows a clear occupancy
      signature (not a separate iteration): a test-only ncols=16 dispatch arm
      (ncols1=4,ncols2=4, existing F16 512 ncols16 row `256,4,64,64`, 27 KiB
      LDS, 8 waves/SIMD if VGPR≤128, at 2× K/V reads). Do not add a dispatch
      arm to the production patch unless Stage 0 warrants it.
  - reports compiler VGPR/scratch/LDS if visible from the probe build, plus
    passes targeted `test-backend-ops test` for cfg1–3.
Tester runs through `bench/run.py op` only:
  - decisive op on **ROCm0**, order-interleaved `cfg0,cfg1,cfg2,cfg3,cfg3,
    cfg2,cfg1,cfg0`, tags `s0-op-hip-cfg*`, same probe binary; plus **F16**
    `type_K=f16,type_V=f16` sibling on ROCm0 (dequant-cost reference) and the
    same q8_0/F16 cases on **Vulkan0** (`--dev Vulkan0`) to calibrate the
    Vulkan coopmat1 vs HIP tile single-op gap;
  - a second depth/batch shape if cheap (e.g. `nb=128` at `kv=33280`) to see
    whether any config win is grid/parallelism-dependent; keep all cases
    test-only;
  - targeted correctness `run.py op ... FLASH_ATTN_EXT --test --dev ROCm0
    --case "hsk=512,hsv=512,nh=2,nr23=\[4,1\]" --env GGML_CUDA_FA_TILE_512_CFG=$cfg`
    for each variant.
**Stage 0 stop conditions (pre-registered, before any production code):**
  1. Prerequisite `current-base-rebuild` is complete and verified; if not,
     stop. Fresh baseline profile matches the old kernel/template and share
     (16K ≥~40 %, 64K ≥~70 %; tile time within ~10 % after accounting for
     build/clock), and decisive op control matches iter21's ~170.7 ms
     (~1.63 TF) within ~10 %; otherwise stop and refresh the analysis.
  2. Continue to Stage 1 only if a cfg1–3 variant gives **≥1.08×** on the
     decisive q8_0 D512 GQA4 ROCm op (≥7.4 % lower us/run) consistently in
     both interleaved directions (or ≥1.08× paired mean with CI <0.5× the
     effect), and targeted correctness passes. By the profile arithmetic
     1.08× kernel ⇒ expected +3.1 % / +5.4 % / +6.2 % e2e at 16K/64K/128K;
     this leaves margin over the 2 % paired e2e bar. If the best variant is
     <1.08× or all variants are within ±3 % of cfg0 (config sensitivity
     falsified), **stop: no production patch, no e2e matrix; report evidence
     and re-rank** (next-if-fails).
  3. If the probe build cannot compile a variant cleanly or fails targeted
     correctness, drop that variant; if no variant survives, stop and return
     to planner. Do not tune new configs outside this approved set.
  4. Vulkan op is recorded as calibration only; if HIP cfg0 is already within
     ~5 % of Vulkan op time, the deep e2e gap is not primarily a tile gap —
     still require the same ≥1.08× op bar, and note the reduced expected
     ceiling in the evidence.

**Stage 1 — production candidate (only after Stage 0 passes).** Minimal
generic env-gated change in the fresh iteration worktree
(`$BENCH_SRC/llama-iter24`, branch from the verified baseline; do not touch
`igpu-build`, `build-igpu`, or `bench/results/TUNING-PLAN-iter23.md`):
  - `ggml/src/ggml-cuda/fattn-tile.cuh`: add the winning
    `GGML_CUDA_FATTN_TILE_CONFIG_CASE(Q8_0, Q8_0, 512, 512, 32, ...)` row to
    the RDNA table, and thread a compile-time config variant through the
    existing `flash_attn_tile` / `ggml_cuda_flash_attn_ext_tile_case` so the
    old F16-fallback row remains the default/off path. The condition is
    purely kernel-shape + env (`type_K==Q8_0 && type_V==Q8_0 && DKQ==512 &&
    DV==512 && ncols==32`, RDNA table; no model/layer constants).
  - `ggml/src/ggml-cuda/fattn-tile.cu` (and only if needed
    `ggml/src/ggml-cuda/fattn.cu`): cached `getenv` read for the default-off
    gate **`GGML_CUDA_FA_TILE_Q8_512`** (`0`/unset = existing fallback, `1` =
    winning Q8_0 512 row; other values -> off). Off path must compile to the
    same kernel/config/launch as today; no host conversion/scratch, no
    allocation change.
  - `tests/test-backend-ops/attention.cpp`: keep a persistent eval case for
    D=512 GQA4 q8_0 (view + mask; plus F16 sibling and decode/small-nb coverage
    for the unchanged path) and the unique perf case `kv=33280,nb=512` for the
    decisive op.
  - No PR/issue numbers in commit messages (docs only), no upstream comments;
    patch/series/manifest entry (next series position, 8) only after reviewer
    accepts the measured result.

## Expected gain

Arithmetic from the measured profile, using full-tile share `s` at each depth
(tile time unchanged elsewhere; SWA/matmul/elemwise/quant are flat). For a
tile kernel speedup `r = t_old / t_new`, e2e gain = `s · (1 - 1/r)`:

| depth | total ms | tile ms | share s | r=1.05 | r=1.08 | r=1.10 | r=1.15 | r=1.25 (Vulkan-FA ceiling) | r=0.95 (slower) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2122.3 | 127.5 | 6.0 % | +0.29 % | +0.45 % | +0.55 % | +0.79 % | +1.20 % | −0.32 % |
| 16K | 3534.4 | 1489 | 42.1 % | +2.01 % | **+3.12 %** | +3.83 % | +5.49 % | +8.43 % | −2.22 % |
| 64K | 7453.6 | 5417 | 72.7 % | +3.46 % | **+5.38 %** | +6.61 % | +9.48 % | +14.54 % | −3.83 % |
| 128K | 12592.7 | 10547 | 83.8 % | +3.99 % | **+6.21 %** | +7.62 % | +10.93 % | +16.75 % | −4.41 % |

- At deep shapes the tile is 73–84 % of e2e, so the paired **+2 %** bar needs
  only **r ≥ 1.044 at 16K** and **r ≥ 1.024 at 128K**; the Stage 0 decisive
  op gate is set to **r ≥ 1.08** to leave noise/realization margin.
- At d0 full-attention tile is only 6 % of prefill, so even r=1.25 is
  +1.2 % — d0 is a no-regression guard, not an accept target; the profile
  ceiling is deep.
- The Vulkan contrast calibrates the ceiling: because Vulkan's non-FA is
  ~8 % faster at d0, the observed +23 % e2e at 128K implies Vulkan's FA is
  ~1.25–1.28× HIP tile; closing all of that is ~+8 %/+15 %/+17 % e2e at
  16K/64K/128K (not +23 % from FA alone). A config-only win is expected to
  capture a fraction of that; the **primary prediction** is that cfg1/cfg2
  reduce register/LDS pressure and cfg3 tests whether 3 blocks/WGP (6
  waves/SIMD) beats the extra spills, with expected r≈1.05–1.15 if the
  occupancy/config hypothesis is right. This is genuinely uncertain — Stage 0
  cfg0/cfg1/cfg2/cfg3 and the F16-vs-q8_0 op decide it before production code.

## Test matrix

All GPU work is run by the **tester subagent only** (one GPU owner), through
`bench/run.py` only, with `gpu-first` active (`tuned-adm active` and
`platform_profile=performance`), no build/CPU-heavy job beside an arm, intact
27G `systemd-run` guard, `-r 5` for e2e, Gemma model override
`GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
(`export BENCH_MODEL="$GEM"` for `k`/`ppl`; pass `--model "$GEM"` to `run.py p`),
q8_0 KV fixed on both arms, and the current shipped HIP gates held fixed
(`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; do not add the dropped sparse-quant
gate). Record binary SHA, sclk mean/max, raw tags under
`$BENCH_ROOT/results/runs/`. One owner at a time; order-reversed/interleaved
pairs; no build during measurements.

**Tier 0a — fresh baseline refresh on current 7-patch base (no code):**

```bash
BIN=/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin   # fresh rebuild
GEM=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
export BENCH_MODEL="$GEM"
GATES="--env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1"
for d in 0 16384 65536 131072; do
  bench/run.py b abs s0-gemma-hip-pp${d} "$BIN/llama-bench" $d --pp 2048 --tg 0 \
    --kv q8_0 --dev ROCm0 --reps 5 $GATES
done
bench/run.py b abs s0-gemma-hip-tg16384 "$BIN/llama-bench" 16384 --pp 0 --tg 128 \
  --kv q8_0 --dev ROCm0 --reps 5 $GATES
bench/run.py p s0-gemma-tr16384 "$BIN/llama-bench" 16384 --pp 2048 --tg 0 -r 3 \
  --marker softcap_f32 --model "$GEM" --kv q8_0 --dev ROCm0 $GATES
bench/run.py p s0-gemma-tr65536 "$BIN/llama-bench" 65536 --pp 2048 --tg 0 -r 3 \
  --marker softcap_f32 --model "$GEM" --kv q8_0 --dev ROCm0 --allow-deep-trace $GATES
```

Also run one `--dev Vulkan0` e2e sanity at 16K/64K/128K (no gates; same
binary) if not already covered by the current matrix; reference values are the
old profile/`BENCHMARKS.md` and iter21 op control 170.67 ms.

**Tier 0b — test-only probe binary (one env-gated probe build, reviewer
checked; no production patch):**

Add the unique D=512 GQA4 q8_0 perf/eval cases and the test-only
`GGML_CUDA_FA_TILE_512_CFG=0..3` variants described in Stage 0b; build
canonical dual via `bench/build_igpu.sh`; report rc, binary SHA, compile
VGPR/scratch if available. Tester runs:

```bash
PROBE=$BENCH_SRC/llama-iter24-probe/build/bin
CASE_Q8="kv=33280,nb=512,type_K=q8_0,type_V=q8_0"
CASE_F16="kv=33280,nb=512,type_K=f16,type_V=f16"
for cfg in 0 1 2 3 3 2 1 0; do
  bench/run.py op s0-op-hip-q8-cfg${cfg} "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
    --dev ROCm0 --case "$CASE_Q8" --env GGML_CUDA_FA_TILE_512_CFG=$cfg
done
bench/run.py op s0-op-hip-f16 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev ROCm0 --case "$CASE_F16"
bench/run.py op s0-op-vk-q8 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev Vulkan0 --case "$CASE_Q8"
bench/run.py op s0-op-vk-f16 "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
  --dev Vulkan0 --case "$CASE_F16"
# targeted correctness for each variant (filter matches the new eval cases;
# run one process per cfg, tester only)
for cfg in 1 2 3; do
  bench/run.py op s0-fa-test-cfg${cfg} "$PROBE/test-backend-ops" FLASH_ATTN_EXT \
    --test --dev ROCm0 --case "kv=33280,nb=512" --env GGML_CUDA_FA_TILE_512_CFG=$cfg
done
```

If existing cases already provide a decisive D=512 GQA4 q8_0 perf shape, use
that instead of adding a duplicate; if not, the probe cases above are the
approved shape. The same probe binary can also run `run.py op --dev Vulkan0`
on the exact q8_0/F16 cases to quantify the Vulkan coopmat1 vs HIP tile gap.
Optional cheap `nb=128` sibling at `kv=33280` for grid-dependence; keep the
probe set small and do not run an e2e matrix for a variant below the 1.08×
stop gate.

**Tier 1 — production candidate correctness (same binary, gate 0 vs 1):**

```bash
B="$BENCH_SRC/llama-iter24/build/bin"
GATE0="--env GGML_CUDA_FA_TILE_Q8_512=0"
GATE1="--env GGML_CUDA_FA_TILE_Q8_512=1"
RUN_GATES="--env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1"
for g in 0 1; do
  bench/run.py op iter24-fa-test-$g "$B/test-backend-ops" FLASH_ATTN_EXT --test \
    --dev ROCm0 $RUN_GATES --env GGML_CUDA_FA_TILE_Q8_512=$g
done
```

Require full `FLASH_ATTN_EXT` pass equal on both arms plus the new D=512 GQA4
eval case(s) (view/mask; nb 1/17/64/512/1024, q8_0 and F16; no trap /
`NO_DEVICE_CODE` / new unsupported). Also run decisive same-binary op order
`off1/on1/on2/off2` on the q8_0 D=512 GQA4 shape (`kv=33280,nb=512`) and
controls on D=256 q8_0 tile / D=512 F16 off/on flat (≤1 %).

**Tier 2 — quality hard gate (same binary, gate off vs on; q8_0 KV fixed;
shipped gates held fixed; reference = same-binary control):**

```bash
PP="$B/llama-perplexity"
export BENCH_MODEL="$GEM"
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_TILE_Q8_512=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_TILE_Q8_512=1"
bench/run.py k iter24-gemma-kld512 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
  --ctx 512 --chunks 4 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter24-gemma-kld1536 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
  --ctx 1536 --chunks 1 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter24-gemma-kld4096 "$PP" "$PP" --dev ROCm0 --kv q8_0 \
  --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE $TEST
```

`-c512 --chunks4 --ub512` exercises the 512-token Q tile (ncols1=8,
ncols2=4) on every full-attention layer; `-c1536`/`-c4096 --chunks1` exercise
longer KV accumulation at the same tile/launch and catch depth-only numeric
drift. Stock full-vocab logits reserve for ctx4096 is ~4.1 GiB (fits the 27G
guard with Gemma; if it refuses, report the limitation — do not extrapolate;
the streaming-tool build is an option only if both arms use it). Collect
mean/median/99.9/max KLD, top-p, `Mean PPL(Q)`/`PPL(base)` from these logs;
also run one direct PPL check at `--ctx 1536 --chunks 1 --ub 512` with gate
off/on if `run.py k` PPL is not sufficient. No numeric exception is
pre-registered: any mean/max/top-p beyond the same-binary control floor, or
PPL drift, is a numeric reject.

**Tier 3 — speed, no-regression, mechanism (same binary, gate 0 vs 1):**

```bash
for d in 0 16384 65536 131072; do
  for arm in off1 on1 on2 off2; do
    g=0; [ "$arm" = on1 -o "$arm" = on2 ] && g=1
    bench/run.py b abs iter24-pp-d${d}-$arm "$B/llama-bench" $d --pp 2048 --tg 0 \
      --kv q8_0 --dev ROCm0 --reps 5 $RUN_GATES --env GGML_CUDA_FA_TILE_Q8_512=$g
  done
done
# decode no-regression guard:
for d in 0 16384 65536 131072; do
  for arm in off1 on1 on2 off2; do
    g=0; [ "$arm" = on1 -o "$arm" = on2 ] && g=1
    bench/run.py b abs iter24-tg-d${d}-$arm "$B/llama-bench" $d --pp 0 --tg 128 \
      --kv q8_0 --dev ROCm0 --reps 5 $RUN_GATES --env GGML_CUDA_FA_TILE_Q8_512=$g
  done
done
# mechanism traces (marker softcap_f32; allow-deep-trace for 64K; at 16K and 64K off/on):
for d in 16384 65536; do
  for g in 0 1; do
    extra=""; [ "$d" = 65536 ] && extra="--allow-deep-trace"
    bench/run.py p iter24-prof-d${d}-off$g "$B/llama-bench" $d --pp 2048 --tg 0 -r 3 \
      --marker softcap_f32 --model "$GEM" --kv q8_0 --dev ROCm0 $extra --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_TILE_Q8_512=$g
  done
done
```

Add `--gtt-trace` to one 128K off/on pair to confirm no memory regression
(refactor has no new scratch; report base/peak/tail). If the 16K pair sits
near the bar or CI >1 %, add a third reversed round at the primary deep
shapes; do not weaken the bar. No 128K trace required (not needed to prove
mechanism; 64K is already allowed deep trace).

Reference comparisons: baseline e2e from Tier 0a and published
`BENCHMARKS.md`; iter21 op control 170.67 ms; same-binary gate-off arm for
every A/B; Vulkan op from Tier 0b; KLD base logits saved once by `run.py k`
and reused by any rerun with `--base-kld`.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Quality (hard):** same-binary gate-off vs gate-on KLD at the control
   floor on all Gemma shapes (`-c512 --chunks4`, `-c1536 --chunks1`,
   `-c4096 --chunks1`, all `--batch512 --ub512`, q8_0): mean **0.000000**,
   max **~4.3e-5** (≤~5e-5 null), top-p **100 %**; `Mean PPL(Q)`/`PPL(base)`
   identical/control-floor with no systematic drift. **No numeric exception
   is pre-registered**; any drift is a numeric reject, no retune exception.
2. **Correctness:** full `FLASH_ATTN_EXT` `test-backend-ops --test` passes on
   both gate values with identical counts plus the persistent D=512 GQA4
   q8_0/F16 view/mask/small-nb cases; no kernel fault/trap/`NO_DEVICE_CODE`
   or new unsupported case. Full `run.py op --test` counts recorded.
3. **Speed:** same-binary order-reversed paired `pp2048` mean **≥ +2 % e2e**
   at the primary deep shapes **16K and 128K** (and 64K), with both paired
   directions positive (third reversed round if near bar/CI >1 %); `d0`
   paired mean ≥ −1 %; `tg128` paired mean ≥ −1 % at 0/16K/64K/128K, not both
   directions losing. Stage 0/production decisive op must show **≥1.08×**
   (gate-on faster than gate-off, both orders). If op is not ≥1.08× or deep
   e2e is parity/negative, **reject/no-ship**; the speed bar is not waived
   (this is not a bit-exact capacity return, so no below-bar exception is
   pre-registered).
4. **Mechanism/generic:** off trace (`GGML_CUDA_FA_TILE_Q8_512=0`) matches
   base kernel name/counts/timings (16 full-tile calls per 2048 tokens; SWA
   `flash_attn_ext_f16<256,256,16,4>`, matmul/quant flat); on trace shows the
   same template with reduced full-tile time consistent with the op pairing
   and e2e; gate is default-off and off path is code/launch identical; no
   model/layer/expert/shape hardcoding (only generic config-table key
   `type_K=Q8_0, type_V=Q8_0, DKQ=512, DV=512, ncols=32` + env on RDNA);
   GTT report no regression (no new scratch).
5. **Post-accept only after reviewer accepts evidence:** commit diff on the
   iteration branch; add `patches/` entry and `manifest.tsv` row (next series
   position 8; `no-pr` + one-line reason unless an upstream ref is approved);
   add `GGML_CUDA_FA_TILE_Q8_512=1` to `bench/suite.json` `ours-hip` env only
   as the shipped config (code default remains 0/off); update `STACK.md`,
   `HISTORY.md`, `BENCHMARKS.md` and README headline tables with tag/base/
   date/flags; run `python3 bench/tools/check_docs.py` and `uvx ruff`; never
   put upstream PR/issue numbers in commit messages (docs only) and do not
   comment/push upstream without owner approval (PR #34900 is open).

## Risks and falsifiers

- **Config sensitivity is absent (main falsifier):** if `cfg0..cfg3` are all
  within ±3 % on the decisive op and no variant reaches 1.08×, the
  config-row hypothesis is falsified (bottleneck is elsewhere in the kernel,
  e.g. dequant instruction schedule/issue/LDS banking, not the
  F16-fallback row). Stop at Stage 0, ship nothing.
- **Occupancy hint too aggressive:** cfg3 forces ≤~170 VGPR/3 blocks; the
  compiler may spill heavily or fail. Falsifier: compile warning/error,
  VGPR/scratch rise, or op slower than cfg0 — drop variant; do not tune a
  fourth unapproved config in the same iteration.
- **Q8_0 dequant cost not config-addressable:** F16 vs q8_0 op comparison may
  show q8_0 slower than the F16 tile (unlike RDNA4 issue #30838 where they
  were near equal). That is not a config win; it points to a separate
  loader/conversion plan, not this one. Do not silently replace the direct
  loader.
- **Numeric drift:** changing `nthreads/occupancy/nbatch_fa/nbatch_K` (or a
  future ncols dispatch) could alter accumulation/reduction order; KLD at
  512/1536/4096 catches it. Any control-floor breach is a reject (no
  exception).
- **Decode/shallow regression:** the new row is keyed to ncols=32 prefill
  template and gate default-off; if the gate leaks to decode/small batches or
  d0/tg128 regresses >1 %, reject/return to plan. Do not add a model-specific
  guard.
- **Baseline drift / clock/measurement errors:** fresh profile differs from
  old `fca76e14b` or op control differs >10 % from 170.7 ms; stop and refresh
  baseline/clock rather than attributing a spurious gain. One-owner/package
  busy, `-r 5`, `gpu-first`, and interleaved pairs are mandatory.
- **Compile/binary cost:** env-gated compile-time config variants add one
  more kernel instantiation for the D=512 Q8_0 TU; if build time/binary
  growth is disproportionate, reviewer should reject the mechanism; prefer
  the smallest compile-time variant (host only selects one config per
  type/shape).
- **Vulkan comparison misread:** Vulkan op includes one-time f16 cache
  conversion and coopmat1 non-flip; do not treat Vulkan's e2e +23 % as an
  all-FA gap (non-FA is ~8 % at d0; FA ceiling ~1.25×). If the HIP control op
  is already near Vulkan op, adjust the expected e2e ceiling in the evidence
  and still apply the 1.08× gate.

## Next if it fails

Return raw evidence to the planner; do not improvise a new mechanism or retune
configs in the iteration branch. Re-rank using `CHECKLIST.md`/owner priorities:

1. **Stage 0 no variant ≥1.08× / config sensitivity falsified:** reject/no
   production patch, discard probe worktree; record op table (cfg0–3, F16,
   Vulkan) and compiler VGPR/scratch. Re-rank: next actionable checklist item
   is `q4-mulmat-ubatch` (shallow Q4_0 `mul_mat_q`, high) for the shallow
   prefill gap, unless the owner keeps deep Gemma as priority. If deep stays
   priority, write a **fresh plan** for a materially different hypothesis —
   e.g., inspect tile scheduling/KV-load order and compiler resource use
   (grid/parallel-blocks, K/V read ordering, L2 lockstep, or ncols=16 dispatch
   arm via its own op probe), or a direct q8_0→f16 conversion/F16-tile
   study (not a silent substitution; prior art #31234 chose in-tile dequant
   and iter21 rejects the existing WMMA config). Do **not** retry the existing
   D=512 WMMA path/config absent a materially different kernel/config
   hypothesis.
2. **Stage 1 op passes but paired e2e fails the 2 % bar (parity/negative at
   deep):** reject/no-ship; record paired summary and traces; do not re-tune
   in the same branch. Re-rank (likely `q4-mulmat-ubatch`, or a new measured
   plan only if trace/op shows a new mechanism); a sub-2 % result is parked
   with a reopen condition, not silently shipped.
3. **KLD/PPL drift beyond control floor:** numeric reject; no exception. If
   the configuration variant is otherwise bit-exact but a different variant
   is not tested numerically, return to planner for a fresh plan with the
   exactness-preserving variant; do not substitute a lower `-ub`/re-batch
   floor.
4. **Decode or shallow regression:** reject; the config row must not change
   the decode/small-batch template. Return to planner; do not add a shape
   exception without measurements and a new plan.
5. **Precondition/baseline failure (fresh rebuild, SHA, KLD control, profile
   mismatch, host/GPU busy):** stop; report; fix `current-base-rebuild`/host
   first, then re-run the fixed Tier 0 recon; do not start a GPU matrix on an
   unverified base.
