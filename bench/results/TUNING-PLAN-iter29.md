# TUNING-PLAN — iter29

Status: **planned, GPU not yet run**; active checklist item
`muse-prefill-attn-plan`. This iteration is narrowed to **one mechanism**:
an RDNA3.5 host-only, default-off dispatch probe that reuses already-compiled
D128 dense-attention kernels/materializations to test the Muse Glimmer 1.5
prefill global-attention WMMA spill/tile decomposition and the direct q8_0
tile. No new kernel, template instantiation, config row, barrier, cache hint,
or model/shape hardcoding. No source modification or GPU job by the planner;
implementation and the approved matrix are separate roles.

## Target

**Muse Glimmer 1.5 prefill on HIP/gfx1152: the D128 GQA16 dense prefill
attention kernel `flash_attn_ext_f16<128,128,8,8,...F16,F16>` (8×8, 64 Q
columns) and its alternatives at the same compiled width family, versus the
direct quantization tile sibling.**

Why this is the largest remaining deficit (measured profile
`bench/results/MUSE-PROFILE-2026-12-19.md`, r3, `gpu-first`, q8_0/q8_0 KV,
ub512, batch2048; ISA `bench/results/MUSE-ISA-2026-12-19.md`, baseline source
`/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`, build13526):

| depth | pp2048 t/s | timed batch ms | flash ms (share) | matmul Q4_K ms (share) | q8_0→F16 dequant ms | global vs SWA flash |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 101.08 ± 0.73 | 20,226.3 | 713.6 (3.5 %) | 18,154.1 (89.8 %) | 4.0 (0.02 %) | both small |
| 16K | 90.13 ± 0.01 | 22,676.3 | 3,186.2 (14.1 %) | 18,096.7 (79.8 %) | 21.9 (0.10 %) | global 2.242 s, SWA 0.944 s |
| 64K | 69.33 ± 0.13 | 29,483.9 | **9,938.4 (33.7 %)** | 18,107.5 (61.4 %) | 66.2 (0.22 %) | **global 8.992 s**, SWA 0.9465 s |

- The 13 global layers are linear in depth: **43.12 → 172.92 ms/call,
  2.24 → 8.99 s/batch, 4.01× for 4× n_kv**. The 39 SWA layers are flat at
  ~0.95 s/batch. The global WMMA work is ~3.2–3.4 TF against the practical
  F16 GEMM roof ~4.3 TF.
- Linear projections from the measured slope (labelled projections, not
  measurements): d256K flash ≈ 36.95 s of ~56.47 s batch (65.4 %, ~36.3 t/s);
  d384K flash ≈ 54.95 s of ~74.47 s batch (**73.8 %**, ~27.5 t/s). Matmul is
  flat at 18.1 s (61.4 % share at 64K, ~24 % at 384K), conversion is ≤0.22 %.
  There is no larger kernel deficit in the measured Muse prefill profile.
- Static cliff (`MUSE-ISA-2026-12-19.md`): selected
  `flash_attn_ext_f16<128,128,8,8,...,F16,F16>` uses **256/107 VGPR/SGPR,
  72 VGPR + 19 SGPR spills, 292 B private/thread, 166 scratch ops**, 19,264
  static instructions and 384 WMMA. Compiled D128 MMA siblings
  (`MUSE-ISA` spill matrix, all already compiled):

| ncols1 × ncols2 (total cols) | VGPR/SGPR | spills V/S | private B | static instr |
|---|---:|---:|---:|---:|
| 8 × 8 (64, selected baseline) | 256/107 | 72/19 | 292 | 19,264 |
| 16 × 4 (64) | 256/107 | **49/18** | **200** | 19,177 |
| 32 × 2 (64) | 256/107 | 70/18 | 232 | 19,562 |
| 8 × 4 (32) | 256/107 | 18/8 | 76 | 13,042 |
| 4 × 8 (32) | 256/107 | 25/8 | 104 | 13,042 |
| 8 × 2 (16) | 256/102 | 0/0 | 0 | 10,116 |
| `flash_attn_tile<128,128,8,8,...,Q8_0,Q8_0>` | 216/41 | **0/0** | 0 | 6,071 |

  The direct q8_0 tile is spill-free (33,792 B LDS, 1,024 dot2 + 1,024 packed
  FMA, 0 WMMA) but the dispatcher rejects it when
  `Q->ne[1]*(Q->ne[2]/K->ne[2]) > 64`; Muse at Q=512, GQA16 is 8,192. The
  baseline q8_0→F16 conversion is only 0.22 % at d64K, so the question is the
  spilled WMMA kernel/tiling balance, not conversion alone.
- Source dispatch read at upstream `075e6c75d9` (the baseline worktree must be
  re-checked at Tier 0 because carried patch 4 touches `fattn.cu`):
  `ggml_cuda_get_best_fattn_kernel()` selects `BEST_FATTN_KERNEL_MMA_F16` for
  this masked GQA-optimized D128 shape via the `amd_wmma_available` branch
  (`Q->ne[1]*ncols2 > 8`); `ggml_cuda_flash_attn_ext_mma_f16_get_ncols2()`
  returns the largest power-of-two divisor of GQA up to 8 = **8**;
  `switch_ncols1` then takes the widest `64/ncols2` branch = **8×8** at Q=512.
  `ggml_cuda_flash_attn_ext_tile_shall_use_quant()` returns false at
  Q×GQA=8,192>64; its final 128-head rule also rejects ncols=64. The compiled
  siblings exist (`switch_ncols2` has 8/4/2/1 cases; MMA `64/ncols2`,
  `32/ncols2`, `16/ncols2`, `8/ncols2` cases are present), so pure host
  dispatch can select them without new device code.

## Prior art

Checked before implementation against upstream PRs/issues (API/read at
2026-12-19), merged history (upstream `075e6c75d9` base source read), the
RDNA3.5 fork, and this repo's earlier probe.

1. **Internal prior rejection — iter26 (same shape family, different
   question).** `bench/results/TUNING-PLAN-iter26.md`,
   `TUNING-EVIDENCE-iter26.md`, `TUNING-VERDICT-iter26.md`:
   Nanbeige D128 GQA6 q8_0/q8_0 prefill (Q=512, kv=33,280) with fixed
   `ncols2=2`: baseline 32×2 was fastest; narrow 16×2 was **1.249× slower**,
   8×2 **2.243× slower**, direct dense tile **1.872× slower** (q8_0
   baseline 147,192 µs/run; 183,823; 330,189; 275,587 µs; F16 consistent).
   **Do not relitigate fixed-`ncols2` width narrowing.** Muse GQA16 allows a
   distinct experiment: hold total block width at 64 columns and change the
   **Q-token × GQA-head decomposition** (`8×8` vs `16×4` vs `32×2`), plus the
   direct q8_0 tile at GQA16/different KV. One 32-column `8×4` control is kept
   only to bound the half-width point; no 16-column or fixed-`ncols2` sweep.
2. **Upstream #28102, merged `16378d93f...` — CUDA/HIP Flash Attention
   tuning (gfx1201)** — https://github.com/ggml-org/llama.cpp/pull/28102.
   Source of the current RDNA `ncols2`/`switch_ncols1` selection and the
   warning not to retry GQA padding/width blindly; its R9700 measurements
   include pp512 at d40K 426.36→639.46 t/s and d150K 164.42→399.01 t/s with
   decode flat; its GQA6 choice keeps `ncols2=2` (~5 % on RDNA4 per iter26
   plan). **Adopt as base logic only** (already in base); do not change
   `ncols2` for ordinary selection, keep baseline gate 0 automatic, and only
   test the equal-total-width decomposition that #28102 did not measure.
3. **Upstream #31234, merged (`fe1563f36...` / `dcfe9e318...`) — CUDA: native
   q4_0/q8_0 K/V in the tile kernel** —
   https://github.com/ggml-org/llama.cpp/pull/31234. Native tile exists in
   our compiled baseline (`MUSE-ISA` direct q8_0 tile); its explicit dispatch
   cap is **64 Q columns per KV head**, chosen on RDNA4 R9700 because
   dequantizing every tile was slower above it. Its batch sweep measured
   q8_0 head-256 GQA16 kv=10000 nb=512 at 1.23× slower before the cap and
   1.00× with the cap; R9700 gains under the cap were e.g. Llama-3.1-8B
   D128 GQA4 pp512 ub4 d16K 182.21→241.02 t/s (1.32×) and decode
   49.52→54.13 @64K (1.09×). **Do not adopt as a claimed win for Muse**
   (Muse is 8,192 Q columns per KV head, far above the cap); test the already
   compiled direct q8_0 tile as a bounded arm to test whether RDNA3.5/D128
   differs. Tier 0 verifies the merge is an ancestor of `d830ee1d3` and that
   the tile sibling is selected by the forced arm.
4. **Upstream #30792, open — native q8_0 KV (and f16 K/q8_0 V) in the tile
   kernel** — https://github.com/ggml-org/llama.cpp/pull/30792. Decode-bs1
   motivation; gfx1151 MiniCPM-V 35B decode +19 % at 16K / +62 % at 63K,
   short context on par; no prefill-prefill decomposition result. It overlaps
   the q8_0 tile support already in base from #31234, not a prefill fix.
   **Not adopted** (no competing PR; decode is not this target).
5. **Upstream #32930, merged `30b90018...` — maskless MMA on RDNA** —
   https://github.com/ggml-org/llama.cpp/pull/32930. On gfx1152 maskless
   D72/D40/D80 improved 2.41–2.78×; already in base and irrelevant to Muse's
   masked prefill shape. **Not an arm.**
6. **Upstream #34629, open — masked MHA MMA on RDNA3/4** —
   https://github.com/ggml-org/llama.cpp/pull/34629. RDNA3 D128 MHA threshold
   results (+21 % at nb=48 etc.); explicitly RDNA3.5 not measured and GQA path
   not changed. **Not applicable** (Muse is GQA16, masked dense).
7. **Upstream #35041, open — pad GQA6 to 8 columns on RDNA3.5** —
   https://github.com/ggml-org/llama.cpp/pull/35041. Small-batch/speculative
   tile padding for GQA6, `nb<=8`, `kv>=32768`, no sinks; gfx1151 small-batch
   speedups up to 4.36×. **Not applicable** to Q=512 masked global prefill or
   GQA16; it would be a different selection/shape patch.
8. **`halo-box/strix-llama.cpp`** —
   https://github.com/halo-box/strix-llama.cpp. README advertises “WMMA path
   for D=256 prefill at depth, Q8_0 KV tile kernel for decode”; no D128
   prefill width/spill fix. Its earlier whole-tree gfx1152 transfer was
   measured in iter26/`STRIX-TRANSFER-2026-12-13.md`: prefill pp2048 d16K
   224.81 vs ours 274.2 t/s (−18.0 %), d64K 216.76 vs 221.5 (−2.1 %), decode
   +17.2 %; nothing D128-prefill to port. **Not adopted.**
9. **Measured reason for a homegrown probe:** no upstream or strix patch
   changes the selected D128 GQA16 `8×8` kernel at equal 64 columns; #28102
   intentionally fixed `ncols2` to a GQA divisor, #31234 proved the direct
   tile cutoff is architecture/workload-sensitive on R9700 but did not test
   gfx1152 or D128 GQA16, and iter26 only falsified fixed-`ncols2` narrowing
   on GQA6. The only way to know whether the 292 B scratch / 72+19 spills or
   the GQA decomposition is costing the ~3.2–3.4 TF rate is a direct
   same-binary Stage-0 A/B on gfx1152.

## Change

**Hypothesis.** The selected 64-column `8×8` D128 WMMA kernel's 72 V + 19 S
spills and 292 B/thread private scratch (166 static scratch ops) are part of
the ~3.2–3.4 TF / 4.3 TF gap, but the alternative decomposition at the **same
64-column block count** has a different Q/KV reuse and block geometry; the
spill-free direct q8_0 tile avoids both conversions and spills but uses scalar
dot2/pk-FMA instead of WMMA and dequantizes in every tile. Only measurement
decides.

**Iteration worktree (implementer, never modify the baseline):**
`$BENCH_SRC/llama-iter29` =
`/var/home/fine/llama-swap/bench/direct/src/llama-iter29`, branch
`iter29-muse-prefill-attn`, created from baseline
`/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`. Build the canonical
dual Vulkan+HIP configuration (`README.md` / `bench/build_igpu.sh` in
`steambox`); keep baseline binary
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` untouched. Report
candidate binary path and SHA-256. Only source candidate changes below.

**Production file: `ggml/src/ggml-cuda/fattn.cu` only (host dispatch).**

Add a cached env-gate helper in the same style as existing
`GGML_CUDA_FA_TILE_DECODE`, default **off/0**, RDNA3.5 only:
`GGML_CUDA_FA_RDNA35_D128_CFG`.

- `unset`/`0`/invalid value: exact baseline behavior; invalid warns once and
  behaves as 0.
- `1`: eligible shape forces `ncols2=4` (keeping the existing widest
  `64/ncols2` branch) → existing compiled
  `flash_attn_ext_f16<128,128,16,4,...F16,F16>` (16×4, total64; 49/18 spills,
  200 B private, 19,177 instr).
- `2`: eligible shape forces `ncols2=2` (widest branch) → existing compiled
  `flash_attn_ext_f16<128,128,32,2,...F16,F16>` (32×2, total64; 70/18 spills,
  232 B, 19,562 instr).
- `3`: eligible **q8_0/q8_0** shape returns `BEST_FATTN_KERNEL_TILE` before
  the quant-tile cutoff; the existing tile selector must launch
  `flash_attn_tile<128,128,8,8,false,false,Q8_0,Q8_0,false,false>` (direct
  q8_0 tile, 0 spills, 216/41, 33,792 B LDS). For F16/F16 or mixed types this
  arm is ineligible/no-op (stays baseline MMA), recording the type scope.
- `4`: bounded half-width control: eligible shape forces `ncols2=4` and the
  existing `32/ncols2` branch → `flash_attn_ext_f16<128,128,8,4,...F16,F16>`
  (8×4, total32; 18/8 spills, 76 B, 13,042 instr). It is a falsifier/control,
  not a claimed production candidate; no 16-column or 2×8/4×8 arms are added
  (iter26 already falsified fixed-`ncols2` narrow widths).
- `get_alloc_size` uses the same `ggml_cuda_get_best_fattn_kernel` selector,
  so the tile arm's scratch sizing stays consistent; MMA arms keep their
  existing F16 conversion scratch.

**Eligibility (generic device/shape predicates, no model/layer/expert
constants):** all of:

1. existing RDNA3.5 device predicate (gfx115x family; use the tree's actual
   predicate, never all RDNA/AMD);
2. plain dense F16 MMA path only: `Q->ne[0] == K->ne[0] == V->ne[0] == 128`;
   baseline would return `BEST_FATTN_KERNEL_MMA_F16` through the masked
   `amd_wmma_available`/GQA branch (not a sparse/tile/vec special case);
3. `gqa_opt_applies` true: `gqa_ratio >= 2`, mask present with
   `mask->ne[2] == 1`, `max_bias == 0`, `n_kv % FATTN_KQ_STRIDE == 0`, no
   indexed bias (`!ggml_flash_attn_ext_bias_is_indexed`), no `kv_rows`
   (`dst->src[5] == nullptr`), no sparse `n_kv_max` (`n_kv_max == 0`), no
   logit softcap (`logit_softcap == 0`), no sinks (`sinks == nullptr`), and
   `Q->ne[1] > 32/ncols2_baseline` so only the wide prefill branch is
   eligible (decode/small-Q untouched);
4. for arms 1/2/4 the forced `ncols2` divides `gqa_ratio` (4|GQA for 1/4, 2|GQA
   for 2) and the requested ncols1/ncols2 is an existing compiled D128
   instantiation; for arm 3 both K/V types are `Q8_0`, the dense tile supports
   that head size/type, and `n_kv_max == 0`/no sparse tile;
5. anything else falls back to the exact baseline branch; no fallback to an
   approximate kernel and no new template/case.

For Muse Q=512 GQA16, baseline ncols2=8, all arms satisfy
`512 > 32/8=4`; SWA (n_kv≤2560) and global (depth≥64K) both exercise the
selected symbol. A `Q8_0` tile forced at Q=512 is deliberately outside
#31234's 64-column cap and must be checked for the compiled 8×8 symbol.

**Off-path codegen contract.** Host-only edit; do not edit
`fattn-mma-f16.cuh`, `fattn-tile.cuh`, `fattn-common.cuh`, any kernel body,
or CMake/compiled instantiation lists. Gate `0`/unset must launch the exact
baseline symbols/configs; all existing D128 MMA/tile object metadata
(VGPR/SGPR/spills/private/LDS/static instr/WMMA) and normalized disassembly
must be unchanged from baseline; no new object/symbol/instantiation. Any
build-path/`__hip_cuid` text differences must be normalized and explained by
the iter26 controlled-prefix-map method.

**Test-only, removable fixture: `tests/test-backend-ops/attention.cpp`.**

Baseline `075e6c75d9` has no generic Muse-like D128 GQA16 `nh=2,nr23=[16,1]`,
`nb=512` fixture (iter26's added GQA6 fixture was deleted with that branch;
verify with `grep` in the iteration worktree before adding). Add a
removable/subclass fixture with unique, regex-safe tags appended to `vars()`:

- `iter29_tag=1`: eligible eval, D128 GQA16, `kv=512, nb=32`, `nh=2,
  nr23=[16,1]`, `mask=1, sinks=0, max_bias=0, logit_softcap=0, prec=f32`,
  F16/F16; `iter29_tag=2`: same with Q8_0/Q8_0.
- Perf tags (`nb=512`, same mask/head/GQA fields):
  `iter29_tag=3` q8_0 `kv=2560`; `=4` q8_0 `kv=16384`; `=5` q8_0
  `kv=65536` (decisive); `=6` F16/F16 `kv=2560`; `=7` F16/F16 `kv=16384`;
  `=8` F16/F16 `kv=65536`.
- Expected printed row must be verified before timing, e.g. for tag 5:
  `FLASH_ATTN_EXT(hsk=128,hsv=128,nh=2,nr23=[16,1],kv=65536,nb=512,mask=1,
  sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,
  type_V=q8_0,permute=[0,1,2,3],kv_view=1,v_is_view_of_k=0,n_kv_max=0,
  q_head_padding=0,mask_heads=1,mask_padded=0,iter29_tag=5)` (actual field
  order/fixture name printed by the test must be confirmed; `run.py op --case
  iter29_tag=5` is unique and bracket-free). No model/shape constants in
  `fattn.cu`; fixture is test-only and removed before any production commit
  unless reviewer adopts generic coverage.

No other files changed. No kernel scheduling/barrier/cache-policy change and no
`Q*GQA` cutoff relaxation for ordinary dispatch.

## Expected gain

Amdahl arithmetic from the measured profile: for kernel speedup
`r = t_old/t_new` and measured flash share `s`, batch speedup is
`1/[1 - s(1 - 1/r)]`, so relative time reduction/e2e t/s gain is
`s · (1 - 1/r)`. Projected depths are explicitly not measurements.

| depth | measured/projected flash share `s` | r=1.08 | r=1.15 | r=1.20 | r=1.30 | r=1.50 |
|---:|---:|---:|---:|---:|---:|---:|
| d0 (measured) | 3.5 % | +0.26 % | +0.46 % | +0.58 % | +0.81 % | +1.17 % |
| d16K (measured) | 14.1 % | +1.04 % | +1.84 % | +2.35 % | +3.25 % | +4.70 % |
| **d64K (measured)** | **33.7 %** | **+2.50 %** | **+4.40 %** | **+5.62 %** | **+7.78 %** | **+11.24 %** |
| d256K (projected) | 65.4 % | +4.84 % | +8.53 % | +10.90 % | +15.09 % | +21.80 % |
| d384K (projected) | 73.8 % | +5.47 % | +9.63 % | +12.30 % | +17.03 % | +24.60 % |

- The Stage-0 pre-registered bar is **r ≥ 1.08**; at d64K that is **+2.5 %**
  if the speedup applies to the full flash share (SWA + global), or **+2.26 %**
  conservatively if only the deep global shape improves (global 8.992 s /
  29.484 s = 30.5 % share). Both clear the project +2 % e2e bar at d64K;
  d16K is only ~+0.7–1.0 % and d0 below noise, so this iteration must prove
  no shallow/16K regression rather than claim a shallow win.
- The d384K line says the same arithmetic gives up to +5.5 % at merely
  r=1.08, but that depth is a **projection** (~156 min fill, not in this
  matrix).
- Confidence is deliberately low-to-moderate because prior art is mostly
  negative for direct tile above 64 Q columns and for narrow blocks: arm 1 is
  the only equal-width sibling with materially fewer spills (292→200 B,
  72/19→49/18 spills); arm 2 barely changes spills and tests GQA
  decomposition; arm 3 pays scalar dot2/pk-FMA and per-tile dequant; arm 4 is
  a width falsifier. The Stage-0 screen is designed to reject cheaply if the
  spill hypothesis is wrong. No capacity/below-bar exception is claimed: a
  tile scratch reduction is not a capacity return unless measured ≥100 MB and
  bit-exact, and this plan does not pre-register that exception.

## Test matrix

All GPU runs by the **tester subagent alone** (single GPU owner), through
`bench/run.py` only, under `gpu-first` (`tuned-adm active` = `gpu-first`,
platform profile `performance`), `MemoryMax=27G`/`MemorySwapMax=0`, no
build/compiler/quantizer/compressor or other CPU-heavy job during any arm, no
`BENCH_ALLOW_BUSY`, and no stale GPU process. Record binary SHA, sclk
mean/max where available, exit status and raw runs under
`$BENCH_ROOT/results/runs/iter29-*`. Model:
`MUSE=/var/home/fine/gitclones/llama.cpp/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`;
KV fixed **q8_0/q8_0** all arms; shipped env fixed
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (do not add the dropped sparse-quant
gate). Reference for all A/B is the **same candidate binary gate 0**; absolute
anchors for sanity are `MUSE-PROFILE-2026-12-19.md` (d0/16K/64K), not a
different binary or stock upstream.

**Tier 0 — worktree/source/build/static precondition (implementer, reviewer;
no GPU timing).**

- Create the worktree from `d830ee1d3`; do not modify `/var/home/fine/gitclones/igpu-build`
  or the baseline binary. Verify in the worktree:
  `git merge-base --is-ancestor 16378d93f... HEAD` (#28102),
  `git merge-base --is-ancestor fe1563f36... HEAD` (#31234), and inspect
  `fattn.cu`/`fattn-tile.cu`/`fattn-mma-f16.cuh` for the dispatch lines
  described above; confirm the existing compiled D128 variants and tile
  sibling, and that patch 4 has not changed this prefill branch. If the
  worktree differs or the gate cannot be host-only, stop and return to
  planner.
- Build canonical dual Vulkan+HIP via `bench/build_igpu.sh` in `steambox`;
  report rc, object count, binary SHA-256. Compare all baseline 172 objects
  and normalized device disassembly/metadata: no new object/symbol/function;
  target `<128,128,8,8>`, `<16,4>`, `<32,2>`, `<8,4>`, tile F16 and tile Q8
  metadata/counters identical; gate 0 launch and symbol identical to baseline.
  Use controlled prefix-map normalization if residual path/`__hip_cuid` text
  differs.
- Confirm the forced tile arm selects
  `flash_attn_tile<128,128,8,8,...Q8_0,Q8_0>` (not another tile variant) and
  that all four MMA/tile arms have no new template instantiation. Verify the
  exact printed fixture rows for tags 1–8 before any timing.

**Tier 1 — correctness (tester, same candidate binary; stop on any failure).**

- Full `FLASH_ATTN_EXT --test --dev ROCm0` for gates **0,1,2,3,4** (baseline
  reference 4715/4715; new fixture adds two eval cases, so record the actual
  count and require equal/expected pass count each gate, 3/3 backends passed,
  no `FAIL`/`ERROR`/trap/`NO_DEVICE_CODE`/fallback).
- Targeted new eval tags 1 (F16/F16) and 2 (Q8_0/Q8_0) for every gate; both
  must pass for all gates. Eligibility at `nb=32` satisfies
  `Q->ne[1] > 32/ncols2_baseline` so arms enter their compiled cases.
- Invalid gate values (`-1`, `999`, `abc`) on tag 1/2: warn once, behave as
  off/0, same pass count; no crash/fallback.
- Targeted ineligible shapes under gates 0–4 must be unchanged: non-GQA/MHA
  (`nr23=[1,1]`), maskless, sinks, `kv_rows`, indexed bias, logit softcap,
  D256, short `nb<=4`, and a sparse `n_kv_max`/forced sparse hint. Full
  `FLASH_ATTN_EXT --test` already covers the grid; record explicit
  ineligible-case logs for at least one representative each with unique
  filters. Any new fallback/NO_DEVICE_CODE is a stop.
- If any arm fails correctness or falls back, remove that arm from timing; do
  not measure it.

**Tier 2 — Stage-0 single-op screen (tester, same binary; stop gate).**

Use the six perf tags 3–8 (`kv=2560`, `16384`, `65536` × q8_0/F16), all with
`nb=512`, `nh=2,nr23=[16,1]`, mask/softcap/bias/sinks as above. Expected
per-run work at `kv=65536` is ~550 GFLOP/run; verify one target row per run
and `run.py op` literal filter `iter29_tag=<N>`.

- For each KV type and depth, run gates in interleaved order
  `0,1,2,3,4,4,3,2,1,0` (one forward/reverse cycle; each invocation through
  `bench/run.py op <tag> "$CAND/test-backend-ops" FLASH_ATTN_EXT --dev ROCm0
  --case iter29_tag=N --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1
  --env GGML_CUDA_FA_RDNA35_D128_CFG=g`). Add a second reversed cycle only if
  a candidate is near 1.08×, directions disagree >1 %, or gate-0 drift >1 %.
  `run.py op` may not record sclk; record any sampled clocks and discard/rerun
  obvious clock-ramp anomalies.
- **Stop condition/selection:** continue to Tiers 3–4 only if one arm is
  **≥1.08× faster** than gate 0 on the decisive q8_0 `kv=65536` tag 5 in
  both interleaved directions (or paired mean ≥1.08× with CI <0.5× effect),
  with F16 tag 8 consistent in direction and **no >1 % regression** at
  shallow/deep tags 3/4/6/7. If several pass, select the fastest tag-5 arm,
  breaking ties by tag-4 speed and simplicity; no new arms/config changes.
  If no arm meets the bar: stop; no KLD/PPL/e2e matrix, no production patch;
  record raw op table and re-rank.

**Tier 3 — quality hard gate (same binary, gate 0 vs selected winning arm,
only after Tier 2 passes; KV q8_0/q8_0, shipped env fixed).**

`run.py k` same-binary pairs, with the same `-c`, `--chunks`, `--batch` and
`--ub` for both arms and a gate-0-vs-gate-0 null on at least one shape:

- `--ctx 512 --chunks 4 --batch 512 --ub 512` (standard c512 path; prefill
  Q=512 with q8_0 KV and D128 GQA16; exercises the selected dispatch).
- `--ctx 4096 --chunks 1 --batch 512 --ub 512` (deeper KV accumulation,
  Q=512; fits the 27 G guard; full-vocab logits reserve ~3.3 GiB at 4096;
  do not substitute 16K without a planner/memory check).
- Decode-shaped PPL guard is not required because the gate explicitly
  excludes `Q->ne[1] <= 32/ncols2` (and Q=1); full FLASH_ATTN_EXT Q=1 eval
  coverage protects it. If budget permits, an optional `--ctx 4096 --ub 1
  --chunks 1` PPL may be recorded, but it is not allowed to replace the
  prefill KLD shapes.

Contract for the winning arm:

- Gate 0 vs gate 0 null must meet the **binary control floor** (mean KLD
  ~0.000000, max ≤4.3e-5, top-p 100 %, identical PPL).
- Because changing ncols1/ncols2 or tile/dequant/dot grouping re-associates
  the same exact F16/q8 arithmetic, the pre-registered measured **full-vocab
  re-batching floor** is the numerical resolution for gate 0 vs winning arm
  at both shapes: **mean KLD ≤0.0114, top-p ≥97.5 %, |PPL_on/PPL_off - 1|
  ≤1.06 % with no systematic sign**. Report mean/median/99.9/max/top-p/PPL
  for every shape, alongside the floor context from
  `bench/results/kld-upstream-summary.txt` (mean 0.011436 ±0.001126, median
  0.000418, 99.9 % 0.434086, max 0.465411, top-p 97.549 ±0.484 %, PPL ratio
  1.010629 ±0.006124). No approximate work reduction, skipped masks/rows, or
  reduced-precision replacement is allowed; if observed, reject regardless
  of drift. If an arm is bit-identical/control-floor, record that; otherwise
  this explicit exact-reassociation pre-registration is the only allowance.

**Tier 4 — real-model trace/e2e (same binary, gate 0 vs winning arm, only
after Tiers 2–3 pass).**

- Prefill e2e `pp2048` via `bench/run.py b abs` at **d0, 16384, 65536**,
  `--model "$MUSE" --pp 2048 --tg 0 --ub 512 --batch 2048 -r 5 --dev
  ROCm0 --ctk q8_0 --ctv q8_0`, shipped env plus gate value, order-reversed
  interleaved **off,on,on,off** at each depth (tags `iter29-pp-d<d>-<arm>`).
  Add a third reversed round if near the +2 % bar or CI >1 %. d64K has
  ~15 min fill per run; run only after and only for the selected winner, and
  report headroom/GTT. Reference is same-binary gate 0; compare absolute
  sanity to `MUSE-PROFILE-2026-12-19.md` (101.08 / 90.13 / 69.33 t/s at
  d0/16K/64K) without treating it as a different-binary gate.
- Mechanism trace via `bench/run.py p` at **d0 and d16384** for both arms:
  `--model "$MUSE" --pp 2048 --tg 0 --ub 512 --batch 2048 -r 3 --marker
  softcap_f32 --tokens 2048` (same config as profile), parse with
  `trace_bins.py` using the marker; confirm gate 0 launches
  `flash_attn_ext_f16<128,128,8,8,...F16,F16>` and winner launches the
  selected compiled symbol (`16×4`, `32×2`, `8×4`, or direct q8_0 tile),
  same attention call count per ubatch (39 SWA + 13 global × ubatches), same
  combine/mask/kernel topology, and no new/fallback/approximate kernel.
  For MMA arms the q8_0→F16 conversion counts remain as baseline; for the
  tile arm the conversion/dequant scratch calls disappear and the direct
  q8_0 tile appears. Check flash-bin time ratio is consistent with Tier 2 and
  e2e share. A `d64K` trace (`--allow-deep-trace`, ~15 min fill per arm) is
  run only if the d16K trace does not resolve symbol/mechanism or e2e d64K
  is near the accept bar.
- Optional decode guard if budget allows: `run.py b abs` `tg128` at d0/d16K
  gate 0 vs winner, order-reversed, `-r 5`, KV q8_0; expected flat because
  gate excludes Q=1. Its omission does not waive the full Q=1 correctness
  tests.

**Tier 5 — delivery only after acceptance.** Commit on the iteration branch;
add the production patch to `patches/` and `patches/manifest.tsv` at the next
series position (7; current series is 6), with `no-pr` + measured reason
unless an upstream ref is separately approved; update `STACK.md`,
`HISTORY.md`, `bench/suite.json` suite env only if it should ship (code
default stays 0/off), and after acceptance `BENCHMARKS.md`/README headline
tables with date/tag/base/flags. Remove the test-only fixture and iteration
wording unless the reviewer adopts generic coverage; run
`python3 bench/tools/check_docs.py` and `uvx ruff check/format bench` if
Python changes exist. Do not comment on/push upstream or open a competing PR
without owner approval; no upstream PR/issue numbers in commit messages. On
reject, delete the worktree/branch; retain raw runs.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Correctness (hard):** full `FLASH_ATTN_EXT --test --dev ROCm0` passes
   with expected counts on gate 0 and the winning arm (and every measured
   arm where run), 3/3 backends; targeted eligible D128 GQA16 Q=512 eval
   cases pass for q8_0/q8_0 and F16/F16; invalid gate values warn/stay off;
   all listed ineligible shapes unchanged; no trap/`NO_DEVICE_CODE`/fallback.
2. **Quality at the path's control (hard):** gate-0 null meets the
   **same-binary control floor** (mean 0.000000, max ≤4.3e-5, top-p 100 %,
   identical PPL). Gate 0 vs winning arm on both `-c512 --chunks4` and
   `-c4096 --chunks1` (`--ub512`, KV fixed q8_0/q8_0) is accepted only if
   the same exact operation set is preserved (no approximation/approximate
   work reduction) and the full-vocab measured re-batching floor holds:
   **mean KLD ≤0.0114, top-p ≥97.5 %, |PPL_on/PPL_off - 1| ≤1.06 % with no
   systematic sign** (report full stats and floor context). If the result is
   at the stricter control floor, record that; if any shape exceeds the
   pre-registered floor, reject—no retune/substitute floor. This is the only
   numeric exception pre-registered; approximate/altered-math paths are not
   allowed regardless of speed.
3. **Speed — Stage-0 screen:** winning arm **≥1.08× faster** than gate 0 on
   the decisive q8_0 D128 GQA16 `kv=65536, nb=512` case in both interleaved
   directions (or paired mean ≥1.08× with CI <0.5× effect); F16 control
   consistent in direction; **no >1 % regression** on q8_0/F16 at kv=2560
   and kv=16384 for the winning arm. No arm meeting the bar = reject at
   Stage-0 (no production patch, no KLD/e2e; retain evidence and re-rank).
4. **Speed — e2e:** same-binary order-reversed `pp2048` paired mean
   **≥+2 % at d64K** (both paired directions positive; third reversed round
   if near bar/CI >1 %); **no >1 % regression at d0 or d16K** (paired mean
   ≥−1 % and not both directions losing); GTT no regression. d256K/d384K
   remain projections unless a separately approved deep run is made; do not
   quote them as measured. **No below-bar exception is pre-registered**
   (no bit-exact/removed-work/capacity waiver is claimed; tile scratch
   reduction alone is not a capacity claim).
5. **Generic/gate/off-path contract:** env
   `GGML_CUDA_FA_RDNA35_D128_CFG` defaults off/0 and is RDNA3.5-only;
   eligible only plain masked dense D128 GQA geometry with no indexed
   bias/kv_rows/sparse/softcap/sinks; no model/layer/expert/shape constants
   in `fattn.cu`; gate 0 launches identical baseline kernel symbols/config
   and all existing object metadata/normalized codegen match baseline; no
   new template instantiation/object; ineligible shapes exact baseline.
6. **Mechanism/measurement:** model trace shows the selected existing
   compiled kernel symbol with same call topology (and conversion behavior
   per arm), flash-time change consistent with Stage-0 and e2e, no
   new/fallback kernel; all runs same-binary paired/interleaved under
   `gpu-first`/27 G/no busy jobs with recorded binary SHA and clocks where
   available.
7. **Delivery hygiene if accepted:** reviewed diff matches plan; Stage-0
   fixture removed for production unless adopted; patch + manifest entry at
   next series position with a measured reason; docs/BENCHMARKS/README
   updated; `check_docs.py`/`ruff` pass; no upstream PR/issue numbers in
   commit messages; worktree/branch retained only if accepted (deleted on
   reject).

## Risks and what would prove the plan wrong

- **Main falsifier — spills are not the limiter:** all arms 1–4 are
  <1.08× (or parity/±3 %) at decisive tag 5. Then the 72+19-spill WMMA
  kernel is limited by WMMA issue/latency, softmax, or K/V traffic rather
  than 292 B scratch; narrower/decomposed variants add block or per-column
  overhead, and direct tile loses WMMA throughput. Stop at Tier 2, do not add
  config rows/barriers/other arms in this branch.
- **Prior-art direction risk:** #31234 explicitly measured direct tile slower
  above 64 Q columns on R9700, and iter26 measured narrow widths/tile
  1.25–2.24× slower on GQA6; both predict failure of arms 3/4 (and maybe
  2). The plausible arm is 1 (same 64-column total, fewer spills); if it also
  loses, the equal-width decomposition hypothesis is falsified. Conversely,
  if arm 2 wins despite nearly unchanged spills, the mechanism is GQA/block
  reuse or scheduling, not spill reduction; if arm 3 wins despite prior
  direction, the reason must be shown in trace/e2e and must clear the full
  KLD floor.
- **Numerical risk:** changing ncols1/ncols2 re-associates f16 reductions;
  the direct tile changes dequant/tile/dot grouping and uses dot2/packed FMA
  rather than WMMA. Any KLD/PPL beyond the pre-registered measured floor, any
  systematic PPL sign, or any altered operation/approximate shortcut is a
  reject. Full correctness and ineligible-shape checks catch gate leaks to
  indexed bias/kv_rows/sparse/softcap/D256/decode.
- **Off-path codegen/leak risk:** a default-off runtime branch in host code
  must not alter any device function/object or accidentally force a tile
  variant/scratch size; Tier 0 static comparison and Tier 1 full tests are
  the proof. If the tile dispatch does not select the compiled 8×8 Q8_0
  symbol or `get_alloc_size` mismatches, stop/replan rather than adding a new
  kernel path.
- **Measurement/budget risk:** package shares 65 W with CPU, thermal drift
  ±2–3 %, and short `run.py op` arms can sit on clock ramps. Interleaving,
  F16 controls, repeat cycles if drift >1 %, and no busy builds are required.
  d64K e2e/trace fills are very long (~15 min/run); do not skip stages or
  substitute a different shape/depth. If the session cannot complete the
  compulsory d64K e2e or KLD, report the missing tier explicitly and do not
  extrapolate an accept.
- **Baseline mismatch:** if the actual `d830ee1d3` worktree differs from the
  upstream dispatch read (patch 4 or another carried patch changes the
  prefill branch), or expected compiled variants/symbols are absent, stop at
  Tier 0 and return to planner.

## Next if it fails

Return to planner with raw evidence; **do not improvise a new kernel,
config row, ncols2/width sweep, barrier or cache hint in this branch.**
Delete the probe worktree/branch on rejection and retain raw runs.

1. **Stage-0 <1.08× (or shallow/deep regression):** reject/no production
   patch; record all op rows, metadata and controls. Re-rank per
   `CHECKLIST.md`/`HANDOFF.md`: next high **`muse-profile-dflash`** (draft
   decode vs target verify vs feature injection/DFlash2 readback), and next
   shallow prefill mechanism **`q4-mulmat-ubatch`** (Q4_K MMQ is 89.8 % of
   measured d0 batch and flat 18.1 s, 61.4 % at d64K; scheduling/L2/ubatch
   sweep, not a spill fix). `wmma-d256-spill-probe` remains the other D256
   model-class probe. Conversion, `quantize_q8_1`, and cache-hint paths are
   already below their measured material share and should not be promoted
   without new trace evidence.
2. **Stage-0 passes but d64K e2e <+2 %:** reject/no-ship (below-bar result may
   be parked only with a new trace/mechanism condition; no pre-registered
   exception here). Re-rank the same candidates; do not silently ship a
   sub-bar gate.
3. **KLD/PPL beyond the pre-registered measured floor (or any approximate/
   altered-math finding):** numeric reject; no retune/substitute floor;
   restore exact baseline off path, delete branch, re-rank.
4. **Mechanism/trace mismatch or gate leak:** reject/return to planner; fix
   only if the plan itself was mis-specified, otherwise next target.
5. **Precondition failure (baseline mismatch, missing ancestor/symbol, wrong
   profile, busy package, build failure):** stop and report; fix the
   baseline/host and rerun Tier 0 before any GPU matrix. If an arm is accepted
   after all tiers, proceed to Tier 5 delivery and update published rows in
   the same session.
