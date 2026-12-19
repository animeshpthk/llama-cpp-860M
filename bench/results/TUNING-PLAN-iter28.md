# TUNING-PLAN — iter28

## Target

**Nanbeige4.3-3B q8_0/q8_0 decode attention on HIP (gfx1152): the D=128 GQA-6
Q=1 `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,false,false>` kernel reading the
shared K/V head once per query head instead of once per GQA group.**

This iteration is narrowed to **one mechanism**: a default-off, host-gated,
RDNA3.5-only **GQA-grouped vector decode kernel path** that gives one block a
whole KV head's query-head group (up to 8 query heads, grouped generically)
and reuses one staged raw K/V tile across the heads, while preserving every
query head's baseline `fattn-vec` arithmetic exactly (same Q q8_1 quantization,
same K int8 dot/lane reduction, same V dequantization/accumulation order, same
128-row chunk boundaries and `grid.y` KV partition, same combine reduction).
No model/layer/expert/GQA-ratio constant; no tile/MMA precision-path change;
no approximate work reduction; no F16 conversion; no new kernel body inside
existing template instances.

Why this is the largest remaining deficit (numbers from
`bench/results/NANBEIGE-DECODE-KV-2026-12-19.md` and
`bench/results/MODEL-ISA-AUDIT-2026-12-19.md`, baseline `98ab422e0`):

| trace | total ms/tok | `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` | share | other |
|---|---:|---:|---:|---|
| d0 q8_0/q8_0 | 63.80 | 1.27 ms | 2.0 % | Q6_K matvec 50.89 ms (94.8 GB/s, roof); Q8_0 matvec 10.45 ms (94.4 GB/s, roof) |
| d16K q8_0/q8_0 (decode-only) | **129.38** | **63.92 ms** | **49.4 %** | matvec total 63.35 ms (~92 GB/s, weight roof); other ~2.1 ms |
| d64K q8_0/q8_0 | 571 ms (1.75 t/s) | not decomposed; scales with KV | grows with depth | matvec flat at weight roof |

- Nanbeige is pure dense 22 physical blocks looped ×2 = 44 logical layers,
  D128 Q48/KV8 **GQA6**, q8_0/q8_0 dense causal decode; no SWA/recurrent/MoE.
- d0 is at the active-weight memory roof (~5.81 GB/token at 91 GB/s; Q6_K/Q8_0
  matvec 94.8/94.4 GB/s vs 94/102 GB/s roofs). **Do not target d0 matvec.**
- At 16K, one-read q8_0 K/V is **1.57 GB/token ≈ 16.7 ms at 94 GB/s**; the
  vec kernel takes **63.92 ms/token (~4× its single-read traffic floor)**.
  Static vec kernel: 190 VGPR / 89 SGPR, 0 spills, 1,280 B fixed LDS, 2,412
  instructions, 64 `v_pk_fma`, 0 `v_dot2`, 189 `cvt`. The vec kernel assigns
  one block per query head (`head = blockIdx.z`, K/V offset `head /
  gqa_ratio`), so the six query heads of each KV head stream the same K/V rows
  separately. Removing that reread is the only lever with a multi-x attention
  speedup; the owner's floor estimate is **~12 t/s at 16K / ~8 t/s at 64K** if
  GQA reread is removed, which at 16K corresponds to attention falling from
  63.92 ms toward its 16.7 ms traffic floor.
- `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` also lists the native
  tile/MMA alternatives: D128 GQA6 prefill width was already rejected in
  iter26; Q6_K forced-MMQ was already rejected in iter27. No other Nanbeige
  decode kernel has the 49 % share plus a ~4× traffic deficit.

### Current dispatch selection (baseline source + audit; verify in worktree Tier 0)

At upstream `c000059b` (+ carried 7-patch series, baseline `98ab422e0`), for a
plain dense D128 GQA6 Q=1 q8_0/q8_0 decode with a shared mask, `max_bias=0`,
`logit_softcap=0`, no sinks/bias/kv_rows and aligned `n_kv % 256 == 0`:

1. `gqa_opt_applies` is true (`gqa_ratio >= 2`, `mask->ne[2]==1`, `max_bias==0`,
   `n_kv % FATTN_KQ_STRIDE == 0`, aligned non-quantized tensor strides).
2. The HIP sparse-tile gate (`#32741` + patch
   `hip-fa-decode-tile-rdna35`) requires `n_kv_max > 0`,
   `tile_shall_use_sparse` and, on RDNA3.5 quantized decode,
   `gqa_ratio >= gqa_tile_min` with `gqa_tile_min = 8`
   (`GGML_CUDA_FA_TILE_DECODE` env override; patch file
   `patches/hip-fa-decode-tile-rdna35.patch`). Nanbeige dense decode has
   `n_kv_max == 0` (not a sparse-mask graph) and GQA6 < 8, so this gate does
   not select tile.
3. The earlier RDNA3/RDNA4 quantized tile preference
   (`ggml_cuda_flash_attn_ext_tile_shall_use_quant`) calls
   `tile_can_use_quant` + the `ncols` heuristic in `fattn-tile.cu`. For
   GQA6, `ncols2=2`; with `Q->ne[1]=1`, `ncols = max(ncols2, 2) = 2`. The
   guard `(K->ne[0] == 128 || 256) && ncols >= 4 && ncols <= 32` returns
   **false** (and `ncols2 < 2` / `ncols == 4 && ncols2 == 2` guards also
   reject narrow shapes). Thus GQA6 Q=1 falls through to the vector branch.
   GQA4/GQA8 Q=1 have `ncols=4/8` and take the tile kernel before vec.
4. `can_use_vector_kernel` is true; quantized K/V and `Q->ne[1] <= 2` return
   `BEST_FATTN_KERNEL_VEC`, launching
   `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,false,false>` with
   `ncols=1`, `nthreads=128` (4 warps), `grid.y` parallel KV blocks, and
   `flash_attn_combine_results<128>` when `parallel_blocks > 1`.

Compiled metadata relevant to the alternatives (audit `results.json`,
`98ab422e0`): `<128,128,1,2,Q8_0,Q8_0>` tile = 85 VGPR / 41 SGPR, 0 spills,
5,248 B LDS, 1,597 instr, 64 dot2/64 pk_fma (falls back to the F16 D128
`ncols=2` config loader; no tuned q8_0 `ncols=2` row); `<128,128,1,8,Q8_0,Q8_0>`
tile = 93 VGPR / 0 spills, 2,574 instr (exists, but cannot be selected for
GQA6 without padding/head-wrap semantics — `head0 = blockIdx.z*ncols2` assumes
`ncols2` divides `gqa_ratio`, and `<128,128,1,8,F16,F16>` MMA is an 8-instr
stub). `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` = 190 VGPR / 89 SGPR, 0 spills,
1,280 B LDS, 2,412 instr.

## Prior art

Checked 2026-12-19 against upstream PR/issue search, current upstream source,
merged history, `halo-box/strix-llama.cpp` README/commits/file search, and the
baseline audit/patches. Links and measured comparisons:

1. **PR #31234, merged `fe1563f36b91a9c99b99e1a347e43edde8e5f880` (2026-12-14)**
   — https://github.com/ggml-org/llama.cpp/pull/31234 — “CUDA: use q4_0 and
   q8_0 K/V in the tile kernel”. Adds native q4_0/q8_0 tile K/V (dequant on
   tile load), and makes RDNA3/RDNA4 prefer tile ahead of vec/WMMA for GQA
   shapes **at 4 to 32 Q columns per block** (head 64: 4 columns; head 128/256:
   4–32 columns); RDNA3/3.5 was enabled but **not tested or measured by the
   author**. RDNA4 (gfx1201) measured tg128 Llama-3.1-8B D128 GQA4 q8_0:
   d0 1.00×, 16K 1.02×, 32K 1.05×, 64K 1.09×, 128K 1.11×; Qwen3.6-35B D256
   GQA8 q8_0: 32K 1.07×, 64K 1.15×. **Present in baseline** (`c000059b` is
   after Dec 14; verify with
   `git -C /var/home/fine/gitclones/igpu-build merge-base --is-ancestor
   fe1563f36b91a9c99b99e1a347e43edde8e5f880 HEAD` → expect true). This is the
   source of the existing native q8_0 tile path and the `ncols >= 4` dispatch
   guard that excludes GQA6 Q=1 (`ncols=2`). **Not chosen as iter28's
   mechanism**: it only shares 2 GQA heads for GQA6, measured +2–15 % on
   RDNA4 (not the ~4× floor), and switching q8_0 decode from vec to tile
   changes the KQ arithmetic path (vec quantizes Q to q8_1/int8 dot; tile
   converts Q and dequantized K/V to F16/dot2), so it is not bit-exact or a
   pure reduction re-association under the project floor rules.

2. **PR #30792 (open, Woody-Hu)** —
   https://github.com/ggml-org/llama.cpp/pull/30792 — “CUDA: native q8_0 KV
   (and f16 K / q8_0 V) in the flash-attn tile kernel”. Same native-tile idea
   on gfx1151: MiniCPM-V 4.7 35B-A3B qwen35moe q8_0 tg t/s 16K 50.05→59.56
   (+19 %), 64K 31.19→50.51 (+62 %); f16-q8_0 16K +22 %, 64K +77 %; q8_0/q8_0
   part is superseded in baseline by #31234, f16-q8_0 pair not compiled.
   Open/not merged; verify not ancestor (expect false). The same arithmetic-path
   caveat applies; its q8_0/q8_0 benefit is tile sharing, not GQA-grouped vec.

3. **PR #35041 (open, fhanuman, 2026-12-17)** —
   https://github.com/ggml-org/llama.cpp/pull/35041 — “HIP: pad GQA 6 to 8
   columns for small batches at long context on RDNA3.5”. Host
   `get_ncols2` returns `ncols2=8` for GQA6 `Q->ne[1] <= 8`, `nh_kv >= 8`,
   `n_kv >= 32768`, no sinks. On gfx1151 F16 D128 GQA6 KV-cache layout:
   **1 token unchanged (1.00×)** because the MMA threshold
   `Q->ne[1]*ncols2 > 8` is false at Q=1; 2 tokens 3.25×, 3 tokens 1.21×,
   4 tokens 1.28×, 8 tokens 2.19× at 32K; e2e MAI-Code draft verify 64K +8 %,
   120K +24 %. **Not an arm here**: it targets MMA, leaves Q=1 unchanged, and
   baseline `<128,128,1,8,F16,F16>` MMA is a stub. It confirms GQA6 reuse on
   the same ISA is a real long-context lever but does not solve single-token
   decode.

4. **PR #32813 (closed, not merged, fhanuman)** —
   https://github.com/ggml-org/llama.cpp/pull/32813 — “HIP: Reduce KV cache
   reads in RDNA flash attention”. Row-list/sliding-window HIP path pads GQA6
   to an eight-column tile (source of the #35041 padding), measured gfx1151
   MAI-Code 64K +11.6 % / 120K +15.9 % per draft-verify cycle, was closed
   2026-12-16; explicitly only changes how the kernel consumes a **row list**,
   not direct dense decode, and adds 2 padded columns. Not adoptable for
   direct q8_0 decode without a new kernel and arithmetic path.

5. **Metal GQA vec decode: #30728 (draft, anantshri) and #30645 (ethanhq)** —
   https://github.com/ggml-org/llama.cpp/pull/30728 and
   https://github.com/ggml-org/llama.cpp/pull/30645 — bundle GQA query heads
   in `vec` decode so K/V blocks are read once per threadgroup instead of once
   per query head. #30645 (F16, D128/256) measured M5 Pro D128 GQA6 8K 1 token
   100.7→46.9 µs (2.15×), 32K 383.6→267.4 µs, 4 tokens 737.9→404.5 µs; D256
   8K 216.6→163.7 µs; #30728 adds opt-in `GGML_METAL_FA_VEC_GQA` with groups
   2..8 and a group-split rule. **Same mechanism class, different backend**;
   not portable code but direct evidence that GQA-grouped vec decode is worth
   1.9–2.9× on attention and that a host env gate + group size cap is an
   accepted pattern. Our HIP implementation must state a measured reason to
   exist: no HIP/CUDA `fattn-vec` GQA grouping exists (below), and the CUDA
   tile padding/quant paths above do not cover Q=1 GQA6 vec decode.

6. **CPU GQA-grouped decode: #35128 (open, ardecode) and RFC #34862** —
   https://github.com/ggml-org/llama.cpp/pull/35128 and
   https://github.com/ggml-org/llama.cpp/issues/34862 — one K/V tile load
   shared across up to 16 query heads in the split-KV decode path; Qwen2.5-7B
   D128 F16 attention time 2.92× at 1×16K on M4, 2.14× at 4×8K, 1.89× at
   16×2K; Xeon e2e +1.11× with split path. F16 only, CPU; same mechanism and
   magnitude, not our backend/type.

7. **OpenCL multi-query decode: #34503 (open, wanghqc)** —
   https://github.com/ggml-org/llama.cpp/pull/34503 — one workgroup per KV
   head for GQA decode, each K/V row read once for all query heads; Adreno X2
   90 Llama-3.2-3B Q4_0 tg at 4K 18.04→38.26 t/s (+112 %), 8K 12.27→32.32
   (+163 %); ratio 3 already generic in `MQ_GQA`, host change enables ratio 3
   at D128. Again prior art that grouping all query heads is the high-leverage
   mechanism; not portable to HIP.

8. **`halo-box/strix-llama.cpp`** — README/commit/file search: its HIP
   attention work is QSA decode (`ggml/src/ggml-cuda/qsa-decode.cu`), Qwen4
   QSA/Q8 tile and MMQ/MMVQ/GDN tuning; **no generic GQA-grouped q8_0/q8_0
   `fattn-vec` decode patch for Q=1** (its Metal/OpenCL/Vulkan shaders are
   separate). Its earlier RDNA3.5 transfers are already carried (`GDN chunk`,
   `_fq`). No port candidate.

9. **Our own merged/rejected history:** PR #32741 (sparse tile mask) merged
   upstream `9eb67f8feac7cb6485163827b4295f219862861a` on 2026-12-18 18:43,
   after baseline `c000059b` 13:31; baseline still carries the 9-commit patch
   (`hip-sparse-tile-rdna.patch`) and its decode threshold extension
   (`hip-fa-decode-tile-rdna35.patch`, `GGML_CUDA_FA_TILE_DECODE`,
   `gqa_tile_min=8` on RDNA3.5 vs 12 elsewhere). `git merge-base --is-ancestor
   9eb67f8feac7cb6485163827b4295f219862861a HEAD` should be **false** in the
   baseline worktree (merge is later than `c000059b`); verify the two patches
   are in `patches/series` and their hunks are present in the worktree. iter26
   D128 MMA width and iter27 Q6_K forced-MMQ were rejected at Stage-0; do not
   reopen either. No local/CUDA/HIP PR or merged commit implements
   GQA-grouped `fattn-vec` decode for Q8_0/Q8_0.

10. **Measured reason for a homegrown HIP implementation (and scope)**:
    every direct prior art item above is either (a) a tile/MMA path that
    changes the KQ precision/arithmetic path or only groups 2 heads for GQA6
    (#31234/#30792/#35041/#32813), (b) non-HIP backend code (#30645/#30728/
    #35128/#34503), or (c) left Q=1 unchanged (all current HIP candidates
    measured 1.00× at 1 token). #31234 is already in baseline and its
    RDNA3/3.5 choice was explicitly unmeasured; its native q8_0 tile is
    **not** selected for GQA6 Q=1 and does not eliminate the 6-head reread.
    The only way to test the 49 % share / ~4× floor deficit on gfx1152 with the
    project's numeric policy is a vec-compatible GQA-grouped decode kernel
    that keeps per-head arithmetic bit-exact. Build cost is bounded to one
    new template instance (D128 Q8_0/Q8_0) behind a default-off host env gate;
    upstreamability is a generic `fattn-vec` GQA grouping that can later cover
    all `FATTN_VEC_CASES_ALL_D` types/head sizes once proven here.

Ancestry/precondition checks are listed in Tier 0 below; the planner session
could not execute `git` directly (shell denied), so the merge-base commands
are mandatory first-gate checks for implementer/reviewer before any build or
GPU work.

## Change

**Mechanism.** Add a **GQA-grouped vector decode path** (host gate
`GGML_CUDA_FA_GQA_VEC`, default off/0) that reuses the existing per-head
`fattn-vec` math while reading each KV head's raw q8_0 K/V row once per
128-row chunk per block and looping over the query heads that share that KV
head. One block owns `(sequence, kv_head, KV slice)` instead of
`(sequence, query_head, KV slice)`.

**Files / structure (fresh iteration worktree from baseline `98ab422e0`; do
not modify `/var/home/fine/gitclones/igpu-build` or `build-igpu/bin`):**

- **New device header/impl** `ggml/src/ggml-cuda/fattn-vec-gqa.cuh` (or a
  standalone new `.cu` containing the kernel; do not edit the body of
  `fattn-vec.cuh` or existing template-instance files):
  - A new kernel `flash_attn_ext_vec_gqa` templated on
    `<int D, int ncols, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, ...>`
    with the baseline `flash_attn_ext_vec` signature (so it can share the
    existing `launch_fattn`/combine logic where possible) and a generic
    runtime GQA head-group loop capped at `kMaxGqaGroup = 8` heads per block
    (for `gqa_ratio > 8`, split each KV head into deterministic subgroups of
    up to 8; no GQA ratio constant, no model/layer/layer-count constant).
  - **Kernel semantics:** `ncols=1` (Q=1 decode) and `D=128, type_K=type_V=Q8_0`
    are the compiled/eligible specialization for the probe. Block mapping:
    one block per `(sequence, KV head, subgroup, KV parallel slice)`. At the
    start of each block, quantize each query head's Q row to q8_1 with the
    same `quantize_q8_1_to_shared` helper/layout as baseline (so every head's
    `Q_i32`/`Q_ds` values are identical) and keep the per-head quantized Q
    rows in LDS. For each KV chunk `k_VKQ_0 = blockIdx.y*128; ...;
    += gridDim.y*128` (same 128-row boundary and `grid.y` partition as
    baseline), stage the chunk's **raw q8_0 K and V row bytes** into LDS once
    (`D/32` blocks of 34 B per row; pad row stride only for bank/alignment,
    bytes copied verbatim), then for each query head `g` in the group
    sequentially:
    1. run the same KQ dot using the existing `get_vec_dot_KQ<Q8_0,D,2>()`
       primitive with the same lane/warp row assignment and reduction order as
       baseline (`nthreads_KQ=2` on RDNA), reading K from the staged tile;
    2. apply the same mask/slope/softmax update at the same chunk boundary,
       maintaining per-head `KQ_max`/`KQ_sum`;
    3. run the same V dequantization using the existing
       `get_dequantize_V<Q8_0,half,V_rows_per_thread>()` helper on the staged
       V bytes with the same per-thread element offsets/accumulation order and
       per-head `VKQ` half2 state.
    After the KV loop, write each head's result/meta with the same layout and
    submit the same `flash_attn_combine_results<128>` combine when
    `parallel_blocks > 1`. The only changes vs baseline are: KV global reads
    happen once per KV-head group (not once per query head) and the block owns
    the group sequentially; no per-head operation value/order changes.
  - **State/register budget:** per-head state is `KQ_max`, `KQ_sum`, and the
    existing per-thread `VKQ` registers (baseline `VKQ` is 2 half2 for Q8_0
    D128 on RDNA); for `kMaxGqaGroup=8` this is bounded and must be checked
    for 0 spills in Tier 0. Current-head `Q_i32`/`Q_ds` are loaded from LDS
    each chunk rather than duplicated per head in registers. LDS budget for
    128 raw K + 128 raw V q8_0 rows (~2×17.4 KiB) + per-head quantized Q + KQ
    buffers is ~38–40 KiB, so it fits the 128 KiB/WGP LDS (target ≥2–3 blocks
    per WGP); if the implementation cannot stay spill-free or within LDS
    budget, stop and return to planner.
- **Host dispatch** in `ggml/src/ggml-cuda/fattn.cu` (host-only edit; do not
  touch device kernel bodies in that TU):
  - Add a cached env helper for **`GGML_CUDA_FA_GQA_VEC`**: unset/`0`/invalid
    = exact baseline; `1` = enable the new path; invalid non-empty values warn
    once and stay off (same style as `GGML_CUDA_MMQ_PREC`/
    `GGML_CUDA_FA_TILE_DECODE`). Gate is HIP-only (`#ifdef GGML_USE_HIP`);
    Vulkan/CUDA and other backends untouched.
  - Select the new path **only when all of the following hold**, otherwise
    fall back to the exact baseline `BEST_FATTN_KERNEL_VEC` launch:
    1. `GGML_CUDA_CC_IS_RDNA3_5(cc)` and gate helper returns 1;
    2. baseline `ggml_cuda_get_best_fattn_kernel(device, dst)` for this shape
       returns `BEST_FATTN_KERNEL_VEC` (so shapes already routed to tile/MMA/
       sparse by baseline are untouched: GQA4/GQA8 q8_0 decode stays on tile,
       prefill/MMA unchanged);
    3. `Q->ne[1] == 1` (single-token decode), `Q->ne[2] % K->ne[2] == 0`,
       `gqa_ratio = Q->ne[2]/K->ne[2] >= 2`, and a compiled specialization
       exists for `Q->ne[0] == V->ne[0] == 128` and `K->type ==
       V->type == GGML_TYPE_Q8_0` (via a small case table analogous to
       `ggml_cuda_get_fattn_vec_case`, not a hardcoded model path);
    4. plain dense path: `mask != nullptr`, `mask->ne[2] == 1`, `max_bias == 0`,
       `logit_softcap == 0`, not indexed bias, `sinks == nullptr`,
       `dst->src[5] == nullptr` (no kv_rows), `ggml_get_op_params_i32(dst, 4)
       == 0` (no sparse `n_kv_max` hint), `n_kv % FATTN_KQ_STRIDE == 0`;
       K/V rows are contiguous q8_0 row bytes (or staged with the existing
       `s11`/`s21` stride without changing arithmetic; if the strides are not
       row-contiguous/aligned for the raw staging, fall back baseline);
    5. no new F16 conversion/scratch is required (`need_f16_K/V` false;
       `get_alloc_size` unchanged; q8_0/q8_0 reads in place).
  - Add a minimal host launcher `launch_fattn_vec_gqa` (modeled on the
    existing `launch_fattn` path) that keeps the **same `parallel_blocks`/
    `grid.y` choice and combine-results invocation** as the baseline launch for
    the same shape, only reducing `grid.z` from `ne02*ne03` to
    `(ne02/gqa_ratio)*ne03` (times subgroups if gqa_ratio > 8). This is
    required to keep each head's reduction order/combine result bit-exact.
  - No model/layer/GQA-ratio/depth constants: eligibility uses device class,
    baseline-vec selection, tensor types/head-size compiled availability,
    dense-mask predicates and generic GQA divisibility only.
- **One new template instance TU** (e.g.
  `ggml/src/ggml-cuda/template-instances/fattn-vec-gqa-instance-q8_0-q8_0-dkq128.cu`
  or a small explicit `.cu` linked in the HIP build) instantiating only the
  probe specialization `D=128, type_K=type_V=Q8_0`; add the build entry and
  report wall-time/object-count delta. Do not extend `FATTN_VEC_CASES_ALL_D`
  or instantiate all type/head combinations in this probe (build-cost and
  off-path control); the template itself is generic and can be expanded after
  Stage-0/e2e acceptance.
- **Test-only Stage-0 fixture** `tests/test-backend-ops/attention.cpp`
  (explicitly removable; verify exact printed rows before timing):
  - eval sibling with **`nb=1`** so the decode gate is actually exercised:
    `test_flash_attn_ext(128, 128, 8, {6, 1}, 512, 1, true, false, 0, 0,
    GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)` plus an F16/F16 sibling
    `(128,128,8,{6,1},512,1,true,false,0,0,GGML_PREC_F32,F16,F16)` for
    ineligible-path invariance; add GQA2 `{2,1}`/GQA4 `{4,1}`/GQA8 `{8,1}`
    `nb=1` eval siblings only if the baseline suite lacks an equivalent
    decode sibling (verify with the printed case list; `kv=512` is a multiple
    of `FATTN_KQ_STRIDE=256`).
  - perf cases with the **KV-cache decode layout** and `nb=1`:
    - decisive q8_0/q8_0 GQA6: `(128,128,8,{6,1},16384,1,true,false,0,0,
      GGML_PREC_F32,Q8_0,Q8_0)` and the same at `kv=65536`;
    - controls: q8_0/q8_0 GQA4 `{4,1}` and GQA8 `{8,1}` at `kv=16384,nb=1`
      (baseline already selects tile; gate-on/off must be dispatch-invariant),
      and F16/F16 GQA6 `{6,1}` at `kv=16384,nb=1` (ineligible type control).
    If any exact shape already exists in the baseline perf list, reuse it and
    do not add a duplicate (it would make `run.py op` ambiguous); confirm the
    printed row string has `permute=[0,2,1,3]`/the intended KV layout and
    `n_kv_max=0`.
  - No model code or dispatch hacks in tests; remove iteration-only perf/eval
    fixtures before any production commit unless reviewer adopts them as
    generic coverage.

No other source path changes. Shipped gates remain fixed on both arms:
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; production KV for this iteration's
quality/e2e is **q8_0/q8_0** (`--ctk q8_0 --ctv q8_0`). Do **not** bundle the
native q8_0-q5_1 FA pair, Groot, or Inkling into iter28; owner keeps the
mixed q8_0/q5_1 production config after this iteration and native q5_1 is the
next queued task.

## Expected gain

Arithmetic from the measured 16K decode-only profile. For a grouped-vec
attention speedup `r = t_old/t_new` and attention share `s = 0.4944`
(63.92 of 129.38 ms/token), token time becomes
`129.38 - 63.92·(1 - 1/r)` ms; t/s is `7.39 × 129.38 / t_new` at 16K for the
same wall-overhead ratio (d0 unchanged at ~15.21 t/s). The full single-read
traffic floor is 16.7 ms/token at 94 GB/s (r ≈ 3.8 if the kernel reaches its
traffic floor, before any shared-V/compute overhead).

| `r` (attention speedup) | attention ms/tok at 16K | token ms/tok | projected 16K t/s | e2e gain (16K) |
|---:|---:|---:|---:|---:|
| 1.00 | 63.92 | 129.38 | 7.39 | 0 % |
| 1.08 (Stage-0 stop bar) | 59.19 | 124.65 | 7.67 | **+3.79 %** |
| 1.25 | 51.14 | 116.60 | 8.20 | +10.96 % |
| 1.50 | 42.61 | 108.07 | 8.85 | +19.74 % |
| 2.00 | 31.96 | 97.42 | 9.82 | +32.81 % |
| 2.50 | 25.57 | 91.03 | 10.51 | +42.13 % |
| 3.00 | 21.31 | 86.77 | 11.03 | +49.11 % |
| 3.60 (floor-ish) | 17.76 | 83.22 | 11.49 | +55.47 % |

- **Primary prediction:** GQA-grouped vec reads each KV head's 1.57 GB/token
  once instead of the observed ~4× effective reread, so the 16K attention
  kernel should move from 63.92 ms toward the 17–30 ms range depending on
  LDS/occupancy and shared-K scheduling: expected **r ≈ 1.5–2.5**, i.e.
  **~8.9–10.5 t/s at 16K** (approaching the owner's ~12 t/s if r reaches
  ~3.6). At 64K the attention share grows with depth (matvec stays ~63 ms at
  the weight roof), so the same mechanism should give a larger e2e gain in
  that direction; 64K is measured at Stage-0 (`kv=65536`) and in Tier 4
  (~8 t/s only if the single-read floor is approached; report the measured
  value, do not promise the floor).
- The pre-registered **Stage-0 stop bar is r >= 1.08× on both kv=16384 and
  kv=65536** (7.4 % kernel-time reduction) to leave thermal/noise margin and
  clear the project +2 % paired e2e bar at the measured 49.4 % share (r=1.08
  projects +3.8 % e2e at 16K; r=1.043 would be the bare break-even, so 1.08
  is the bracket margin). If the grouped kernel is only latency-bound and
  cannot clear 1.08×, stop at Stage-2; do not carry a sub-bar or tile
  arithmetic-path detour.
- No below-bar exception is pre-registered: the mechanism is bit-exact but
  returns no GTT/VRAM capacity and removes per-head KV reads without freeing a
  serving slot/context/ubatch; if e2e is below +2 % at 16K/64K, reject/no-ship
  (park only with a written reopen condition).

## Test matrix

All GPU work is run by the **tester subagent only** (one GPU owner), through
`bench/run.py`, with `gpu-first` active (`tuned-adm active` says `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), no build/CPU-heavy job
during any arm, `MemoryMax=27G`/`MemorySwapMax=0` intact, no
`BENCH_ALLOW_BUSY`, no stale GPU processes. Record binary SHA, sclk mean/max
where available, raw tags under `$BENCH_ROOT/results/runs/`. Same binary for
all arms. Model:
`NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf`
(export `BENCH_MODEL="$NAN"` for `k`/`b`/`ppl`; pass `--model "$NAN"` to `p`).
KV fixed across arms: **`--ctk q8_0 --ctv q8_0`**. Shipped gates fixed on
both arms: `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`. Target env gate:
`GGML_CUDA_FA_GQA_VEC=0/1`. Build command pattern:

```bash
distrobox enter steambox -- bash -lc 'cd /var/home/fine/gitclones/llama-cpp-860M && \
  SRC=/var/home/fine/llama-swap/bench/direct/src/llama-iter28 \
  BUILD=/tmp/opencode/iter28-build OUT=/tmp/opencode/iter28-dist \
  SKIP_DEVICE_CHECK=1 bench/build_igpu.sh'
# B=/tmp/opencode/iter28-build/bin
```

**Tier 0 — baseline/build/static/off-path contract (implementer + reviewer;
no GPU, or tester only if a smoke is needed).**

- Fresh worktree `$BENCH_SRC/llama-iter28` (`/var/home/fine/llama-swap/bench/
  direct/src/llama-iter28`, branch `iter28-fa-vec-gqa-decode` from `98ab422e0`,
  upstream `c000059b` + 7 carried patches). Never modify
  `/var/home/fine/gitclones/igpu-build` or `build-igpu/bin`.
- Mandatory ancestry/source checks **in that worktree** (planner environment
  could not execute git; expected outcomes from upstream merge metadata):
  ```bash
  git merge-base --is-ancestor fe1563f36b91a9c99b99e1a347e43edde8e5f880 HEAD  # #31234 expect true
  git merge-base --is-ancestor 9eb67f8feac7cb6485163827b4295f219862861a HEAD  # #32741 merge after c000059b: expect false; patches/series carries it
  git merge-base --is-ancestor 6ca93df89df71578b612dbe8b2fbed8d1a8e1293 HEAD  # #35041 head: expect false/absent
  ```
  Confirm `#31234` native q8_0 tile code (`fattn-tile.cu`:
  `tile_can_use_quant` q8_0/q8_0 branch, config fallback table with no Q8_0
  D128 ncols=2 row) is present; confirm `hip-sparse-tile-rdna.patch` +
  `hip-fa-decode-tile-rdna35.patch` (`GGML_CUDA_FA_TILE_DECODE`,
  `gqa_tile_min=8`) are in `patches/series`/manifest and in `fattn.cu`;
  confirm `#35041`'s GQA6-pad block is absent; confirm baseline selection for
  D128 GQA6 Q=1 dense q8_0/q8_0 is `BEST_FATTN_KERNEL_VEC` and symbol
  `flash_attn_ext_vec<128,1,Q8_0,Q8_0,false,false,false>`. If baseline source
  differs from this description, stop and return to planner.
- Build canonical dual via `bench/build_igpu.sh` in `steambox`; report rc,
  binary SHAs, object count (expected 172 + 1 new TU/object only), build wall
  time vs baseline, and new kernel static metadata (VGPR/SGPR/spills/private/
  LDS/instr/dot2/pk_fma). Require new kernel **0 VGPR/SGPR spills, 0 private
  scratch**; if it spills or needs LDS beyond occupancy target, stop/return to
  planner (do not ship a spilled probe; a revise to reduce group/state is a
  plan decision, not an improvisation).
- Off-path codegen/symbol contract: no edits to existing device kernel bodies
  (`fattn-vec.cuh`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`, `fattn-common.cuh`,
  existing `template-instances/*`). Existing 172 device objects must have
  identical metadata and normalized disassembly/symbol sets after ignoring
  build-path/`__hip_cuid`/address columns; new object contains only the new
  grouped kernel (plus its helpers) and does not alter existing symbols.
  `fattn.cu` host object may change only for the cached helper/eligibility/
  launcher; gate unset/`0` must launch the exact baseline
  `flash_attn_ext_vec<128,1,Q8_0,Q8_0,...>` symbol and identical grid/combine
  configuration for the target shape (verify by trace and, if needed, host
  launch logging in the probe). No new F16 scratch allocation; `get_alloc_size`
  unchanged for q8_0/q8_0. Any unexplained off-path codegen/symbol/alloc
  difference is a Tier-0 stop/return to planner.

**Tier 1 — correctness (tester, same binary; stop on failure).**

- Full `FLASH_ATTN_EXT --test --dev ROCm0` with gate 0 and gate 1: identical
  pass counts and `3/3 backends passed`, no trap/`NO_DEVICE_CODE`/fallback/
  new unsupported case. Baseline reference is 4715/4715 on `98ab422e0`; the
  probe may add the new eval siblings, so record equal arm counts on the
  probe binary.
- Targeted D128 GQA6 **Q=1** eval filter (new `kv=512,nb=1` sibling, both
  q8_0/q8_0 and F16/F16; verify exact unique regex against the printed case
  list first):
  `bench/run.py op i28-t1-g6-g${g} "$B/test-backend-ops" FLASH_ATTN_EXT
  --test --dev ROCm0 --env GGML_CUDA_FA_GQA_VEC=${g} --case
  "hsk=128,hsv=128,nh=8,nr23=.6,1.,kv=512,nb=1"`
  for g=0,1. `nb=1` is required to enter the decode gate; `nb>1` would not
  exercise it.
- GQA4/GQA8 q8_0/q8_0 decode eval siblings (if added) at gate 0/1 pass with
  identical rows/counts and remain on the baseline tile path; GQA2 decode
  sibling (if added) passes at gate 0/1 (generic path eligibility); plus
  ineligible shapes (Q>1 prefill, sinks/indexed-bias/softcap or non-q8_0
  types) unchanged. Any failure rejects that arm; no fallback allowed.

**Tier 2 — decisive Stage-0 single-op perf (tester, same binary; stop gate).**

- Exact decisive shape: `FLASH_ATTN_EXT(hsk=128,hsv=128,nh=8,nr23=[6,1],
  kv=16384,nb=1,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,
  prec=f32,type_K=q8_0,type_V=q8_0,permute=[0,2,1,3],kv_view=1,
  v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0)`
  and the same with `kv=65536,nb=1`. Both are existing/new generic perf
  cases (verify printed row literally before timing; confirm exactly one row
  matches each filter; `--case` is a literal substring for perf row selection
  — use the full contiguous fields):
  - `CASE_16K="hsk=128,hsv=128,nh=8,nr23=[6,1],kv=16384,nb=1,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"`
  - `CASE_64K` = same with `kv=65536`.
  If the printed vars order differs or multiple rows match, prepend/adjust the
  shortest unique contiguous literal and report it in evidence; do not use an
  ambiguous filter.
- Controls at `kv=16384,nb=1` (same binary, same gate):
  - q8_0/q8_0 GQA4 `{4,1}` and GQA8 `{8,1}` (`hsk=128,hsv=128,nh=8,
    nr23=[4,1]` / `[8,1]`) — baseline already selects tile; gate 0 vs gate 1
    must be dispatch-invariant (same symbol/identical time within noise);
  - F16/F16 GQA6 `{6,1}` — ineligible type control (same kernel symbol; drift
    control).
  Use analogous full contiguous `CASE_G4`, `CASE_G8`, `CASE_F16` filters;
  verify uniqueness first.
- Interleaved order per decisive shape: **`0,1,1,0,0,1,1,0`** (two
  order-reversed blocks, four samples/arm), unique tags, e.g.
  ```bash
  i=0
  for g in 0 1 1 0 0 1 1 0; do
    i=$((i+1))
    bench/run.py op i28-s0-16k-r${i}-g${g} "$B/test-backend-ops" FLASH_ATTN_EXT \
      --dev ROCm0 --case "$CASE_16K" --env GGML_CUDA_FA_GQA_VEC=$g
  done
  # repeat for CASE_64K with unique tags i28-s0-64k-r${i}-g${g}
  ```
  Add a third reversed block for either depth if the two directions disagree
  >1 % or either is near the stop bar. Run controls with at least
  `0,1,1,0` (or same interleaved if budget allows). `run.py op` does not
  record sclk; sample sysfs sclk and record ramps; no busy CPU/GPU jobs.
- Compute us/run, effective GB/s or TF (nominal dense FLOP), both-direction
  ratios, paired means/CIs, and control drift. **Pre-registered stop gate:**
  continue to Tier 3/4 only if gate 1 is **>= 1.08× faster than gate 0 on
  both kv=16384 and kv=65536** in both interleaved directions (or paired mean
  >=1.08× with CI <0.5× effect on both shapes), with the GQA4/GQA8 controls
  dispatch-invariant and the F16 control drift <=1 %. If either shape is
  <1.08× or loses, or a control drifts >1 % and does not settle on rerun,
  **stop**: no KLD/PPL, no e2e, no production patch; record evidence and
  re-rank. Do not add tile/MMA dispatch arms or change the mechanism in this
  branch.

**Tier 3 — quality hard gate (same binary, gate 0 vs gate 1, only after
Tier 2 passes; KV fixed q8_0/q8_0).**

**Floor classification (decided before GPU work):** the mechanism is designed
to preserve **every query head's exact baseline arithmetic order**: the same
`quantize_q8_1_to_shared` Q conversion, the same `vec_dot_KQ = get_vec_dot_KQ
<Q8_0,D,2>()` int8 dot/lane reduction, the same V `dequantize_V` values and
half2 FMA accumulation order, the same 128-row chunk boundaries and per-head
`grid.y` parallel partition, and the same `flash_attn_combine_results`
reduction. Sharing raw K/V staged bytes across query heads and block scheduling
does not re-associate any per-head reduction. Therefore the required gate is
the **same-binary control floor**, not the 0.0114 re-batching floor:
**mean KLD ~0.000000, max KLD <= ~4.3e-5 (local max <=5e-5), top-p 100 %,
identical PPL** at each shape. The lighter measured re-batching floor is
**not** borrowed (this is not a reduction re-association), and no arbitrary
intermediate tolerance is allowed; if the implementation accidentally changes
a per-head operation order and drifts above control, that is a **hard numeric
reject** (fix is a plan/implementation return, not a looser floor).

Shapes that exercise decode (`Q=1`) on the target path, with `B` the probe
build and `PP="$B/llama-perplexity"`:

```bash
NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf
export BENCH_MODEL="$NAN"
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_GQA_VEC=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_GQA_VEC=1"
# full-vocab KLD at decode-shaped ubatch=1 (every token has Q=1)
bench/run.py k i28-kld-dec4096 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 4096 --chunks 1 --batch 512 --ub 1 $BASE $TEST
# null control gate0 vs gate0 on same shape
bench/run.py k i28-kld-null4096 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 4096 --chunks 1 --batch 512 --ub 1 $BASE \
  --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_GQA_VEC=0
# decode-shaped PPL guard (12K, ub1) gate0 vs gate1
bench/run.py ppl i28-ppl-12k-off "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 12288 --chunks 1 --ub 1 $BASE
bench/run.py ppl i28-ppl-12k-on  "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 \
  --ctx 12288 --chunks 1 --ub 1 $TEST
```

- `-ub 1` is required: the gate excludes `Q->ne[1] != 1`, and a routine
  `-c512 --chunks4 --ub512` prefill KLD would be blind to this kernel. If
  `-ctx 4096 --ub 1` runs into the 27 G guard/OOM, stop and report; do not
  substitute a shape or extrapolate. (Nanbeige 3B + q8_0/q8_0 KV + 4096
  full-vocab logits has fitted in iter26/27; verify headroom.)
- Also run a prefill/off-path guard `bench/run.py k i28-kld-prefill512 "$PP"
  "$PP" --dev ROCm0 --ctk q8_0 --ctv q8_0 --ctx 512 --chunks 4 --batch 512
  --ub 512 $BASE $TEST` (gate-off path identical; control floor; catches host
  leakage/regression).
- Report full mean/median/99.9 %/max KLD, top-p and PPL for each shape.
  Pass: mean KLD ~0.000000 (within control), max <= ~4.3e-5 (local <=5e-5),
  top-p 100 %, identical PPL (decode guard exact printed value/identical
  per-chunk PPL). Any drift above the control floor is a numeric reject; no
  retune, no substitute floor.

**Tier 4 — same-batch e2e and mechanism (same binary, gate 0 vs gate 1, only
after Tier 2 + Tier 3 pass).**

- Headline decode `tg128` at depths **0, 16384, 65536, and 131072** if GTT
  headroom and session budget allow (Nanbeige 3B q8_0/q8_0 KV fits under the
  27 G guard; check sysfs GTT before 128K; if 128K is not run, record the
  omission explicitly and do not extrapolate; 16K and 64K are compulsory
  deep points). Same-binary order-reversed `off1,on1,on2,off2` (add a third
  reversed round at 16K/64K if near the bar or CI >1 %):
  ```bash
  bench/run.py b abs i28-tg-d${D}-r${R}-g${g} "$B/llama-bench" $D \
    --pp 0 --tg 128 --ctk q8_0 --ctv q8_0 --dev ROCm0 --reps 5 \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
    --env GGML_CUDA_FA_GQA_VEC=${g}
  ```
  with g sequence `0,1,1,0` per round. Compute paired deltas `on/off - 1`,
  both directions and mean; report sclk/raw tags. Expected: **d0 unchanged**
  (attention ~2 % of d0 and at weight roof; paired mean >= -1 %, both
  directions not losing); **16K toward ~12 t/s** and **64K toward ~8 t/s**
  if a multi-x share of the single-read floor is recovered. Acceptance speed
  bar is the project +2 % paired e2e bar at 16K and 64K (both directions
  positive; third reverse round if near bar/CI >1 %); 64K/128K and d0 are
  non-regression points if the measured share behaves as projected.
- Prefill guard because the mechanism must leave prefill untouched: quick
  `pp2048` at d16K order-reversed `off1,on1,on2,off2` same binary (`--pp 2048
  --tg 0 --ctk q8_0 --ctv q8_0 ... --reps 5`), expected gate-ineligible/same
  kernel and paired mean >= -1 % (both directions not losing); report raw
  time if budget allows.
- Mechanism trace at 16K decode (both gates, `run.py p --no-bins` with
  `--model "$NAN"`, `q8_0/q8_0`, shipped gates fixed; use the
  `NANBEIGE-DECODE-KV-2026-12-19.md` decode-only trace method and
  `trace_bins.py --marker k_bin_bcast --decode --steps 128`; no busy jobs):
  - gate 0 launches baseline `flash_attn_ext_vec<128,1,Q8_0,Q8_0,...>`
    44 calls/token, 63.92 ms/tok, matvec 63.35 ms/tok;
  - gate 1 launches the new grouped vec kernel symbol for the same 44
    FLASH_ATTN_EXT calls/token (no added attention launches; grid.z reduced,
    same combine-results call count) with identical matvec kernel calls/time
    (~63.35 ms/tok at roof), no new conversion/dequant/fallback kernels, no
    new spills/scratch, no new F16 scratch/GTT regression;
  - attention ms/tok drops from 63.92 toward the 17–30 ms range consistent
    with Tier 2 and the e2e delta; if trace total differs from the baseline
    diagnostic by >10 % unexplained, stop and refresh baseline before ruling.
- Generic/other-model guards: the probe is compiled only for D128 q8_0/q8_0
  Q=1 dense GQA and only when baseline selects VEC; GQA4/GQA8 q8_0 decode
  remain on baseline tile (Tier-2 dispatch-invariance controls), Groot/Gemma
  D256, Inkling indexed-bias D128, and prefill are ineligible/unchanged. No
  Groot/Inkling e2e run is required for this probe; if the gate is later
  shipped in shared `suite.json` env, add a generic GQA4/GQA8 model guard
  then (the shared env has no eligible other D128 q8_0 baseline-VEC model
  here).

**Tier 5 — delivery only after accept.** Commit on the iteration branch; add
`patches/hip-fa-vec-gqa-decode-rdna35.patch` at series position 8 and a
`patches/manifest.tsv` row (`no-pr` + one-line reason unless owner approves
an upstream ref; credit/link prior art in docs, not commit messages); update
`bench/docs/STACK.md`, `bench/docs/HISTORY.md`, and after acceptance
`BENCHMARKS.md`/`README.md` rows with date/tag/base/flags (Nanbeige has no
published rows yet; add baseline/candidate rows and note KV q8_0/q8_0); add
the winning gate to `bench/suite.json` `ours-hip` env only if the suite ships
this model (code default stays 0/off); remove Stage-0 perf/eval fixtures and
iteration wording; run `python3 bench/tools/check_docs.py` and
`uvx ruff check/format bench`. Never put upstream PR/issue numbers in commit
messages; do not comment/push upstream without owner approval (PR #34900
remains open; #32741 merge note belongs in docs). On reject, delete the
worktree/branch and retain raw runs. Do not include the native q8_0-q5_1 FA
pair, Groot, or Inkling in iter28; owner keeps mixed q8_0/q5_1 production
config and native q5_1 is the immediate next task.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Correctness (hard):** full `FLASH_ATTN_EXT --test --dev ROCm0` passes
   with identical counts on gate 0 and gate 1 (all measured arms), no
   trap/`NO_DEVICE_CODE`/fallback/new unsupported case; targeted D128 GQA6
   **`nb=1`** q8_0/q8_0 and F16/F16 eval cases pass at gate 0/1; GQA2/GQA4/
   GQA8 decode eval siblings (if present/added) pass with expected dispatch
   (GQA4/GQA8 stay tile); ineligible shapes (Q>1, non-q8_0, sparse/kv_rows,
   sinks/bias/softcap) unchanged.
2. **Quality (hard; same-binary control floor, not re-association):** the
   mechanism preserves per-head arithmetic order and must match the
   same-binary control floor on all decode-exercising shapes:
   - gate-0 vs gate-0 null pair at `--ctx 4096 --chunks 1 --ub 1` control
     (mean KLD ~0, max <=~4.3e-5, top-p 100 %, identical PPL);
   - gate-1 vs gate-0 at `--ctx 4096 --chunks 1 --ub 1` and the prefill
     off-path `--ctx 512 --chunks 4 --ub 512` (KV fixed q8_0/q8_0, shipped
     gates fixed): **mean KLD ~0.000000, max <= ~4.3e-5 (local <=5e-5),
     top-p 100 %, identical PPL** at each shape; report full mean/median/
     99.9 %/max/top-p/PPL. Any drift above control is a **hard numeric
     reject**; do not borrow the 0.0114 re-batching floor, do not retune or
     substitute a tolerance.
   - decode-shaped PPL guard `--ctx 12288 --ub 1 --chunks 1` gate 0 vs gate 1
     identical (printed PPL/per-chunk identical); any drift rejects.
3. **Speed — Stage-0 decisive op:** gate 1 **>= 1.08× faster than gate 0 on
   both kv=16384 and kv=65536** q8_0/q8_0 GQA6 Q=1 in both interleaved
   directions (or paired mean >=1.08× with CI <0.5× effect on both), with
   GQA4/GQA8 q8_0/q8_0 controls dispatch-invariant and F16 GQA6 control drift
   <=1 %. If either shape is <1.08× or loses: stop, no production patch, no
   KLD/e2e, record evidence and re-rank.
4. **Speed — e2e project bar:** same-binary order-reversed `tg128`
   (q8_0/q8_0, `-r 5`) paired mean **>= +2.0 % at 16K and 64K** (both paired
   directions positive; third reversed round if near bar/CI >1 %); d0 paired
   mean **>= -1.0 %** (both directions not losing); 128K, if run, paired
   mean **>= -1.0 %** (report exact gain/omission); prefill `pp2048` 16K
   guard paired mean **>= -1.0 %** (both directions not losing). No below-bar
   exception pre-registered (bit-exact but no capacity/GTT return and no
   launch-budget return; below +2 % e2e is reject/no-ship).
5. **Generic + gate contract:** `GGML_CUDA_FA_GQA_VEC` default off
   (`0`/unset), invalid warns once and stays off; only RDNA3.5 + baseline-VEC
   dense Q=1 decode path + compiled D128 q8_0/q8_0 specialization + generic
   GQA divisibility eligible; no model/layer/GQA-ratio/depth constants;
   non-eligible shapes and all other backends/archs fall back exact baseline;
   gate=0 off path has zero existing device-object metadata/disassembly/symbol
   diffs, no edits to existing device kernel bodies, and launches the exact
   baseline symbol/grid/combine/F16-scratch contract; gate=1 uses only the new
   single instantiation/new TU (build cost/object count reported); new kernel
   spill-free (0 VGPR/SGPR spills, 0 private) and no runtime fallback.
6. **Mechanism:** gate-1 16K decode trace shows the new grouped kernel symbol
   for the same 44 FLASH_ATTN_EXT calls/token (reduced grid.z, same combine
   calls), attention ms/tok drop consistent with Tier 2/e2e, matvec unchanged
   at the weight roof, no new kernel/conversion/scratch/fallback/spill/GTT
   regression, prefill unchanged.
7. **Delivery hygiene:** reviewer accepts diff/evidence before commit; Stage-0
   fixtures removed for production; `check_docs.py` and `uvx ruff` pass; no
   upstream PR/issue numbers in commit messages; on rejection worktree/branch
   deleted and raw runs retained.

## Risks and what would prove the plan wrong

- **Main falsifier — shared-LDS grouped kernel is not >=1.08× faster:** the
  vec kernel may be latency/occupancy-bound rather than DRAM-bound, and
  reducing grid.z from 48 query-head blocks to 8 KV-head blocks (even with
  larger per-block work) plus ~35–40 KiB LDS and per-head state could lower
  occupancy or add shared-memory/bank/sync overhead. If both Stage-0 shapes
  are <1.08× (or lose), the GQA-grouped vec hypothesis is falsified; stop at
  Tier 2, do not switch to a tile/MMA arithmetic-path detour or add config
  variants in this branch.
- **Bit-exactness breaks unintentionally:** staging raw K/V bytes, changing
  the block z mapping, using a different `grid.y`/parallel_blocks, or moving
  per-head softmax/V accumulation across heads could change per-head reduction
  order or FP rounding. The design fixes same 128-row chunk boundaries, same
  `grid.y`/combine count, and reuses the exact `vec_dot_KQ`/`dequantize_V`
  helpers; Tier 1/3 must confirm. Any KLD/PPL drift above the control floor is
  a **hard numeric reject** — do not reclassify to the 0.0114 re-batching
  floor or loosen tolerance; return to planner if the implementation cannot be
  made exact.
- **Register spills / LDS budget:** 8-head state arrays plus current-head Q
  temps may exceed the 256-VGPR cap or drop occupancy below useful; baseline
  vec is already 190 VGPR. Tier 0 requires 0 spills/0 private and reports LDS;
  if the kernel spills or configuration cannot fit, stop/return to planner
  (do not silently truncate GQA groups to a model-specific size).
- **Generic/off-path leakage:** new kernel code must not be included from
  existing template instance TUs, and host gate edits must not perturb
  existing device codegen or `get_alloc_size`. Host default-off could still
  alter dispatch/trace; verify exact baseline symbol/grid/combine and all 172
  existing objects unchanged. If off-path differs or an ineligible shape
  (prefill/GQA4/GQA8/indexed-bias/kv_rows) changes, reject/revise before
  measurement.
- **Build cost/instantiation scope:** new TU/CMake entry must add only the
  target specialization and report object count/build time; expanding
  `FATTN_VEC_CASES_ALL_D` or adding many instantiations in this probe is
  out of scope and should stop for planner decision. Upstreamability depends
  on the generic template later covering all types/D without changing
  existing baselines; keeping the probe specialization isolated preserves the
  off-path contract.
- **Measurement noise/resources:** ±2–3 % thermal/clock drift and the shared
  65 W package; use order-reversed `-r 5`, sclk sampling, control drift <=1 %,
  no busy jobs. 128K e2e is long; verify sysfs GTT headroom and record any
  omission rather than substituting a shape. `run.py op` does not record
  sclk; sample it separately.
- **Baseline/precondition mismatch:** if the worktree ancestry/dispatch
  differs from this plan (e.g. #35041 or changed #31234 guard present,
  sparse-tile patches absent, baseline already routes GQA6 Q=1 to tile), stop
  and return to planner; do not build on an unverified base. Also do not
  bundle q5_1 FA/Groot/Inkling/prefill changes into this branch.

## Next if it fails

Return raw evidence to the planner; do not improvise a tile/MMA dispatch
switch, new config row, GQA-ratio-specific case, or threshold change in the
iteration branch. Discard the probe worktree/branch and retain raw runs.

1. **Stage-0 <1.08× on either kv=16384 or kv=65536 (grouped-vec hypothesis
   falsified) or e2e/prefill/control regression:** no production patch; record
   per-op table (gate 0/1, controls, sclk, static metadata, trace if any) and
   re-rank. The immediate **next queued task per owner order is the native
   q8_0-q5_1 FlashAttention vec/template pair** (`native-q5-1-fa-vec`:
   `FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)` exists but is excluded from
   `GGML_CUDA_FA_QUANTS`; verify template/build/upstreamability and classify
   its numeric floor; expected easy enable after iter28; owner keeps mixed
   q8_0/q5_1 production config). After that, re-rank from `CHECKLIST.md`:
   `groot-bf16-kv-decode-trace`, `inkling-attn-indexed-spill`,
   `inkling-nvfp4-moe`, `wmma-d256-spill-probe`, `q4-mulmat-ubatch`, then
   serving/ISA/upstream backlog. Do not fall back to a tile dispatch switch
   under this plan; if a tile/MMA grouping mechanism is later proposed, it
   needs a new plan with its own arithmetic/precision floor decision.
2. **Stage-0 passes but KLD/PPL drifts above the control floor:** hard numeric
   reject per policy; no retune/substitute floor; do not ship; take the
   ranked next task above and record full KLD/PPL stats for a future policy
   discussion.
3. **Stage-0 and KLD pass but e2e is below +2 % at 16K/64K:** reject/no-ship;
   park the sub-bar result with a written reopen condition (new trace/kernel
   evidence or a bundled win); do not silently ship; re-rank the next tasks
   above.
4. **64K/128K/d0/prefill regression, GQA4/GQA8 leakage, or spill/scratch
   contract failure:** reject; restore exact baseline off path, no shape
   exceptions; return to planner.
5. **Precondition/host failure (ancestry/source mismatch, wrong TuneD, busy
   package, build/CPU failure, missing compiled specialization):** stop and
   report; fix baseline/host and rerun Tier 0 before any GPU matrix on an
   unverified base.
