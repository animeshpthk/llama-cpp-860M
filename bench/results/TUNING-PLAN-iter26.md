# TUNING-PLAN — iter26

## Target

**Nanbeige4.3-3B pure-dense prefill on HIP (gfx1152): the D=128 GQA-6
`flash_attn_ext_f16<128,128,32,2,...F16,F16>` MMA/WMMA kernel's register-spill
and ncols1 dispatch.**

This iteration is narrowed to **one mechanism**: an env-gated, host-only
dispatch probe on RDNA3.5 that selects among **already-compiled, unchanged**
dense D<=128 F16 MMA variants (`ncols1 = 32/ncols2`, `16/ncols2`) and the
already-compiled dense tile fallback for shapes where the current dispatch
would choose the 64-column MMA branch. No new kernel, no new template
instantiation, no config-row retune, no ncols2 change, no scheduling barrier,
no model/layer/expert/shape constant.

Why this is the largest remaining deficit (numbers from the Phase-2/3 audit,
`bench/results/MODEL-ISA-AUDIT-2026-12-19.md`):

| trace | total | `flash_attn_ext_f16<128,128,32,2,F16,F16>` | share | other |
|---|---:|---:|---:|---|
| d0, q8_0/q5_1 (4 batches) | 37.37 s | 12.4 % | 12.4 % | `Cijk` 62.9 %, Q6_K dequant 10.7 %, convert 3.8 %, KV fallback 0.3 % |
| d16k, q8_0/q5_1 (incl. 16K fill) | 207.21 s | **106.108 s** | **51.2 %** | `Cijk` 34.3 %, Q6_K dequant 5.8 %, convert 2.1 %, Q8_0 MMQ 1.8 %, KV fallback 1.2 % |

- The d16k trace is dominated by one kernel: 2,112 calls of
  `flash_attn_ext_f16<128,128,32,2,false,false,false,false,F16,F16>` = 51.2 %
  of the whole trace (which includes the 16K fill). Using the fill/timed batch
  decomposition (8 fill batches, average KV 8,192; 4 timed batches at depth
  16,384, average KV 17,408), the timed-at-depth attention share is ~62 %
  (54.7 s of ~88.4 s); even the conservative whole-trace 51.2 % is the largest
  single remaining deficit.
- The kernel's **dense-equivalent achieved rate is ~2.8 TF** (299 TFLOP over
  106.108 s; 44 logical layers × 48 query heads × D128 × 4 FLOP/MAC over the
  fill+timed token-KV pairs), i.e. ~66 % of the measured practical FP16 roof
  **4.3 TF** (`bench/docs/ROOFLINE.md`; vendor bound 12.29 TF) and ~53 % of the
  measured q8_0 MMQ 5.4 TF. There is ~1.5 TF of kernel-side deficit.
- Static baseline metadata (`/tmp/opencode/model-isa-audit/results.json`,
  HEAD `98ab422e0`, source base upstream `c000059b`):

| kernel (all already compiled/launched for D128 GQA6) | VGPR/SGPR | spills (V/S) | private B/thread | static instr | WMMA | scratch ops | LDS |
|---|---|---:|---:|---:|---:|---:|---:|
| `flash_attn_ext_f16<128,128,32,2,...,F16,F16>` (baseline, 64 columns) | 256 / 107 | **70 / 18** | **232** | 19,562 | 384 | **171** | dynamic |
| `flash_attn_ext_f16<128,128,16,2,...,F16,F16>` (32 columns) | 256 / 107 | **13 / 8** | 56 | 13,153 | 192 | 34 | dynamic |
| `flash_attn_ext_f16<128,128,8,2,...,F16,F16>` (16 columns) | 256 / 102 | **0 / 0** | 0 | 10,116 | 96 | 0 | dynamic |
| `flash_attn_tile<128,128,32,2,false,false,F16,F16,false,false>` | 228 / 42 | 0 / 0 | 0 | 5,972 | 0 | 0 | 33,792 B |

  Baseline `flash_attn_ext_f16<128,128,32,2>` sits at the 256-VGPR cap with
  70 VGPR + 18 SGPR spills, 232 B/thread private (scratch) and 171 static
  scratch ops inside a 19.6k-instruction kernel. The already-compiled narrower
  MMA variants cut spills to 13/8 (56 B, 34 scratch ops) and 0/0 (0 B, 0
  scratch ops); the already-compiled tile sibling is spill-free but uses
  scalar dot2/pk_fma instead of WMMA.

Current dispatch (source at upstream `c000059b`, baseline `98ab422e0` adds
only the 7 carried patches; verify in worktree per Tier 0):
`ggml_cuda_flash_attn_ext_mma_f16_get_ncols2()` on RDNA picks the largest
power-of-two divisor of the GQA ratio bounded by 8; for GQA 6 it returns
`ncols2=2` (the `#28102` rule: dividing the group, no padding). On a large
prefill batch `Q->ne[1] > 32/ncols2` (Q=512 > 16), `switch_ncols1()` selects
`ncols1=64/ncols2=32`, total `ncols=64`. The RDNA D128 config rows select
`nthreads=128` (4 warps, `np=1`) for total ncols 64 and 32, and
`nthreads=64` (2 warps, `np=2`) for total ncols 16. Changing `ncols1` changes
`np` (warps cooperating over KV rows), so this is a **re-association** of the
same f16 attention arithmetic, not an approximate reduction.

## Prior art

Checked 2026-12-19 against upstream open/closed PRs/issues, merged history
(raw source at `c000059b` + baseline docs), `halo-box/strix-llama.cpp`, and
other RDNA forks/records. Links and measured comparisons:

1. **PR #28102, merged `16378d93f` (2026-09-11)** —
   https://github.com/ggml-org/llama.cpp/pull/28102 — “CUDA/HIP: Flash
   Attention tuning (gfx1201)”. This is the source of the current RDNA
   selection logic (`get_ncols2` power-of-two GQA divisor; whole-tile vs
   stream-K; D256 RDNA4 MMA enablement and config rows). The thread explicitly
   measured the GQA-6 trade-off: on NVIDIA padding GQA 6 to effective GQA 8 was
   faster, but on RX 9060 XT (RDNA4) **GQA ratio 2 (`ncols2=2`, no padding) was
   ~5 % faster**, with a break-even batch ~160; maintainers kept the
   dividing/padding logic as-is. The baseline `fattn.cu` contains this logic
   (`get_ncols2` + `switch_ncols1` thresholds) and `fattn-mma-f16.cuh` contains
   the RDNA config table with the D128 rows above. **Not a new arm**: keep
   `ncols2=2` and do not retry GQA padding/ncols2; this plan only tests
   `ncols1` width inside the same `ncols2`.

2. **Issue #28761, closed not planned (2026-09-11)** —
   https://github.com/ggml-org/llama.cpp/issues/28761 — sm_75 FA mma-f16
   32-token Q-tile cap: ptxas data showed D128 at tile32 194/200 regs and 0 B
   spill, tile64 221–228 regs and **0 B spill**; on Llama-3.1-8B (D128, GQA4)
   tile64 was **+2–14 % faster** from d0 to d16K; D256 hit the 255-register cap
   at both sizes and spilled. **Not adoptable**: NVIDIA sm_75, different
   register file/limit, no D128 spill there; it warns the opposite direction
   (wider tiles can win) and is why this plan measures narrower width before
   claiming a win from spill counts. Also note D256 GQA6 was the failing shape
   there, not D128.

3. **PR #26419, closed not merged (2026-08-01…2026-11-28)** —
   https://github.com/ggml-org/llama.cpp/pull/26419 — “ggml-cuda: enable MMA
   FlashAttention for head dim 256 on AMD RDNA”. RDNA4 D256 MMA enablement +
   LDS bypass; measured on gfx1201: Qwen 27B/Baseline pp4096 +13.6/+19.1/+21.8 %
   at 16K/64K/126K; but on **gfx1151 (RDNA3.5)** an independent A/B measured
   **−5.0 / −10.2 / −14.1 % pp at 16K/32K/64K**, causing it to be scoped to
   RDNA4; closed Nov 28 as refactored/unnecessary. **Not adoptable**: D256
   only, closed, and the RDNA3.5 evidence is negative; D<=128 is not its path.
   Verify in worktree that no #26419 code is present (`git merge-base
   --is-ancestor` on its commits; it is closed, not merged).

4. **PR #31746, draft/closed “hip: tune D256 MMA FlashAttention on RDNA3”
   (2026-11-05..)** — https://github.com/ggml-org/llama.cpp/pull/31746 —
   RDNA3/RDNA3.5 D256, `ncols2` 2/4 64-column tiles: stream Q from LDS, halve
   KV block 64→32, add WMMA scheduling barriers; on W7800 gfx1100 the D256
   GQA6 `<32,2>` went from 558 VGPR spills / 1,316 B scratch to 0/0 (some
   SGPR spills), op geomean 0.755×/0.836×/0.783× (ROCm 7.2.4) across GQA2/4/6
   at 4K/32K/131K KV, pp32K 1.079–1.125×; GQA8 kept master. **Not adoptable
   here**: D256 config/body change on gfx1100, not gfx1152; the stew675 fork
   notes RDNA3.5 keeps its own separately tuned Strix Halo row rather than
   taking #31746. It confirms MMA spill/config sensitivity on RDNA3, but our
   iteration is narrowed to existing compiled D<=128 dispatch variants; a
   config/scheduling-barrier plan would be a separate iteration if this fails.

5. **`akandr/bc250-rocm` RDNA1 FATTN spill report (2026-09-17)** —
   https://github.com/akandr/bc250-rocm/blob/070932236d88dda11aa1d7de705317117bafc75e/logs/rdna1-fattn-spill-2026-09-17/README.md
   — RDNA1 tile kernel `D=128` at 256 VGPR with **569 spilled VGPR / 2,280 B
   scratch**; an RDNA1-only tile config row (nthreads 512, nbatch_fa 32) reached
   211 VGPR/0 spills and `FLASH_ATTN_EXT` went 114.7 ms → 16.9 ms (6.8×), e2e
   prefill +37 %; gfx1100 tile was 125 VGPR/0 spills, gfx1030 215/0. **Not
   adoptable**: RDNA1 tile kernel without `v_dot2_f32_f16`, not D128 MMA and
   not gfx1152; but it is direct measured precedent that RDNA register spills
   can be worth tens of percent and that the decisive single-op shape
   (`FLASH_ATTN_EXT`) plus depth ladder/PPL is the right method.

6. **stew675/llama.cpp `rdna-boosts` block 05 (fork commit
   `3786807f23b93d5e1da1edad644c916d3098ef8f`, 2026-11)** — public fork; its
   r314 amendment covers **128-dim heads with GQA ratios not divisible by 8
   (ratios 5, 6, 7, 9..12)**: the generic dispatch folds only the largest
   power of two, so GQA 6 uses `ncols2=2`; it adds a new banded WMMA kernel
   path compiled into `ncols1 <= 4` instances and gates it on work >= 20,000
   cells; r372 notes RDNA3 takes #31746 rows while **RDNA3.5 keeps its own
   Strix Halo row**. **Not adoptable**: new kernel/band mechanism, not an
   existing compiled dispatch variant, measured on gfx1201/gfx1100 not gfx1152;
   no upstream PR/ready patch. Relevant only as evidence that GQA-6 D128
   width is a live area; our plan stays on existing variants.

7. **Pedapudi gfx1151 optimization gist (2026-08)** —
   https://gist.github.com/pedapudi/f414fbcd838610cc6bd8319c11a6cc87 — a
   gfx1151 (same RDNA3.5 family) unofficial diff: adds `GGML_CUDA_FA_QCHUNK`
   (default 256, min KV 8192) to split Q rows across launches because many
   concurrent Q-column tiles lose K/V cache sharing; comments claim 1.4× at
   32K and 1.8× at 64K on gfx1151 at ubatch 2048, plus a tile unroll cap for
   D256 and a dedicated D256 WMMA kernel. **Not adopted**: unofficial gist,
   D256/Qwen 27B context, and Q-chunking is a different launch/L2 mechanism
   (not spill width); it would be a separate arm only if width fails and a
   trace shows cross-tile L2 thrash. It confirms gfx1151 FA is occupancy/cache
   sensitive.

8. **`halo-box/strix-llama.cpp`** — README carry list advertises “WMMA path
   for D=256 prefill at depth, Q8_0 KV tile kernel for decode”; open/closed PR
   search for attention/fattn/flash shows #345 QSA attention, #347 decode
   matrix-vector, #351 UMA ring, #364 Vulkan output gate, #369/#373/#381
   Vulkan/Qwen4/GDN; **no D128 prefill ncols/width spill fix**. Our
   `STRIX-TRANSFER-2026-12-13.md` measured their whole-tree gfx1152 retune:
   prefill `pp2048` 16K 224.81 vs ours 274.2 (−18.0 %), 64K 216.76 vs 221.5
   (−2.1 %), decode 16K +17.2 % — their prefill FA does not transfer to
   gfx1152 and there is no D128 width patch to port.

9. **AMD PR Set 3 / discussion #26377** —
   https://github.com/ggml-org/llama.cpp/discussions/26377 — AMD-Ecosystem
   #40/#41 for RDNA3.5 D256 (MMA routing +13.7 % pp1024; D256 tile config
   nbatch_K 128→64); D256 only, and rocWMMA was removed (#26046, present in
   baseline). Not applicable to D128.

10. **Other checked, not applicable:** #33603 (gfx1151 19 % pp regression from
    #31617 `__shfl*_sync`; closed as old-ROCm compiler codegen, not spill);
    #33761 (MHA GQA1 MMA abort), #34167 (gfx1100 ncols2=1 compile), #34186
    (gfx1100 D256 GQA8 NaN), #30884/#30175 (long-context FA numerics), #24437
    (rocWMMA gfx1151 −41 %), #28943/#34607 (fully-masked tile skip; exact but
    different work-reduction route, not a spill/width fix), and our carried
    #32741 sparse tile (dense Nanbeige prefill trace shows MMA, not sparse).
    Merged-history/ancestor checks required in the worktree (Tier 0) before
    citing any of these as present/absent:
    `git -C /var/home/fine/gitclones/igpu-build merge-base --is-ancestor
    16378d93f94012d4228c8c7683adce3f286aee5d HEAD` (expect true, #28102);
    `git merge-base --is-ancestor fa72aeccb23947074c12b5fec25f5b6ced28cbfe
    HEAD` (expect true, rocWMMA removal); and verify `fattn.cu` has the
    `get_ncols2`/`switch_ncols1` lines described below and that patch 5 only
    changes the decode threshold. If not, stop and return to planner.

11. **Why our own dispatch probe exists (measured reason):** no upstream or
    strix implementation moves D<=128 RDNA3.5 MMA to a narrower compiled
    `ncols1` or to the tile fallback. #28102 explicitly chose `ncols2=2` for
    GQA6 but left the wide `ncols1=32` (64-column) instantiation that spills
    70 VGPR/18 SGPR; #28761 and the RDNA1 report say the spill/width trade-off
    is workload/ISA-specific. The only way to know whether the 232 B/thread
    scratch traffic costs more than the extra blocks/redundant K/V loads is a
    direct single-op A/B on gfx1152, which this plan pre-registers.

## Change

**Hypothesis.** In the D128 GQA-6 prefill MMA kernel, the 70 V + 18 S spills
and 232 B/thread scratch (171 static scratch ops) of the 64-column
`<128,128,32,2>` variant cost a material fraction of the ~2.8 TF / 4.3 TF
(65 %) rate. Already-compiled narrower variants remove most/all spills
(`<128,128,16,2>`: 13/8 spills, 56 B, 34 scratch ops; `<128,128,8,2>`: 0/0,
0 B, 0 scratch ops) at the cost of 2×/4× more blocks, more per-column
overhead and less K/V reuse. If the spill cost dominates, a generic host-only
dispatch gate selecting those existing variants will produce a measurable
single-op win while preserving exact attention arithmetic; if the extra
blocks/redundant loads dominate, the narrower variants or tile fallback will
lose and the hypothesis is falsified.

**Files (fresh iteration worktree from baseline `98ab422e0`; do not modify
`/var/home/fine/gitclones/igpu-build` or `build-igpu/bin`):**

- **`ggml/src/ggml-cuda/fattn.cu` only for production dispatch:**
  - Add a cached env-gate read helper (same style as the existing
    `GGML_CUDA_FA_TILE_DECODE` gate) for **`GGML_CUDA_FA_RDNA35_D128_CFG`**:
    - `0` / unset / invalid = exact baseline path.
    - `1` = 32-column MMA: in `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1`
      on the branch that would launch the 64-column kernel
      (`Q->ne[1] > 32/ncols2`), call the already-instantiated
      `mma_f16_case<DKQ,DV,32/ncols2,ncols2,...>` (for GQA6 this is the existing
      `<128,128,16,2>`).
    - `2` = 16-column MMA: same branch calls the existing
      `mma_f16_case<DKQ,DV,16/ncols2,ncols2,...>` (for GQA6 `<128,128,8,2>`).
    - `3` = dense tile fallback: in `ggml_cuda_get_best_fattn_kernel`, where
      baseline would return `BEST_FATTN_KERNEL_MMA_F16` for an eligible shape,
      return `BEST_FATTN_KERNEL_TILE` instead (existing tile dispatch then
      selects the compiled tile kernel for the K/V type: `<128,128,32,2,
      F16,F16>` for F16 or mixed/unsupported quant pairs, or the compiled
      Q8_0/Q8_0 tile for q8_0/q8_0; `get_alloc_size` uses the same selector so
      F16 scratch sizing stays consistent).
  - **Eligibility (generic, no Nanbeige/layer/expert/model constants named):**
    gate active only when all of:
    1. `GGML_CUDA_CC_IS_RDNA3_5(cc)` (gfx1150/1151/1152 family);
    2. the existing baseline selector would take plain dense MMA_F16 for a
       GQA-optimized attention (`gqa_opt_applies`, mask present, no indexed
       bias, no `kv_rows`/`src[5]`, `max_bias == 0`, `logit_softcap == 0`,
       `DKQ == DV`, `DKQ <= 128` — the existing WMMA head-size class, never
       `DKQ == 128`/GQA==6/Q==512 specifically);
    3. the baseline `switch_ncols1` would choose its widest branch
       (`Q->ne[1] > 32/ncols2`), so decode/small-Q and already-narrow shapes
       are untouched;
    4. for arms 1/2 the target `ncols1 = 32/ncols2` or `16/ncols2` is an
       integer compiled instantiation (`ncols2` divides 32/16; for D<=128
       `ncols2` is a power of two <=8);
    5. for arm 3 tile is dense (`n_kv_max == 0` / no forced sparse gate on
       both arms) and the tile path supports the head/KV pair, so the gate
       never enables #32741 sparse tile or any approximate path.
    Anything not eligible (or any gate arm whose shape/variant is not
    compiled) falls back to the exact baseline branch/launch. No model/layer/
    expert/shape hardcoding may appear in `fattn.cu` conditions.
  - **Off-path codegen contract:** host-only change; no edits to
    `fattn-mma-f16.cuh`, `fattn-tile.cuh`, `fattn-common.cuh` or any kernel
    body; no new template instantiations; gate `0`/unset must launch the exact
    baseline kernel symbols/config (`<128,128,32,2>` for D128 GQA6) and the
    already-compiled kernel symbols for D<=128 must have identical static
    metadata (VGPR/SGPR/spills/private/LDS/instr/WMMA) to baseline; no
    always-on runtime branch inside a kernel. Verify gate=0 does not alter
    codegen by comparing the relevant `fattn-mma-f16-instance-*` and
    `fattn-tile-instance-*` object metadata and normalized disassembly
    (ignoring build-path/`__hip_cuid` symbol names and printed address lines):
    require zero executable-instruction differences for all target kernels and
    no added/removed device functions/symbols. Any raw-object hash difference
    must be explained by path/`__hip_cuid` only, not codegen.
- **Test-only Stage-0 fixture (explicitly removable):**
  `tests/test-backend-ops/attention.cpp`: add a unique D128 GQA-6 perf/eval
  registration if the baseline suite lacks one:
  - eval siblings: `hsk=128, hsv=128, nh=8, nr23={6,1}, kv=512, nb=32, mask=1,
    sinks=0, max_bias=0, logit_softcap=0, prec=f32, type_K/type_V = f16/f16
    and q8_0/q8_0` (view/mask/eligible-Q coverage; `Q->ne[1]=32 > 32/ncols2=16`
    is required so arms 1/2/3 actually enter the gate; a `nb=8` sibling is
    ineligible and must not be used as the targeted evidence);
  - perf cases: the same shape with `kv=33280, nb=512` for `f16/f16` and
    `q8_0/q8_0` (unique `kv=33280,nb=512` is a contiguous literal on the
    printed vars line; confirm the exact printed row in the probe binary
    before the tester runs, and remove the perf fixture before any production
    commit unless the reviewer adopts it as generic coverage).
  - No model code, no dispatch hacks in tests; fixture only registers the
    generic FLASH_ATTN_EXT shape.

No other code path changes. No `need_f16` change for MMA arms (MMA path
already requests F16 K/V scratch; gate=3 uses the existing tile `get_alloc_size`
logic and must report any scratch delta).

## Expected gain

Arithmetic from the measured profile. For a kernel speedup `r = t_old/t_new`
and kernel share `s`, e2e gain is `s · (1 - 1/r)`:

| depth / basis | attention share `s` | r=1.05 | r=1.07 | r=1.08 | r=1.10 | r=1.15 | r=1.25 | r=1.43 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d0 (trace) | 12.4 % | +0.59 % | +0.81 % | +0.92 % | +1.13 % | +1.62 % | +2.48 % | +3.73 % |
| d16k whole trace (measured) | 51.2 % | +2.44 % | +3.35 % | **+3.79 %** | +4.65 % | +6.68 % | +10.55 % | +16.0 % |
| d16k timed-at-depth (decomposed) | ~61.8 % | +2.94 % | +4.04 % | **+4.58 %** | +5.62 % | +8.06 % | +12.7 % | +19.3 % |
| 64K (projected: attention linear in depth, non-attention flat) | ~86 % | +4.1 % | +5.6 % | **+6.4 %** | +7.8 % | +11.2 % | +17.7 % | +26.8 % |
| 128K (projected) | ~92 % | +4.4 % | +6.0 % | **+6.8 %** | +8.4 % | +12.0 % | +19.0 % | +28.6 % |

- The conservative d16k whole-trace share already clears the project **+2 %
  paired e2e bar** at `r >= 1.043`; the pre-registered Stage-0 decisive-op bar
  is **r >= 1.08** (7.4 % kernel-time reduction) to leave thermal/noise and
  realization margin. At r=1.08 the expected d16k e2e is **+3.8 %** on the
  conservative whole-trace share and **+4.6 %** on the timed decomposition;
  64K/128K projections are stronger.
- **Primary prediction:** if spills are limiting, `ncols1=16` (13/8 spills,
  34 scratch ops) gives **r ≈ 1.05–1.15**; `ncols1=8` removes all spills but
  has 4× the blocks and much higher per-column static instruction overhead
  (10,116 instr for 16 columns vs 19,562 for 64 columns: ~632 vs ~306 static
  instr/column) and may be slower despite 0 spills. The tile sibling has 0
  spills/5,972 instr but uses scalar dot2/pk_fma (1,024 + 1,024) instead of
  WMMA, so its rate may be lower; it is a bounded fallback arm, not a claimed
  win. This is genuinely bimodal; the single-op A/B decides before any
  production code.
- No below-bar exception/capacity exception is pre-registered for speed: this
  change adds no memory/capacity return (for mixed q8_0/q5_1 the F16 scratch
  need is unchanged; q8_0/q8_0 tile may reduce scratch but the target model is
  mixed KV). If e2e is below +2 %, reject/no-ship.

## Test matrix

All GPU work by the **tester subagent only** (one GPU owner), through
`bench/run.py` only, `gpu-first` active (`tuned-adm active` says `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`), no build/CPU-heavy job
beside any arm, `MemoryMax=27G`/`MemorySwapMax=0` intact, no
`BENCH_ALLOW_BUSY`, no stale GPU processes. Use `-r 5` for e2e reportable rows;
record binary SHA, sclk mean/max, raw tags under `$BENCH_ROOT/results/runs/`.
Shipped gates held fixed on both arms: `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`
(do not add the dropped sparse-quant gate). Model:
`NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf`
(export `BENCH_MODEL="$NAN"` for `k`/`ppl`; pass `--model "$NAN"` to `p`).
KV fixed across arms: production recommended **K=q8_0 / V=q5_1**
(`--ctk q8_0 --ctv q5_1`; fallback single `--kv q8_0` only if a command does
not accept mixed flags — do not silently change KV between arms). Target gate:
`GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3`.

**Tier 0 — baseline/build/static precondition (implementer + reviewer, no GPU
or tester only if a smoke is needed).**

- Fresh worktree from baseline `98ab422e0` (e.g.
  `$BENCH_SRC/llama-iter26`, branch `iter26-fa-d128-width`), never modifying
  `/var/home/fine/gitclones/igpu-build` / `build-igpu/bin`.
- Mandatory ancestry/source checks in the worktree (planner read upstream
  `c000059b` raw; verify actual worktree because patch 5 touches `fattn.cu`):
  `git merge-base --is-ancestor 16378d93f94012d4228c8c7683adce3f286aee5d HEAD`
  (expect true, #28102), `git merge-base --is-ancestor
  fa72aeccb23947074c12b5fec25f5b6ced28cbfe HEAD` (expect true, rocWMMA
  removal), inspect `ggml_cuda_flash_attn_ext_mma_f16_get_ncols2`,
  `switch_ncols1`, `ggml_cuda_get_best_fattn_kernel` and `fattn-tile.cu`
  `tile_can_use_quant`/tile dispatch; if the actual baseline differs from the
  plan's dispatch description (or the gate cannot be host-only), stop and
  return to planner.
- Build canonical dual via `bench/build_igpu.sh` in `steambox`; report rc,
  binary SHAs, object count/build time. Static metadata (VGPR/SGPR/spills/
  private/LDS/instr/WMMA) for `<128,128,32,2>`, `<128,128,16,2>`,
  `<128,128,8,2>`, `<128,128,32,2,F16,F16>` tile and the q8_0 tile sibling:
  gate=0 must match baseline exactly; gate=1/2 must reuse the same compiled
  kernels; confirm no new template instantiations and gate=0 launch/kernel
  symbol identical (off-path codegen contract).

**Tier 1 — correctness (tester, same binary; stop on any failure).**

- Full `FLASH_ATTN_EXT --test --dev ROCm0` with gate 0, 1, 2, 3 (at minimum
  gate 0 and each arm selected for Tier 2; complete all four if runtime
  permits): identical pass counts, `3/3 backends passed`, no trap /
  `NO_DEVICE_CODE` / fallback / new unsupported case. Baseline reference is
  4715/4715 on `98ab422e0` (current baseline; probe may include new fixture
  cases so record equal arm counts).
- Targeted D128 GQA-6 eval cases (new eligible `kv=512,nb=32` fixture plus
  existing `hsk=128,hsv=128` cases): use
  `bench/run.py op iter26-fa-test-<gate> "$B/test-backend-ops"
  FLASH_ATTN_EXT --test --dev ROCm0 --env
  GGML_CUDA_FA_RDNA35_D128_CFG=<g> --case
  "hsk=128,hsv=128,nh=8,nr23=.6,1.,kv=512,nb=32"` (verify the exact unique
  filter against the printed case list; run each gate 0–3 and the f16/f16 and
  q8_0/q8_0 eval siblings). The fixture must have `Q->ne[1] > 32/ncols2` (for
  GQA6, `nb > 16`); `nb=8` is ineligible and does not exercise the gate. Also
  confirm an ineligible shape (e.g. existing D256 or softcap/indexed-bias
  case) is unchanged under gate=1/2/3.
- If any arm fails correctness or falls back, stop that arm; do not measure it.

**Tier 2 — decisive single-op perf (tester, same binary; stop gate).**

- Add/confirm Stage-0 perf fixture for exact D128 GQA-6 shape: `hsk=128,
  hsv=128, nh=8, nr23=[6,1], kv=33280, nb=512, mask=1, sinks=0,
  max_bias=0.000000, logit_softcap=0.000000, prec=f32`. Run both `f16/f16`
  (F16 control/kernel-time reference) and `q8_0/q8_0` (production-like
  conversion-inclusive sibling).
- Exact `run.py op` filters (verify printed row first; `--case` is regex for
  test-backend-ops and literal substring for row selection; keep full
  contiguous vars fields):
  `CASE_Q8="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"`
  and the same with `type_K=f16,type_V=f16`; if multiple cases match, prepend
  `hsk=128,hsv=128,nh=8,nr23=.6,1.,` and report the printed literal used.
- Order-interleaved arms `0,1,2,3,3,2,1,0` (add a third reversed pair if either
  direction disagrees >1 %):
  `for g in 0 1 2 3 3 2 1 0; do bench/run.py op s0-op-hip-q8-gate${g}
  "$PROBE/test-backend-ops" FLASH_ATTN_EXT --dev ROCm0 --case "$CASE_Q8"
  --env GGML_CUDA_FA_RDNA35_D128_CFG=$g; done`
  and the same for `$CASE_F16` (F16 control). Compute us/run, effective TF,
  both-direction ratios, and F16/q8 drift control.
- **Stop condition:** continue to KLD/e2e only if one arm is **>= 1.08×
  faster** than gate 0 in both interleaved directions (or paired mean >= 1.08×
  with CI < 0.5× effect) on the q8_0 sibling, with the F16 control consistent
  in direction (and drift <=1 % on unchanged checks). If all arms < 1.08×:
  stop, no production patch, no KLD/e2e matrix; record evidence and re-rank.
  Do not amend configs or add new arms in this branch.

**Tier 3 — quality hard gate (same binary, gate 0 vs winning arm, only after
Tier 2 passes; KV fixed K=q8_0/V=q5_1).**

**Which floor applies — choose by the change's arithmetic contract, not by
convenience:**

| change class | arithmetic effect | required gate |
|---|---|---|
| gate 0 vs gate 0 (same binary same config), baseline binary gate-off vs patched gate-off, decode path excluded by the gate, or any change claimed bit-exact | none; output must be identical | **binary control floor:** mean KLD ~0.000000, max <= ~4.3e-5 (local max <=5e-5), top-p 100 %, identical PPL |
| `ncols1` dispatch (`np` warps over KV rows) or dense tile VKQ grouping (arms 1–3 here) | mathematically exact, but reduction/re-association order changes by design | **measured re-batching floor** (the pre-registered resolution for exact re-association): mean KLD <= 0.0114, top-p >= 97.5 %, PPL relative drift <= 1.06 %, no systematic sign, full stats reported |
| approximate work reduction / altered math / changed operation set | not permitted | **reject regardless of measured drift** |

The lighter floor is not a free tolerance or a chosen number: it is the
measured upstream full-vocab `-ub 128 vs 512` re-batching floor, and it is used
only where the mechanism inherently re-associates exact arithmetic (here
`ncols1`/`np` and tile VKQ grouping). Any drift beyond that floor is a reject,
and arbitrary intermediate tolerances (for example 0.001 mean KLD) are not
allowed. A change that does not re-associate arithmetic must still pass the
binary control floor; gate 0 vs gate 0 determinism is always judged at the
binary control floor.

```bash
NAN=/var/home/fine/gitclones/llama.cpp/models/Nanbeige4.3-3B-Q6_K.gguf
export BENCH_MODEL="$NAN"
PP="$B/llama-perplexity"
BASE="--env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_RDNA35_D128_CFG=0"
TEST="--env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_RDNA35_D128_CFG=$W"
bench/run.py k iter26-nan-kld512  "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q5_1 --ctx 512  --chunks 4 --batch 512 --ub 512 $BASE $TEST
bench/run.py k iter26-nan-kld4096 "$PP" "$PP" --dev ROCm0 --ctk q8_0 --ctv q5_1 --ctx 4096 --chunks 1 --batch 512 --ub 512 $BASE $TEST
```

- Shapes: `-c512 --chunks4 --ub512` exercises the 512-token Q tile on the
  D128 GQA6 prefill path; `-c4096 --chunks1 --ub512` exercises deeper KV
  accumulation at the same path. These fit the 27 G guard for the 3B Q6_K
  model (stock full-vocab logits reserve ~4.1 GiB at 4096; do not run 8K/12K
  KLD unless memory headroom is checked and the planner approves). If a shape
  OOMs/refuses under the 27 G guard, report it, do not extrapolate from a
  different shape.
- **Explicit measured-resolution gate (not the bit-identical control floor):**
  `ncols1` changes `np` (KV reduction grouping) and the tile fallback changes
  VKQ grouping, re-associating the same f16 MMA/dot2/softmax arithmetic — the
  same mathematical situation as changing `-ub` re-batching. The pre-registered
  numerical resolution is therefore the project's measured **upstream
  full-vocab re-batching floor** (`bench/results/kld-upstream-summary.txt`
  §floor; AGENTS.md rule 1: **0.0114 mean KLD / 2.5 % top-p**):
  - `-ub` 128 vs 512: Mean KLD **0.011436 ± 0.001126**, median 0.000418,
    99.9 % 0.434086, max 0.465411, Same top p **97.549 ± 0.484 %**; mean
    PPL(Q)/PPL(base) **1.010629 ± 0.006124**, mean PPL delta **0.020957 ±
    0.012152** (PPL Q 1.992636 vs base 1.971679) — floor context only, not a
    Nanbeige value.
  - Do not use the obsolete truncated custom noise floor
    (`bench/results/noise-floor.txt`, ~0.005105 mean / 62-64 top-1) as the
    gate; the official AGENTS reference is the full-vocab 0.0114 / 2.5 %
    floor.
  - **Pass/fail at each shape (gate 0 vs winning arm, same binary, KV fixed
    `q8_0/q5_1`):** mean KLD **<= 0.0114** and Same top p **>= 97.5 %**.
    Report full mean/median/99.9 %/max KLD, top-p, and PPL for each shape,
    including median/max context against the floor's values (median 0.000418,
    99.9 % 0.434086, max 0.465411); any mean or top-p beyond the re-batching
    floor is a **numeric reject** (no retune, no substitute floor; stop Tier
    3, do not run e2e, take the next candidate Q6_K forced-MMQ).
  - PPL is reported off/on alongside the floor context (relative PPL shift
    ~1.06 %, absolute ~0.021 on the old base, both well above the actual
    Nanbeige scale — check local values): define the explicit pass/fail bound
    as **|PPL_on / PPL_off - 1| <= 1.06 %** with no systematic sign across
    shapes; do not require literal identical PPL unless the observed drift is
    actually zero. Report both absolute delta and PPL values; a relative
    drift beyond 1.06 % or a systematic sign is a numeric reject.
  - The strict control floor is kept only as the **gate-off vs gate-off**
    determinism/control reference (same binary, mean ~0.000000, max <= ~4.3e-5,
    local max <=5e-5, top-p 100 %, identical PPL); it is not used to reject a
    mathematically exact re-association. No approximate work reduction is
    allowed: the same operation set, masks, softmax and KV work must run
    (verify via trace/mechanism and review).
- Also run a null same-binary gate0-vs-gate0 KLD on the same shape (or use
  the existing baseline control) to record the local control floor, and one
  decode-shaped PPL guard `bench/run.py ppl` at `--ctx 12288 --ub 1 --chunks 1`
  with gate 0 vs winning arm (decode path excluded by the gate; expected at
  control floor; any drift is a reject). If budget forbids the 12K PPL, the
  `tg128` e2e guard below plus full FLASH_ATTN_EXT decode eval cases are the
  minimum, and record the omission.

**Tier 4 — same-batch e2e and mechanism (same binary, gate 0 vs winning arm,
only after Tier 2 + Tier 3 pass).**

- Headline prefill `pp2048`, order-reversed/interleaved `off1,on1,on2,off2`
  at depths **0, 16384, 65536** and **131072 if session budget/GTT allows**
  (Nanbeige 3B + mixed q8_0/q5_1 KV fits under 27 G at 128K; estimate
  ~5.4 GiB KV total at 128K, but 128K fill/reps are long — check headroom and
  agree budget before starting; if 128K is not run, record it explicitly and
  do not extrapolate; 16K and 64K are the compulsory deep points):
  `bench/run.py b abs iter26-pp-d${d}-$arm "$B/llama-bench" $d --pp 2048 --tg 0
  --ctk q8_0 --ctv q5_1 --dev ROCm0 --reps 5 $RUN_GATES
  --env GGML_CUDA_FA_RDNA35_D128_CFG=$g`
  with g=0 for off arms, g=$W for on arms (`RUN_GATES="--env
  GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1"`). Add a third reversed round
  at 16K/64K if near the +2 % bar or CI >1 %.
- Decode no-regression guard: `tg128` order-reversed
  `off1,on1,on2,off2` at the same depths (`--pp 0 --tg 128 --reps 5`,
  `--ctk q8_0 --ctv q5_1`), expected bit-identical/rate-flat (gate excludes
  `Q->ne[1] <= 16` and sparse decode path); paired mean >= -1 % at every
  depth, not both directions losing.
- Mechanism trace (both gates, `run.py p` at 16K, `--no-bins` as Phase 2
  Nanbeige traces, `--ckv/--ctv` held, `--model "$NAN"`, `--pp 2048 --tg 0
  -r 3`): verified baseline gate 0 launches
  `flash_attn_ext_f16<128,128,32,2,...F16,F16>` (or the tile kernel only if
  W=3), winning arm launches the selected compiled kernel symbol
  (`<128,128,16,2>` / `<128,128,8,2>` / tile) with the same FA call count
  (2,112 in the d16k whole trace) and same KV dequant/convert kernels and
  counts; no new scratch/allocation, no new sparse/approximation kernel;
  flash time ratio consistent with Tier 2 and e2e share. If `--no-bins` trace
  total differs from Phase-2 baseline by >10 % unexplained, stop and refresh
  the baseline before ruling.
- Reference discussion: current baseline control (same binary gate 0), not
  the old 9-patch published table; report paired deltas and sclk. Nanbeige
  has no published BENCHMARKS rows yet; record baseline and candidate pair
  so acceptance can add new rows.

**Tier 5 — delivery only after acceptance.** Commit on the iteration branch;
add `patches/` entry (next series position 8) and `patches/manifest.tsv` row
(`no-pr` + one-line reason unless owner approves an upstream ref); update
`STACK.md`, `HISTORY.md`, and after acceptance `BENCHMARKS.md`/README headline
tables with date/tag/base/flags; add winning gate to `bench/suite.json`
`ours-hip` env only if the suite ships this model (code default stays 0/off);
remove Stage-0 perf fixture/iteration wording; run
`python3 bench/tools/check_docs.py` and `uvx ruff check/format bench`. Never
put upstream PR/issue numbers in commit messages (docs only); do not
comment/push upstream without owner approval (PR #34900 is open). On reject,
delete the worktree/branch and retain raw runs.

## Accept criteria

Per `bench/docs/TUNING-ROLES.md` §“What counts as an accept” and `AGENTS.md`:

1. **Correctness (hard):** full `FLASH_ATTN_EXT --test --dev ROCm0` passes
   with identical counts on gate 0 and the winning gate (and all measured arms
   where run); targeted eligible D128 GQA6 eval cases (`Q->ne[1] > 32/ncols2`,
   f16/f16 and q8_0/q8_0, view, mask) pass; no trap/`NO_DEVICE_CODE`/fallback/new unsupported
   case; ineligible shapes unchanged.
2. **Quality (hard; use the correct floor per change class):**
   - **Binary control floor — gate-off vs gate-off determinism and any
     non-re-associating path:** mean KLD ~0.000000, max <= ~4.3e-5 (local max
     <=5e-5), top-p 100 %, identical PPL. The decode guard (path excluded by
     the gate) and any claimed bit-exact path must meet this floor. This floor
     is not used to reject an exact re-association.
   - **Measured re-batching floor — gate-on vs gate-off for this iteration's
     `ncols1`/`np` or tile VKQ re-association (the only class allowed the
     lighter floor):** same binary, KV fixed `q8_0/q5_1`, shipped gates fixed,
     on `-c512 --chunks4 --ub512` and `-c4096 --chunks1 --ub512`:
     - `ncols1`/`np` (and tile VKQ grouping) re-associates the same f16
       MMA/dot2/softmax arithmetic — the project's measured upstream
       full-vocab `-ub` 128-vs-512 re-batching floor (AGENTS.md rule 1;
       `bench/results/kld-upstream-summary.txt` §floor) is the pre-registered
       resolution: **mean KLD <= 0.0114** and **top-p >= 97.5 %** at each
       shape. Report mean, median, 99.9 %, max KLD, top-p and PPL for each
       shape (floor context: mean 0.011436 ± 0.001126, median 0.000418,
       99.9 % 0.434086, max 0.465411, top-p 97.549 ± 0.484 %, mean
       PPL(Q)/PPL(base) 1.010629 ± 0.006124, mean PPL delta 0.020957 ±
       0.012152 on PPL 1.992636/1.971679). Any mean KLD or top-p beyond the
       re-batching floor is a numeric reject; no retune, no substitute floor,
       take Q6_K forced-MMQ next.
     - **PPL bound:** report PPL off/on and the floor context; pass/fail is
       **|PPL_on / PPL_off - 1| <= 1.06 %** with no systematic sign across
       shapes (do not demand literal identical PPL unless observed drift is
       zero). A larger relative drift or systematic sign is a numeric reject.
     - **No approximate work reduction:** same operation set, masks, softmax
       and KV work set; only tiling/reduction grouping changes. The obsolete
       truncated noise-floor file (`bench/results/noise-floor.txt`) is not the
       gate; the full-vocab 0.0114 / 2.5 % floor is. No arbitrary floor between
       the two (for example 0.001 mean KLD) is permitted.
   - decode-shaped PPL guard at `--ctx 12288 --ub 1 --chunks 1` (if run)
     control-floor identical; any drift is a reject.
3. **Speed — Stage-0 decisive op:** winning arm **>= 1.08× faster** than gate
   0 on the D128 GQA6 `kv=33280,nb=512` q8_0 (and F16 consistent) case in
   both interleaved directions, or paired mean >= 1.08× with CI <0.5× effect.
   Below 1.08×: stop, no production patch, no KLD/e2e matrix; record evidence
   and re-rank.
4. **Speed — e2e project bar:** same-binary order-reversed paired `pp2048`
   mean **>= +2 % e2e at 16K and 64K** (both paired directions positive;
   third reversed round if near bar/CI >1 %); `d0` paired mean **>= -1 %**;
   if 128K is run, its paired mean must also be **>= +2 %** with both
   directions positive; `tg128` paired mean **>= -1 %** at 0/16K/64K (and 128K
   if run), not both directions losing. No below-bar exception is
   pre-registered (no capacity return for mixed KV; bit-exactness alone is not
   a speed/quality waiver).
5. **Generic + gate contract:** `GGML_CUDA_FA_RDNA35_D128_CFG` default
   off/0; off path launches identical baseline kernel symbols/launch/codegen
   (verified static metadata/object check for D128 and no new instantiations);
   no model/layer/expert/shape hardcoding in `fattn.cu` (only RDNA3.5 device,
   existing dense MMA predicate, head-size class <=128, existing Q threshold,
   compiled-variant eligibility); tile arm is dense only, never sparse/
   approximate and no `kv_rows`; ineligible shapes fall back baseline.
6. **Mechanism:** gate-on trace shows the selected existing compiled kernel
   symbol with the same call count/KV conversion kernels and no new scratch/
   allocation; flash-time reduction consistent with the op pairing and e2e;
   GTT no regression (report base/peak/tail if tile/scratch changes).
7. **Delivery hygiene:** reviewer accepts diff and evidence before commit
   inclusion; Stage-0 perf fixture removed for production; `check_docs.py` and
   `uvx ruff` pass; no upstream PR/issue numbers in commit messages; on
   rejection worktree/branch deleted.

## Risks and what would prove the plan wrong

- **Main falsifier — spills are not the bottleneck:** if all of arms 1–3 are
  <1.08× on the decisive op (or within ±3 % / parity of gate 0), the spill
  hypothesis is falsified. Narrower MMA has 2×/4× the blocks and higher
  per-column instruction overhead (static instr/column ~306 → ~411 → ~632),
  and the tile sibling has no WMMA; the kernel may be limited by WMMA issue/
  latency, softmax, or K/V traffic rather than the 232 B scratch. Stop at
  Tier 2; do not add config rows/barriers or ncols2 in this branch.
- **Prior-art direction risk:** #28102 chose GQA-6 `ncols2=2` on RDNA4 and
  #28761 found wider tiles faster at D128 on sm_75; the RDNA3.5 VGPR cap makes
  spills worse at 64 columns, but the optimal width is genuinely unknown.
  Falsifier: ncols1=16/8 and tile all lose; then this architecture's D128
  narrow-width route is closed for existing variants and a config/scheduling
  or loader mechanism needs a new plan.
- **Numerics from reduction re-grouping:** `np` changes from 1 (64-col) to 2
  (32/16-col) and tile uses different VKQ grouping, so KLD/PPL drift is
  expected at the level of the project's measured upstream full-vocab
  re-batching floor, even though the operation set is exact. The gate is the
  measured resolution, not bit-identical equality: **mean KLD <= 0.0114 and
  top-p >= 97.5 %** per shape, with PPL relative drift **<= 1.06 %** and no
  systematic sign; report median/99.9 %/max and PPL alongside the floor
  context. If gate-on exceeds that measured floor, it is a **numeric reject**
  (no retune/substitute; take Q6_K forced-MMQ next). The strict control floor
  applies only to gate-off vs gate-off determinism; `noise-floor.txt`'s
  obsolete ~0.0051/62-64 top-1 is not the gate. Also verify
  kv_rows/sparse/indexed paths are not accidentally routed; full correctness
  and the ineligible-shape check catch leaks.
- **Gate/off-path leakage or codegen drift:** host-only edit should leave
  device code untouched, but verify gate 0 kernel names/config/codegen and no
  new template objects; the default-off runtime branch trap (`HANDOFF.md`) is
  checked by static metadata/object comparison. If gate 0 differs or an
  ineligible shape changes, reject/revise before measurement.
- **Tile fallback path differences:** for q8_0/q8_0 `tile_can_use_quant` is
  true on HIP, so arm 3 runs the compiled Q8_0/Q8_0 tile (not the F16 tile
  sibling), while mixed q8_0/q5_1 or F16 uses the F16 tile; record both and
  verify no #32741 sparse selection (n_kv_max==0/dense). A tile win on one KV
  type is not a win on the production mixed-KV path unless e2e confirms.
- **Measurement noise/resource:** ±2–3 % thermal/clock drift and shared 65 W
  package; use order-reversed `-r 5`, sclk, F16 control consistency, no busy
  jobs. If control drift >1–2 % or clocks don't ramp, discard/rerun. 128K
  e2e/KLD budget can be large for Nanbeige; verify GTT headroom (model 3B +
  mixed KV; logits cap at KLD 4096) and stop with explicit limitation rather
  than substituting a different shape.
- **Baseline/precondition mismatch:** if the actual `igpu-build` worktree
  lacks #28102's `get_ncols2`/`switch_ncols1`, already differs from the static
  metadata, or patch 5 changes the described dispatch, stop and return to
  planner; do not build on an unverified base.

## Next if it fails

Return raw evidence to the planner; do not improvise a new mechanism, config
row or ncols2/barrier change in the iteration branch. Discard the probe
worktree/branch and retain raw runs. Re-rank per `CHECKLIST.md` /
`HANDOFF.md` / `MODEL-ISA-AUDIT-2026-12-19.md`:

1. **Tier 2 <1.08× (spill/width hypothesis falsified) or e2e/KLD/regression
   rejection:** reject/no production patch; record op table (arms 1–3, f16 and
   q8_0), static metadata, F16 control and any trace. Next candidate is the
   independent **Nanbeige Q6_K forced-MMQ at ub512** probe: `should_use_mmq`
   gates Q6_K off at `ne11<=256` (`ggml/src/ggml-cuda/mmq.cu:502`), so ub512
   takes Q6_K dequant + hipBLAS (`Cijk` 62.9 % d0 / ~40% d16k including
   dequant/convert); test a generic RDNA3.5 env-gated direct forced-MMQ
   threshold at ub512 (keep default off), exact MUL_MAT/e2e check, also
   touches Groot's ~10 % Q6_K BLAS share; do not assume MMQ wins (ub256/128
   were slower). This is candidate 2 from Phase 3 and is independent of this
   D128 plan.
2. If the width/MMQ route also fails or after it: Inkling indexed-bias D128
   attention `<128,128,64,1,false,true>` (90 spills/224 B, 10.9 % d0/30.2 %
   d16k; existing ncols1 32/16 variants) and NVFP4 MoE MMQ (51.9 % d0/44.0 %
   d16k, 0 spills, 96 v_perm; needs its own kernel/prior-art plan); Groot
   D256 GQA8 attention (20.7 % whole d16k, 273/10 spills; all D256 variants
   spill, BF16 conversion falsified); Gemma4-26B lower priority (global D512
   closed, SWA spill small). Multi-instance serving remains the alternate if
   owner prioritizes it.
3. **Tier 2 passes but e2e fails +2 %:** reject/no-ship; park sub-bar result
   with the reopen condition (new trace evidence or a bundled win), do not
   silently ship; re-rank the above candidates.
4. **KLD/PPL beyond the pre-registered measured re-batching floor (including
   from `ncols1` reduction re-association or tile VKQ grouping):** mean KLD
   > 0.0114, top-p < 97.5 %, or PPL relative drift > 1.06 % (or systematic
   sign) is a numeric reject; no retune or substitute floor; return to
   planner with failing shape/stats/mapping and take the next candidate (Q6_K
   forced-MMQ).
5. **Decode/shallow regression or gate leakage:** reject; restore exact
   baseline off path, no shape exceptions; return to planner.
6. **Precondition/host failure (baseline mismatch, missing #28102, wrong
   TuneD, busy package, binary failure):** stop and report; fix baseline/host
   and re-run Tier 0 before any GPU matrix on an unverified base.
