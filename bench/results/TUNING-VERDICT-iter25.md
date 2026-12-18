# TUNING-VERDICT — iter25 (coalesced Q8_0/Q8_0 tile loader, Stage-0 probe)

**Reviewer verdict: accept** — for the Stage-0 probe diff only (no production
patch accepted by this verdict). Proceed to the tester for Tier 1/2 with the
corrected trace/name expectation and command strings below. No blocking code
defect found.

Reviewed worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-iter25`
(branch `iter25-q8-coalesced` from `98ab422e0`, uncommitted diff). Evidence
inspected: plan, `AGENTS.md`, `bench/HANDOFF.md`, `bench/docs/TUNING-ROLES.md`,
`bench/docs/METHOD.md`, iter24 verdict, `RDNA35-ISA-ROOFLINE-2026-12-18.md`,
worktree sources at `fattn-common.cuh` / `fattn-tile.cuh` / `fattn-tile.cu` /
`tests/test-backend-ops/attention.cpp`, and `/tmp/opencode/iter25-build3.log`.
No GPU, build, or source edits.

## Findings (severity ordered)

### 1. Medium / measurement contract — gate-1 kernel has a new symbol; the plan's trace expectation is stale
`bench/results/TUNING-PLAN-iter25.md:363-368` and `:409-410` expect
`flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` on gate=1, but the implementation
deliberately selects a separate kernel
`flash_attn_tile_q8_coalesced<512,512,8,4,Q8_0,Q8_0>`
(`ggml/src/ggml-cuda/fattn-tile.cuh:1200-1208,1610-1619`; implementer deviation
1). This is allowed by the plan's change wording (`TUNING-PLAN-iter25.md:164-169`)
and is the safe way to keep gate=0 codegen untouched, but the trace step as
written will not show the old name when the gate is on.

- `bench/tools/trace_bins.py:36` classifies any name containing `flash_attn`
  as `flash_attn`, so the new kernel will still roll up in the flash class.
- **Required tester/planner adjustment:** gate=0 trace must show
  `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>`; gate=1 trace must show
  `flash_attn_tile_q8_coalesced<512,512,8,4,Q8_0,Q8_0>` with the same launch
  count (16 per ubatch at pp2048/ub512 for Gemma full-attention layers), same
  stage `flash_attn`, flat matmul/SWA/elemwise/quantize, no new
  scratch/allocation. Compare the new symbol's time against gate-0's old symbol.
  Do not treat the name change itself as a mechanism failure; do treat any count
  change or missing/duplicated calls as one.

### 2. Medium / Tier-0 reporting — build/object-count overhead not reported; production patch duplicates the full kernel body
`bench/results/TUNING-PLAN-iter25.md:284-292` requires reporting static
metadata **and** build/object-count overhead; the implementer report gives SHAs
and static metadata but no object count, build time, or `libggml-hip.so` size
delta. The new kernel duplicates the complete `flash_attn_tile` body
(`fattn-tile.cuh:1200-1608`, ~409 lines) and is instantiated through
`ggml_cuda_fattn_tile_select_kernel` for every eligible dense Q8_0/Q8_0
`(DKQ,DV,ncols,ncols2,softcap)` combination (head pairs 64/64, 128/128,
192/128, 256/256, 320/256, 512/512, 576/512 — see `DECL_FATTN_TILE_CASE` Q8_0
list `fattn-tile.cuh:1877-1884`). The build log shows all tile instance TUs
rebuilt (`/tmp/opencode/iter25-build3.log:49-109`), but carries no timing/size.

- Not blocking Stage-0 correctness/Tier-2 measurement (the code is generic and
  compiles).
- **Next step before Tier-5 production commit:** report added kernel
  specialization count, `libggml-hip.so` size delta, and build time vs baseline.
  If disproportionate, either share the kernel body via a templated
  `__device__` body inlined into two thin entry points (after re-verifying
  gate-0 VGPR/LDS/spills/static counts) or narrow the coalesced instantiation
  to the eligible Q8_0 dense tile set while keeping generic eligibility
  (`TUNING-PLAN-iter25.md:450-453`).

### 3. Low / process — implementer correctness counts need tester-side logs; exact filters should be pinned
Implementer reports `FLASH_ATTN_EXT --test` 4717/4717 on both gates and targeted
2/2 both, but no log paths/commands, no `3/3 backends passed` text, and no
explicit `NO_DEVICE_CODE`/fallback/unsupported-count check
(`TUNING-PLAN-iter25.md:294-304`). Tier 1 must still be run by the tester
through `bench/run.py` and attached.

Suggested exact filters (avoid the iter24 regex/substring traps):
- Full gate 0 / gate 1: `bench/run.py op iter25-fa-test-g0 "$B/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0 --env GGML_CUDA_FA_TILE_Q8_COALESCED=0` and the same with `=1`; confirm identical pass counts, `3/3 backends passed`, no trap/`NO_DEVICE_CODE`, no fallback/new unsupported case.
- Targeted D512 GQA-4 eval siblings (`attention.cpp:1702-1703`): `--case "hsv=512,nh=2,nr23=.4,1.,kv=512,nb=8"` matches exactly the two new D512 eval cases (the existing `hsk=128` case at `attention.cpp:1929` and the `nb=3` case at `attention.cpp:1700` are excluded); run under both gates.
- Perf decisive-op filters remain the iter24 corrected literals from `TUNING-PLAN-iter25.md:309-311`:
  `CASE_Q8="kv=33280,nb=512,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=q8_0,type_V=q8_0"`
  and `CASE_F16=...type_K=f16,type_V=f16`. These match the single perf rows at `attention.cpp:2229-2230`.

### 4. Low / delivery hygiene — Stage-0 fixture must be cleaned before any production commit
`tests/test-backend-ops/attention.cpp:1701-1703` and `:2228-2230` carry
“iter25 Stage-0 test-only fixture” comments/cases. This is correct for the
probe, and the eval siblings (`kv=512,nb=8`, Q8 and F16) are useful generic D512
correctness coverage. Before Tier 5 production commit, remove the
`kv=33280,nb=512` perf fixture (`:2228-2230`) and the iteration-specific wording
unless the planner explicitly adopts generic perf coverage
(`TUNING-PLAN-iter25.md:221-230`). No `patches/`/`manifest.tsv` entry yet is
correct for a Stage-0 probe.

## Verified conformance / no action

### Exactness and mapping of the 68-byte segment loader (`fattn-common.cuh:500-608`)
- `block_q8_0` size is 34 bytes (`2` scale + `32` qs); two blocks = 68 bytes =
  exactly 17 uint32 words. Word 0 = `{d0 lo, hi, qs0[0], qs0[1]}`, word 8 =
  `{qs0[30], qs0[31], d1 lo, hi}`, words 9–16 = `qs1[0..31]`.
- Lane mapping (16 lanes/half-warp, `fattn-common.cuh:550-605`) is correct for
  every lane:
  - lanes 0–7: `byte_perm(w, w_hi, 0x5432)` selects
    `w[2],w[3],w_hi[0],w_hi[1]` = values `4l..4l+3` of block 0 (`lane 7` uses
    word 8 bytes 0–1 = `qs0[30..31]`, no d1 contamination); scale
    `w_d0 & 0xffff` = `d0` from lane 0's word.
  - lanes 8–14: `qbytes = w_hi = w_next` selects next word = `qs1` groups;
    lane 15 uses `w_tail = word16` = `qs1[28..31]`; scale `w_d1 >> 16` = `d1`
    from lane 8's word.
  - Output order: `q01_bits` selector `0x4140` packs
    `{biased byte0, 0x64, biased byte1, 0x64}` => half2 `(q0,q1)`;
    `q23_bits` selector `0x4342` => `(q2,q3)`; `uint2` store writes them in the
    baseline `half2` order at `tile_KV + i*stride_tile + seg*32 + lane*2`
    (`fattn-common.cuh:602-605`). This matches baseline
    `dequantize_V_q8_0<half,8>` layout for every value.
- Magic-bias conversion (`:587-600`) is exact for all int8 [-128,127]:
  `q ^ 0x80` gives `0..255`, bits `0x6400|u` = `1152 + q` (exact half for range
  1024..1279), `0xE480` = `-1152.0h`, `__hadd2` yields exact integer half, then
  `__hmul2(d_h2, q)` is the same half2 multiply as baseline
  `d * make_half2(qs[...])`; zeros keep `+0` and sign/exponent handling matches;
  bit-exact by construction.
- HIP `v_perm_b32` expansion (`fattn-common.cuh:522-537`, `vendors/hip.h:318-335`)
  is consistent: `flash_attn_q8_byte_perm(lo,hi,sel)` = CUDA
  `__byte_perm(lo,hi,sel)` and HIP `ggml_hip_perm(hi,lo, expanded nibbles)`
  where selector 0–3 picks `lo` bytes and 4–7 picks `hi` bytes. Matches existing
  `vecdotq.cuh` usage oracles.
- Half-warp shuffles use width 16 (`:580-583`) with
  `GGML_CUDA_FULL_THREAD_MASK`; both half-warps execute the same instruction
  after branch reconvergence; `lane` is relative `threadIdx.x & 15`, matching
  width-16 segments. Shuffle mask is full-warp but all lanes participate; no
  divergence around shfl.
- OOB/zero-fill (`:561-577,602`) is safe: invalid rows (`!row_valid` or
  `oob_check && i >= i_sup`) read nothing, compute zero from `w=w_tail=0`
  (`biased=0x80...` => `q=0`, `d=0`) and write zero; non-`rows_exact` invalid
  tail lanes skip writes, matching baseline `break`. `oob_check=false` full-tile
  rows are valid by dispatch (`ncols2>1` requires `n_kv % 256 == 0` and
  `nbatch_fa` divides 256 for all relevant configs; D512
  `get_best_fattn_kernel` requires `gqa_opt_applies`, `fattn.cu:979-985`).
- Unconditional `src[16]`: **safe**. The 68-byte segment is exactly 17 words;
  word 16 is bytes 64–67, the last four `qs1` bytes, not an over-read. For every
  eligible shape (row bytes = DKQ/32 or DV/32 × 34; segment ends at the row end
  on the last chunk/segment: D512 last V seg bytes 476–543, word 16 = 540–543;
  D512 K last chunk = blocks 14–15 bytes 476–543; D64 = full row 0–67; D576
  last chunk = blocks 16–17 bytes 544–611). All lanes read the same word 16
  address (broadcast); only lane 15 consumes it. Comment could say "word index
  16" instead of "16 words + tail", but no bounds issue. Keep the unconditional
  load for gate-1 codegen stability as reported.

### Alignment / eligibility / fallback (`fattn-tile.cu:4-61`)
- Gate env parsing (`:6-17`) is default-off, cached once, accepts only exact
  integer `1`; unset/0/invalid returns baseline. `GGML_CUDA_FA_TILE_Q8_COALESCED`
  appears nowhere else.
- Eligibility checks are generic (`:22-60`): K/V type Q8_0/Q8_0, not indexed
  bias, no `kv_rows`, `fast_fp16_available(cc)` (true for AMD/HIP,
  `common-arch.cuh:49-53`), `DKQ % 64 == 0`, `DV % 64 == 0`, config exists,
  `nbatch_K % 64 == 0`, K/V data pointers and `nb[1..3]` 4-byte aligned.
  `K->nb[0]` contiguous block layout is covered by the existing launch asserts
  (`fattn-common.cuh:887-889`); `j_0` is always 0 because coalesced is only used
  when `nbatch_K % 64 == 0` and the K offset `k_KQ_0/K_ne` is even in blocks, so
  segment start is always 4-aligned (verified for DKQ 192/512/576 offsets).
- Ineligible shapes correctly fall back to the baseline `flash_attn_load_tile`
  (`fattn-tile.cuh:480-487,721-723`); no model/layer/expert/shape constants
  anywhere in the production gate/loader. `select_kernel` only selects the
  coalesced kernel inside `if constexpr (Q8_0/Q8_0 && !bias_indexed &&
  !use_kv_rows && DKQ%64 && DV%64)` (`fattn-tile.cuh:1610-1619`), and sparse is
  excluded upstream (`may_use_sparse` is F16/F16-only, `fattn-tile.cuh:437-442`).
- No allocation change: `need_f16_K/V` unchanged and false for direct Q8_0; LDS
  size unchanged 59,392 B; no new scratch.

### Gate-0 codegen / symbol preservation
- Baseline `flash_attn_tile` template and body (`fattn-tile.cuh:792-1198`) are
  untouched; `select_kernel` returns the identical
  `flash_attn_tile<DKQ,DV,cols_per_block/ncols2,...>` pointer at gate 0
  (`:1618`). The new branch in `iter_KQ`/`iter` is compile-time `if constexpr`
  on `use_coalesced_q8_loader=false` for baseline, so no always-on runtime branch
  in the hot loop.
- Implementer static metadata gate=0 matches baseline exactly: 167 VGPR, 0
  spills, 0 B private, 59,392 B LDS, 12,999 static instructions, 0 WMMA
  (`TUNING-EVIDENCE-iter24.md`/ISA doc baseline row). Gate=1 isolated kernel:
  179 VGPR, 0 spills, 0 B private, 59,392 B LDS, 12,974 static instructions,
  0 WMMA.

### VGPR +12 occupancy impact
- Hardware `128 KiB register file per SIMD` = 32,768 32-bit regs/SIMD; 4
  waves/SIMD budget = 1024/4 = 256 VGPR/thread (with 8 VGPR allocation row
  granularity, 179→184 still 4×184×32 = 23,552 ≤ 32,768). Both 167 and 179 fit
  the same wave count; occupancy is LDS-limited to 1 block/CU = 2 blocks/WGP =
  4 warps/SIMD (`59,392 B` per block, hardware/HANDOFF
  `TUNING-PLAN-iter25.md:252-253`, `RDNA35-ISA-ROOFLINE`), so **no occupancy
  drop and no spills**. The plan's Tier-0 phrase "no VGPR regression" is
  literally exceeded by +12 VGPR, but it does not cross an occupancy threshold;
  accept for measurement and note the +12 in Tier-2 analysis.

### Correctness coverage
- Manual exactness proof above is bit-identical for all int8 and half scales.
  Implementer reports full `FLASH_ATTN_EXT --test` 4717/4717 on gate 0 and gate
  1, targeted D512 eval 2/2 both gates, target case 4/4 gate 1. The full suite
  contains D512 Q8_0 GQA eval cases at `attention.cpp:1700` (cols16 path),
  `:1702` (new nb=8 cols32 path) and `:1725` (gqa8 cols32 path), plus the F16
  sibling `:1703`; gate=1 must actually route these through
  `flash_attn_tile_q8_coalesced` (verify with trace/test log). Note: for D512
  GQA-opt shapes the `oob_check=true` zero-fill branch is not reachable (dispatch
  requires `n_kv % 256 == 0` and `nbatch_fa | 256`); the zero-fill logic is
  verified by inspection and by smaller-head coalesced Q8 cases where the oob
  path is reachable. Tester must rerun Tier-1 full/targeted tests through
  `run.py` and attach logs before Tier 2.

## Deviations — disposition
1. **Separate kernel symbol:** acceptable under plan `:164-169`; needed for
   exact gate-0 codegen; update trace expectation (Finding 1).
2. **Unconditional `src[16]`:** safe (17 words = 68 bytes, in-bounds row end;
   broadcast load); accept.
3. **HIP `v_perm_b32` expansion:** verified against `ggml_hip_perm` semantics
   and CUDA `__byte_perm`; accept.
4. **Stage-0 test fixture retained:** correct for probe; remove perf
   fixture/iteration comments before production (Finding 4).
5. **Generic host eligibility + baseline fallback:** matches plan
   (`TUNING-PLAN-iter25.md:171-191`); accept.

## Tester next steps (from plan, unchanged accept bars)
1. Tier 1 as in Finding 3; stop on any failure/count mismatch.
2. Tier 2 decisive op: `CASE_Q8`/`CASE_F16` above, interleaved
   `off1,on1,on2,off2` (third reversed pair if directions disagree >1 %), F16
   control flat ≤1 %, report us/run and effective TF. **Stop gate remains ≥1.07×
   faster in both interleaved directions (or paired mean ≥1.07× with CI <0.5×
   effect).** Below 1.07×: stop, no KLD/e2e, record evidence and re-rank.
3. Only after Tier 2 passes: Tier 3 KLD/PPL at `-c512 --chunks4 --ub512`,
   `-c1536 --chunks1 --ub512`, `-c4096 --chunks1 --ub512` (q8_0 KV,
   `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, gate off vs on same binary),
   decode-shaped `ppl --ctx 12288 --ub1 --chunks1`; require control floor mean
   0.000000, max ≤~5e-5, top-p 100 %, identical PPL; no numeric exception.
4. Only after Tier 3: Tier 4 order-reversed `pp2048` at 0/16K/64K/128K
   (project +2 % e2e bar at 16K/128K/64K, d0 ≥−1 %, tg128 ≥−1 %, no below-bar
   exception), plus mechanism traces with the new gate-1 symbol name and no
   GTT/scratch change.
5. Tier 5 only after all gates: production cleanup (remove perf fixture),
   patch/manifest/STACK/HISTORY updates, `check_docs.py` + `ruff`, no upstream PR
   numbers in commit messages.
