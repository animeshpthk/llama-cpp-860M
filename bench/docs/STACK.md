# STACK — what this fork changes, and where each change comes from

One page per question: **what exactly do we run on top of upstream?** For each
patch: what it does mechanically, where it came from, its env gate, its measured
effect, its numeric status, and whether it can go upstream.

Authority for the list is `patches/series` + `patches/manifest.tsv`. Replay with
`bench/igpu_update.sh` (`git am --3way`); a patch is retired when it merges
upstream. Numbers here are the measurements of record; the published matrix lives
in `BENCHMARKS.md` and the evidence in `bench/results/`.

## Overview

| # | patch | backend | source / author | env gate | effect (measured) | numerics | upstream |
|---:|---|---|---|---|---|---|---|
| 1 | `hip-iter6-dsv4-hc-post` | HIP | **ours** | none | +2.13 % @16K (with entry 2) | exact | **no PR yet** — existing upstream op; upstreamable after isolated re-measure |
| 2 | `hip-iter7-gdn-nofuse` | HIP | **ours** | none (removes a fusion) | +2.13 % @16K, +1.72 % @8K, +0.24 % decode | bit-exact | **no PR** (needs another part) |
| 3 | `hip-gdn-chunk-rdna35` | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_GDN_CHUNK=0` | pp2048 +4.8 % @16K, +4.0 % @64K; op 3.3× | KLD at floor | **no PR** (port of strix) |
| 4 | `hip-fa-decode-tile-rdna35` | HIP | **ours**, on top of upstream PR #32741's heuristic | `GGML_CUDA_FA_TILE_DECODE` | `tg128` 18.3→20.3 / 15.8→20.2 / 8.5→18.2 | 12K decode PPL 4.7780→4.7672 | **no PR** (extends #32741) |
| 5 | `hip-mmvq-fq-rdna35` | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_CUDA_MMVQ_FQ=2` (0 off default) | decode +9.9 / +10.6 / +8.0 % | bit-exact (PPL 6.3359 both arms) | **no PR** (port of strix) |
| 6 | `get-rows-raw-idx-k` | HIP | **ours** | `LLAMA_IDX_K_RAW=1` (0 off default) | decode **+6.4–7.8 % @64K**, +2.24 % mean @16K (5 rounds), +2.3 % trace kernel time; prefill +1.0/+1.2 %; 8K no regression | KLD control floor `−0.000009`, PPL ub1 `4.7690` identical | **no PR yet** (new generic core op) |
| 7 | `hip-fa-sparse-quant-kv` | HIP | **ours** | `GGML_CUDA_FA_SPARSE_QUANT_KV=1` (0 off default) | direct q8_0 K/V in sparse tile: removes 20 conversion calls/token; q8 sparse tile 61.5 µs vs F16 71.4 µs; Qwen 64K **+2.33 %** mean, 16K −1.45 % unresolved; FA 4721/4721 both gates; Gemma 64K guard +0.35 %; **no memory claim** | bit-exact: PPL 7.3911/4.7690 identical both gates; null/Gemma KLD control floor | **no PR yet** (accepted locally iter35; reduced re-gate) |
| 8 | `dflash2-fullblock-adaptive-verify` | host/common | **ours** | `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1` (both default off) | DFlash2 keeps full trained `block_size` draft geometry and truncates returned verify prefix; deep d64K paired two blocks **+3.157 %** mean (+2.745/+3.572 % dirs), `draft_n` 306→194, drafted/round 13.909→8.08–8.44, ~34 % fewer target verify rows; d16K fixed full-block n5/n7 +15.3/+14.3 % accepted 41 vs 40; shallow guard +0.33 %/−0.30 % | greedy digests identical shallow/d16K/d64K (`2e2f13fc...`); Gemma KLD control floor; E4B PPL 45.9449 both | **no PR yet** (accepted locally iter36 under Path-2; default-off) |

Patch numbers are the 1-based position in `patches/series` (the authority for
the list); merged work is not listed here, it lives in `UPSTREAMED.md`. Merged
upstream and no longer carried: the Vulkan dequant+transpose fast path
(`51071835c`, #34371), the Vulkan sparse-prefill patch (superseded by
`0dd4d2268`, #34421), and **PR #32741** (`9eb67f8fe`, sparse tile FA on
RDNA2/3/4). On 2026-12-19 the 6-patch series was replayed against upstream master
`075e6c75d9` (48 commits after `c000059b`, including #32741 and Glimmer 1.5
vision/video #35153): all **6** carried patches apply cleanly after updating
the `fattn.cu` heuristic and `llama-context.cpp` resolution contexts for the
squashed upstream #32741 changes. iter35 accepted a 7th patch on that base on
2026-12-21, and iter36 accepted an 8th (host/common) patch on 2026-12-22; the
next rebuild/tag must include all 8 patches.

Backend split (active): **7** HIP patches (entries 1–7) plus **1** host/common
patch (entry 8, DFlash2 full-block + adaptive verify); six are device or
kernel-shape work and one (entry 3: chunked GDN) is algorithmic.

**Dropped 2026-12-18, restored 2026-12-21:** `sparse-prefill` (formerly entry
1) is superseded upstream by PR #34421; f0ld closed issue #33836 and dropped the
carried gist patch. `hip-fa-sparse-quant-kv` (formerly entry 8) was rejected at
iter22 because it caused a Gemma HIP q8_0 decode regression (the split-TU fix
left a dense residual), and was removed from the series. iter35 re-derived it
as a truly sparse-only TU with predicate parity and the explicit occupancy
override, verified dense gfx1152 device code/metadata/link layout unchanged
(28/28 objects identical; baseline `.hip_fatbin` exact prefix), and accepted it
as series entry 7 on 2026-12-21 under the Path-2 deterministic work-removal
amendment plus reduced re-gate. Tag `igpu-20261217` still physically contains
the old rejected patch 8 and the superseded sparse-prefill patch; the next
rebuild will carry the 8-patch series (entry 7 + iter36 entry 8). Evidence:
`bench/results/TUNING-VERDICT-iter22-final.md`,
`bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`,
`bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
`bench/results/FA-SPARSE-QUANT-KV-2026-12-14.md` (historical).

## 1. `hip-iter6-dsv4-hc-post` — ours, existing upstream op

- **Files**: `ggml/src/ggml-cuda/dsv4-hc.cu`, `tests/test-backend-ops/other.cpp`.
- **Mechanism**: the DeepSeek-V4-style hyper-connection *post* op is rewritten as one thread per `(i0, token)` with a warp reduction, instead of the generic elementwise form. The op family **is** upstream (`dsv4-hc.cu`, `GGML_OP_DSV4_HC_POST`); the old "model family" note was wrong (corrected 2026-12-15).
- **Effect**: +2.13 % @16K, measured jointly with entry 2 (they interact in the same graph region).
- **Upstreamability**: a normal kernel PR once isolated from #4 and re-measured on the current base (`bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`).

## 2. `hip-iter7-gdn-nofuse` — local HIP regression fix

- **Files**: `ggml/src/ggml-cuda/fusion.cu`, `tests/test-backend-ops/fusion.cpp`.
- **Mechanism**: **removes** a fusion. The GDN prologue fusion is skipped for multi-token non-replay HIP launches, because there it cost more than it saved (the fused conv had no LDS staging and re-read `x` once per tap).
- **Effect**: +2.13 % @16K, +1.72 % @8K, +0.24 % decode, bit-exact; group 1.29×.
- **Upstreamability**: plausible, but it is an AMD-specific regression in an upstream fusion, so it needs reproduction on a second AMD part (gfx1100/gfx1201) before it can be argued. No PR.

## 3. `hip-gdn-chunk-rdna35` — port of strix, no PR

- **Files**: `gated-delta-net-chunk.cu`, `gated-delta-net-chunk.cuh`, `gated_delta_net.cu`, `tests/test-backend-ops/recurrent.cpp`.
- **Mechanism**: the GDN (linear-attention) prefill recurrence is replaced by a chunked form using the WY representation and WMMA: the per-token sequential scan becomes chunk-parallel matmuls.
- **Source**: `halo-box/strix-llama.cpp` (`gfx1152-retune`), adapted to our tree; not our design.
- **Effect**: the op itself 3.3× faster (3925 → 1176 µs at 512 tokens); `pp2048` +4.8 % @16K and +4.0 % @64K; KLD at the floor (mean −9e-6, max 1e-6, top-p 100 %).
- **Gate**: `GGML_GDN_CHUNK=0` disables.
- **Upstreamability**: PR-able, but upstream's chunked MMA path is gated at ≥ 2048 tokens and skips `n_head == 4`, which is why this exists as a separate patch. A PR would have to reconcile the two gates.
- **Replay note (2026-12-15)**: upstream split `common.cuh` (#34725); the patch context is refreshed for upstream/master `603610e1d6` and the chunk kernel includes `common-context.cuh` + `common-reduce.cuh` for the helpers moved out of `common.cuh`. No semantic change.
- **Replay note (2026-12-17)**: context refreshed again for upstream master `98c03e148c`: upstream added `const ggml_type type_qkv` to `test_gated_delta_net`, resolved beside `max_nmse_err`. Series applies cleanly.

## 4. `hip-fa-decode-tile-rdna35` — local heuristic patch

- **Files**: `ggml/src/ggml-cuda/fattn.cu` (a few lines).
- **Mechanism**: #32741 gates the sparse tile for quantized K/V behind a GQA ratio ≥ 12, tuned on gfx1100/gfx1201. This model is GQA 8, so quantized decode fell back to the dense *vector* kernel and collapsed with depth. The patch extends the heuristic on RDNA3.5 to `GQA ≥ 8` at `n_kv ≥ 8192`.
- **Effect**: `tg128` 18.3 → 20.3 (8K), 15.8 → 20.2 (16K), 8.5 → 18.2 (64K, +115 %); prefill unchanged; 12K decode-shaped PPL 4.7780 → 4.7672.
- **Gate**: `GGML_CUDA_FA_TILE_DECODE` sets the threshold (A/B).
- **Upstreamability**: small and generic in form, but it changes another author's heuristic — ask the #32741 author before proposing.

## 5. `_fq` — port of strix, series entry 5

- **Files**: `ggml/src/ggml-cuda/mmvq-fq.cu` (new), `mmvq-fq.cuh` (new), `mmvq.cu` (+7: include + hook), `tests/test-backend-ops/gemm.cpp` (+8).
- **Mechanism**: every quantized matvec quantized its activation to q8_1 in a separate kernel first (453 launches/token in the quantize family). The fused kernel quantizes the single activation row into LDS **inside** the matvec block, then runs the same `vec_dot` loop, so the q8_1 global write + re-read disappears and 292 launches/token are removed (trace: `quantize_q8_1` 57 946 → 20 595 over 128 decode tokens; kernels/token 2204 → 1912). One wave per row, `nwarps` 16/8/4 by `nsm`; the K-quant wide variant replays HIP's DPP reduction order (strix's CUDA order would not have been bit-exact here).
- **Effect**: decode +9.9 % (8K), +10.6 % (16K), +8.0 % (64K); `quantize_q8_1` 57 946 → 20 595 launches, kernels/token 2204 → 1912, matvec mean 75.9 → 68.2 µs/call. Bit-exact: `ppl --ub 1 --ctx 12288` reads 6.3359 ± 0.10017 on both arms with identical per-chunk values.
- **Gate**: `GGML_CUDA_MMVQ_FQ` — 0 off (default), 1 Q8_0+Q6_K, 2 +Q4_K/Q5_K wide (the shipping stage), 3 +IQ types.
- **Replay note (2026-12-17)**: `mmvq-fq.cu` includes `common-{arch,context,launch,reduce,fastdiv,math}.cuh` for the helpers upstream moved out of `common.cuh` on `98c03e148c`. No semantic change.
- **Upstreamability**: a new RDNA3.5-gated kernel, so it needs its own PR after it ships and gates here; credit strix for the original.

## 6. `get-rows-raw-idx-k` — ours, generic core op + Qwen4 pooled gather

- **Files** (16 files, +397/−5; tests now in `tests/test-backend-ops/{other,attention}.cpp`): `ggml/include/ggml.h`, `ggml/src/ggml.c`
  (new `GGML_OP_GET_ROWS_RAW` + `ggml_get_rows_raw`), `ggml-backend-meta.cpp`,
  `ggml-cpu/{ggml-cpu.c,ggml-cpu.cpp,ops.cpp,ops.h}` (CPU reference),
  `ggml-cuda/{getrows.cu,getrows.cuh,ggml-cuda.cu}` (HIP raw-copy kernel with
  uint4/uint2 alignment+occupancy gates and uint32/uint8 tails),
  `src/llama-{context.cpp,cparams.h,graph.h}`, `src/llama-memory-hybrid-idx.h`,
  `src/models/qwen4exp.cpp`, `tests/test-backend-ops/{other,attention}.cpp`.
- **Mechanism**: `GET_ROWS_RAW` copies selected rows of `src0` as raw row bytes,
  preserving `src0->type`, instead of `GET_ROWS`' F32 dequantisation. The QSA
  indexer's pooled K gather uses it when `LLAMA_IDX_K_RAW=1`, the indexer cache
  is quantized, and `resolve_fused_ops` confirms both the raw gather and the
  quantized `lightning_indexer` are on the layer device. The indexer
  dequantises q8_0 K in-register; the old path read 0.557 MB q8_0, wrote
  2.097 MB F32 and read it back per layer at 16K — the raw path moves
  1.67 MB (−65 %, ~30.8 MB/token across 10 layers). Unsupported backends
  (Vulkan stage 1) fall back to the F32 gather with no extra copy; the off
  path builds no raw nodes.
- **Effect**: HIP decode shipped-config pairing, `LLAMA_IDX_K_RAW=0` vs `=1`:
  **64K +6.4/+6.4/+7.8 %** (3 order-reversed rounds); **16K +0.31/+1.62/+3.28
  %** (pre-registered 3 rounds) and **+1.77/+4.22 %** (2 extra rounds, mean
  +2.24 %, median +1.77 %); 8K no regression (7 rounds, median +0.69 %, side
  means equal); prefill `pp2048` +0.97 % @16K / +1.16 % @64K; F16 KV flat;
  Vulkan fallback flat. Trace 16K: pooled dequant gather 137.3→43.6 ms,
  quantized indexer 46.2→24.2 ms over 128 decode bins, median bin
  40.1→39.2 ms (+2.3 % kernel-time rate). Op: raw gather 21.22 µs (74 GB/s),
  indexer q8_0 13.82 µs vs F32 27.84 µs.
- **Numerics**: KLD q8_0 c512/chunks4 same-binary **−0.000009 mean, 1e-6 max,
  top-p 100 %** (control floor); decode PPL `--ub 1 --ctx 12288` **4.7690 ±
  0.14651** identical both arms.
- **Gate**: `LLAMA_IDX_K_RAW` — 0 off (default, off path identical), 1 on.
  Shipped config enables `=1` in `bench/suite.json` `ours-hip` env alongside
  `_fq=2`. Vulkan stage 2 (raw shader)
  is not implemented; the probe logs "not supported, set to disabled".
- **Acceptance note**: 16K weaker order pairing is below 2 %; accepted under
  the plan's exception (exact/control floor, strictly fewer bytes/work in the
  trace, prefill no loss, transient pooled activation 136 B/row vs 512 B/row,
  though the ~6 MB/layer-at-64K saving is not a serving-slot capacity claim).
  Evidence: `bench/results/TUNING-EVIDENCE-iter16.md`.
- **Upstreamability**: generic core op + reused quantized indexer; no upstream
  PR yet (prior-art search found no same-type gather op). Needs a cross-backend
  op story (Vulkan/Metal/SYCL fallback or implementations) before proposing.

## 7. `hip-fa-sparse-quant-kv` — ours, sparse-only q8_0 tile loader

- **Files** (6 files, +339/−3): `ggml/src/ggml-cuda/fattn-common.cuh` (new
  sparse-only q8_0 loader), `ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu`
  (new appended TU, host launcher, predicate, four sparse q8 instances),
  `ggml/src/ggml-cuda/fattn-tile.cu`/`.cuh` (gate/eligibility dispatch and
  `can_use_quant` match), `ggml/cmake/common.cmake` (append the new TU last for
  HIP + `q8_0-q8_0` with `GGML_CUDA_FA_Q8_0_Q8_0=1`), and
  `tests/test-backend-ops/attention.cpp` (new `n_kv_max=2051` head256/head128
  sparse q8 cases and dense/F16 controls).
- **Mechanism**: sparse decode previously converted the selected q8_0 KV rows
  to F16 (20 `dequantize_block_q8_0_f16<true,true>` launches/token = 10 QSA
  layers × K/V) and then ran the F16 sparse tile. The sparse-only q8_0 loader
  mirrors the F16 sparse row-list/padding semantics (including `oob_check`
  false/true and float sibling) and reads q8_0 blocks in-tile, removing the
  row conversion and F16 row-scratch round trip. The predicate matches gate0
  selection (RDNA3.5, `Q->ne[1] <= 2`, Q8_0/Q8_0, `n_kv >= 8192` fast-convert
  path, GQA/contiguity/stride checks, no bias/kv_rows/softcap, native RDNA q8
  config) and falls back on any non-eligible shape. The sparse launcher passes
  an explicit trailing `launch_fattn` occupancy override using the F16 table
  occupancy (6 head256 / 8 head128); dense callers pass 0, and each
  specialization links a single `launch_fattn` capsule. `may_use_sparse` stays
  F16-only; dense tile/loader code is untouched (28/28 dense gfx1152 device
  objects ELF/disasm/metadata identical, `.hip_fatbin` baseline exact prefix).
- **Gate**: `GGML_CUDA_FA_SPARSE_QUANT_KV` — 0 off (default; invalid/unset
  disables, invalid warns once), 1 on.
- **Effect**: removes 20 conversion calls/token (`dequantize_block_q8_0_f16<true,true>`
  absent on gate1 trace16; kernels/token 243,277 → 240,717 over 128 bins); q8
  sparse tile 1,280 calls, 61.5 µs mean, LDS 13,312, VGPR 144 vs gate0 F16
  tile 71.4 µs / LDS 21,504. Qwen4 `tg128` 64K: 21.18/21.33 → 21.68/21.82 t/s,
  paired **+2.33 %** mean; 16K: −1.45 % mean (noisy, unresolved drift band, no
  speed claim). Gemma E4B q8_0 16K same-binary neutral (−0.11 %); Gemma 64K
  candidate-gate0 vs baseline guard spot **+0.35 %** mean. No capacity/memory
  claim.
- **Numerics**: bit-exact same-binary streaming decode PPL ctx8192 `7.3911 ±
  0.29910` and ctx12288 `4.7690 ± 0.14651` on both gates; null KLD mean
  `−0.000009`/max `1e-6`/top-p 100 %; Gemma KLD mean `−0.000000`/max `5.1e-5`/
  top-p 100 %; full `FLASH_ATTN_EXT --test` 4721/4721 both gates; targeted
  `n_kv_max=2051` 6/6 both gates.
- **Acceptance note**: restored iter35 after iter22 rejected the original
  all-in-one patch; accepted under the owner Path-2 deterministic work-removal
  amendment and reduced re-gate (dense proof exact). Evidence:
  `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter35.md`. Not yet in the rebuilt baseline/
  tag.
- **Upstreamability**: generic sparse-only loader/TU; no upstream PR yet.
  Extends upstream #32741's sparse tile to q8_0 KV with the earlier #33682/
  #31234 direction; ask the #32741 author before proposing.

## 8. `dflash2-fullblock-adaptive-verify` — ours, host/common DFlash2 draft geometry + verify prefix

- **Files** (3 files, +210/−11): `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp`; host/common only — no model, kernel, server, CMake,
  harness or GGUF change.
- **Mechanism**: default-off `--spec-draft-full-block` /
  `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK` makes DFlash2 compute its draft forward and
  lattice with the trained `block_size` geometry from `dflash.block_size`
  metadata (16 tokens = anchor + 15 draft positions for Muse) and truncate only
  the returned draft prefix to the effective verify width; the generic
  `--spec-draft-adaptive` / `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE` policy sizes that
  width from the iter34 per-sequence per-position acceptance EMA
  (`alpha=0.25`, `init=1.0`, `floor=0.10`, `probe=0.25`, shared batch max
  width) and records the actual returned `result.size()` in `last_draft`
  (never the full-block geometry). The existing `p_min` early stop remains
  inside the returned prefix (`p_min=0` skips the softmax as baseline). This
  fixes iter34's shrink-induced acceptance/round loss by decoupling draft
  block geometry from the target verify width.
- **Gate**: `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`
  (both default off); unset/`0` is baseline-identical with no new INFO/alloc/
  work. Non-DFlash drafters warn once and are unchanged; `full_block` on
  non-DFlash2 warns and keeps baseline geometry; DFlash2 adaptive without
  full-block warns about the geometry-shrink coupling.
- **Effect**: deep d64K paired `off,on,on,off` two blocks combined **5.92235 →
  6.10929 t/s (+3.157 %)** (directions **+2.745 % / +3.572 %**); block 1
  +2.505 % (dirs +0.600/+4.410), block 2 +3.804 % (dirs +4.890/+2.733);
  `draft_n` **306 → 194**, drafted/round **13.909 → 8.08–8.44**, ~34 % fewer
  target verify rows, full draft geometry compute unchanged (`dur_draft_ms`
  similar), accepted 40→38/39, rounds 22→23/24. Deep `prompt_ms` guard −0.047 %
  combined. d16K fixed full-block `n_max 5/7`: **+15.3 %/+14.3 %** decode with
  accepted **41 vs 40**, drafted/round 5.000/6.905; d16K adaptive **+3.68 %**
  with drafted/round 13.909→8.522, accepted 40 both. Shallow guard summary
  value **+0.33 %**, JSONL **−0.30 %** (both within 0.5 %). Graph reallocs
  0/0 all; GTT p90 equal 22,044.5 MiB, no peak growth/no OOM; **no capacity
  claim**.
- **Numerics**: Muse greedy `message_sha256` identical off==on and to baseline
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f` on
  shallow/d16K/d64K; generic Gemma Q4_K_XL KLD at control floor (mean
  −0.000000, max/99.9 % 0.000038, top-p 100 %, PPL 2409.272613); E4B safe
  decode PPL 45.9449 ± 3.84970 both. No KLD shape exercises Muse DFlash2;
  greedy digest is the path exactness gate.
- **Acceptance note**: accepted locally 2026-12-22 under Path 2 (stackable
  micro-win) on cumulative stack `d830ee1d3` (upstream `075e6c75d9` + 6
  patches, build13526); Path 1 (+5 % deep) not met. Owner-approved exception:
  Stage 2c d16K `prompt_ms` paired mean +0.674 % (above the 0.5 % guard) was
  waived as noise (option 2) before deep because the changed code runs only in
  decode draft/accept. Candidate diff sha256
  `d01cf56aec3680cedbefb99345906084ecad5cc02747241d05fc7bdda33d4de3`;
  controlled `libggml-hip` path/CUID equivalence recorded with 174/174 object
  proof. Evidence: `bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter36.md`. Not yet in the rebuilt baseline/
  tag; next rebuild must include patches 7 and 8.
- **Upstreamability**: generic host/common DFlash2 geometry option plus
  adaptive verify policy; no upstream PR yet. Prior art: strix
  `--spec-draft-adaptive` option/EMA/shared-width scaffold (not its
  accepted-count EMA and not its coupled geometry), upstream issue #34109
  (open adaptive draft-length feature request), #33429 (open ANS post-draft
  pruning, different mechanism), #35371 (redundant DFlash2 copies, orthogonal).

## Rules this stack follows

- One rule per patch, one env gate each, **off path identical to today**; a patch
  that cannot be disabled is not accepted.
- Every patch has a `patches/manifest.tsv` row with an upstream ref (or `no-pr`
  and a one-line justification) and a `HISTORY.md` entry.
- **Every carried patch names its author** and which of three it is: ours, a
  port from `halo-box/strix-llama.cpp`, or someone else's PR/gist. Do not open a
  PR over a gist or another author's patch; report numbers and ask first.
- Numeric status is stated per patch: bit-exact, KLD at the control floor, or PPL
  identical. A stack is at most the sum of its parts, so each part is measured.
- Quality gates compare **the same configuration on both sides**, including the KV
  type (AGENTS rule 1).
- No model, layer, expert or shape hardcoding; device gates only
  (`RDNA3_5`, `__GFX11__`) and configuration heuristics.
- When an upstream PR merges, the patch and its manifest row are deleted on the
  next rebase — `bench/sync_upstream.sh` reports merged/changed/missing, and the
  merge is recorded in `UPSTREAMED.md`.
- Patch numbering is the position in `patches/series`; keep it aligned with
  `manifest.tsv` and README/RELEASE-igpu lists.
