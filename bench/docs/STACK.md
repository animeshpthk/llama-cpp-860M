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
| 1 | `sparse-prefill` | Vulkan | **f0ld**, gist on issue #33836 (carried by us as `63dea6ee9`); we added the gfx1152 validation | `GGML_VK_FA_SPARSE_PREFILL_DISABLE` | +14.8 % @64K, +21.3 % @128K; issue table +13.7 % @64k | exact path | **no PR** (f0ld checking direction) |
| 2 | `hip-iter6-dsv4-hc-post` | HIP | **ours** | none | +2.13 % @16K (with entry 3) | exact | **no PR yet** — existing upstream op; upstreamable after isolated re-measure |
| 3 | `hip-iter7-gdn-nofuse` | HIP | **ours** | none (removes a fusion) | +2.13 % @16K, +1.72 % @8K, +0.24 % decode | bit-exact | **no PR** (needs another part) |
| 4 | `hip-sparse-tile-rdna` | HIP | **Carl Philipp Klemm**, PR #32741 (9 commits, carried) | none | 64K `pp512` 152 → 245 t/s (+61 %) | 4K KLD max 4e-6; 8K PPL = dense | **PR #32741** |
| 5 | `hip-gdn-chunk-rdna35` | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_GDN_CHUNK=0` | pp2048 +4.8 % @16K, +4.0 % @64K; op 3.3× | KLD at floor | **no PR** (port of strix) |
| 6 | `hip-fa-decode-tile-rdna35` | HIP | **ours**, on top of PR #32741's heuristic | `GGML_CUDA_FA_TILE_DECODE` | `tg128` 18.3→20.3 / 15.8→20.2 / 8.5→18.2 | 12K decode PPL 4.7780→4.7672 | **no PR** (extends PR #32741) |
| 7 | `hip-mmvq-fq-rdna35` | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_CUDA_MMVQ_FQ=2` (0 off default) | decode +9.9 / +10.6 / +8.0 % | bit-exact (PPL 6.3359 both arms) | **no PR** (port of strix) |
| 8 | `hip-fa-sparse-quant-kv` | HIP | **ours** | `GGML_CUDA_FA_SPARSE_QUANT_KV=1` (0 off default) | decode +1.9–2.5 % @8K, +1.1–1.4 % @16K, +1.2–1.4 % @64K | bit-exact (`ppl --ub 1` identical) | **no PR** (sparse complement of the merged dense tile-quant) |
| 9 | `get-rows-raw-idx-k` | HIP | **ours** | `LLAMA_IDX_K_RAW=1` (0 off default) | decode **+6.4–7.8 % @64K**, +2.24 % mean @16K (5 rounds), +2.3 % trace kernel time; prefill +1.0/+1.2 %; 8K no regression | KLD control floor `−0.000009`, PPL ub1 `4.7690` identical | **no PR yet** (new generic core op) |

Patch numbers are the 1-based position in `patches/series` (the authority for
the list); merged work is not listed here, it lives in `UPSTREAMED.md`. The
Vulkan dequant+transpose fast path merged upstream as `51071835c` (PR #34371,
2026-12-14) and is no longer carried.

Backend split (active): Vulkan carries 1 (entry 1); HIP carries 8 (entries 2–9).
Seven of the nine are device or kernel-shape work; two (entries 4–5: sparse
tile/PR #32741 and chunked GDN) are algorithmic.

## 1. `sparse-prefill` — f0ld's gist on issue #33836, validated by us

- **Files**: `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `tests/test-backend-ops.cpp`.
- **Source**: the patch is **f0ld's**, published as a gist
  (`gist.github.com/f0ld/58f26e85f63f32e26327a22406d0b47e`) attached to issue
  #33836, which f0ld opened. The local commit (`63dea6ee9`, `From:
  animeshpthk`) is only the rebase that carries it; the local `From:` line must
  not be read as authorship.
- **Our contribution is the validation on this part**, posted in the issue:
  q8_0 KV at `-ub 512` gives +0.5 / +5.6 / +6.1 / +13.7 % at 8k/16k/32k/64k, and
  a forced-sparse break-even sweep puts the crossover at **~12.5k KV** — which is
  exactly where the default gate (`6 × n_kv_max = 6 × 2048 = 12288`) sits, so on
  gfx1152 the default is break-even at the threshold and profitable above it.
  The KLD control is identical to its logits (mean −0.000000, max 4.3e-5,
  top-p 100 %).
- **Mechanism**: a host-side decision, not a kernel: with the sparse FA mask
  hint, a large batch also takes the GQA layout (one token's heads per
  workgroup), so each token gathers only its own ≤ `n_kv_max` positions instead
  of the dense kernel scanning all KV for every row tile. The sparse kernel
  already existed; upstream simply never selected it for prefill.
- **Effect here**: `BENCHMARKS.md` carries +14.8 % @64K and +21.3 % @128K from our
  own suite runs (different session than the issue table above; both are ours).
- **Gate**: `GGML_VK_FA_SPARSE_PREFILL_DISABLE` (disables); a ratio override
  (`GGML_VK_FA_SPARSE_PREFILL_RATIO`) was added by the author for testing.
- **Upstreamability**: high and cheap, but it is f0ld's code and there is no PR —
  f0ld is checking the direction with the maintainers, and the PR would add
  `test-backend-ops` cases at prompt shapes. Report numbers on the issue with
  approval; never open a PR over the gist.

## 2. `hip-iter6-dsv4-hc-post` — ours, existing upstream op

- **Files**: `ggml/src/ggml-cuda/dsv4-hc.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: the DeepSeek-V4-style hyper-connection *post* op is rewritten as one thread per `(i0, token)` with a warp reduction, instead of the generic elementwise form. The op family **is** upstream (`dsv4-hc.cu`, `GGML_OP_DSV4_HC_POST`); the old "model family" note was wrong (corrected 2026-12-15).
- **Effect**: +2.13 % @16K, measured jointly with entry 3 (they interact in the same graph region).
- **Upstreamability**: a normal kernel PR once isolated from #4 and re-measured on the current base (`bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`).

## 3. `hip-iter7-gdn-nofuse` — local HIP regression fix

- **Files**: `ggml/src/ggml-cuda/fusion.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: **removes** a fusion. The GDN prologue fusion is skipped for multi-token non-replay HIP launches, because there it cost more than it saved (the fused conv had no LDS staging and re-read `x` once per tap).
- **Effect**: +2.13 % @16K, +1.72 % @8K, +0.24 % decode, bit-exact; group 1.29×.
- **Upstreamability**: plausible, but it is an AMD-specific regression in an upstream fusion, so it needs reproduction on a second AMD part (gfx1100/gfx1201) before it can be argued. No PR.

## 4. `hip-sparse-tile-rdna` — PR #32741 (Carl Philipp Klemm, carried)

- **Files**: `fattn-common.cuh`, `fattn-tile.cuh`, `fattn.cu`, `fattn-mma-f16.cuh` (9 commits as authored).
- **Mechanism**: sparse tile flash-attention for prefill on RDNA2/3/4, plus a masking-kernel rewrite. Instead of every query attending the full dense KV, the kernel scores and keeps a bounded row set (`n_kv_max`) and masks the rest.
- **Effect**: 64K `pp512` 152 → 245 t/s (+61 %); exact — 4K KLD max 4e-6, 8K PPL equal to dense, `d0` unchanged. This is what produces the large prefill rows at depth versus stock (published `cfg1215r5`: +74.5 % @64K and +146.3 % @128K HIP).
- **Status**: carried from the open upstream PR; it superseded our own MMA enablement (231 t/s, 8K PPL 1.8386) and that was discarded. Tracked as PR #32741; do not modify without the author.
- **Rebase note (2026-12-14)**: upstream moved `flash_attn_combine_results` out of `fattn-common.cuh` into `fattn.cu` (#34513), so 4 of the 9 commits' combine-results hunks were re-applied at the new home. Same 9 commits, same 27 hunks, same +335/-224.

## 5. `hip-gdn-chunk-rdna35` — port of strix, no PR

- **Files**: `gated-delta-net-chunk.cu`, `gated-delta-net-chunk.cuh`, `gated_delta_net.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: the GDN (linear-attention) prefill recurrence is replaced by a chunked form using the WY representation and WMMA: the per-token sequential scan becomes chunk-parallel matmuls.
- **Source**: `halo-box/strix-llama.cpp` (`gfx1152-retune`), adapted to our tree; not our design.
- **Effect**: the op itself 3.3× faster (3925 → 1176 µs at 512 tokens); `pp2048` +4.8 % @16K and +4.0 % @64K; KLD at the floor (mean −9e-6, max 1e-6, top-p 100 %).
- **Gate**: `GGML_GDN_CHUNK=0` disables.
- **Upstreamability**: PR-able, but upstream's chunked MMA path is gated at ≥ 2048 tokens and skips `n_head == 4`, which is why this exists as a separate patch. A PR would have to reconcile the two gates.
- **Replay note (2026-12-15)**: upstream split `common.cuh` (#34725); the patch context is refreshed for upstream/master `603610e1d6` and the chunk kernel includes `common-context.cuh` + `common-reduce.cuh` for the helpers moved out of `common.cuh`. No semantic change.
- **Replay note (2026-12-17)**: context refreshed again for upstream master `98c03e148c`: upstream added `const ggml_type type_qkv` to `test_gated_delta_net`, resolved beside `max_nmse_err`. Series applies cleanly.

## 6. `hip-fa-decode-tile-rdna35` — local heuristic patch

- **Files**: `ggml/src/ggml-cuda/fattn.cu` (a few lines).
- **Mechanism**: #32741 gates the sparse tile for quantized K/V behind a GQA ratio ≥ 12, tuned on gfx1100/gfx1201. This model is GQA 8, so quantized decode fell back to the dense *vector* kernel and collapsed with depth. The patch extends the heuristic on RDNA3.5 to `GQA ≥ 8` at `n_kv ≥ 8192`.
- **Effect**: `tg128` 18.3 → 20.3 (8K), 15.8 → 20.2 (16K), 8.5 → 18.2 (64K, +115 %); prefill unchanged; 12K decode-shaped PPL 4.7780 → 4.7672.
- **Gate**: `GGML_CUDA_FA_TILE_DECODE` sets the threshold (A/B).
- **Upstreamability**: small and generic in form, but it changes another author's heuristic — ask the #32741 author before proposing.

## 7. `_fq` — port of strix, series entry 7

- **Files**: `ggml/src/ggml-cuda/mmvq-fq.cu` (new), `mmvq-fq.cuh` (new), `mmvq.cu` (+7: include + hook), `tests/test-backend-ops.cpp` (+8).
- **Mechanism**: every quantized matvec quantized its activation to q8_1 in a separate kernel first (453 launches/token in the quantize family). The fused kernel quantizes the single activation row into LDS **inside** the matvec block, then runs the same `vec_dot` loop, so the q8_1 global write + re-read disappears and 292 launches/token are removed (trace: `quantize_q8_1` 57 946 → 20 595 over 128 decode tokens; kernels/token 2204 → 1912). One wave per row, `nwarps` 16/8/4 by `nsm`; the K-quant wide variant replays HIP's DPP reduction order (strix's CUDA order would not have been bit-exact here).
- **Effect**: decode +9.9 % (8K), +10.6 % (16K), +8.0 % (64K); `quantize_q8_1` 57 946 → 20 595 launches, kernels/token 2204 → 1912, matvec mean 75.9 → 68.2 µs/call. Bit-exact: `ppl --ub 1 --ctx 12288` reads 6.3359 ± 0.10017 on both arms with identical per-chunk values.
- **Gate**: `GGML_CUDA_MMVQ_FQ` — 0 off (default), 1 Q8_0+Q6_K, 2 +Q4_K/Q5_K wide (the shipping stage), 3 +IQ types.
- **Replay note (2026-12-17)**: `mmvq-fq.cu` includes `common-{arch,context,launch,reduce,fastdiv,math}.cuh` for the helpers upstream moved out of `common.cuh` on `98c03e148c`. No semantic change.
- **Upstreamability**: a new RDNA3.5-gated kernel, so it needs its own PR after it ships and gates here; credit strix for the original.

## 8. `hip-fa-sparse-quant-kv` — ours, series entry 8 (decode)

- **Files** (rebased 2026-12-14 onto the merged dense tile-quant): `fattn-common.cuh` (the `use_sparse` template parameter and sparse read in upstream's `flash_attn_load_tile_dequant`, two `use_sparse=true` specializations, `vpe` asserts), `fattn-tile.cuh` (`may_use_sparse` for q8_0, `need_f16_K/V` at the sparse launch), `fattn-tile.cu` (the gate predicate + `ncols2` mirror, dispatch OR), `fattn.cu` (`get_alloc_size` OR), `tests/test-backend-ops.cpp` (5 cases). 5 files, +169/-17 — the dense subset is upstream now.
- **Mechanism**: at decode (`Q->ne[1] <= 2`) with a q8_0 K/V cache, the sparse tile loader reads the `block_q8_0` rows where the sparse indices point instead of running `k_get_rows` + `dequantize_block_q8_0_f16` into an f16 scratch first. Bit-exact: same `__hmul2` operands and rounding as the row converter.
- **Effect**: decode +1.93 / +1.14 / +1.40 % at 8K / 16K / 64K (shipped-config pairing, 3 order-reversed rounds), +2.50 / +1.44 / +1.20 % on the `_fq`-off pairing. Accounting: -1.086 ms/token of conversion, +0.404 ms of in-tile dequantisation, net 0.68 ms.
- **Gate**: `GGML_CUDA_FA_SPARSE_QUANT_KV` — 0 off (default), 1 on (q8_0 only).
- **Replay note (2026-12-15)**: context refreshed for upstream/master `603610e1d6`; test additions moved after upstream's new FA test block. No semantic change.
- **Memory**: not demonstrated. The f16 scratch is per FA node; the all-layers hypothesis (~2.7 GiB at 128K) is refuted by the GTT sign, the one-buffer case (~134 MB) is below the sampler noise.
- **Upstreamability**: the combination the merged dense tile-quant work left out ("sparse stays FP16 only"); needs a `61-virtual` compile check for the `!FAST_FP16_AVAILABLE` sibling before submission, and the gate dropped or made compile-time.

## 9. `get-rows-raw-idx-k` — ours, generic core op + Qwen4 pooled gather

- **Files** (16 files, +397/−5): `ggml/include/ggml.h`, `ggml/src/ggml.c`
  (new `GGML_OP_GET_ROWS_RAW` + `ggml_get_rows_raw`), `ggml-backend-meta.cpp`,
  `ggml-cpu/{ggml-cpu.c,ggml-cpu.cpp,ops.cpp,ops.h}` (CPU reference),
  `ggml-cuda/{getrows.cu,getrows.cuh,ggml-cuda.cu}` (HIP raw-copy kernel with
  uint4/uint2 alignment+occupancy gates and uint32/uint8 tails),
  `src/llama-{context.cpp,cparams.h,graph.h}`, `src/llama-memory-hybrid-idx.h`,
  `src/models/qwen4exp.cpp`, `tests/test-backend-ops.cpp`.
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
  `_fq=2` and `GGML_CUDA_FA_SPARSE_QUANT_KV=1`. Vulkan stage 2 (raw shader)
  is not implemented; the probe logs "not supported, set to disabled".
- **Acceptance note**: 16K weaker order pairing is below 2 %; accepted under
  the plan's exception (exact/control floor, strictly fewer bytes/work in the
  trace, prefill no loss, transient pooled activation 136 B/row vs 512 B/row,
  though the ~6 MB/layer-at-64K saving is not a serving-slot capacity claim).
  Evidence: `bench/results/TUNING-EVIDENCE-iter16.md`.
- **Upstreamability**: generic core op + reused quantized indexer; no upstream
  PR yet (prior-art search found no same-type gather op). Needs a cross-backend
  op story (Vulkan/Metal/SYCL fallback or implementations) before proposing.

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
