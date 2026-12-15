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
| 1 | `vulkan-fa-kv-dequant-transpose` | Vulkan | **ours** | none (always on) | +64–72 % @64K | PPL identical | **MERGED upstream 2026-12-14** (`51071835c`, via PR #34371) — patch and manifest row deleted; now part of the base |
| 2 | `sparse-prefill` | Vulkan | **f0ld**, gist on issue #33836 (carried by us as `63dea6ee9`); we added the gfx1152 validation | `GGML_VK_FA_SPARSE_PREFILL_DISABLE` | +14.8 % @64K, +21.3 % @128K; issue table +13.7 % @64k | exact path | **no PR** (f0ld checking direction) |
| 3 | `hip-iter6-dsv4-hc-post` | HIP | **ours** | none | +2.13 % @16K (with #4) | exact | **no PR yet** — existing upstream op; upstreamable after isolated re-measure |
| 4 | `hip-iter7-gdn-nofuse` | HIP | **ours** | none (removes a fusion) | +2.13 % @16K, +1.72 % @8K, +0.24 % decode | bit-exact | **no PR** (needs another part) |
| 5 | `hip-sparse-tile-rdna` | HIP | **Carl Philipp Klemm**, PR #32741 (9 commits, carried) | none | 64K `pp512` 152 → 245 t/s (+61 %) | 4K KLD max 4e-6; 8K PPL = dense | **PR #32741** |
| 6 | `hip-gdn-chunk-rdna35` | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_GDN_CHUNK=0` | pp2048 +4.8 % @16K, +4.0 % @64K; op 3.3× | KLD at floor | **no PR** (port of strix) |
| 7 | `hip-fa-decode-tile-rdna35` | HIP | **ours**, on top of #32741's heuristic | `GGML_CUDA_FA_TILE_DECODE` | `tg128` 18.3→20.3 / 15.8→20.2 / 8.5→18.2 | 12K decode PPL 4.7780→4.7672 | **no PR** (extends #32741) |
| 8 | `_fq` (shipped `fb7c8e979`) | HIP | **halo-box/strix-llama.cpp** (port) | `GGML_CUDA_MMVQ_FQ=2` | decode +9.9 / +10.6 / +8.0 % | bit-exact (PPL 6.3359 both arms) | **no PR** (port of strix) |
| 9 | `hip-fa-sparse-quant-kv` | HIP | **ours** | `GGML_CUDA_FA_SPARSE_QUANT_KV=0` | decode +1.9–2.5 % @8K, +1.1–1.4 % @16K, +1.2–1.4 % @64K | bit-exact (`ppl --ub 1` identical) | **no PR** (sparse complement of the merged dense tile-quant) |

Backend split: Vulkan carries 2, HIP carries 7. Seven of the nine are device or
kernel-shape work; two (5, 6) are algorithmic.

## 1. `vulkan-fa-kv-dequant-transpose` — MERGED as `51071835c` (was PR #34371)

- **Files**: `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders/dequant_transpose.comp`, `dequant_q4_0.comp`, `dequant_q8_0.comp`, `vulkan-shaders-gen.cpp`.
- **Mechanism**: the FA path needs K/V transposed for `v_trans`; upstream dequantized and transposed in two passes. This replaces them with one shared `dequant_transpose.comp` that dequantizes **and** writes transposed, plus an f16 clamp, covering Q5_1/Q5_0/Q4_1/IQ4_NL.
- **Effect**: +64–72 % at 64K; `test-backend-ops` 6155/6155; PPL identical.
- **Status**: open upstream PR, needs two maintainer approvals plus workflow approval. **Do not push or comment.**
- **If merged**: delete from `patches/series` + manifest on the next rebase.

## 2. `sparse-prefill` — f0ld's gist on issue #33836, validated by us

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

## 3. `hip-iter6-dsv4-hc-post` — ours, existing upstream op

- **Files**: `ggml/src/ggml-cuda/dsv4-hc.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: the DeepSeek-V4-style hyper-connection *post* op is rewritten as one thread per `(i0, token)` with a warp reduction, instead of the generic elementwise form. The op family **is** upstream (`dsv4-hc.cu`, `GGML_OP_DSV4_HC_POST`); the old "model family" note was wrong (corrected 2026-12-15).
- **Effect**: +2.13 % @16K, measured jointly with #4 (they interact in the same graph region).
- **Upstreamability**: a normal kernel PR once isolated from #4 and re-measured on the current base (`results/UPSTREAMABILITY-PLAN-2026-12-15.md`).

## 4. `hip-iter7-gdn-nofuse` — local HIP regression fix

- **Files**: `ggml/src/ggml-cuda/fusion.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: **removes** a fusion. The GDN prologue fusion is skipped for multi-token non-replay HIP launches, because there it cost more than it saved (the fused conv had no LDS staging and re-read `x` once per tap).
- **Effect**: +2.13 % @16K, +1.72 % @8K, +0.24 % decode, bit-exact; group 1.29×.
- **Upstreamability**: plausible, but it is an AMD-specific regression in an upstream fusion, so it needs reproduction on a second AMD part (gfx1100/gfx1201) before it can be argued. No PR.

## 5. `hip-sparse-tile-rdna` — PR #32741 (Carl Philipp Klemm, carried)

- **Files**: `fattn-common.cuh`, `fattn-tile.cuh`, `fattn.cu`, `fattn-mma-f16.cuh` (9 commits as authored).
- **Mechanism**: sparse tile flash-attention for prefill on RDNA2/3/4, plus a masking-kernel rewrite. Instead of every query attending the full dense KV, the kernel scores and keeps a bounded row set (`n_kv_max`) and masks the rest.
- **Effect**: 64K `pp512` 152 → 245 t/s (+61 %); exact — 4K KLD max 4e-6, 8K PPL equal to dense, `d0` unchanged. This is what produces our +71 %/+137 % prefill rows at 64K/128K versus stock.
- **Status**: carried from the open upstream PR; it superseded our own MMA enablement (231 t/s, 8K PPL 1.8386) and that was discarded. Tracked as PR #32741; do not modify without the author.
- **Rebase note (2026-12-14)**: upstream moved `flash_attn_combine_results` out of `fattn-common.cuh` into `fattn.cu` (#34513), so 4 of the 9 commits' combine-results hunks were re-applied at the new home. Same 9 commits, same 27 hunks, same +335/-224.

## 6. `hip-gdn-chunk-rdna35` — port of strix, no PR

- **Files**: `gated-delta-net-chunk.cu`, `gated-delta-net-chunk.cuh`, `gated_delta_net.cu`, `tests/test-backend-ops.cpp`.
- **Mechanism**: the GDN (linear-attention) prefill recurrence is replaced by a chunked form using the WY representation and WMMA: the per-token sequential scan becomes chunk-parallel matmuls.
- **Source**: `halo-box/strix-llama.cpp` (`gfx1152-retune`), adapted to our tree; not our design.
- **Effect**: the op itself 3.3× faster (3925 → 1176 µs at 512 tokens); `pp2048` +4.8 % @16K and +4.0 % @64K; KLD at the floor (mean −9e-6, max 1e-6, top-p 100 %).
- **Gate**: `GGML_GDN_CHUNK=0` disables.
- **Upstreamability**: PR-able, but upstream's chunked MMA path is gated at ≥ 2048 tokens and skips `n_head == 4`, which is why this exists as a separate patch. A PR would have to reconcile the two gates.

## 7. `hip-fa-decode-tile-rdna35` — local heuristic patch

- **Files**: `ggml/src/ggml-cuda/fattn.cu` (a few lines).
- **Mechanism**: #32741 gates the sparse tile for quantized K/V behind a GQA ratio ≥ 12, tuned on gfx1100/gfx1201. This model is GQA 8, so quantized decode fell back to the dense *vector* kernel and collapsed with depth. The patch extends the heuristic on RDNA3.5 to `GQA ≥ 8` at `n_kv ≥ 8192`.
- **Effect**: `tg128` 18.3 → 20.3 (8K), 15.8 → 20.2 (16K), 8.5 → 18.2 (64K, +115 %); prefill unchanged; 12K decode-shaped PPL 4.7780 → 4.7672.
- **Gate**: `GGML_CUDA_FA_TILE_DECODE` sets the threshold (A/B).
- **Upstreamability**: small and generic in form, but it changes another author's heuristic — ask the #32741 author before proposing.

## 8. `_fq` — port of strix, shipped as patch 8 (`fb7c8e979`)

- **Files**: `ggml/src/ggml-cuda/mmvq-fq.cu` (new), `mmvq-fq.cuh` (new), `mmvq.cu` (+7: include + hook), `tests/test-backend-ops.cpp` (+8).
- **Mechanism**: every quantized matvec quantized its activation to q8_1 in a separate kernel first (453 launches/token). The fused kernel quantizes the single activation row into LDS **inside** the matvec block, then runs the same `vec_dot` loop, so the q8_1 global write + re-read disappears and the launch is gone. One wave per row, `nwarps` 16/8/4 by `nsm`; the K-quant wide variant replays HIP's DPP reduction order (strix's CUDA order would not have been bit-exact here).
- **Effect**: decode +9.9 % (8K), +10.6 % (16K), +8.0 % (64K); `quantize_q8_1` 57 946 → 20 595 launches, kernels/token 2204 → 1912, matvec mean 75.9 → 68.2 µs/call. Bit-exact: `ppl --ub 1 --ctx 12288` reads 6.3359 ± 0.10017 on both arms with identical per-chunk values.
- **Gate**: `GGML_CUDA_MMVQ_FQ` — 0 off (default), 1 Q8_0+Q6_K, 2 +Q4_K/Q5_K wide (the shipping stage), 3 +IQ types.
- **Upstreamability**: a new RDNA3.5-gated kernel, so it needs its own PR after it ships and gates here; credit strix for the original.

## 9. `hip-fa-sparse-quant-kv` — ours, patch 9 (decode)

- **Files** (rebased 2026-12-14 onto the merged dense tile-quant): `fattn-common.cuh` (the `use_sparse` template parameter and sparse read in upstream's `flash_attn_load_tile_dequant`, two `use_sparse=true` specializations, `vpe` asserts), `fattn-tile.cuh` (`may_use_sparse` for q8_0, `need_f16_K/V` at the sparse launch), `fattn-tile.cu` (the gate predicate + `ncols2` mirror, dispatch OR), `fattn.cu` (`get_alloc_size` OR), `tests/test-backend-ops.cpp` (5 cases). 5 files, +169/-18 — the dense subset is upstream now.
- **Mechanism**: at decode (`Q->ne[1] <= 2`) with a q8_0 K/V cache, the sparse tile loader reads the `block_q8_0` rows where the sparse indices point instead of running `k_get_rows` + `dequantize_block_q8_0_f16` into an f16 scratch first. Bit-exact: same `__hmul2` operands and rounding as the row converter.
- **Effect**: decode +1.93 / +1.14 / +1.40 % at 8K / 16K / 64K (shipped-config pairing, 3 order-reversed rounds), +2.50 / +1.44 / +1.20 % on the `_fq`-off pairing. Accounting: -1.086 ms/token of conversion, +0.404 ms of in-tile dequantisation, net 0.68 ms.
- **Gate**: `GGML_CUDA_FA_SPARSE_QUANT_KV` — 0 off (default), 1 on (q8_0 only).
- **Memory**: not demonstrated. The f16 scratch is per FA node; the all-layers hypothesis (~2.7 GiB at 128K) is refuted by the GTT sign, the one-buffer case (~134 MB) is below the sampler noise.
- **Upstreamability**: the combination the merged dense tile-quant work left out ("sparse stays FP16 only"); needs a `61-virtual` compile check for the `!FAST_FP16_AVAILABLE` sibling before submission, and the gate dropped or made compile-time.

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
  next rebase — `bench/sync_upstream.sh` reports merged/changed/missing.
