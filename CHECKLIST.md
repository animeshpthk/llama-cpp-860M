# CHECKLIST — working list

<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->

Scratchpad of open work only. Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.
Delete items when done; edit via the `checklist_*` tools.

## Active

- [ ] ![priority: urgent](https://img.shields.io/badge/priority-urgent-critical) **Shallow-prefill matmul: Q4_0 `mul_mat_q` ubatch sensitivity**
      area: gemma4-prefill · id: q4-mulmat-ubatch
      Accounting probe found Q4_0 matmul slows as `-ub` grows.
      Investigate config/occupancy/dispatch per ubatch shape; generic and exact; profile shallow with no deep/decode regression.
      refs: `bench/results/GEMMA4-SWA-UB-2026-12-16.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`

## Waiting on external review

- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Streaming perplexity upstream PR #34900 — open for review (no comments without owner approval)**
      area: upstream · id: streaming-perplexity-pr
      Branch `animeshpthk:pr/perplexity-stream` (`ef35ec7d8` on master `7b923e60a`) linked to issue #34897.
      Drafts: `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-{body,issue}.md`.
      refs: `https://github.com/ggml-org/llama.cpp/pull/34900`, `https://github.com/ggml-org/llama.cpp/issues/34897`

## Blocked

- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Dense re-quant to ~4.5 bpw — BLOCKED by owner decision (2026-12-14)**
      area: model-experiments · id: dense-requant-blocked
      Lower bpw changes every weight, so no equivalence proof exists. Re-open only as a separate GGUF with a documented trade, never as a tuning patch; same-bits relayout does not fall under this block.

## Parked / deferred

- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **`_fq` — parked on fork; test later**
      area: upstreamables · id: fq-parked
      Branch `pr/mmvq-fq-rdna35` at `7d1bce3b3` cleanly rebased onto upstream master `864f14b86` and pushed to fork `animeshpthk/llama-cpp-860M` (no PR/issue yet).
      Gate cleanup + review fixes accepted: always-on eligible RDNA3.5 decode (Q8_0 plain, Q4_K/Q5_K/Q6_K wide); strix credit, `Assisted-by` trailer, no upstream numbers.
      Not tested after rebase; pending test-backend-ops cases, decode-shaped KLD/PPL, tg128 A/B vs baseline (`pr/mmvq-fq-rdna35` build rc0 pre-rebase at `a866e028a`; baseline `3f4c934b9` build ready).
      Upstreamability PAUSED while PR #34900 is open; no draft/issue/PR for `_fq`.
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **A1: open only after #32741 lands for RDNA3.5**
      area: upstreamables · id: a1-flash-attn
      Needs the `61-virtual` float-sibling compile check, gate dropped/made compile-time, decode-shaped PPL/KLD, check #30792 overlap.
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **A1b (`get-rows-raw-idx-k`)**
      area: upstreamables · id: a1b-get-rows-raw
      Accepted locally 2026-12-15; new generic `GGML_OP_GET_ROWS_RAW` needs a cross-backend story before an upstream PR — queue after `_fq`/A1.
      Optional Vulkan raw-shader stage 2 remains unstarted (needs its own op pre-gate).
      refs: `bench/results/TUNING-EVIDENCE-iter16.md`, `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **GDN chunk upstreamability**
      area: upstreamables · id: gdn-chunk-upstream
      Strix credit + reconcile with upstream's existing chunked GDN gates (≥2048, skips `n_head == 4`); KLD shape `--chunks 1 --ub 512`.
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **After those: dsv4-hc-post / gdn-nofuse / decode-tile follow-ups**
      area: upstreamables · id: upstream-followups-dsv4-gdn
      Isolate/re-measure `dsv4-hc-post`; `gdn-nofuse` needs a second AMD part; decode-tile asks the #32741 author and re-measures after #31234.
      Do not open over `sparse-prefill` (f0ld's gist/issue) or #32741 (author's PR).
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **vLLM/SGLang**
      area: misc · id: vllm-sglang
      Not a near-term lever (no PyTorch ROCm wheel for gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on this box matters more than single-stream.
- [ ] ![priority: misc](https://img.shields.io/badge/priority-misc-lightgrey) **bf16-native encoder (iter18) — deferred by owner 2026-12-16 until manual override; keep experimental, gate default off**
      area: multimodal · id: bf16-native-encoder
      Branch `iter18-bf16-mmproj` at `784d22660` (production `0e20ba4dd` + `784d22660`, test-only `e1bf075c3`); `MTMD_BF16_GRAPH` default off and not in `suite.json`, series, manifest, or upstream.
      Evidence: exact greedy gate fails on 4/4 fixed images (off == base exact; on embeddings rel L2 3.64 %, cosine 0.99934, finite); op/KLD controls pass; cold encode +4.3 % but noisy; hot max-clock encode +2.78 % (2.62–2.98 % positive both directions) with two-image total only ~0.3–0.6 % (e2e bar fails).
      Official Qwen4 weights are BF16 but cannot be run here as a reference, and the F32 baseline is not proven gold standard (upstream #34457); drift may be expected BF16 rounding across elementwise ops, not a reference fix.
      Before dropping or upstreaming (only after owner override): generate 20–50 PIL synthetic images with known ground truth (colors/shapes/counts/text) plus fixed real images, run gate off/on at temp=0, score task correctness (not text equality); drop if not equal/better, or propose upstream with a tolerance gate only if evidence justifies the ~2.8 % encode gain. Until then leave the gate off.
      refs: `bench/results/TUNING-EVIDENCE-iter18.md`
- [ ] ![priority: misc](https://img.shields.io/badge/priority-misc-lightgrey) **NPU offload (XDNA) — queued reference only**
      area: misc · id: npu-offload-xdna
      Amdahl at pp2048@16K: dense non-expert matmuls are 32 % of the step; 4–6× on that share gives +31–36 % prefill (infinite NPU +47 %; experts needed for more).
      Caveats: Zest duplicates weights into BFP16 (~5 GB dense subset; IQ4_XS falls back to BFP16, experts need ~34 GB 9-bit copies); copies must fit on this UMA box without hurting the engram page cache; Zest is Vulkan-only (cannot sit next to HIP — would require a Vulkan path); zero-copy shared allocation unverified; cross-backend KLD is judged against the same-config baseline (owner 2026-12-15), not the 0.000000 same-binary gate.
      Not adoptable as-is; queued bring-up: XRT on this host (amdxdna present, XRT absent) → reference plugin against our headers or pin b12109 → paired Vulkan+NPU prefill vs Vulkan on Qwen4 (`-ub 2048`, `ZEST_MAX_COPY_GB` 1/2/4, `ZEST_TRACE=1`) → cross-backend KLD drift.
      refs: `bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`

## Backlog

- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Gemma-4 E4B draft cost-benefit + dense decode profile**
      area: gemma4-decode · id: gemma4-draft-cost-benefit
      Memory done 2026-12-16: ctx32768 np1 q8_0 base+mmproj ~4.11 GiB; +MTP BF16 ~+0.2 GiB; +dspark Q8_0 ~+1.8 GiB; +dspark BF16 ~+2.4 GiB.
      Next: sustained warmed base vs MTP BF16 vs dspark Q8/BF16 acceptance/speed cost-benefit (require ramped `sclk`, discard short-arm timing) and dense decode profile.
      `GemmaE4BChat` uses BF16 MTP; `GemmaE4BDspark` remains Q8_0 pending cost-benefit.
      refs: `bench/results/GEMMA4-DRAFT-MEMORY-2026-12-16.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Gate-on KLD table**
      area: benchmarks · id: gate-on-kld-table
      Rerun the main KLD table on the current series at shapes that actually exercise the decode-only gates (`_fq`, A1 sparse quant, A1b).
      Runner env inheritance is fixed (`c18fee5bc`); streaming perplexity on branch `tools/kld-stream` (`fca76e14b`) lifts the logits cap and enables true 12K decode-path full-vocab KLD (`run.py k`/`logits --ub`).
      refs: `bench/docs/METHOD.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Next igpu release after patch 8 removal (rebuild + refreshed matrix)**
      area: release · id: next-igpu-release
      Repo series now has 8 patches; `igpu-20261217` tag still physically contains rejected patch 8, and published `BENCHMARKS.md`/README tables remain the 9-patch record.
      Next release: rebuild from current series, run acceptance matrix + KLD with shipped gates `GGML_CUDA_MMVQ_FQ=2` + `LLAMA_IDX_K_RAW=1`, update BENCHMARKS/README/charts, tag new igpu.
      refs: `bench/results/TUNING-VERDICT-iter22-final.md`, `bench/docs/RELEASE-igpu.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Engram page-fault diagnostic**
      area: model-experiments · id: engram-page-faults
      Lazy file-backed mmap is already the base default (`TENSOR_READ_LAZY`, `-lm mmap -lzm on`); file-backed reclaimable page cache is not RSS.
      Measure major/minor page faults before any footprint decision; do not quote the old ~1.9 ms/token (4.3 %) engram attribution — iter14 trace assigned those kernels to indexer K gather and sparse-tile listed rows.
- [ ] ![priority: misc](https://img.shields.io/badge/priority-misc-lightgrey) **Video/audio (mmproj)**
      area: multimodal · id: video-audio-mmproj
      Capacity-bound, not kernel-bound; low priority.
