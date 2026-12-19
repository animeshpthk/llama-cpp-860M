# CHECKLIST — working list

<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->

Scratchpad of open work only. Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.
Delete items when done; edit via the `checklist_*` tools.

## Active

- [ ] ![priority: high](https://img.shields.io/badge/priority-high-orange) **Muse Glimmer 1.5 ISA decompile (hot kernels on gfx1152)**
      area: muse-isa · id: muse-isa-decompile
      First step of the Muse optimization cycle; baseline source d830ee1d3 / build-igpu, model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (52 layers: 39 SWA-2048 local + 13 global full attention, GQA32/2, head_dim128, Q4_K/Q6_K dense mats, 1M native ctx).
      Reuse the completed ISA method in bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md and MODEL-ISA-AUDIT-2026-12-19.md: llvm-objdump/readelf on gfx1152 device objects, cite RDNA3.5 ISA sections only by number/paraphrase; record VGPR/SGPR/LDS/spills, instruction mix (dot2/int8/WMMA vs FMA/convert), scheduling/waitcnt/clause, cache flags, occupancy.
      Targets: Muse Q4_K/Q6_K matvec/matmul kernels, 13 global attention layers (GQA16 full attention DOMINATES at 128K-384K), 39 SWA-2048 local attention layers, DFlash draft kernels only if needed; compare against measured roof (DRAM ~102GB/s, FP16/INT8 practical peaks) and check for spills/bad path selection/codegen regressions.
      No GPU work; CPU-only decompile first. Output: records in bench/results/MUSE-ISA-* with concrete generic/env-gated candidate mechanisms or an explicit no-lever finding. Do not start runtime work before this audit; Stage-0 synthetic wins are not sufficient for decode attention (iter28 lesson).
      refs: `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`, `bench/results/CAPACITY-ROLES-2026-12-19.md`
- [ ] ![priority: high](https://img.shields.io/badge/priority-high-orange) **Muse Glimmer 1.5 runtime profiling by depth (0/64K/256K/384K)**
      area: muse-profile · id: muse-runtime-profile
      Follows muse-isa-decompile; use the ISA findings to choose what to measure. Baseline d830ee1d3/build-igpu, current MuseChat: Q4_K_XL + Q4 mmproj + DFlash2 n_max15, q8_0/q8_0 KV, ctx393216 (384K); also text-only/no-draft arms to isolate.
      Measure shallow/mid/deep: attention (13 global full-attn layers vs 39 SWA-2048), matvec/matmul, KV read share, GTT headroom; quantify full-attention dominance at 128K/256K/384K and confirm where the linear KV term takes over.
      Include DFlash pipeline breakdown: draft-block decode (5-layer 2.8B Q4 weights ~1.78GB/step, SWA 50MiB KV) vs target verification vs target-feature injection (device-buffer path) vs DFlash2 lattice CPU readback/host sync; shallow vs 384K. Existing DFlash caches: draft SWA KV injected incrementally, prompt-cache/slot checkpoints save+restore draft state (`save_slot_draft`/`load_slot_draft`, `common_speculative_get/set_state`). 714MiB headroom could cache more state, but likely no gain vs drafting weight-read cost; only pursue measured pipeline/cache optimization if profile shows a real share (e.g. host readback/sync or reused draft state).
      All GPU work via tester/run.py only (bounded; no build/CPU-heavy jobs during); use run.py p/server appropriately; no throwaway benchmark scripts. Only proceed to candidate patches if a generic exact lever clears Stage-0 + real-model trace/e2e + KLD gate; else report structural full-attention limit and stop. Capacity facts: vision+DFlash 384K peak22174MiB (714MiB headroom); text-only fit target1024→844544 (~912MiB actual); DFlash fit needs ~2837 target.
      refs: `bench/results/CAPACITY-ROLES-2026-12-19.md`, `bench/results/FIT-MUSE-2026-12-19.md`, `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`

## Waiting on external review

- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Streaming perplexity upstream PR #34900 — open for review (no comments without owner approval)**
      area: upstream · id: streaming-perplexity-pr
      Branch `animeshpthk:pr/perplexity-stream` (`ef35ec7d8` on master `7b923e60a`) linked to issue #34897.
      Drafts: `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-{body,issue}.md`.
      refs: `https://github.com/ggml-org/llama.cpp/pull/34900`, `https://github.com/ggml-org/llama.cpp/issues/34897`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Nemotron-Labs Cascade-3 30B-A3B — await official GGUF**
      area: model-experiments · id: cascade-3-gguf-watch
      No GGUF available yet (owner 2026-12-19); architecture 52 layers (23 Mamba,23 MoE,6 attention), hidden2688, 128 experts 6+1 shared, 3B active, 1M context; baseline has LLM_ARCH_NEMOTRON_H_MOE/52-layer handling and conversion/nemotron.py, but support/speed unverified.
      Potential fast generalist/long-context candidate if GGUF appears: ~16-18GB Q4, tiny KV/state at depth, expected high speed; still uncertain it beats Qwen4 (SWE Pro V2 95.3 / NL2Repo55.6 / CyberGym74.5 strong; Qwen4 leads DeepSWE61.8/TB4.1 21.2/HLE; likely less strong generally).
      When official GGUF exists: bounded bring-up with actual size/GTT and b abs d0/16K/64K/128K + server; move role only if it beats Qwen4 on real tasks or clearly on memory/speed; no pre-work now.
      refs: `bench/HANDOFF.md`

## Blocked

- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Dense re-quant to ~4.5 bpw — BLOCKED by owner decision (2026-12-14)**
      area: model-experiments · id: dense-requant-blocked
      Lower bpw changes every weight, so no equivalence proof exists. Re-open only as a separate GGUF with a documented trade, never as a tuning patch; same-bits relayout does not fall under this block.

## Parked / deferred

- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Gemma-4 E4B draft cost-benefit + dense decode profile**
      area: gemma4-decode · id: gemma4-draft-cost-benefit
      Memory done 2026-12-16: ctx32768 np1 q8_0 base+mmproj ~4.11 GiB; +MTP BF16 ~+0.2 GiB; +dspark Q8_0 ~+1.8 GiB; +dspark BF16 ~+2.4 GiB.
      2026-12-19 cleanup: deleted GemmaE4BDspark config and both dspark draft files (Q8_0/BF16); kept GemmaE4BChat with BF16 MTP as E4B audio/lightweight profile. E4B draft cost-benefit no longer active unless E4B usage becomes primary.
      refs: `bench/HANDOFF.md`, `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`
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
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **vLLM/SGLang**
      area: misc · id: vllm-sglang
      Not a near-term lever (no PyTorch ROCm wheel for gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on this box matters more than single-stream.
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Gemma deep prefill: D=512 Q8_0 full-attention tile (closed — parked)**
      area: gemma4-prefill · id: gemma-d512-tile
      Closed by evidence: iter20 SWA mask bounds +1.01% d0/+0.61% 16K sub-bar; iter21 D512 WMMA 1.84x slower; iter24 Q8_0 tile configs worse (cfg1 +11.5%, cfg2/3 ~6x slower); iter25 coalesced Q8_0 loader ~2% slower; no production patch. Global D512 tile remains ~52% timed d16k for Gemma4-26B. Reopen only with a materially new architecture/lever or owner priority.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/TUNING-EVIDENCE-iter25.md`, `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Exact SWA/full causal mask bounds (iter20) — bundle-only**
      area: gemma4-prefill · id: gemma-swa-mask-bounds
      Tested in iter20: +1.01 % d0 / +0.61 % 16K e2e, correctness 4583/4583 and KLD at control floor; SWA is ~127 ms flat (~1 % at 128K), below the standalone 2 % bar; branch/worktree deleted.
      Reopen only as a bundle with another exact win or if a changed deep-context hypothesis makes removed masked work matter; do not spend a standalone iteration on it.
      refs: `bench/results/TUNING-EVIDENCE-iter20.md`, `bench/results/GEMMA4-SWA-UB-2026-12-16.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Isolate/re-measure dsv4-hc-post upstream follow-up**
      area: upstreamables · id: dsv4-hc-post
      Isolate/re-measure `dsv4-hc-post`; do not open over f0ld's row-list grouping work (#34958/#34959 draft) or #32741 (author's PR).
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **gdn-nofuse upstream follow-up (needs second AMD part)**
      area: upstreamables · id: gdn-nofuse
      Needs a second AMD part; re-measure after #31234.
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **decode-tile upstream follow-up after #31234**
      area: upstreamables · id: decode-tile-followup
      Ask #32741 author and re-measure after #31234; do not open over #32741 (author's PR).
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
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

- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Shallow-prefill matmul: Q4_0 `mul_mat_q` ubatch/grid-X sensitivity**
      area: gemma4-prefill · id: q4-mulmat-ubatch
      Evidence (2026-12-17): Q4_0 `mul_mat_q` uses the same kernel/config across `-ub` 256/512/2048; Q4_0 time 1533.5/1565.0/1612.5 ms per 2048 batch (+2.1%/+5.2%); measured d0 e2e ceiling from ub256 is ~+2.3% (962.6 vs 941 t/s), depth share falls to 42% @16K / 12.5% @128K.
      Next action: single-op `run.py op`/trace sweep at n_tokens 256/512/1024/2048 vs the ~5.8 TF practical roof, test whether loss tracks grid X/L2 reuse/tile config; then generic exact config/scheduling fix with no deep/decode regression.
      refs: `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/GEMMA4-SWA-UB-2026-12-16.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/docs/ROOFLINE.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Gate-on KLD table**
      area: benchmarks · id: gate-on-kld-table
      Rerun main KLD table on the current 7-patch series (patch 8 and sparse-prefill removed) at shapes that exercise decode-only gates (`_fq`, A1b), KV held fixed.
      Streaming perplexity on branch `tools/kld-stream` (`fca76e14b`) lifts the logits cap and enables true 12K decode-path full-vocab KLD (`run.py k`/`logits --ub`); fold into candidate acceptance gates and next release rather than running eagerly. Runner env inheritance fixed (`c18fee5bc`).
      refs: `bench/docs/METHOD.md`, `bench/results/TUNING-VERDICT-iter22-final.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Next igpu release after patch 8 removal (rebuild + refreshed matrix)**
      area: release · id: next-igpu-release
      Baseline rebased 2026-12-19 to upstream 075e6c75d9 + 6 patches (source HEAD d830ee1d3, build13526); published igpu-20261217 (9 patches) and BENCHMARKS/README tables remain stale. #32741 merged upstream and removed from series; Muse 1.5 vision support now in baseline.
      Baseline revalidation done 2026-12-19: FLASH_ATTN_EXT 4715/4715 default+gates; Gemma KLD control and gates-off-vs-on mean -0.000000 max 0.000038 top-p100% identical PPL/saved logits.
      After accepted candidates: rebuild/tag next igpu, refresh headline tables/charts with shipped gates GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1, update BENCHMARKS/README per release policy.
      refs: `bench/results/TUNING-VERDICT-iter22-final.md`, `bench/docs/RELEASE-igpu.md`, `bench/HANDOFF.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Disassemble gfx1152 hot kernels and interpret against RDNA3.5 ISA sections**
      area: benchmarks · id: isa-kernel-audit
      Baseline Gemma/Qwen pass completed 2026-12-18 (see bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md): D512 Q8 tile is spill-free 167 VGPR/58 KiB LDS/0 WMMA; D256 WMMA SWA+dense kernels spill at 256 VGPR; IQ4_XS J16, sparse tile, indexer and GDN are spill-free/clean. Reuse the same method on probe binaries.
      iter24 probe metadata (test-only cfg variants on 98ab422e0, q8_0 D=512 ncols=32): cfg0 167 VGPR/0 spills/59,392 B LDS; cfg1 222 VGPR/0 spills/46,080 B LDS; cfg2/cfg3 256 VGPR/448 spills/1,768 B private/41,984 B LDS. Static whole-function counts; see TUNING-EVIDENCE-iter24.md.
      CPU-only audit using llvm-objdump on baseline/probe objects; interpret with RDNA3.5 ISA section numbers only (paraphrase, no verbatim extraction): VGPR allocation/limits §3.3.2, LDS §3.3.4/§12, cache controls GLC/DLC/SLC §4.1.1, clauses §5.2, WMMA scheduling §7.9.1, buffer instruction fields §9.1, dot-product semantics §16.10, lane permute/swizzle §12.5.2.
      Record actual instruction mix (v_dot2_f32_f16 vs FMA/convert), LDS widths and access pattern, waitcnt/clause shape, scratch spills, and cache flags. Use findings to select/falsify config changes in the Q4_0 MMQ ubatch/grid hypothesis and the D256 WMMA spill probe; D=512 config axis was falsified in iter24; also check whether 1.66 TF is near the scalar dot2 issue roof rather than the 4.3 TF GEMM roof.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/TUNING-PLAN-iter24.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **D=256 WMMA dense attention spills (Groot D256 GQA8 / Qwen dense / Gemma SWA)**
      area: gemma4-prefill · id: wmma-d256-spill-probe
      Static baseline (98ab422e0): D256 64-column WMMA kernels spill heavily — Groot `<256,256,8,8>` 273 V/10 S, 812 B/thread private, 503 scratch ops; Qwen dense `<256,256,8,8>` 273/10 (812 B/503); Gemma SWA `<256,256,16,4>` 246/10 (676 B/451). All compiled D256 WMMA variants spill (149-480). Runtime: Groot D256 GQA8 is 20.7% of whole d16k trace (11.456 s), Gemma SWA ~7-9% flat, Qwen dense relevant.
      Falsified hypothesis: Groot BF16 KV conversion is only 0.07% d0 / 0.46% d16k; do not pursue conversion removal as the fix.
      Next action: prior-art + exact Stage-0 `FLASH_ATTN_EXT` probe of smaller ncols/config rows or a scheduling/occupancy mechanism on D256 GQA8/GQA4 shapes; since all D256 variants spill, do not assume a simple ncols change wins. D512 tile/WMMA routes are closed.
      refs: `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`, `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/PP2048-0-16K-PROFILE-2026-12-15.md`, `bench/results/TUNING-EVIDENCE-iter24.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Decide Gemma-4 E4B role: keep for audio input vs prune**
      area: model-experiments · id: gemma-e4b-audio-role
      E4B mmproj is the only local model with audio encoder: clip.has_audio_encoder=1, audio.projector_type=gemma4a, 12 blocks, 128 mel bins, projection_dim2560. 26B/Muse/Qwen4 mmprojs are vision-only.
      Audio smoke PASS 2026-12-19 via llama-mtmd-cli --audio with 16k mono espeak speech: n_chunks1, encoded 928ms, reproduced '742'; upstream warns audio experimental/reduced quality. Doc bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md.
      Model cleanup 2026-12-19: kept GemmaE4BChat (E4B Q4 + mmproj + MTP BF16); removed GemmaE4BDspark profile and deleted both dspark draft files. Kept E4B as audio/lightweight niche; text/vision covered by 26B MTP.
      Remaining optional: retest audio with real speech/longer output; decide whether E4BChat stays primary or only audio tool.
      refs: `bench/HANDOFF.md`, `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Validate production config changes: QwenChat 183552, Muse image@384K, time-slicing**
      area: serving · id: capacity-config-smokes
      QwenChat CTX raised to 183552 (fit target512) and QwenVision CTX98304/UB256 with OVERRIDE_TENSOR CPU; opencode Qwen profiles/models consolidated with Unsloth sampling. Not yet GPU-smoked at new settings: run bounded run.py/llama-swap load/GTT check for QwenChat183552 and QwenVision (mmproj + image).
      MuseChat CTX393216 + Q4 mmproj + DFlash15 + IMAGE_MAX_TOKENS4096: load smoke peak22174MiB/headroom714MiB passed, but an image request at 384K (mmproj encode/image tokens) has not been smoked; check GTT headroom and any OOM.
      Muse/Gemma llama-swap orchestration/time-slicing: test disk KV-slot save/restore and switching between 4x128K GemmaChat, MuseChat384K and Qwen profiles without co-residency; verify slot/draft state restore.
      Also optional GemmaE4BChat audio/lightweight longer smoke if kept; Qwen MTP remains untested/not enabled (fit with mmproj+MTP only ~79K and tight).
      Use tester subagent only; no build/CPU-heavy jobs during GPU arms; docs via check_docs + gated commit.
      refs: `bench/HANDOFF.md`, `bench/results/CAPACITY-ROLES-2026-12-19.md`, `bench/results/FIT-QWEN-2026-12-19.md`, `bench/results/FIT-MUSE-2026-12-19.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Engram page-fault diagnostic**
      area: model-experiments · id: engram-page-faults
      Lazy file-backed mmap is already the base default (`TENSOR_READ_LAZY`, `-lm mmap -lzm on`); file-backed reclaimable page cache is not RSS.
      Measure major/minor page faults before any footprint decision; do not quote the old ~1.9 ms/token (4.3 %) engram attribution — iter14 trace assigned those kernels to indexer K gather and sparse-tile listed rows.
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Shallow Gemma non-matmul overhead: elemwise + quantize probe**
      area: gemma4-prefill · id: shallow-nonmatmul-overhead
      At d0, elemwise ~232 ms + quantize ~79 ms is ~15 % of 2122 ms, flat with depth (gelu ~90 ms, rms_norm, `quantize_mmq_q8_1`). Lower priority after matmul/attention.
      Only exact generic fusion/kernel-reduction probe with a pre-registered gain target; do not start before the major tile/matmul targets.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Gemma uncached / multistream serving profile**
      area: serving · id: gemma-serving-uncached
      Warm-cache evidence: np4 gives ~3x aggregate decode with per-stream 74-77% of single-stream (22-23 t/s); `--kvu` is a capacity knob, not a throughput win; Gemma fits ~16 slots with mmproj.
      Unmeasured: uncached concurrent prefill, cold-start latency, peak GTT under real concurrent prefill. Next action if serving becomes a target: clarify scope (one llama-server concurrent slots vs multiple server processes/models on 22 GiB UMA) and profile.
      refs: `bench/results/SERVING-KVU-2026-12-16.md`, `bench/results/IGPU-REBASE-2026-12-17.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **ISA-guided load cache-hint probe for streaming KV/activations vs reused weights**
      area: gemma4-prefill · id: isa-cache-policy-probe
      Read cache-control fields (RDNA3.5 ISA §4.1.1/§9.1) of hot kernel loads in objdump; only if defaults look wrong for one-use KV/activations vs L2-reused weights, probe generic env-gated cache-hint variants.
      Candidate shapes: Q4_0 `mul_mat_q` ubatch L2 traffic (if row-inner leaves activation traffic) and streaming KV/activation loads; exact Stage-0 first, paired e2e + KLD if changed; no model-specific or approximate work.
      refs: `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
- [ ] ![priority: misc](https://img.shields.io/badge/priority-misc-lightgrey) **Video/audio (mmproj)**
      area: multimodal · id: video-audio-mmproj
      Capacity-bound, not kernel-bound; low priority.
