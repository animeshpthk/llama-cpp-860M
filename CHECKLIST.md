# CHECKLIST — working list

<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->

Scratchpad of open work only. Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.
Delete items when done; edit via the `checklist_*` tools.

## Active

- [ ] ![priority: high](https://img.shields.io/badge/priority-high-orange) **Shallow-prefill matmul: Q4_0 `mul_mat_q` ubatch/grid-X sensitivity**
      area: gemma4-prefill · id: q4-mulmat-ubatch
      Trace check: same kernel/config across `-ub` 256/512/2048; Q4_0 total 1533.5 / 1565.0 / 1612.5 ms per 2048 batch (+2.1 % / +5.2 % vs 256), grid X 64/128/512, per-call time slightly superlinear.
      Measured d0 e2e ceiling from `-ub 256` is ~+2.3 % (962.6 vs 941 t/s; SWA cache also smaller); depth share falls to 42 % @16K / 12.5 % @128K, so modest unless op efficiency is worse.
      First probe (after current-base rebuild): single-op `run.py op`/trace sweep at `n_tokens` 256/512/1024/2048 to measure absolute Q4_0 efficiency vs the ~5.8 TF practical ceiling and test whether loss tracks grid X, L2 reuse, or tile config. Then generic exact config/scheduling fix with no deep/decode regression.
      refs: `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/GEMMA4-SWA-UB-2026-12-16.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/docs/ROOFLINE.md`
- [ ] ![priority: high](https://img.shields.io/badge/priority-high-orange) **Nanbeige D128 GQA6 prefill attention spill (iter26)**
      area: nanbeige-prefill · id: nanbeige-d128-attn
      Phase-2 trace evidence (2026-12-19): baseline `flash_attn_ext_f16<128,128,32,2,false,false,false,false,F16,F16>` is 51.2% of d16k whole trace (106.108s/207.21s; timed-at-depth ~62%), 12.4% d0; static 256 VGPR/107 SGPR, 70/18 spills, 232 B private, 19,562 instr, 384 WMMA, 171 scratch ops. Existing compiled variants: `<128,128,16,2>` 256/107, 13/8 spills, 56 B, 13,153 instr, 192 WMMA, 34 scratch ops; `<128,128,8,2>` 256/102, 0/0 spills, 0 B, 10,116 instr, 96 WMMA, 0 scratch ops; tile sibling `flash_attn_tile<128,128,32,2,false,false,F16,F16,false,false>` 228/42, 0/0 spills, 0 B, 5,972 instr, 0 WMMA, 0 scratch ops, 33,792 B LDS. Required KV K=q8_0/V=q5_1; no q5_1 FA template; KV fallback only 0.3% d0/1.2% d16k.
      iter26 plan approved (2026-12-19, revised gate): `bench/results/TUNING-PLAN-iter26.md` env-gated host-only RDNA3.5 dispatch probe `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3` (default off/identical off path; 1=<128,128,16,2>, 2=<128,128,8,2>, 3=dense tile fallback; no new kernels/templates/config rows/model constants). Stage-0 decisive op >=1.08x both directions on kv=33280,nb=512 hsk=hsv=128 nh=8 nr23=[6,1] q8_0. Tier-3 numeric gate uses the measured upstream full-vocab re-batching floor: mean KLD <=0.0114, top-p >=97.5% per shape, |PPL_on/PPL_off-1| <=1.06% with no systematic sign, full mean/median/99.9%/max/top-p/PPL reported; strict control floor only for gate-off vs gate-off determinism, bit-exact paths/decode guard. Exceeding floor is a numeric reject. Floor-selection table in plan Tier 3/Accept 2.
      Reviewer re-review 2026-12-19: ACCEPT (`bench/results/TUNING-VERDICT-iter26.md`). Blocker fixes verified: targeted eligible D128 GQA6 eval fixture now kv=512,nb=32 (Q=32>16) f16/f16 + q8_0/q8_0, 2/2 gates 0/1/2/3; full FLASH_ATTN_EXT --test 4717/4717 gates 0-3; ineligible 4/4; normalized static comparison shows 0 target-kernel instruction diffs across MMA D128 32/16/8, tile F16/Q8, all 16 fattn.cu.o ext_f16 targets, no added/removed symbols, path-only residual proven by controlled -fmacro-prefix-map reproduction. Probe test-backend-ops SHA256 53cecd3020cc97ff3c7d366aec696891f8edcfe27a52a16213554a77514931ea. Next: tester Stage-0 Tier-2 interleaved single-op arms 0,1,2,3,3,2,1,0 q8_0 + F16 control.
      Next fallback if iter26 fails: independent Nanbeige Q6_K forced-MMQ threshold at ub512 (Q6_K dequant+Cijk 62.9% d0/~40% d16k; `should_use_mmq` ne11<=256 at mmq.cu:502; ub256/128 slower so direct threshold probe required); then Inkling indexed-bias attention spill / NVFP4 MoE MMQ, Groot D256, Gemma26B low.
      refs: `bench/results/TUNING-PLAN-iter26.md`, `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Multi-model ISA/objdump audit: Groot, Nanbeige, Inkling-2, Gemma4-26B**
      area: benchmarks · id: multi-model-isa-audit
      GGUF metadata confirmed 2026-12-18: Groot = qwen35moe (41 blocks, 10 full-dense + GDN, Q16/KV2 D256 GQA8, MoE 128 used8, Q4_K_M); Nanbeige = nanbeige (22 physical blocks x 2 passes = 44 logical, pure dense attention Q48/KV8 D128 GQA6, Q6_K); Inkling-2-Mini = inkling2_loop (24 physical, loop core [6,18) x 3 passes -> 48 logical layer visits, 24 local SWA window1024 + global, Q24/KV8 D128 GQA3, shortconv cache4, relative bias, MoE 128 used8, Q4_K_XL); Gemma4-26B = gemma4 (30 blocks, 25 SWA window1024 D256 Q16/KV8 + 5 global D512 Q16/KV2, MoE 128 used8, Q4_K_XL). Qwen4/Qwen4exp and Gemma-4-E4B already audited.
      Recommended/model configs (2026-12-19): GrootChat uses ctk/ctv bf16, ctx262144, kv-unified, np2, b512/ub512, temp1/top_p0.95/top_k20/min_p0/presence1.5, reasoning auto; GemmaChat/GemmaE4B use ctk/ctv q8_0, ctx32768, b2048/ub512, temp1/top_p0.95/top_k64/min_p0; Qwen configs in ~/llama-swap/config/config.yaml. Nanbeige docs: K=q8_0/V=q5_1 recommended; sampling agentic temp1.0/top_p0.95/top_k20/max_new65536/preserve_thinking True, reasoning/chat temp0.6/top_p0.95/top_k20/max_new131072/False. Inkling recommended temp1.0/top_p1.0/top_k0/min_p0.0. No q5_1 FA template is compiled (only q4_0-q4_0/q8_0-q8_0/f16-f16/bf16-bf16/f8_e4m3-f8_e4m3).
      Phase 1 COMPLETE 2026-12-19: 172 objects scanned (162 device, 10 host-only), 10,340 kernels (7,595 non-stub); doc `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`; scan/results `/tmp/opencode/model-isa-audit/{scan.py,results.json}`; validated exact D512 q8_0 baseline. Static findings: Nanbeige q8_0/q5_1 no native FA template (Q5_1 absent); prefill D128 GQA6 MMA <128,128,32,2> spills 70 V/18 S, tile/spill-free variants exist; Q6_K/Q8_0 MMQ clean. Groot D256 GQA8 <256,256,8,8> 273/10 spills; BF16 KV whole-cache conversion; GDN/SSM/MoE clean. Gemma4-26B actual weights Q4_0/F32, SWA D256 GQA2 <256,256,32,2> 270/10 spills; global D512 GQA8 tile 168 V/0 spills. Inkling actual tensors Q8_0/NVFP4/BF16/F32 (no Q4_K), indexed bias; shortconv/rel_bias/depth_mix/loop_ctrl/situ clean.
      Phase 2 COMPLETE 2026-12-19: nine `run.py p` traces (Groot bf16 d0/d16k no-bins; Gemma26B q8_0 d0/d16k marker; Inkling q8_0 d0/d16k marker; Nanbeige q8_0/q5_1 d0/d16k no-bins + q8_0/q8_0 d0), raw under `$BENCH_ROOT/results/runs/phase2-*`. Groot d0: mul_mat_q 59%, flash D256 3.7%, GDN/conv 5.6%, BF16 conversion only 0.07% (falsified); d16k whole trace flash D256 20.7% (11.456 s), GDN 2.7%, Cijk+Q6K dequant ~8%. Gemma26B timed d0 flash 15.8% (SWA 8.7% + global 7.3% whole trace), matmul 66.1%; d16k timed flash 52.3% (global D512 tile dominates, SWA flat ~7.4% whole) — lower priority. Inkling timed d0 matmul 69.3% (NVFP4 `mul_mat_q<(ggml_type)40,32>` 51.9%), flash 10.9%; d16k flash 30.2% (actual kernel `flash_attn_ext_f16<128,128,64,1,false,true,...>` 90 spills/224 B/33.6k instr), NVFP4 44.0%; rel_bias/depth_mix/situ/conv ~8%, spill-free. Nanbeige d0: Cijk hipBLAS 62.9% + dequant Q6_K 10.7% + half/float convert 3.8% (Q6_K `should_use_mmq` threshold `ne11<=256` at mmq.cu:502; ub512 takes dequant+Cijk), flash D128 GQA6 12.4%, KV fallback dequant q8_0+q5_1 0.3%; d16k: flash 51.2% (106.108 s), Cijk 34.3% + dequant 5.8% + convert 2.1%, KV fallback 1.2%. ub sweep d0 q8_0/q5_1 interleaved: ub512 406.62/393.42 t/s, ub256 377.50/372.19, ub128 312.17/309.79 -> smaller ubatch slower; not an easy ub-threshold win.
      Phase 3 candidate ranking (next): (1) Nanbeige D128 GQA6 prefill attention spill `<128,128,32,2>` 51.2% d16k, 70/18 spills -> Stage-0 existing smaller ncols1 `<128,128,16,2>` 13 spills / `<128,128,8,2>` 0 spills / tile sibling; (2) Nanbeige Q6_K dequant+hipBLAS vs forced-MMQ threshold at ub512 (62.9% d0/~40% d16k; also Groot ~10%; direct probe, do not assume MMQ wins); (3) Inkling indexed-bias D128 attention `<128,128,64,1,false,true>` 90 spills/224B/33.6k instr, 10.9% d0/30.2% d16k -> existing ncols1 32/16 variants, plus NVFP4 MoE MMQ 51.9% d0/44.0% d16k (0 spills, 2180 instr, 96 v_perm, 6 WMMA; generic unpack optimization needs prior art/plan); (4) Groot D256 GQA8 attention 20.7% d16k (273/10 spills; all D256 variants spill) + Q6K path ~10%; (5) Gemma26B SWA D256 spills low share, global D512 closed. Doc `MODEL-ISA-AUDIT-2026-12-19.md`; no production code changes yet.
      refs: `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`, `/home/fine/llama-swap/config/config.yaml`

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
      Do not open over f0ld's row-list grouping work (#34958/#34959 draft) or #32741 (author's PR).
      refs: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **vLLM/SGLang**
      area: misc · id: vllm-sglang
      Not a near-term lever (no PyTorch ROCm wheel for gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on this box matters more than single-stream.
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Gemma deep prefill: D=512 Q8_0 full-attention tile efficiency**
      area: gemma4-prefill · id: gemma-d512-tile
      Profile (`fca76e14b`, refresh on current base): full `flash_attn_tile<512,512,8,4,Q8_0,Q8_0>` is 1.49 s / 42 % @16K, 5.42 s / 73 % @64K, 10.55 s / 84 % @128K; effective ~1.66 TF vs 4.3 TF measured FP16 GEMM and ~5.5–5.8 TF practical MMQ roof; Vulkan same model is ~+23 % e2e @128K.
      Rejected: D=512 WMMA route in iter21 (1.84× slower), Stage-0b direct Q8_0 tile config probe in iter24 (cfg0 169.04 ms; cfg1 188.41 ms +11.5 % slower; cfg2/3 ~6.2–6.3× slower), and iter25 coalesced Q8_0 loader in Stage-0 (gate1 173.71/173.21 ms vs gate0 170.61/169.39 ms, ~1.8–2.3 % slower; F16 control drifted ~2.2 %; correctness 4717/4717 both gates; no KLD/e2e/prod patch; worktree/branch deleted).
      iter25 approved (2026-12-18): coalesced Q8_0/Q8_0 D=512 tile loader behind `GGML_CUDA_FA_TILE_Q8_COALESCED` (default off; 32-bit coalesced reads + shuffle scales + exact magic-bias conversion, same LDS/layout/math) per `bench/results/TUNING-PLAN-iter25.md`. Stage-0 op gate ≥1.07× both directions — failed; evidence `bench/results/TUNING-EVIDENCE-iter25.md`.
      Quick -np scaling diagnostic pp8192@d0, one rep, baseline: aggregate prompt t/s np1 824.3, np2 827.4 (+0.4 %), np4 846.9 (+2.7 %, sclk ramp) with prompt_n ~6663/stream; flat, so single stream already saturates issue/occupancy (2 blocks/WGP = 4 warps/SIMD).
      Current state: D512 non-config/routes exhausted by current evidence (iter20 SWA mask bounds +1.01 % d0/+0.61 % 16K sub-bar; iter21 WMMA rejected; iter24 config rejected; iter25 coalesced loader rejected). Parked; reopen only with a materially new architecture/lever or owner priority. Owner direction 2026-12-18: likely pivot to multi-instance serving optimizations and/or other models.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/TUNING-EVIDENCE-iter21.md`, `bench/results/FA-BACKEND-GAP-2026-12-12.md`, `bench/docs/ROOFLINE.md`, `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/TUNING-PLAN-iter24.md`, `bench/results/TUNING-VERDICT-iter24.md`, `bench/results/TUNING-EVIDENCE-iter24.md`, `bench/results/TUNING-PLAN-iter25.md`, `bench/results/TUNING-VERDICT-iter25.md`, `bench/results/TUNING-EVIDENCE-iter25.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Exact SWA/full causal mask bounds (iter20) — bundle-only**
      area: gemma4-prefill · id: gemma-swa-mask-bounds
      Tested in iter20: +1.01 % d0 / +0.61 % 16K e2e, correctness 4583/4583 and KLD at control floor; SWA is ~127 ms flat (~1 % at 128K), below the standalone 2 % bar; branch/worktree deleted.
      Reopen only as a bundle with another exact win or if a changed deep-context hypothesis makes removed masked work matter; do not spend a standalone iteration on it.
      refs: `bench/results/TUNING-EVIDENCE-iter20.md`, `bench/results/GEMMA4-SWA-UB-2026-12-16.md`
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
      Rerun the main KLD table on the current 7-patch series (patch 8 and sparse-prefill removed), at shapes that exercise the decode-only gates (`_fq`, A1b) with KV held fixed.
      Runner env inheritance is fixed (`c18fee5bc`); streaming perplexity on branch `tools/kld-stream` (`fca76e14b`) lifts the logits cap and enables true 12K decode-path full-vocab KLD (`run.py k`/`logits --ub`). Fold into candidate acceptance gates and the next release rather than running eagerly.
      refs: `bench/docs/METHOD.md`, `bench/results/TUNING-VERDICT-iter22-final.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Next igpu release after patch 8 removal (rebuild + refreshed matrix)**
      area: release · id: next-igpu-release
      Repo series now has 7 patches; `igpu-20261217` tag still physically contains rejected patch 8 and superseded sparse-prefill, and published `BENCHMARKS.md`/README tables remain the 9-patch record.
      After `current-base-rebuild` and any accepted Gemma candidate (or an upstream move): rebuild, run acceptance matrix + KLD with current shipped gates `GGML_CUDA_MMVQ_FQ=2` + `LLAMA_IDX_K_RAW=1`, update BENCHMARKS/README/charts, tag new igpu.
      refs: `bench/results/TUNING-VERDICT-iter22-final.md`, `bench/docs/RELEASE-igpu.md`, `bench/HANDOFF.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **Disassemble gfx1152 hot kernels and interpret against RDNA3.5 ISA sections**
      area: benchmarks · id: isa-kernel-audit
      Baseline Gemma/Qwen pass completed 2026-12-18 (see bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md): D512 Q8 tile is spill-free 167 VGPR/58 KiB LDS/0 WMMA; D256 WMMA SWA+dense kernels spill at 256 VGPR; IQ4_XS J16, sparse tile, indexer and GDN are spill-free/clean. Reuse the same method on probe binaries.
      iter24 probe metadata (test-only cfg variants on 98ab422e0, q8_0 D=512 ncols=32): cfg0 167 VGPR/0 spills/59,392 B LDS; cfg1 222 VGPR/0 spills/46,080 B LDS; cfg2/cfg3 256 VGPR/448 spills/1,768 B private/41,984 B LDS. Static whole-function counts; see TUNING-EVIDENCE-iter24.md.
      CPU-only audit using llvm-objdump on baseline/probe objects; interpret with RDNA3.5 ISA section numbers only (paraphrase, no verbatim extraction): VGPR allocation/limits §3.3.2, LDS §3.3.4/§12, cache controls GLC/DLC/SLC §4.1.1, clauses §5.2, WMMA scheduling §7.9.1, buffer instruction fields §9.1, dot-product semantics §16.10, lane permute/swizzle §12.5.2.
      Record actual instruction mix (v_dot2_f32_f16 vs FMA/convert), LDS widths and access pattern, waitcnt/clause shape, scratch spills, and cache flags. Use findings to select/falsify config changes in the Q4_0 MMQ ubatch/grid hypothesis and the D256 WMMA spill probe; D=512 config axis was falsified in iter24; also check whether 1.66 TF is near the scalar dot2 issue roof rather than the 4.3 TF GEMM roof.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/TUNING-PLAN-iter24.md`
- [ ] ![priority: medium](https://img.shields.io/badge/priority-medium-yellow) **D=256 WMMA dense attention spills: probe smaller ncols/config (Gemma SWA + Qwen dense)**
      area: gemma4-prefill · id: wmma-d256-spill-probe
      Static objdump of baseline 98ab422e0: Gemma SWA flash_attn_ext_f16<256,256,16,4> has VGPR 256 (cap), 246 VGPR spills, 10 SGPR spills, 676 B/thread private segment and 451 static scratch ops; Qwen dense flash_attn_ext_f16<256,256,8,8> has VGPR 256, 273 VGPR spills, 10 SGPR spills, 812 B/thread and 503 static scratch ops. Both are 64-column WMMA instances (ncols1*ncols2=64); no other sampled kernel has comparable spills.
      First check prior art/the source dispatch and probe generic smaller-ncols variants (e.g. 32-column ncols1/2 combinations already compiled) and/or config rows on decisive FLASH_ATTN_EXT single-op shapes before any production change; exact KLD/PPL at Gemma SWA and Qwen dense shapes, no decode regression. This is independent of the iter21-rejected D=512 WMMA route and the iter24-rejected D=512 tile config probe.
      Evidence: bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md; profile context GEMMA4-PREFILL-PROFILE-2026-12-16.md and PP2048-0-16K-PROFILE-2026-12-15.md.
      refs: `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`, `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/PP2048-0-16K-PROFILE-2026-12-15.md`, `bench/results/TUNING-EVIDENCE-iter24.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Engram page-fault diagnostic**
      area: model-experiments · id: engram-page-faults
      Lazy file-backed mmap is already the base default (`TENSOR_READ_LAZY`, `-lm mmap -lzm on`); file-backed reclaimable page cache is not RSS.
      Measure major/minor page faults before any footprint decision; do not quote the old ~1.9 ms/token (4.3 %) engram attribution — iter14 trace assigned those kernels to indexer K gather and sparse-tile listed rows.
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Baseline Gemma decode parity spot-check (build/KLD/smoke done)**
      area: release · id: current-base-rebuild
      Build fixed/verified 2026-12-18: patches/get-rows-raw-idx-k.patch now sets tests/test-backend-ops/common.h GGML_OP_COUNT == 102 (commit 8a1de0227); 7-patch replay clean; build-igpu rebuilt from igpu-build 98ab422e0 rc0; binary SHAs recorded in bench/HANDOFF.md.
      Raw verification: same-binary Gemma HIP q8_0 KLD control mean -0.000000, max 0.000051, 99.9% 0.000050, top-p 100%; FLASH_ATTN_EXT --test 4715/4715 passed. Single 64K decode pair vs upstream 98c03e148c was noisy: A 22.03/21.19, B 20.80/21.34, paired -5.58%/+0.71%, mean -2.44% (sclk 2896/3000); 128K skipped by owner. Recheck only if needed before next release.
      refs: `bench/HANDOFF.md`, `bench/docs/HISTORY.md`, `bench/results/TUNING-VERDICT-iter22-final.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Shallow Gemma non-matmul overhead: elemwise + quantize probe**
      area: gemma4-prefill · id: shallow-nonmatmul-overhead
      At d0, elemwise ~232 ms + quantize ~79 ms is ~15 % of 2122 ms, flat with depth (gelu ~90 ms, rms_norm, `quantize_mmq_q8_1`). Lower priority after matmul/attention.
      Only exact generic fusion/kernel-reduction probe with a pre-registered gain target; do not start before the major tile/matmul targets.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **Gemma uncached / multistream serving profile**
      area: serving · id: gemma-serving-uncached
      Warm-cache evidence: np4 gives ~3× aggregate decode with per-stream ~74–77 % of single-stream rate (22–23 t/s); `--kvu` is a capacity knob, not a throughput win. Gemma load-memory fits ~16 slots with mmproj.
      Unmeasured: uncached concurrent prefill, cold-start latency, peak GTT under real concurrent prefill. Only pursue if serving becomes a target; prefill single-stream is the current owner priority.
      Candidate next area after iter25 rejected (owner direction 2026-12-18): multi-instance serving optimizations. Clarify scope: concurrent slots on one llama-server vs multiple server processes/models sharing 22 GiB UMA; models folder has Gemma4-26B-A4B (14 GB, mmproj), Groot-19B-A3B, Qwen4-35B-A3B, Gemma-4-E4B drafts, Nanbeige-3B and Inkling-2-Mini (download active).
      refs: `bench/results/SERVING-KVU-2026-12-16.md`, `bench/results/IGPU-REBASE-2026-12-17.md`
- [ ] ![priority: low](https://img.shields.io/badge/priority-low-blue) **ISA-guided load cache-hint probe for streaming KV/activations vs reused weights**
      area: gemma4-prefill · id: isa-cache-policy-probe
      First read the cache-control fields of the hot kernel loads in objdump (RDNA3.5 ISA §4.1.1 and §9.1: GLC/DLC/SLC and buffer load controls). Only if defaults look wrong for one-use KV/activations or L2-reused weights, probe generic env-gated cache-hint variants.
      Candidate shapes: Q4_0 mul_mat_q ubatch L2 sensitivity (if row-inner leaves activation traffic) and Gemma D=512 tile KV streaming; decisive single-op first, then same-binary paired e2e and exact KLD control at the exercised shapes. Any numerical deviation is a reject; no model-specific or approximate work reduction.
      refs: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`, `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `bench/results/TUNING-PLAN-iter24.md`
- [ ] ![priority: misc](https://img.shields.io/badge/priority-misc-lightgrey) **Video/audio (mmproj)**
      area: multimodal · id: video-audio-mmproj
      Capacity-bound, not kernel-bound; low priority.
