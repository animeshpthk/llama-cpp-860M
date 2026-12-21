# CHECKLIST — working list

<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->

Scratchpad of open work only. Keep it **atomized**: one deliverable per item,
split multi-step work into separate items, and keep notes to 1–2 short lines.
Put facts/numbers in `bench/HANDOFF.md` or `bench/results/*.md` and link them in
refs; longer notes/refs stay inside each item's expandable details block.
Delete items when done; edit via the `checklist_*` tools.

Durable facts live in `bench/docs/HISTORY.md`, `bench/HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.

## Active

- [ ] **Evaluate Muse DFlash adaptive draft length at long context**
  - **Priority:** `high` · **Area:** `muse-decode` · **ID:** `muse-adaptive-draft-length`

  <details><summary>3 notes · 6 refs</summary>

  **Notes**
  - Active 2026-12-21 (resumed from prepared iter34 state): default-off generic per-position acceptance-EMA adaptive DFlash width (not strix accepted-count EMA); Stage -1 source, Stage 0 fixed 15/5 d16K+d64K probe, Stage 1 shallow/d16K screens, Stage 2 exactness + shallow/d64K pairs; >=5% deep decode-phase or stackable >=0.5% path; worktree llama-iter34 prepared.
  - Strix prior-art `--spec-draft-adaptive` (per-seq acceptance EMA, probe-up on full accept); upstream issue #34109. Deep iter30 acceptance 39/321=12.15% (draft 10.9% of steady decode); shallow 43.5% must not regress.
  - Deep data sharpens/bounds upside: Muse no-draft 64K 5.03 t/s/16.137 GB/tok; one unpaired deep DFlash15 arm ~5.57-5.9 t/s (acceptance12.15%, draft10.9% wall, target verify87.2%); shallow 2.0-2.3x. Pair deep baseline curve first (muse-dflash-depth-paired); adaptive is a few-% deep gain, not 2x.

  **Refs**
  - `bench/results/TUNING-PLAN-iter34.md`
  - `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/ggml-org/llama.cpp/issues/34109`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp`
  - `bench/results/PROFILING-GAPS-2026-12-20.md`

  </details>

## Waiting on external review

- [ ] **Streaming perplexity upstream PR #34900 — await review**
  - **Priority:** `medium` · **Area:** `upstream` · **ID:** `streaming-perplexity-pr`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Open for review; no comments/actions/pushes without owner approval.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/34900`

  </details>

- [ ] **Cascade-3 30B-A3B — await official GGUF**
  - **Priority:** `medium` · **Area:** `model-experiments` · **ID:** `cascade-3-gguf-watch`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - No official GGUF yet; bring up only when weights appear and compare against Qwen4.

  **Refs**
  - `bench/HANDOFF.md`

  </details>

## Blocked

- [ ] **Dense re-quant to ~4.5 bpw — blocked**
  - **Priority:** `low` · **Area:** `model-experiments` · **ID:** `dense-requant-blocked`

  <details><summary>1 note</summary>

  **Notes**
  - Owner decision 2026-12-14; same-bits only unless a separate GGUF trade is documented.

  </details>

## Parked / deferred

- [ ] **Gemma-4 E4B draft cost-benefit (parked)**
  - **Priority:** `low` · **Area:** `gemma4-decode` · **ID:** `gemma4-draft-cost-benefit`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Dspark removed; revisit only if E4B becomes primary beyond audio/lightweight.

  **Refs**
  - `bench/HANDOFF.md`
  - `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`

  </details>

- [ ] **`_fq` — parked while PR #34900 open**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `fq-parked`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Test after rebase when upstreamability resumes; no PR/issue yet.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **A1 — open only after #32741 lands**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `a1-flash-attn`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Needs float-sibling compile check, gate cleanup, KLD/PPL and decode A/B.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **A1b get-rows-raw-idx-k upstreamability**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `a1b-get-rows-raw`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Needs cross-backend story before upstream PR; Vulkan stage-2 optional.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **GDN chunk upstreamability**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `gdn-chunk-upstream`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Strix credit; reconcile upstream chunked GDN gates; KLD shape --chunks1 --ub512.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **Exact SWA/full causal mask bounds (bundle-only)**
  - **Priority:** `low` · **Area:** `gemma4-prefill` · **ID:** `gemma-swa-mask-bounds`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Iter20 gain sub-bar; reopen only in a bundle or with new hypothesis.

  **Refs**
  - `bench/results/TUNING-EVIDENCE-iter20.md`

  </details>

- [ ] **dsv4-hc-post follow-up (parked)**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `dsv4-hc-post`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Do not open over active upstream grouping work/author PR.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **gdn-nofuse follow-up (needs second AMD part)**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `gdn-nofuse`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Re-measure after second AMD part and #31234.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **decode-tile upstream follow-up**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `decode-tile-followup`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Coordinate with #32741 author; re-measure after #31234.

  **Refs**
  - `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`

  </details>

- [ ] **PMU profile long-context prefill and 384K decode**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `longctx-prefill-384k-pmu`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Have decode PMU d64K (Qwen/Gemma/Muse) and d128K Gemma only; timed prefill PMU at depth and 384K decode unmeasured.
  - Fills cost 219s Qwen64K, 358s Gemma64K, 800s Muse64K, 1489s Gemma128K; 384K/Qwen128K likely hours and GTT-tight — run only when a long-context change needs a guard.

  **Refs**
  - `bench/results/PROFILING-GAPS-2026-12-20.md`
  - `bench/results/MUSE-PROFILE-2026-12-19.md`

  </details>

- [ ] **BF16-native encoder experiment (parked)**
  - **Priority:** `misc` · **Area:** `multimodal` · **ID:** `bf16-native-encoder`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Failed exact greedy gate; revisit only after owner override with task-correctness evidence.

  **Refs**
  - `bench/results/TUNING-EVIDENCE-iter18.md`

  </details>

- [ ] **NPU offload (XDNA) reference only**
  - **Priority:** `misc` · **Area:** `misc` · **ID:** `npu-offload-xdna`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Not adoptable as-is: copy/memory constraints and Vulkan-only Zest.

  **Refs**
  - `bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`

  </details>

## Backlog

- [ ] **HIP flash_attn_ext_rows for unified KV**
  - **Priority:** `high` · **Area:** `serving` · **ID:** `kvu-hip-kv-rows`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Paused to backlog 2026-12-21 while Muse DFlash adaptive draft length is active; resume after iter34 closes (ROCm resolve_fused_ops assigns K/V rows to CPU and disables fused_kv_rows).
  - Enable/validate HIP vec decode + tile prefill rows paths for iq4_nl/q8_0/f16 GQA shapes (Muse/Gemma); then A/B np2 kvu vs np1/one-slot and run correctness tests.

  **Refs**
  - `bench/results/HYBRID-KV-SERVING-2026-12-21.md`
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`
  - `bench/results/SERVING-KVU-2026-12-16.md`

  </details>

- [ ] **Small-model multi-slot batching throughput ladder**
  - **Priority:** `high` · **Area:** `serving` · **ID:** `batch-serving-throughput`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Baseline np=8/16/32/64 small-model short-ctx ladder via run.py server: aggregate prompt/decode, p95 latency, GTT; compare unified vs non-unified.
  - Identify scheduler, dense-mask, M=8-64 kernel/graph and prefix-cache gaps vs vLLM before selecting general fixes.

  **Refs**
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`
  - `bench/results/SERVING-KVU-2026-12-16.md`

  </details>

- [ ] **Gate-on KLD table for current 7-patch series**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `gate-on-kld-table`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Rerun gate-on KLD at decode-gate shapes with KV fixed; use tools/kld-stream if needed. Current series has 7 patches (adds iter35 sparse q8 tile gate GGML_CUDA_FA_SPARSE_QUANT_KV=1).

  **Refs**
  - `bench/docs/METHOD.md`

  </details>

- [ ] **Next igpu release rebuild/tag**
  - **Priority:** `medium` · **Area:** `release` · **ID:** `next-igpu-release`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - iter35 accepted patch #7 hip-fa-sparse-quant-kv.patch on base d830ee1d3 (6→7 patches); baseline build13526/igpu branch still 6 patches until rebuild. Rebuild/tag from d830ee1d3 with patch 7, refresh BENCHMARKS/README tables and charts with shipped gates; reduced re-gate caveats: Qwen 64K +2.33 %, 16K unresolved, 64K Gemma guard spot +0.35 %, dense device ELFs 28/28 identical, streaming PPL exactness ctx8192 7.3911 / ctx12288 4.7690 both gates.
  - Run full release suite on tagged build (full matrix on final 7-patch lib) before publishing headline numbers.

  **Refs**
  - `bench/docs/RELEASE-igpu.md`
  - `bench/HANDOFF.md`
  - `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`

  </details>

- [ ] **D256 WMMA dense attention spills probe**
  - **Priority:** `medium` · **Area:** `gemma4-prefill` · **ID:** `wmma-d256-spill-probe`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - Test smaller ncols/config rows or scheduling on D256 WMMA shapes; all compiled variants spill.
  - Upstream PR #31746 open: gfx1100 op 0.70-0.84x GQA2/4/6, fixes spills, but KLD differs vs master (~0.0023); exactness check/bit-exact variant required before GPU.

  **Refs**
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/ggml-org/llama.cpp/pull/31746`

  </details>

- [ ] **Decide Gemma-4 E4B audio/lightweight role**
  - **Priority:** `medium` · **Area:** `model-experiments` · **ID:** `gemma-e4b-audio-role`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Only local audio encoder (gemma4a); audio smoke passed.
  - Keep GemmaE4BChat vs prune; dspark variant/files already deleted.

  **Refs**
  - `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`

  </details>

- [ ] **Smoke QwenChat 183552 and QwenVision 98304 configs**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `qwen-config-smoke`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Verify load/health and GTT headroom for QwenChat CTX183552 and QwenVision CTX98304/UB256+mmproj.

  **Refs**
  - `bench/HANDOFF.md`
  - `bench/results/FIT-QWEN-2026-12-19.md`

  </details>

- [ ] **Smoke Muse image request at 384K**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `muse-image-384k-smoke`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Muse now np2+kvu @384K, iq4_nl global/f16 SWA, IMAGE_MAX_TOKENS=4096; load-only validation peak21,957MiB/931MiB headroom.
  - Send actual image request at 384K+4096 through live/guarded smoke; verify GTT headroom and no OOM.

  **Refs**
  - `bench/results/HYBRID-KV-SERVING-2026-12-21.md`
  - `bench/results/CAPACITY-ROLES-2026-12-19.md`
  - `bench/results/FIT-MUSE-2026-12-19.md`

  </details>

- [ ] **Smoke llama-swap disk KV slot save/restore**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `llamaswap-timeslice-smoke`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - 2026-12-21 switch path optimized and measured (unload-only 2.06s -> 0.10s; Muse<->Gemma switch sequence measured).
  - Still verify disk KV slot save/restore with >512-token context and draft/spec state restore across Muse/Gemma/Qwen.

  **Refs**
  - `bench/results/LLAMA-SWAP-SWITCH-2026-12-21.md`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Port strix fixed-grid Q8_0 short-row matvec**
  - **Priority:** `medium` · **Area:** `qwen4-decode` · **ID:** `qwen4-shortrow-q8-matvec`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - RDNA3.5 Q8_0 single-column K<=512 >=4096 rows (qwen4 HC projection 8192x256); strix cf73b18e/2058da6f, bit-identical MUL_MAT_EXACT_BATCH.
  - Independent of the L2 prefetch arm; measure standalone on Qwen4 IQ4_XS.

  **Refs**
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/halo-box/strix-llama.cpp/commit/cf73b18e20226980e4643611041e5a988249e690`
  - `https://github.com/halo-box/strix-llama.cpp/commit/2058da6f7492807d33052ebd7abef369729aa820`
  - `https://github.com/halo-box/strix-llama.cpp/pull/347`

  </details>

- [ ] **Profile Gemma SWA decode q8_0 vec share**
  - **Priority:** `medium` · **Area:** `gemma4-decode` · **ID:** `gemma-swa-decode-profile`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Trace Gemma4 E4B/26B decode SWA q8_0 vec share and run Q=1 D256 GQA2 op q8_0 vs F16 vec comparison; static instr inflation is not proof of loss.
  - No matching upstream fix found (#30792 is asymmetric F16-K/Q8_0-V only); profile before proposing code.

  **Refs**
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`
  - `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`

  </details>

- [ ] **Evaluate strix grouped decode/MoE fusions on Qwen4/Gemma**
  - **Priority:** `medium` · **Area:** `qwen4-decode` · **ID:** `strix-decode-fusion-sweep`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - Strix fused router+topk, Q/K/V groups, norm/RoPE pair, residual add cut Qwen3-Coder kernels/launch cost (individual commits ~2-7% decode pieces); graph eligibility on our models unverified.
  - Check Qwen4/Gemma graph op patterns and profile before porting any one mechanism; avoid bundling without isolation.

  **Refs**
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/halo-box/strix-llama.cpp/commit/f58716c3`
  - `https://github.com/halo-box/strix-llama.cpp/commit/49a847a3`
  - `https://github.com/halo-box/strix-llama.cpp/commit/2f2b6012`

  </details>

- [ ] **Build GDN chunk prologue fusion v2 (override-map + LDS-staged x)**
  - **Priority:** `medium` · **Area:** `qwen4-prefill` · **ID:** `gdn-chunk-fusion-v2`

  <details><summary>2 notes · 6 refs</summary>

  **Notes**
  - Prior graph-gather attempt was -1.6% @16K/+0.6% @64K because fused conv had no LDS staging (4x x reads + serialized work); do not revive that implementation.
  - New attempt: strix override-map pattern, stage x in LDS (or two-phase norm+gate), fold output norm; target ~1-3% prefill (strix v2 +1.1%, inventory ceiling ~3-4%), 0% decode; gate pp2048 paired >=2% at 16K/64K + KLD --chunks1 --ub512; potential cumulative stack with iter20 mask bounds (measure incrementally, no additivity assumption).

  **Refs**
  - `bench/results/GDN-CHUNK-FUSION-2026-12-14.md`
  - `bench/results/GDN-CHUNK-PORT-2026-12-13.md`
  - `bench/results/FUSION-INVENTORY-2026-12-13.md`
  - `bench/results/GDN-GAP-2026-12-13.md`
  - `bench/results/TUNING-EVIDENCE-iter20.md`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/gated-delta-net-chunk.cu`

  </details>

- [ ] **Revalidate iter20 exact FA mask bounds on current stack + stacks**
  - **Priority:** `medium` · **Area:** `qwen4-prefill` · **ID:** `iter20-mask-bounds-stack`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - iter20 was bit-exact and removed SWA/full-tile work (-22.4ms d0, -28.3ms 16K), +1.01% d0/+0.61% 16K both directions; rejected only by old 2% bar, missing tg128/64K/128K guards; measured on old base with dropped patch8.
  - Re-test on current d830ee1d3 cumulative stack and check Qwen4/Muse/Gemma26B (not only Gemma E4B); evaluate prefill stack with GDN fusion v2 and Gemma decode stack with upstream #34122, measuring incrementally (no additive assumptions).

  **Refs**
  - `bench/results/TUNING-EVIDENCE-iter20.md`
  - `bench/results/TUNING-PLAN-iter20.md`
  - `bench/results/TUNING-VERDICT-iter20.md`
  - `bench/results/OPTIMIZATION-STRATEGY-SYNTHESIS-2026-12-17.md`

  </details>

- [ ] **Check Gemma #34122 producer q8_1 overlap with MMVQ_FQ=2**
  - **Priority:** `medium` · **Area:** `gemma4-decode` · **ID:** `gemma-q8-producer-fq-overlap`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Upstream #34122 (producer q8_1) is now in baseline (8d406b03c); Gemma4-26B showed ~+1.9% decode (sub-2%) with 236->90 quantize launches, but carried `_fq` dispatches in `mmvq.cu` before cached q8_1 lookup, potentially shadowing the producer.
  - Measure Gemma4-26B `MMVQ_FQ=0/2` x `CONVERT_SCRATCH=0/1` (paired, KLD/PPL floor), determine whether `_fq` ignores the producer cache and whether a generic dispatch/no-op fix recovers a stacked gain; Qwen4 is no-op.

  **Refs**
  - `bench/results/Q8-PROD-QUANT-2026-12-14.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `bench/docs/STACK.md`

  </details>

- [ ] **Measure paired Muse DFlash depth curve (16K/32K/64K/128K)**
  - **Priority:** `medium` · **Area:** `muse-decode` · **ID:** `muse-dflash-depth-paired`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Existing: shallow real-chat DFlash2 2.0–2.3× (acceptance43.5%); one unpaired 64K DFlash15 arm ~5.57–5.9 t/s vs no-draft cross-run 5.0 (acceptance12.15%, draft10.9% wall, target verify87.2%); 16K/32K/128K DFlash unmeasured.
  - Use same server/model/prompt pairs no-draft vs DFlash15 (and adaptive widths if iter34) at d16K/d64K/d128K with exact prompt/N lengths; report t/s, acceptance, net PMU GB/output token; feeds iter34 acceptance decision.

  **Refs**
  - `bench/results/PROFILING-GAPS-2026-12-20.md`
  - `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`
  - `bench/results/MUSE-PROFILE-2026-12-19.md`

  </details>

- [ ] **Attribute host-gap DRAM bytes and CPU phases**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `hip-host-gap-attribution`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Qwen d0 gap16.2% wall carries10.5% PMU bytes (busy64.9/gap39.3 GB/s); Gemma9.8% wall/7.6% bytes; platform-wide PMU mixes CPU/PLE/copies/background and 0.5ms timeline still blurs <1ms edges.
  - Add default-off named host phase timers or finer PMU+stack sampling aligned to trace anchors to split PLE/graph splits/copies from GPU work; no HIP per-kernel counters until debugfs/rootless path.

  **Refs**
  - `bench/results/PROFILING-GAPS-2026-12-20.md`
  - `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`
  - `bench/tools/host_profile.py`

  </details>

- [ ] **Wire rootless VK perf counters into Vulkan dispatch attribution**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `vk-perf-query-backend-wiring`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Standalone vk_perf_query validates RADV 16 counters: VRAM read exact (+0.0004%), waves/cycles exact, L2 hit33.33%; VRAM write1.50× expected needs calibration; multi-counter queries hit passes=2 stall (single counter per query ~0.05s).
  - Next: calibrate write/cache semantics and instrument actual llama Vulkan backend dispatches (hooks/layer) for GPU-only per-kernel attribution; not yet wired.

  **Refs**
  - `bench/results/PROFILING-GAPS-2026-12-20.md`
  - `bench/tools/vk_perf_query.cpp`
  - `bench/tools/vk_stream.comp`

  </details>

- [ ] **Recycle SWA cells earlier under unified KV**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `kvu-swa-cache-reuse`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - size_swa=n_swa*n_seq_max+n_ubatch (Muse np2: 4608 cells vs 2560 np1); one active slot fills slack before ring wrap so SWA layers scan larger span.
  - Prefer SWA-masked reusable cells / earlier head reset (or per-seq ring segments); measure single-slot np2 kvu vs np1.

  **Refs**
  - `bench/results/HYBRID-KV-SERVING-2026-12-21.md`
  - `bench/results/SERVING-KVU-2026-12-16.md`

  </details>

- [ ] **Massively batched inference optimization ideas (vLLM-informed)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `batch-vllm-scope`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - vLLM advantage = PagedAttention block KV + prefix sharing + iteration-level mixed prefill/decode scheduler + batched GEMM/graph capture/fused ops; not all upstreamable.
  - Scope general batching plan after ladder/kv_rows: keep upstreamable server scheduler + decode kernels separate from long-term paged-KV/prefix-cache redesign.

  **Refs**
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`

  </details>

- [ ] **Server scheduler: work-conserving prefill/decode token budget**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `batch-scheduler-token-budget`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Upstreamable server-only direction: chunked prefill, mixed prefill/decode iteration budgets, preemption instead of equal-split stalls; benchmark np16-64 mixed prompt lengths.
  - Measure after batch-serving-throughput baseline + HIP kv_rows; gate single-stream latency and exactness.

  **Refs**
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`

  </details>

- [ ] **Batch decode efficiency M=8-64 on HIP (GEMM/fusion/graphs)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `batch-decode-graph-gemm`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Profile batched decode at M=8/16/32/64 on a small model; separate matmul vs attention vs elemwise/launch/CPU gap.
  - Try tall-skinny GEMM paths, fused elementwise/norm, and HIP graph replay/capture where robust; upstreamable backend/graph work, not a model-specific kernel.

  **Refs**
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`

  </details>

- [ ] **Per-stream Gemma MTP on/off gate (one-way decay)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `gemma-mtp-per-stream-gate`

  <details><summary>3 notes · 3 refs</summary>

  **Notes**
  - Gemma MTP n_max4 acceptance varies widely across streams: real-chat np1 0.842/mean len4.20, np4 0.566-0.842; synthetic low streams 0.0/0.018/0.267 vs high 0.92. np4 benefit limited by draft/verify compute (achieved BW ~49 vs 69 GB/s no-draft).
  - Candidate generic per-seq gate: start request on at n_max4, smoothed accepted/round with slow/hysteretic decay 4->2->off (limit graph shapes), once off stay off until begin()/new request; no probe re-enable. Keep common_speculative_process active while drafting=false for shared Gemma KV/hidden state.
  - Measure fixed widths 1/2/4/off and gate on high/low-acceptance prompts at np1/np4/np8: aggregate decode, p95 latency, graph reallocs, GTT, greedy digest exactness. Not part of iter34 (iter34 leaves MTP unchanged).

  **Refs**
  - `bench/results/DRAFT-BENEFIT-2026-12-19.md`
  - `bench/results/PROFILING-GAPS-2026-12-20.md`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Evaluate conservative ngram spec configs complementing DFlash/MTP**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `ngram-complement-config`

  <details><summary>4 notes · 2 refs</summary>

  **Notes**
  - Ngram has priority over DFlash/MTP and preempts it on non-empty draft; DFlash adaptive ignores is_other=true so ngram wins thin/condition EMA. Use short conservative m-grams and measure drafter-only / ngram-only / combined with impl_last attribution.
  - Muse candidates (DFlash2 np2 384K, 931MiB headroom): ngram-map-k size_n12/size_m8 (per-key accepted-length cap avoids O(ctx) scan and default m48); optional ngram-mod retune n_match24/n_min8/n_max16 (16MiB shared across np2).
  - Gemma candidates (MTP n_max4 np4): ngram-map-k4v size_n8/size_m4/min_hits2 (dominance guard, width matches MTP), fallback ngram-map-k m4; ngram-mod shared pool only if cross-worker repeats measured. Avoid ngram-cache at 128-384K and ngram-simple at long context.
  - Gate: greedy digests, paired shallow/d16K/deep decode + prompt guard, graph reallocs, GTT/RSS; ngram state is per server process and lost across llama-swap switches/kills. Decide per-model config or leave ngram off.

  **Refs**
  - `bench/HANDOFF.md`
  - `bench/results/DRAFT-BENEFIT-2026-12-19.md`

  </details>

- [ ] **Engram page-fault diagnostic**
  - **Priority:** `low` · **Area:** `model-experiments` · **ID:** `engram-page-faults`

  <details><summary>1 note</summary>

  **Notes**
  - Measure page faults before any footprint claim; old 1.9 ms/token attribution superseded.

  </details>

- [ ] **Shallow Gemma non-matmul overhead probe**
  - **Priority:** `low` · **Area:** `gemma4-prefill` · **ID:** `shallow-nonmatmul-overhead`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Exact generic fusion probe for elemwise+quantize ~15% share; only after major matmul targets.

  **Refs**
  - `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`

  </details>

- [ ] **Gemma uncached/multistream serving profile**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `gemma-serving-uncached`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Profile uncached concurrent prefill, cold start and peak GTT if serving becomes target.
  - PMU coverage now has Gemma np1/np4 no-draft/MTP cached reps (np4 cuts bytes/output ~49%; MTP np4 −36% bytes/+11–12% speed) plus slot restore0.93GB/0.10s; real llama-swap mix, uncached prefill, multi-image/video still unmeasured.

  **Refs**
  - `bench/results/SERVING-KVU-2026-12-16.md`
  - `bench/results/PROFILING-GAPS-2026-12-20.md`

  </details>

- [ ] **ISA-guided cache-hint probe**
  - **Priority:** `low` · **Area:** `gemma4-prefill` · **ID:** `isa-cache-policy-probe`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Inspect cache-control flags on hot kernel loads; probe generic cache-hint variants only if defaults look wrong.

  **Refs**
  - `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`

  </details>

- [ ] **Compact unified KV holes when kv_rows is unavailable**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `kvu-dense-compaction`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Dense-mask fallback scans holes left by slot clear/truncate via used_max_p1; compaction on slot release would shrink span.
  - Lower priority if HIP kv_rows lands; evaluate copy cost against savings.

  **Refs**
  - `bench/results/HYBRID-KV-SERVING-2026-12-21.md`

  </details>

- [ ] **Paged KV blocks + prefix sharing (vLLM-inspired scoping)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `batch-paged-kv-prefix`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - PagedAttention-style block allocator + block-level prefix cache; large cross-cutting change across SWA/hybrid/recurrent/MTP/checkpoint/backends.
  - Scope only after HIP rows + scheduler/kernel ladder; likely not a small upstream patch.

  **Refs**
  - `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`

  </details>

- [ ] **Video/audio mmproj work**
  - **Priority:** `misc` · **Area:** `multimodal` · **ID:** `video-audio-mmproj`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Capacity-bound, not kernel-bound.
  - Single-request PMU: Gemma image +25.1GB/+0.89s prompt, Muse image +55.8GB/+3.84s, E4B audio +5.19GB/+1.03s (decode unchanged); repeated cached media, multi-image/video and real serving mix unmeasured.

  **Refs**
  - `bench/results/PROFILING-GAPS-2026-12-20.md`

  </details>
