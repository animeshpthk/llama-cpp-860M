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

- [ ] **Wire amd_df PMU DRAM bytes into measurements and profile workloads**
  - **Priority:** `high` · **Area:** `benchmarks` · **ID:** `pmu-dram-byte-profile`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - CAP_PERFMON is live: `BENCH_PERF_PYTHON=/home/fine/bin/python3.15-perf` (cap_perfmon=ep) opens `amd_df` channel 0 (`dram_counters.py --probe` ok, idle 0.5s count 2,127,466 beats). `/sys/kernel/debug/dri` is absent even via run0 -> no debugfs/UMR/RGP/shader counters; integrated APU, no VM/DKMS path.
  - Task: add optional `amd_df` read/write byte sampling to the measurement flow (named `run.py` option or `dram_counters.py` wrapper via tester), collect real DRAM read/write bytes and GB/s on Qwen4/Gemma/Muse decode+prefill, compare against roofline/byte claims; counters are diagnostic, not a lone speed gate.

  **Refs**
  - `bench/docs/PROFILING.md`
  - `bench/tools/dram_counters.py`
  - `bench/results/DECODE-BUDGET-2026-12-14.md`
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`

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

- [ ] **vLLM/SGLang**
  - **Priority:** `low` · **Area:** `misc` · **ID:** `vllm-sglang`

  <details><summary>1 note</summary>

  **Notes**
  - No near-term lever on gfx1152; revisit only if serving becomes priority.

  </details>

- [ ] **Gemma D512 Q8_0 full-attention tile (closed)**
  - **Priority:** `low` · **Area:** `gemma4-prefill` · **ID:** `gemma-d512-tile`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Closed by iter20-25 evidence; no production patch.

  **Refs**
  - `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`
  - `bench/results/TUNING-EVIDENCE-iter25.md`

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

- [ ] **Evaluate Muse DFlash adaptive draft length at long context**
  - **Priority:** `high` · **Area:** `muse-decode` · **ID:** `muse-adaptive-draft-length`

  <details><summary>2 notes · 5 refs</summary>

  **Notes**
  - Strix has prior-art `--spec-draft-adaptive` (per-seq acceptance EMA, probe-up on full accept); upstream issue #34109. Deep iter30 acceptance 39/321=12.15% (draft 10.9% of steady decode); shallow 43.5% must not regress.
  - iter34 plan (`TUNING-PLAN-iter34.md`): default-off generic per-position acceptance-EMA adaptive DFlash width (not strix accepted-count EMA); Stage -1 source, Stage 0 fixed 15/5 d16K+d64K probe, Stage 1 shallow/d16K screens, Stage 2 exactness + shallow/d64K pairs; >=5% deep decode-phase or stackable >=0.5% path; worktree llama-iter34 prepared.

  **Refs**
  - `bench/results/TUNING-PLAN-iter34.md`
  - `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/ggml-org/llama.cpp/issues/34109`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp`

  </details>

- [ ] **Plan restoring iter14 sparse-KV tile without Gemma regression**
  - **Priority:** `high` · **Area:** `qwen4-decode` · **ID:** `iter14-gemma-recovery-plan`

  <details><summary>2 notes · 5 refs</summary>

  **Notes**
  - Focused plan to bring back iter14 A1 (read q8_0 K/V directly in sparse tile): bit-exact, removes 20 conversions/token, +1.1-1.4% @16K/64K and +1.9-2.5% @8K on top of `_fq`; dropped at iter22 for Gemma 128K q8_0 decode regression (split-TU fix rejected).
  - Plan must diagnose the Gemma regression (codegen/split-TU vs shared-path fix, no shape hardcoding), then re-measure cumulative decode stack (`_fq` + GET_ROWS_RAW + A1, optional unmeasured A2 threshold) with Gemma 128K guard and KLD/PPL floor.

  **Refs**
  - `bench/results/FA-SPARSE-QUANT-KV-2026-12-14.md`
  - `bench/results/TUNING-PLAN-iter14.md`
  - `bench/results/TUNING-EVIDENCE-iter14.md`
  - `bench/results/TUNING-EVIDENCE-iter22.md`
  - `bench/results/TUNING-VERDICT-iter22-final.md`

  </details>

- [ ] **Gate-on KLD table for current 6-patch series**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `gate-on-kld-table`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Rerun gate-on KLD at decode-gate shapes with KV fixed; use tools/kld-stream if needed.

  **Refs**
  - `bench/docs/METHOD.md`

  </details>

- [ ] **Next igpu release rebuild/tag**
  - **Priority:** `medium` · **Area:** `release` · **ID:** `next-igpu-release`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Rebuild/tag from rebased d830ee1d3 baseline; refresh BENCHMARKS/README tables and charts with shipped gates.

  **Refs**
  - `bench/docs/RELEASE-igpu.md`
  - `bench/HANDOFF.md`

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

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Send image request at CTX393216 with Q4 mmproj + DFlash15 + IMAGE_MAX_TOKENS4096; verify GTT headroom and no OOM.

  **Refs**
  - `bench/results/CAPACITY-ROLES-2026-12-19.md`
  - `bench/results/FIT-MUSE-2026-12-19.md`

  </details>

- [ ] **Smoke llama-swap time-slicing and KV slot restore**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `llamaswap-timeslice-smoke`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Switch across GemmaChat/MuseChat/Qwen profiles without co-residency; verify disk KV slot and draft/spec state restore.

  **Refs**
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

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Profile uncached concurrent prefill, cold start and peak GTT if serving becomes target.

  **Refs**
  - `bench/results/SERVING-KVU-2026-12-16.md`

  </details>

- [ ] **ISA-guided cache-hint probe**
  - **Priority:** `low` · **Area:** `gemma4-prefill` · **ID:** `isa-cache-policy-probe`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Inspect cache-control flags on hot kernel loads; probe generic cache-hint variants only if defaults look wrong.

  **Refs**
  - `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`

  </details>

- [ ] **Video/audio mmproj work**
  - **Priority:** `misc` · **Area:** `multimodal` · **ID:** `video-audio-mmproj`

  <details><summary>1 note</summary>

  **Notes**
  - Capacity-bound, not kernel-bound.

  </details>
