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

- [ ] **Profile Qwen4 PLE host path and evaluate async/hot-row cache**
  - **Priority:** `high` · **Area:** `qwen4-decode` · **ID:** `qwen4-ple-host-profile`

  <details><summary>2 notes · 6 refs</summary>

  **Notes**
  - Host-stage method implemented (`run.py host`, `tools/host_profile.py`); d0 capture in HOST-STAGE-PROFILE-2026-12-20: prefill exposes ~134 ms prompt-boundary gap (~8.3k minor faults, ~29 MiB reads per 512-ubatch); decode ~7.6 ms traced gap and ~2.32 MiB/token read vs ~120 KiB mapped (~19x readahead), consistent with per-row MADV_WILLNEED on 20.27 GiB lazy PLE table.
  - iter32 plan (`TUNING-PLAN-iter32.md`): default-off `LLAMA_PLE_ADVISE` host prefetch policy in `llama_prefetch_rows` (1=current/off, 0=no-advice diagnostic, 2=adaptive small-gather skip + mincore warm skip); Stage-0 host-trace/ablation then d0/16K/64K paired prefill+decode; depth16K+ and server continuous paths unmeasured.

  **Refs**
  - `bench/results/TUNING-PLAN-iter32.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`
  - `bench/results/DECODE-BUDGET-2026-12-14.md`
  - `https://github.com/ggml-org/llama.cpp/pull/33976`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/src/models/qwen4exp.cpp`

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

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - Strix has prior-art `--spec-draft-adaptive` (per-seq acceptance EMA, probe-up on full accept); upstream feature request #34109. Deep iter30 acceptance 39/321=12.15% (draft 10.9% of steady decode); shallow 43.5% must not regress.
  - Port/validate with same-binary deep steady + shallow real-chat e2e, exact greedy/KLD control, and 64K/384K capacity checks.

  **Refs**
  - `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/ggml-org/llama.cpp/issues/34109`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/common/speculative.cpp`

  </details>

- [ ] **Port strix Qwen4 small decode-weight L2 prefetch**
  - **Priority:** `high` · **Area:** `qwen4-decode` · **ID:** `qwen4-decode-smallweight-prefetch`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - Strix side-stream prefetch of small decode weights on RDNA3.5 for QWEN4EXP; Qwen4-35B-A3B gfx1151 tg128 50.4→54.4 t/s (+7.9%) claimed; read-only/identical outputs.
  - Not in baseline; test on our IQ4_XS with paired 0/16K/64K decode, prefill guard, exact outputs/KLD.

  **Refs**
  - `bench/results/INFO-SWEEP-2026-12-20.md`
  - `https://github.com/halo-box/strix-llama.cpp/commit/e59e505d24e3bfcf8bf6cd0cd88f1191a600af63`
  - `https://github.com/halo-box/strix-llama.cpp/commit/28caec6484b312a96eb876beacdb34c52dc05b87`
  - `https://github.com/halo-box/strix-llama.cpp/pull/347`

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

  <details><summary>2 notes · 5 refs</summary>

  **Notes**
  - Prior graph-gather attempt was -1.6% @16K/+0.6% @64K because fused conv had no LDS staging (4x x reads + serialized work); do not revive that implementation.
  - New attempt: strix override-map pattern, stage x in LDS (or two-phase norm+gate), fold output norm; target ~1-3% prefill (strix v2 +1.1%, inventory ceiling ~3-4%), 0% decode; gate pp2048 paired >=2% at 16K/64K + KLD --chunks1 --ub512.

  **Refs**
  - `bench/results/GDN-CHUNK-FUSION-2026-12-14.md`
  - `bench/results/GDN-CHUNK-PORT-2026-12-13.md`
  - `bench/results/FUSION-INVENTORY-2026-12-13.md`
  - `bench/results/GDN-GAP-2026-12-13.md`
  - `https://github.com/halo-box/strix-llama.cpp/blob/0d74e79f9a7c06806e15ae029ca9e3b841b21031/ggml/src/ggml-cuda/gated-delta-net-chunk.cu`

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
