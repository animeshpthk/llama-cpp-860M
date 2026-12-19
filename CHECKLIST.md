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

- [ ] **Muse ISA: decompile Q4_K/Q6_K matvec/matmul kernels**
  - **Priority:** `high` · **Area:** `muse-isa` · **ID:** `muse-isa-matmul`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Disassemble Muse dense matmul/matvec kernels; record spills, LDS, instruction mix, cache flags and roof headroom.

  **Refs**
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`

  </details>

- [ ] **Muse ISA: decompile global and SWA attention kernels**
  - **Priority:** `high` · **Area:** `muse-isa` · **ID:** `muse-isa-attention`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Disassemble 13 global D128 GQA16 full-attn kernels and 39 SWA-2048 local kernels; record spills, mix, scheduling and cache flags.

  **Refs**
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`

  </details>

- [ ] **Muse ISA: write findings and candidate levers**
  - **Priority:** `high` · **Area:** `muse-isa` · **ID:** `muse-isa-verdict`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Summarize findings in bench/results/MUSE-ISA-*; list generic/env-gated candidates or record no-lever verdict.

  **Refs**
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`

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

- [ ] **Muse runtime profile: depth sweep 0/64K/256K/384K**
  - **Priority:** `high` · **Area:** `muse-profile` · **ID:** `muse-profile-depth`

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - After ISA verdict, profile global full-attn vs SWA vs matmul/KV read at 0/64K/256K/384K with text-only/no-draft controls via tester/run.py.

  **Refs**
  - `bench/results/CAPACITY-ROLES-2026-12-19.md`
  - `bench/results/FIT-MUSE-2026-12-19.md`

  </details>

- [ ] **Muse runtime profile: DFlash pipeline breakdown**
  - **Priority:** `high` · **Area:** `muse-profile` · **ID:** `muse-profile-dflash`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Profile draft-block decode vs target verify vs feature injection vs DFlash2 lattice readback at shallow and 384K; pursue cache/pipeline changes only if material.

  **Refs**
  - `bench/HANDOFF.md`

  </details>

- [ ] **Sweep Q4_0 mul_mat_q ubatch/grid-X**
  - **Priority:** `medium` · **Area:** `gemma4-prefill` · **ID:** `q4-mulmat-ubatch`

  <details><summary>1 note · 3 refs</summary>

  **Notes**
  - Test n_tokens 256/512/1024/2048 vs ~5.8 TF roof; only propose a generic exact config/scheduling fix.

  **Refs**
  - `bench/results/GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`
  - `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`
  - `bench/docs/ROOFLINE.md`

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

  <details><summary>1 note · 2 refs</summary>

  **Notes**
  - Test smaller ncols/config rows or scheduling on D256 WMMA shapes; all compiled variants spill.

  **Refs**
  - `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`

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
