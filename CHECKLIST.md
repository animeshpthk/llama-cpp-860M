# CHECKLIST — working list

<!-- GENERATED from bench/checklist.json by .opencode/plugins/repo-guardrails; do not edit by hand. -->

Scratchpad of open work only. Keep it **atomized**: one deliverable per item,
split multi-step work into separate items, and keep notes to 1–2 short lines.
Put facts/numbers in `bench/HANDOFF.md` or `bench/results/*.md` and link them in
refs; longer notes/refs stay inside each item's expandable details block.
Delete items when done; edit via the `checklist_*` tools.

Durable facts live in `bench/docs/HISTORY.md`, `bench/HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`.

## Waiting on external review

- [ ] **DFlash2 full-block upstream PR #35503 — await review**
  - **Priority:** `high` · **Area:** `upstream` · **ID:** `dflash2-fullblock-pr`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Checked 2026-12-22: open, 0 comments/reviews; issue #35501 open, 0 comments. Branch pr/dflash2-fullblock commit 1bdd230b9; no comments/actions/pushes without owner approval.
  - Clean upstream 3432cc9a evidence: d64K n_max5/p_min0.25 paired decode +16.02% ROCm / +6.00% Vulkan, accepted 40 vs36 / 39 vs37, all 18 digests identical; d16K parity; unit test passes.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35503`
  - `https://github.com/ggml-org/llama.cpp/issues/35501`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Streaming perplexity upstream PR #34900 — await review**
  - **Priority:** `medium` · **Area:** `upstream` · **ID:** `streaming-perplexity-pr`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Checked 2026-12-22: still open, 0 comments/reviews. No comments/actions/pushes without owner approval.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/34900`

  </details>

## PR watchlist

- [ ] **HIP kv_rows flash attention on RDNA3/RDNA4 (PR #35400)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `pr-watch-35400-hip-kv-rows`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Open; cleaner successor to #33992 (both still open; #33992 has gfx1201/gfx1100 test reports and clarkbox posted #35400 as the cleaned-up replacement). Enables use_kv_rows on RDNA3/4 (head <=256); R9700 gfx1201 Qwen4 Q4_K_M q8_0/q8_0 tg128@64k +17.8%, d16k +2.1%, d0 -0.86%, prefill ~within 2%.
  - Directly targets kvu-hip-kv-rows backlog; needs gfx1152/HIP validation and our iq4_nl/f16 shapes. Check before duplicating implementation.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35400`
  - `https://github.com/ggml-org/llama.cpp/pull/33992`

  </details>

- [ ] **Server reuse live SWA state for prompt < n_swa (PR #35292)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `pr-watch-35292-swa-live-reuse`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open; tested Muse Glimmer 1.5 30B with image. Repeated/follow-up short prompts reuse live SWA state instead of older checkpoint, avoiding image re-encode.
  - Relevant to Muse/Gemma hybrid SWA and vision serving; verify short-prompt/image behavior and slot reuse.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35292`

  </details>

- [ ] **mtmd LRU RAM cache for image encoder outputs (PR #35364)**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `pr-watch-35364-mtmd-image-cache`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open opt-in --mtmd-embd-cache-mib; Muse Glimmer 1.5 30B + Q8 mmproj on Radeon 780M: warm hits -6.2s (1K image) / -20.1s (2K), parity diff 0.
  - Repeated-image Muse vision win; default 0 keeps zero-copy path. Test Q4 mmproj, RSS/GTT and real image request.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35364`

  </details>

- [ ] **BF16 layer_inp_dev for DFlash feature buffer (PR #35373)**
  - **Priority:** `medium` · **Area:** `muse-decode` · **ID:** `pr-watch-35373-bf16-layer-inp-dev`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open; backend-probed BF16 SET_ROWS/GET_ROWS halves layer_inp_dev (200->100 MiB example) and feature transfer bandwidth; SYCL measured without degradation.
  - Relevant to Muse DFlash 384K headroom/proxy bytes; verify HIP BF16 op support, DFlash acceptance and KLD/exactness.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35373`

  </details>

- [ ] **Experimental SoloSpec one-pass drafter for Muse Glimmer (PR #35316)**
  - **Priority:** `medium` · **Area:** `muse-decode` · **ID:** `pr-watch-35316-solospec-muse`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open (3 commits, 4 comments); official OneIron GGUF now linked (oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF); OneIron's patch with custom CUDA kernels/ggml changes claims +10-33% over author's version on 3 prompts; LoRA ~224 MiB vs ~2.8 GiB DFlash weights.
  - Quality risk: exact-match tables show 6/8-8/8; requires hard greedy-digest/KLD gate, base+LoRA match, and gfx1152/fit check before any interest.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35316`

  </details>

- [ ] **Upstream merges since baseline — verify on next rebase**
  - **Priority:** `medium` · **Area:** `upstream` · **ID:** `pr-watch-merged-since-baseline`

  <details><summary>3 notes · 15 refs</summary>

  **Notes**
  - Merged after 075e6c75d9: #35226 DFlash feature-buffer device check; #35055 mtmd direct batch_ext embeddings; #35142 MMVQ launch simplification; #33745 Vulkan fused MoE; #34011 Vulkan cmd-buffer reuse; #34878 Vulkan BF16; #35314 CUDA small-K matmul.
  - Newly merged at 2026-12-22 check: #35371 DFlash2 redundant copies/repeats; #35283 Muse Glimmer/spark token-aware parser; #34174 sparse-attention KV mapped file (--kv-offload-dir); #34386 CUDA tile ssm_conv_state fusion; #35356 mmproj VRAM with --moe-cache-fit/--fit off; #35244 Vulkan BF16 matmul CI fix; #35367 graph_optimize through meta backend; #35332 common_chat_dialect chat-parser refactor.
  - Pick up on next rebase; expect mmvq.cu conflict with _fq patch and revalidate DFlash2 draft, Muse parser/routing, sparse-KV offload and GDN/SSM prefill.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35226`
  - `https://github.com/ggml-org/llama.cpp/pull/35055`
  - `https://github.com/ggml-org/llama.cpp/pull/35142`
  - `https://github.com/ggml-org/llama.cpp/pull/33745`
  - `https://github.com/ggml-org/llama.cpp/pull/34011`
  - `https://github.com/ggml-org/llama.cpp/pull/34878`
  - `https://github.com/ggml-org/llama.cpp/pull/35314`
  - `https://github.com/ggml-org/llama.cpp/pull/35371`
  - `https://github.com/ggml-org/llama.cpp/pull/35283`
  - `https://github.com/ggml-org/llama.cpp/pull/34174`
  - `https://github.com/ggml-org/llama.cpp/pull/34386`
  - `https://github.com/ggml-org/llama.cpp/pull/35356`
  - `https://github.com/ggml-org/llama.cpp/pull/35244`
  - `https://github.com/ggml-org/llama.cpp/pull/35367`
  - `https://github.com/ggml-org/llama.cpp/pull/35332`

  </details>

- [ ] **Hybrid SWA KV cache types -ctks/-ctvs — PR #35154 and duplicate #35442**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `pr-watch-35154-35442-swa-kv-types`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Open #35154 (8 comments; live Muse/Gemma hybrid binaries are built on this patch) adds --cache-type-k-swa/v-swa; #35442 is a newer independent duplicate (gfx1201 Muse Glimmer 30B 131K test). Neither merged; upstream must pick one.
  - Directly covers our live iq4_nl global + f16 SWA serving config; on pickup remove the PR #35154 dependency and revalidate Muse/Gemma fit and quality.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35154`
  - `https://github.com/ggml-org/llama.cpp/pull/35442`

  </details>

- [ ] **Preserve RoPE+SET_ROWS fusion through cache views (PR #35360)**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `pr-watch-35360-rope-setrows-fusion`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open CUDA/HIP graph matcher; gfx1151 +1.09-1.40%, gfx1153 +0.4-0.79%, gfx1150 near neutral; non-unified two-slot cache.
  - Check applicability to our cache modes and gfx1152; verify exactness notes in PR.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35360`

  </details>

- [ ] **HIP 4-warp MMVQ for few-row matrices on RDNA3.5 (PR #34997)**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `pr-watch-34997-hip-mmvq-warps`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open; gfx1151 Qwen4 35B Q8_0 tg128 41.08->41.63 t/s (~+1.3%), other models flat; Qwen4 perplexity shifts within noise.
  - Candidate op-level probe on gfx1152; check quant/shape eligibility and exactness gate.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/34997`

  </details>

- [ ] **Experimental ngram-tree/suffix/skipgram + ngram PRs (PR #35200 et al.)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `pr-watch-35200-ngram-drafters`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - Open #35200 experimental ngram-tree/suffix/skipgram drafters; related #35095 shared acceptance traversal got am17an approval 2026-12-21 after review refactors (acceptance policy enum/replay split), with follow-up comments pending; #33856 ngram-mod lookup verify open with merge conflicts; #32990 ngram-map-k prompt compare fix open.
  - Preliminary Quokka results show no overall gain over ngram-simple and some non-byte-identical outputs; evaluate alongside ngram-complement-config.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35200`
  - `https://github.com/ggml-org/llama.cpp/pull/35095`
  - `https://github.com/ggml-org/llama.cpp/pull/33856`
  - `https://github.com/ggml-org/llama.cpp/pull/32990`

  </details>

- [ ] **Vulkan batch expert uploads with tensor_set_n (PR #35389)**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `pr-watch-35389-vulkan-expert-uploads`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open (4 commits); Vulkan/CUDA reviewers positive after Metal/WebGPU findings addressed; Vulkan mmap MoE prefill R9700 pp2048 ~350->552 t/s in PR table; gathers expert uploads then calls tensor_set_n; supersedes #34454.
  - Vulkan/MoE-specific; relevant only if Vulkan path benchmarked.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35389`

  </details>

- [ ] **HIP pad GQA6 to 8 columns at long context on RDNA3.5 (PR #35041)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `pr-watch-35041-hip-gqa6-pad`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open RDNA3.5; FA op 3.25x@32K / 4.36x@128K for GQA6 2-token; DFlash MAI-Code ms/cycle +3-8% at 32K-64K.
  - Only useful if our model shapes use GQA6; verify gfx1152/head dims.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35041`

  </details>

- [ ] **Row-sparse FA long contexts without full-cache f16 conversion (PR #34480)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `pr-watch-34480-row-sparse-fa`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open CUDA; vec fallback avoids full KV f16 scratch for sparse attention long context, allowing 196K-327K loads where master OOMs; greedy matches at 4K/16K.
  - Relevant Qwen4 sparse long context on small VRAM; not Muse/Gemma dense path, check APU/HIP applicability.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/34480`

  </details>

- [ ] **Vulkan graph/TOP_K correctness fixes (PR #35346, #35403)**
  - **Priority:** `low` · **Area:** `upstreamables` · **ID:** `pr-watch-35346-vulkan-graph-fixes`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Open #35346 keeps ADD adjacent to consuming RMS_NORM in graph_optimize (fixes ADD_RMS_NORM fusion changing outputs); #35403 updated to handle a_offset/d_offset for misaligned TOP_K views in shaders and removed CPU fallback; all 536 TOP_K tests passed on Arc 130T.
  - Vulkan correctness fixes; relevant if Vulkan build is used for Gemma/Qwen.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35346`
  - `https://github.com/ggml-org/llama.cpp/pull/35403`

  </details>

- [ ] **Server null draft-model deref with embd batch + draftless spec (PR #35475)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `pr-watch-35475-null-draft-deref`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Open bug fix: decode() dereferences model_dft for non-causal multimodal embd batches when spec type has no separate draft model (ngram-mod/simple, draft-mtp); crashes SIGSEGV (issue #35366).
  - Relevant to Muse vision + draftless spec combinations; verify on next upstream pick/rebase or cherry-pick if hit.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35475`
  - `https://github.com/ggml-org/llama.cpp/issues/35366`

  </details>

- [ ] **Server --min-checkpoint-tokens option (PR #35473)**
  - **Priority:** `low` · **Area:** `serving` · **ID:** `pr-watch-35473-min-checkpoint-tokens`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open opt-in --min-checkpoint-tokens avoids early tiny checkpoints from role splitting; potentially reduces long-prompt checkpointing overhead and memory fragmentation.
  - Relevant to 4x128K Gemma/Muse slot checkpointing; no benchmark/merge yet; verify behavior and GTT/checkpoint budget.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35473`

  </details>

- [ ] **Vulkan coopmat1 FA tile folding for small GQA batches (PR #35300)**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `pr-watch-35300-vulkan-gqa-fold`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Open; folds up to eight 16-row tiles (was two) for small GQA batches, targeting 16:1 GQA speculative verify 5-8 tokens so tokens do not reread the full KV cache.
  - Relevant to Muse/Gemma Vulkan speculative verification; check gfx1152 RDNA3.5/coopmat1 support and exactness/prefill guard.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35300`

  </details>

- [ ] **CUDA mapped host-memory buffer for in-place kernels (PR #35383)**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `pr-watch-35383-cuda-mapped-host`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Open CUDA buffer type registering caller-owned host memory mapped to device so kernels use it in place (is_host/fit counts RAM, no copy); companion direction to merged #34174 sparse-KV mapped file.
  - Relevant to Qwen4 sparse long-context KV offload and APU/GTT headroom; check HIP support/behavior and actual GTT/RAM savings.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35383`
  - `https://github.com/ggml-org/llama.cpp/pull/34174`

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
  - Resume after iter34 closed rejected (2026-12-21); PR watchlist #35400 (and older #33992) directly targets HIP kv_rows FA on RDNA3/4 and should be tested first on gfx1152.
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

- [ ] **Evaluate adaptive draft warm-up/cooling schedule**
  - **Priority:** `high` · **Area:** `muse-decode` · **ID:** `adaptive-draft-warmup-schedule`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - iter36 accepted full-block geometry + adaptive verify-prefix truncation via Path 2 (+3.157% deep d64K combined, digests exact, guards/no graph/GTT growth). Warm-up/cooling schedule can now be evaluated on top of full-block geometry without the iter34 shrink-quality failure.
  - Keep steady-state alpha=0.25/floor=0.10/probe=0.25; use faster early alpha or sample-count/Bayesian posterior for first few observations then clamp to defaults; evaluate shallow/d16K/d64K paired with per-round width logging and hard digest/KLD/prompt/GTT gates.

  **Refs**
  - `bench/results/TUNING-PLAN-iter34.md`
  - `bench/results/TUNING-EVIDENCE-iter34.md`
  - `bench/results/TUNING-VERDICT-iter34.md`

  </details>

- [ ] **Gate-on KLD table for current 8-patch series**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `gate-on-kld-table`

  <details><summary>1 note · 1 ref</summary>

  **Notes**
  - Rerun gate-on KLD at decode-gate shapes with KV fixed; use tools/kld-stream if needed. Current series has 8 patches (adds iter35 sparse q8 tile gate GGML_CUDA_FA_SPARSE_QUANT_KV=1 and iter36 DFlash2 full-block/adaptive verify width host-common patch; iter36 Tier0 Gemma KLD/E4B PPL at control floor).

  **Refs**
  - `bench/docs/METHOD.md`

  </details>

- [ ] **Next igpu release rebuild/tag**
  - **Priority:** `medium` · **Area:** `release` · **ID:** `next-igpu-release`

  <details><summary>2 notes · 4 refs</summary>

  **Notes**
  - iter35 accepted patch #7 hip-fa-sparse-quant-kv.patch and iter36 accepted patch #8 dflash2-fullblock-adaptive-verify.patch on base d830ee1d3 (6->8 patches); baseline build13526/igpu branch still 6 patches until rebuild. Rebuild/tag from d830ee1d3 with patches 7+8, refresh BENCHMARKS/README tables/charts with shipped gates. Iter35 reduced re-gate caveats: Qwen 64K +2.33 %, 16K unresolved, 64K Gemma guard +0.35 %, dense ELFs 28/28 identical, streaming PPL ctx8192 7.3911/ctx12288 4.7690 both gates. Iter36 Path2 evidence: deep d64K two-block combined +3.157 % paired mean (dirs +2.745/+3.572 %), digests identical 2e2f13fc..., KLD/PPL floor, guards/GTT/graphs pass (Stage2c prompt +0.674 % owner-waived); default-off env gates FULL_BLOCK/ADAPTIVE.
  - Run full release suite on tagged build (full matrix on final 8-patch lib) before publishing headline numbers; no PR/push/tag without owner approval.

  **Refs**
  - `bench/docs/RELEASE-igpu.md`
  - `bench/HANDOFF.md`
  - `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`
  - `bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`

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

- [ ] **DFlash2 adaptive draft length PR2 — held pending scope/tests**
  - **Priority:** `medium` · **Area:** `upstream` · **ID:** `dflash2-adaptive-pr2`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Draft only, not committed/pushed: worktree llama-pr-dflash2-adaptive branch pr/dflash2-adaptive (diff sha cf87c43f...); PR1 feedback/merge first; do not post yet.
  - Before opening: clean-upstream standalone/combined runs, settle DFlash/DSpark/LiliCorr coverage, fix checkpoint-replay accepted-count accounting and add integration tests; link #34109 and companion PR #35503.

  **Refs**
  - `https://github.com/ggml-org/llama.cpp/pull/35503`
  - `https://github.com/ggml-org/llama.cpp/issues/34109`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Add confidence-bucketed KLD + confident top-1 to quality gates**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `kld-confidence-buckets`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Bucket per-token KLD by reference top-token confidence ([0-.25, .25-.5, .5-.75, .75-.95, .95-1]); report high-confidence mean/median and top-1 over top2 margin (>1.0) so near-tie tokens do not dominate; subtract same-binary/re-batch floor per token (prior art: exllamav3 qbench/measure.py, tests/testlib/compare.py).
  - Needs per-token KLD from full logits (postprocess base/test logits or sidecar); validate on iter36/quant pairs before using in kld_gate.

  **Refs**
  - `https://github.com/turboderp-org/exllamav3/blob/master/eval/qbench/measure.py`
  - `https://github.com/turboderp-org/exllamav3/blob/master/tests/testlib/compare.py`

  </details>

- [ ] **Record per-round draft acceptance trace in server spec-profile**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `spec-round-acceptance-trace`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Log per-round (generation position, draft window, accepted count, fired/blocked reason) from server/spec path; emit JSONL + position-vs-accepted/window plot and prompt-category/thinking breakdown (prior art: exllamav3 eval/spec_decode.py -dstats/-plot/-print).
  - Supports adaptive-draft-warmup-schedule, ngram-complement-config and DFlash depth/adaptive tests; default-off and must not perturb server timing.

  **Refs**
  - `https://github.com/turboderp-org/exllamav3/blob/master/eval/spec_decode.py`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Add shared-prefix/distinct-row batch decode sweep to server harness**
  - **Priority:** `medium` · **Area:** `serving` · **ID:** `shared-prefix-batch-sweep`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Add server batch sweep comparing rows sharing one long context (dedup prefix pages) vs distinct real-text rows (stride, no duplicate tokens); sweep batch 1/2/3/4/8/16/32, spec seqlens 1..4, decode reps mean/min-max (prior art: exllamav3 eval/perf.py -batched/-sd/-dr).
  - Complements batch-serving-throughput np ladder and kvu-swa-cache-reuse; keep existing server summary columns unchanged.

  **Refs**
  - `https://github.com/turboderp-org/exllamav3/blob/master/eval/perf.py`

  </details>

- [ ] **Add default-off server/source phase timeline for async attribution**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `server-phase-timeline`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Instrument default-off monotonic timestamps around tokenization, queue/scheduler, prompt/checkpoint restore, target/draft extract+inject, verify/sync and finalize; emit JSONL aligned to request rows, --spec-profile and traces so async brackets are no longer reconciled manually.
  - Fill PROFILING.md host/async depth gap (including continuous llama-server/llama-swap and real slots); keep timers disabled in timed e2e runs unless explicitly profiling.

  **Refs**
  - `bench/docs/PROFILING.md`
  - `bench/docs/METHOD.md`
  - `bench/HANDOFF.md`

  </details>

- [ ] **Join trace bins with kernel metadata and roofline targets**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `trace-target-report`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Extend trace_bins.py/run.py p toward a target report: per-kernel/class time + launch count + depth slope, static VGPR/SGPR/LDS/spills/occupancy from the fatbin/objdump audit, and known bytes/FLOPs + measured roof where shape is available.
  - Fix/flag known report traps (48-char kernel truncation, classifier false positives, warmup bin/n_kv offset) so top deficits are ranked from one reproducible artifact.

  **Refs**
  - `bench/tools/trace_bins.py`
  - `bench/docs/PROFILING.md`
  - `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`

  </details>

- [ ] **Canonical paired-run report with guards and CIs**
  - **Priority:** `medium` · **Area:** `benchmarks` · **ID:** `paired-results-report`

  <details><summary>2 notes · 3 refs</summary>

  **Notes**
  - Add a bench/tools report script over summary.tsv/JSONL/docs runs: paired directions, mean/median/min-max, confidence interval or spread, and auto-guards for digest mismatch, missing reallocs=0, GTT/headroom, sclk ramp/drift, sysfs power/temp outliers and missing arms.
  - Replace hand-built result tables and catch noise traps before a plan claims a delta; no GPU.

  **Refs**
  - `bench/README.md`
  - `bench/run.py`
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

- [ ] **Add cold/warm L2-thrash op sweep with analytic traffic ceiling**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `op-warm-cold-l2-sweep`

  <details><summary>2 notes · 1 ref</summary>

  **Notes**
  - Add cold/warm op timing: event-timed warm loop vs cold after 256 MB L2-thrash flush; report GB/s and analytic bytes/FLOPs, flag non-monotonic grid or compile cells (prior art: exllamav3 tests/tools/bench_dsv4_attn_sweep.py).
  - Apply to isolated FA/GEMM/MoE op probes (D256 WMMA, MMVQ, FA tiles) when L2-vs-DRAM attribution matters; not e2e evidence.

  **Refs**
  - `https://github.com/turboderp-org/exllamav3/blob/master/tests/tools/bench_dsv4_attn_sweep.py`

  </details>

- [ ] **Add per-phase power/clock/thermal attribution to host/server profiles**
  - **Priority:** `low` · **Area:** `benchmarks` · **ID:** `phase-power-thermal-attribution`

  <details><summary>2 notes · 2 refs</summary>

  **Notes**
  - Current sysfs power/temp/clocks are whole-run diagnostics; align package PPT, edge temperature and DPM clocks to anchor bins/request phases so shared 65 W CPU/GPU throttling can be attributed by phase, not only run-to-run drift.
  - Keep diagnostic-only (never a normalization gate); low priority until a tuning question depends on power/thermal limits.

  **Refs**
  - `bench/docs/PROFILING.md`
  - `bench/docs/METHOD.md`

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
