# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this
file holds open work and blockers only. Delete an item when it is done.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

Priority order: the four **current tasks** at the top come first. Backlog
sections keep their stable numbers for older references (`§2` was retired; `§1`
and `§3`/`§4` were folded into current tasks 0 and 2; `§9` is unused — see
`bench/docs/HISTORY.md`).

## Current tasks — priority order

### 0. Check library tuning (formerly §3)

- [ ] **Library knobs** (cheap, no build): rocBLAS/Tensile is a sizeable
      prefill slice at `-ub 512`. A/B `ROCBLAS_USE_HIPBLASLT=1`,
      `GGML_CUDA_FORCE_CUBLAS=1`, `GPU_MAX_HW_QUEUES`.

### 1. Get our build working with llama-swap

- [ ] **Load/serve smoke through llama-swap:** point the wrapper/server at the
      current fork-dual build with all three shipped ROCm gates
      (`GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
      `LLAMA_IDX_K_RAW=1`) and test every configured model/profile loads,
      serves and unloads cleanly (`/v1/models`, health, chat/completion,
      unload/reload, slot save/restore). Check both `DEVICE=ROCm0` and the
      default `Vulkan0`; record failures and exact flags/env.

### 2. Get multimodality working in HIP (formerly §4)

- [ ] **HIP mmproj bring-up:** `llama-mtmd-cli` with `-ub 512 --device ROCm0`
      already encodes an image (Qwen4, 1024 image tokens, 2050 ms encode), but
      `-ub 4096` (effective `n_ubatch = 2048`) aborts allocating the 860.98 MiB
      mmproj weights; CPU fallback works (`bench/results/MMPROJ-PROBE-2026-12-14.md`).
      Make HIP mmproj offload load and process images through
      `llama-server`/llama-swap for Qwen4 (`QwenVision`, `QwenVisionShort`) and
      Gemma4 (`GemmaChat`, `GemmaE4B*`) without `--no-mmproj-offload`; check
      greedy/text output on a fixed image.
- [ ] **D=72 → tile attention.** Tile kernel has a D=72 F16 instance
      (`fattn-tile.cu:129`) but the selector sends 40/72 to vec (`fattn.cu:863`);
      vision towers are far below peak. Selector change, not a new kernel.
- [ ] **bf16-native encoder.** `mtmd-graph.cpp:355` builds the graph in F32 while
      the checkpoint is BF16. Perturbs values — gate on greedy token equality
      over a fixed image set, not faith.
- [ ] **Image-token prefill**: split the mask-vs-batch-size gap between the 2D
      non-causal mask and the 1024-vs-2048 batch size. One arm.

### 3. Ensure HIP loads 200K+ context properly

- [ ] **200K+ HIP load/fit/run smoke:** prove the long-context profiles load,
      fit and actually run on HIP at >200K tokens — `QwenAgentLong` (`-c
      225280`, `-ub 256`, q8_0 KV) and `GrootChat` (`-c 262144`, bf16 KV), with
      `QwenChat` 128K as control. Use `--fit off`, quantized KV where
      configured, mmap/lazy, `-ot per_layer_token_embd=CPU`, and the
      `MemoryMax=27G` guard; check sysfs GTT headroom, run one prompt near 200K
      and decode a few tokens. Record the maximum viable context and exact
      flags; no timing matrix needed at this size.

## Backlog — lower priority (stable section numbers)

### 6. Multi-stream serving

- [ ] **The `-kvu` question, measured not assumed**: 4 arms, `np=4` ×
      `{per-slot, --kvu}` (`run.py server --kvu` forwards `--kv-unified`) ×
      `{repeated prefix, distinct prefixes}` via `run.py server` — aggregate t/s,
      per-stream latency and prefix-hit time are three metrics; one t/s number
      conflates them.
- [ ] **Model choice:** `gemma-4 E4B` (QAT Q4_K_XL) is intended for multi-stream;
      verify it loads in this tree before planning. Q4_K is covered by `_fq`
      stage 2; `#34122` (producer-side q8_1) is a no-op on Qwen4 but real on
      gemma4 — candidate once a serving model is fixed.
- [ ] **`--fit` is dead in practice, twice over** (trigger: multi-slot serving):
      (a) it aborts whenever `-ot` is set (serving passes
      `-ot per_layer_token_embd=CPU`), so contexts are hand-tuned, not fitted;
      (b) on UMA `hipMemGetInfo` reports 22.35 GiB free while most is in use;
      fix = honour `-ot` in the fit pass and read `mem_info_gtt_used` in sysfs.

### 7. Harness and tooling

- [ ] **Perplexity tool: stream the log-softmax per batch instead of buffering
      the window.** `tools/perplexity/perplexity.cpp` reserves
      `n_ctx * n_vocab * 4` f32 logits when `num_batches > 1` and writes the last
      half; moving `process_logits` inside the batch loop cuts both capacity and
      live logits and lifts the full-vocab context cap (also needed for a true 12K
      decode-path full-vocab KLD; see `bench/docs/METHOD.md`). Tool-only, must
      leave PPL bit-identical; upstreamable.

### 8. Upstreamables — one `pr/<name>` branch each

- [ ] **Prepare `_fq` first** (self-contained, largest decode win): strix credit,
      compile-time/shipped-stage gate instead of the 0/1/2/3 env matrix,
      current-base gate-on decode-shaped KLD/PPL + gfx1151 datapoint.
- [ ] **A1**: open only after `#32741` lands for RDNA3.5; needs the `61-virtual`
      float-sibling compile check, gate dropped/made compile-time, decode-shaped
      PPL/KLD, check `#30792` overlap.
- [ ] **A1b (`get-rows-raw-idx-k`)**: accepted locally 2026-12-15 (evidence
      `bench/results/TUNING-EVIDENCE-iter16.md`); new generic `GGML_OP_GET_ROWS_RAW`
      needs a cross-backend story before an upstream PR — queue after `_fq`/A1.
- [ ] **GDN chunk**: strix credit + reconcile with upstream's existing chunked
      GDN gates (≥2048, skips `n_head == 4`); KLD shape `--chunks 1 --ub 512`.
- [ ] **After those**: isolate/re-measure `dsv4-hc-post`; `gdn-nofuse` needs a
      second AMD part; decode-tile asks the `#32741` author and re-measures after
      `#31234`. Do not open over `sparse-prefill` (f0ld's gist/issue) or `#32741`
      (author's PR). Full assessment: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`.

### 10. Benchmarks

- [ ] Once §6 exists: **one `-np` aggregate row** via `run.py server` (entry
      exists; no server-mode measurements yet).

### 5. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-14).**
      Lower bpw changes every weight, so no equivalence proof exists. Re-open
      only as a *separate* GGUF with a documented trade, never as a tuning patch;
      same-bits relayout does not fall under this block.
- [ ] **Engram**: file-backed lazy mmap (not anonymous RAM, not `-ot`); its
      decode cost is random-access latency. A file-footprint decision only;
      last (measurements in `bench/docs/HISTORY.md`).

### 11. Misc / look at later — reference only

- [ ] **vLLM/SGLang** (moved from §1): not a near-term lever (no PyTorch ROCm
      wheel for gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on
      this box matters more than single-stream.
- [ ] **Video/audio (mmproj)**: capacity-bound, not kernel-bound; low priority.
- [ ] **NPU offload (XDNA) — reference only, queued:** XRT bring-up on this host
      (amdxdna present, XRT absent) → build reference plugin against our headers
      or pin b12109 → paired Vulkan+NPU prefill vs Vulkan on Qwen4 (`-ub 2048`,
      `ZEST_MAX_COPY_GB` 1/2/4, `ZEST_TRACE=1`) → KLD drift cross-backend (owner
      2026-12-15: backend changes inherently move KLD; judge against the
      same-config baseline, not the 0.000000 same-binary gate). Not adoptable
      as-is; our own XDNA path would be the target (shared buffer + on-NPU unpack
      for zero weight duplication). Assessment, roofline, formats, probe details
      and kill criteria: `bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`.
