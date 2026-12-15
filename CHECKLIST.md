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

### 1. Get our build working with llama-swap (HIP multimodal + 200K+ context are extensions of this)

Qwen configs crash on HIP through llama-swap (ROCm OOM during model/slot load),
so multimodal bring-up and long-context fitting are part of the same
integration workstream (`1a`–`1d`).

- [ ] **1a. Root-cause the HIP crashes in llama-swap:** reproduce every
      configured profile on `DEVICE=ROCm0`, capture the exact OOM/abort site,
      sysfs GTT and whether another compiler process or slot restore is
      resident; separate wrapper/flag/env bugs from loader/fit bugs. Current
      logs show `ROCm error: out of memory` at `ggml-cuda.cu:113` in
      `ggml_backend_alloc_ctx_tensors_from_buft` across QwenChat,
      QwenAgentLong, QwenCasual, QwenVision, QwenVisionShort and Gemma
      profiles; `QwenCasual` also logs `common_fit_params ...:
      tensor_buft_overrides already set by user, abort`; only QwenJudge and
      GrootChat completed the earlier smoke.
- [ ] **1b. Load/serve smoke through llama-swap:** point the wrapper/server at
      the current fork-dual build with all three shipped ROCm gates
      (`GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
      `LLAMA_IDX_K_RAW=1`) and test every configured model/profile loads,
      serves and unloads cleanly (`/v1/models`, health, chat/completion,
      unload/reload, slot save/restore). Check both `DEVICE=ROCm0` and the
      default `Vulkan0`; record failures and exact flags/env.
- [ ] **1c. Multimodality in HIP:** `llama-mtmd-cli` with `-ub 512
      --device ROCm0` already encodes an image (Qwen4, 1024 image tokens,
      2050 ms encode), but `-ub 4096` (effective `n_ubatch = 2048`) aborts
      allocating the 860.98 MiB mmproj weights; CPU fallback works
      (`bench/results/MMPROJ-PROBE-2026-12-14.md`). Make HIP mmproj offload load
      and process images through `llama-server`/llama-swap for Qwen4
      (`QwenVision`, `QwenVisionShort`) and Gemma4 (`GemmaChat`, `GemmaE4B*`)
      without `--no-mmproj-offload`; check greedy/text output on a fixed image.
      Then: **D=72 → tile attention** (tile kernel has D=72 F16 instance but
      selector sends 40/72 to vec; selector change, not new kernel);
      **bf16-native encoder** (`mtmd-graph.cpp:355` builds F32 for BF16
      checkpoint; gate on greedy token equality over a fixed image set); and
      **image-token prefill** (split 2D non-causal mask vs 1024-vs-2048 batch
      size; one arm).
- [ ] **1d. 200K+ context on HIP — `--fit` smoke/testing + root-cause
      analysis + load/fit/run:** targets `QwenAgentLong` (`-c 225280`,
      `-ub 256`, q8_0 KV) and `GrootChat` (`-c 262144`, bf16 KV), with
      `QwenChat` 128K as control, `-ot per_layer_token_embd=CPU` and the
      `MemoryMax=27G` guard.
      - **`--fit` smoke:** run the long-context profiles with `--fit on` (the
        wrapper currently forces it off on ROCm) and capture fit log lines,
        projected-vs-actual GTT, and abort/skip behavior.
      - **`--fit` root-cause analysis:** verify the UMA `hipMemGetInfo`
        over-report (22.35 GiB "free" while most is in use), the `-ot`
        `tensor_buft_overrides` abort, fit-target interaction, and whether
        mmproj/spec-draft extra contexts are accounted for; compare against
        sysfs `mem_info_gtt_used`. Decide whether the fix is in the fit pass or
        hand-sized flags, and record the evidence.
      - **Load/fit/run proof:** with the working fit configuration (or
        `--fit off` if fit stays broken), prove each profile loads, fits and
        runs above 200K (quantized KV where configured, mmap/lazy, sysfs GTT
        headroom check; one prompt near 200K and a few decoded tokens). Record
        maximum viable context and exact flags; no timing matrix needed at this
        size.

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
