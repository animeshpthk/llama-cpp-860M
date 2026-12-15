# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

## 1. Decode

- [ ] **A1b — the indexer's K gather is F32-only by construction.** Two
      `ggml_get_rows` per attention layer on the q8_0 indexer K cache
      (`llama-memory-hybrid-idx.cpp:587-610`, `qwen4exp.cpp:925-961`); only the
      pooled half scales (`n_pool = ceil(n_kv/kpool)`): 1.07 ms/token at 16K,
      ~4.3 at 64K — the 8K→16K depth delta is 98 % this. `ggml_get_rows` is
      F32-only by design (`ggml.c:4084`); fix = type-preserving block copy
      (34 B/row instead of 34 read + 512 write) or a row-index list in
      `lightning_indexer` — core `ggml`, own CPU reference. Needs its own plan.
- [ ] **vLLM/SGLang**: not a near-term lever (no PyTorch ROCm wheel for gfx1152;
      FA kernels are CDNA-shaped). Revisit only if serving on this box matters
      more than single-stream.

## 3. Kernel layout and instruction work

- [ ] **Library knobs** (cheap, no build): rocBLAS/Tensile is 5.1 % of prefill
      kernel time at `-ub 512`. A/B `ROCBLAS_USE_HIPBLASLT=1`,
      `GGML_CUDA_FORCE_CUBLAS=1`, `GPU_MAX_HW_QUEUES`.

## 4. Vision / mmproj

- [ ] **D=72 → tile attention.** Tile kernel has a D=72 F16 instance
      (`fattn-tile.cu:129`) but the selector sends 40/72 to vec (`fattn.cu:863`);
      vision towers run at ~3 % of peak. Selector change, not a new kernel.
- [ ] **bf16-native encoder.** `mtmd-graph.cpp:355` builds the graph in F32 while
      the checkpoint is BF16 (~250 ms/image). Perturbs values — gate on greedy
      token equality over a fixed image set, not faith.
- [ ] **Image-token prefill**: split the 4.78 vs 3.38 ms/token gap between the 2D
      non-causal mask and the 1024-vs-2048 batch size. One arm.
- [ ] Video (`MTMD_VIDEO=ON`, ffmpeg present) is capacity-bound, not
      kernel-bound; audio is the same cost model. Both low priority.

## 5. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-14).**
      Lower bpw changes every weight, so no equivalence proof exists. Re-open
      only as a *separate* GGUF with a documented trade, never as a tuning patch;
      same-bits relayout does not fall under this block.
- [ ] **Engram**: 20.27 GiB, file-backed lazy mmap (not anonymous RAM, not
      `-ot`), ~8.8 KB/token; its 4.3 % decode cost is random-access latency. A
      file-footprint decision only; last.

## 6. Multi-stream serving

- [ ] **The `-kvu` question, measured not assumed**: 4 arms, `np=4` ×
      `{per-slot, --kv-unified}` × `{repeated prefix, distinct prefixes}` via
      `run.py server` — aggregate t/s, per-stream latency and prefix-hit time are
      three metrics; one t/s number conflates them.
- [ ] **Model choice:** `gemma-4 E4B` (QAT Q4_K_XL) is intended for multi-stream;
      verify it loads in this tree before planning. Q4_K is covered by `_fq`
      stage 2; `#34122` (producer-side q8_1) is a no-op on Qwen4 but real on
      gemma4 — candidate once a serving model is fixed.
- [ ] **`--fit` is dead in practice, twice over** (trigger: multi-slot serving):
      (a) it aborts whenever `-ot` is set (serving passes
      `-ot per_layer_token_embd=CPU`), so contexts are hand-tuned, not fitted;
      (b) on UMA `hipMemGetInfo` reports 22.35 GiB free while most is in use;
      fix = honour `-ot` in the fit pass and read `mem_info_gtt_used` in sysfs.

## 7. Harness and tooling

- [ ] **Perplexity tool: stream the log-softmax per batch instead of buffering
      the window.** `tools/perplexity/perplexity.cpp` accumulates f32 logits for
      the last half of the window when `num_batches > 1` (`n_ctx > n_batch`):
      `n_ctx/2 * n_vocab * 4` = 6.1 GiB at 12,288 ctx on Qwen4; moving
      `process_logits` inside the batch loop cuts it to `n_batch/2 * n_vocab * 4`
      (~1 GiB) and lifts the full-vocab context cap (also needed for a true 12K
      decode-path full-vocab KLD). Tool-only, ~50–80 lines, must leave PPL
      bit-identical; upstreamable.

## 8. Upstreamables — one `pr/<name>` branch each

- [ ] **Prepare `_fq` first** (self-contained, largest decode win): strix credit,
      compile-time/shipped-stage gate instead of the 0/1/2/3 env matrix,
      current-base gate-on decode-shaped KLD/PPL + gfx1151 datapoint.
- [ ] **A1**: open only after `#32741` lands for RDNA3.5; needs the `61-virtual`
      float-sibling compile check, gate dropped/made compile-time, decode-shaped
      PPL/KLD, check `#30792` overlap.
- [ ] **GDN chunk**: strix credit + reconcile with upstream's existing chunked
      GDN gates (≥2048, skips `n_head == 4`); KLD shape `--chunks 1 --ub 512`.
- [ ] **After those**: isolate/re-measure `dsv4-hc-post`; `gdn-nofuse` needs a
      second AMD part; decode-tile asks the `#32741` author and re-measures after
      `#31234`. Do not open over `sparse-prefill` (f0ld's gist/issue) or `#32741`
      (author's PR). Full assessment: `results/UPSTREAMABILITY-PLAN-2026-12-15.md`.

## 9. Closed — do not re-propose without new evidence

- **Main-model re-quant** (owner decision, §5): value-changing, no equivalence.
- **iter15 / prefill at `-ub 512`**: cap-J16 gate lost the both-orders e2e
  accept; wide row below the bar; coalesced IQ4_XS loader 1.78× slower; no
  model-file repack (b)/(c). Evidence `results/TUNING-EVIDENCE-iter15.md`.
- **Concat tile** (`#28303` port): rejected; deleted
  (`results/CONCAT-TILE-2026-12-14.md`).
- **A2 / `_fq` at k=4096**: never implemented (`MMVQ_FQ=4` clamps to 0); sub-bar.
- **MTP speculative decode** and **n-gram speculation**: closed.
- **`#34122` producer-side q8_1 on Qwen4**: no-op; tracked upstream (gemma4 is
  the open case, §6).
- **GDN chunk prologue fusion**, **norm+scalar folding**: under the bar.
- **`GGML_HIP_NO_MMQ_WMMA`**: wash; WMMA is compiled in and not the lever.
- **ROCm rebuild**: 95 % of prefill/closing time is our kernels compiled by
  clang; no lever there, hipBLASLt is the env A/B in §3.
- **Zest as an adoptable plugin**: b12109-pinned/Vulkan-only; reference only
  (§11).

## 10. Benchmarks

- [ ] Once §6 exists: **one `-np` aggregate row** via `run.py server` (entry
      exists; no server-mode measurements yet).

## 11. NPU offload (XDNA) — reference only, queued

- [ ] **Probe:** XRT bring-up on this host (amdxdna present, XRT absent, memlock
      8 MB) → build reference plugin against our headers or pin b12109 → paired
      Vulkan+NPU prefill vs Vulkan on Qwen4 (`-ub 2048`, `ZEST_MAX_COPY_GB`
      1/2/4, `ZEST_TRACE=1`) → KLD drift cross-backend (owner 2026-12-15: backend
      changes inherently move KLD; judge against the same-config baseline, not
      the 0.000000 same-binary gate). Not adoptable as-is; our own XDNA path
      would be the target (shared buffer + on-NPU unpack for zero weight
      duplication). Assessment, roofline, formats, probe details and kill
      criteria: `results/NPU-ZEST-REFERENCE-2026-12-15.md`.
