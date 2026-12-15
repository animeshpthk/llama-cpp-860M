# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this
file holds open work and blockers only. Delete an item when it is done.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

Priority order: the **current tasks** at the top come first. Backlog sections
keep their stable numbers for older references (old `§1`/`§3`/`§4` were folded
into current tasks 1–2; task 0 library knobs closed null in iter17, old `§2` is
retired, `§9` is unused — see `bench/docs/HISTORY.md`).

## Current tasks — priority order

### 1. Get our build working with llama-swap

Done 2026-12-15: HIP crash root cause fixed (`TEMP` env collision; config uses
`SAMPLING_TEMP`, wrapper `unset TEMP`), all 10 profiles text smoke 200, and
image requests work via llama-swap on HIP. Evidence:
`bench/results/LLAMA-SWAP-HIP-2026-12-15.md`.

- [ ] **Long context works on HIP:** profiles load/serve on HIP at
      `QwenAgentLong` (`-c 225280`, `-ub 256`, q8_0 KV) and `GrootChat` (`-c
      262144`, bf16 KV) — already smoke-tested with a short prompt. Still run
      one prompt near 200K and decode a few tokens under `MemoryMax=27G` with
      sysfs GTT headroom, and record maximum viable context + exact flags. No
      timing matrix needed at this size.
- [ ] **`--fit` smoke, testing and root-cause analysis (long context):** run
      the long-context profiles with `--fit on` (wrapper currently forces it off
      on ROCm) and capture fit logs, projected-vs-actual GTT, abort/skip
      behavior. RCA the UMA `hipMemGetInfo` over-report (22.35 GiB "free" while
      in use), the `-ot` `tensor_buft_overrides` abort, fit-target and
      mmproj/spec-draft extra-context accounting; compare with sysfs
      `mem_info_gtt_used`. Decide whether the fix is in the fit pass or
      hand-sized flags, and record the evidence.

### 2. Multimodal optimizations (mmproj, formerly §4)

- [ ] **D=72 → tile attention.** Tile kernel has a D=72 F16 instance
      (`fattn-tile.cu:129`) but the selector sends 40/72 to vec (`fattn.cu:863`);
      vision towers are far below peak. Selector change, not a new kernel.
- [ ] **bf16-native encoder.** `mtmd-graph.cpp:355` builds the graph in F32 while
      the checkpoint is BF16. Perturbs values — gate on greedy token equality
      over a fixed image set, not faith.
- [ ] **Image-token prefill**: split the mask-vs-batch-size gap between the 2D
      non-causal mask and the 1024-vs-2048 batch size. One arm.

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
