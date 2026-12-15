# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this
file holds open work and blockers only. Delete an item when it is done.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

Priority order: the **current tasks** at the top come first. Backlog sections
keep their stable numbers for older references (task 1 llama-swap closed
2026-12-15 and its section was removed; old `§1`/`§3`/`§4` were folded into
current tasks 1–2; task 0 library knobs closed null in iter17, old `§2` is
retired, `§9` is now prefill attention — see `bench/docs/HISTORY.md`).

## Current tasks — priority order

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

### 9. Prefill attention (pp2048 0→16K cliff)

- [ ] **Delay/retune sparse tile selection on RDNA3.5 prefill.** Profile
      `bench/results/PP2048-0-16K-PROFILE-2026-12-15.md`: at `pp2048@d16384`
      flash_attn is 411 ms/ub (36 ms at d0; ~78 % of the +480 ms slowdown).
      At `n_kv≈10752` `fattn.cu:1105-1125` / RDNA3 heuristic
      `fattn.cu:387-396` flips from dense `flash_attn_ext_f16` (181 ms/ub at
      10240) to sparse `flash_attn_tile` + combine + mask→indices (391 ms/ub),
      then plateaus 405–412 ms through 20K. Dense extrapolates to ~310 ms/ub
      at 16K; hypothesis: delay sparse tile on RDNA3.5 prefill until its real
      break-even could recover ~5–6 % e2e at 16K (not remove intrinsic dense
      scaling) with no 64K regression. Needs planner/prior-art check before
      implementation, then paired 16K + 64K e2e/traces; no code change yet.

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
