# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `bench/docs/HISTORY.md`,
`bench/HANDOFF.md`, `BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this
file holds open work and blockers only. Delete an item when it is done.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

Sections are numbered in priority order 1–10 (renumbered 2026-12-16); older
docs that cite previous section numbers are historical. Task 1 is the parked
experimental BF16 vision patch awaiting independent quality evidence; task 2 is
the next actionable work.

## Current tasks — priority order

### 1. Multimodal optimizations (mmproj) — experimental patch parked

- [ ] **bf16-native encoder (iter18) — keep experimental, gate default off.**
      Branch `iter18-bf16-mmproj` at `784d22660` (production `0e20ba4dd` +
      `784d22660`, test-only `e1bf075c3`); `MTMD_BF16_GRAPH` default off and
      not in `suite.json`, series, manifest, or upstream. Evidence
      `bench/results/TUNING-EVIDENCE-iter18.md`: exact greedy gate fails on
      4/4 fixed images (off == base exact; on embeddings rel L2 3.64 %, cosine
      0.99934, finite); op/KLD controls pass; cold encode +4.3 % but noisy;
      hot max-clock encode **+2.78 %** (2.62–2.98 % positive both directions)
      with two-image total only ~0.3–0.6 % (e2e bar fails). Official Qwen4
      weights are BF16 but cannot be run here as a reference, and the F32
      baseline is not proven gold standard (upstream #34457); drift may be
      expected BF16 rounding across elementwise ops, not a reference fix.
      **Before dropping or upstreaming:** generate 20–50 PIL synthetic images
      with known ground truth (colors/shapes/counts/text) plus fixed real
      images, run gate off/on at `temp=0`, score task correctness (not text
      equality); drop if not equal/better, or propose upstream with a tolerance
      gate only if evidence justifies the ~2.8 % encode gain. Until then leave
      the gate off.

### 2. Quality infrastructure (next; required for gate-on evidence)

- [ ] **Fix KLD pair env inheritance in `bench/run.py`.** `run_pairs` passes
      only `pair.get("env")` to the test side, not the build env used for the
      saved logits, so a claimed "gates on" KLD table can actually measure
      gates off. Make the test side inherit gate env consistently with the
      reference/config, and verify with a real KLD pair before publishing a
      gate-on table.
- [ ] **Stream log-softmax per batch in `llama-perplexity`.**
      `tools/perplexity/perplexity.cpp` reserves `n_ctx * n_vocab * 4` f32
      logits when `num_batches > 1` and writes only the last half; moving
      `process_logits` inside the batch loop cuts capacity and live logits
      (11.4 GiB at 12,288; 16K OOM), lifts the full-vocab context cap, and
      enables a true 12K decode-path full-vocab KLD. Tool-only; must leave PPL
      bit-identical; upstreamable.

## Backlog — lower priority (priority order)

### 3. Prefill attention (pp2048 0→16K cliff)

- [ ] **RDNA3.5 prefill sparse-tile break-even sweep.** Profile:
      `flash_attn` 36.3→411.1 ms/ub; at `n_kv≈10752` dense
      `flash_attn_ext_f16` (181 ms/ub at 10240) flips to sparse
      `flash_attn_tile` (378.2 tile + ~13–15 combine/mask→indices = 391) and
      plateaus 405–412 through 20K. Dense is only measured to 10.24K — "dense
      better until ~20K" is extrapolation, true break-even unknown. First
      measure dense at **12K/14K/16K/20K** with prefill and decode gates
      separately, then planner/prior-art and paired 16K/64K e2e with
      same-binary control. Helpers are only ~13–15 ms/ub: the threshold is the
      lever, not helper micro-opt. Potential ~5–6 % e2e at 16K if dense wins
      there, with no 64K regression.

### 4. Multi-stream serving

- [ ] **The `-kvu` question, measured not assumed**: 4 arms, `np=4` ×
      `{per-slot, --kvu}` (`run.py server --kvu` forwards `--kv-unified`) ×
      `{repeated prefix, distinct prefixes}` via `run.py server` — aggregate
      t/s, per-stream latency and prefix-hit time are three metrics; one t/s
      number conflates them. Frame as capacity/aggregate/prefix questions;
      launch overhead is already closed (`HIP graphs` default on, ~1 %).
- [ ] **Model choice:** `gemma-4 E4B` (QAT Q4_K_XL) is intended for multi-stream;
      verify it loads in this tree before planning. Q4_K is covered by `_fq`
      stage 2; `#34122` (producer-side q8_1) is a no-op on Qwen4 but real on
      gemma4 — candidate once a serving model is fixed.

### 5. Memory / capacity

- [ ] **128K component breakdown.** Measure compute buffer, HIP pool, KV,
      mmproj weights and scratch at 128K; existing evidence is only partial
      (8K logs, ub512/2048 sizes and long-context totals, not a 128K
      decomposition). Apply AGENTS rule 11: bit-exact + strictly removes work
      + returns **≥100 MB** GTT/VRAM.
- [ ] **HIP `kv_rows` / full F16 mask.** HIP's `fused_kv_rows` probe fails
      (NVIDIA `turing_mma_available` path only), so the fallback materializes a
      full F16 `[n_kv, n_tokens]` mask per layer: ~16.8 MB/layer at 16K,
      67 MB at 64K, **134 MB/layer at 128K prefill ub512**, then compacts it
      with mask→indices. The row-list/group path (`sel_group`,
      `qsa_top_k_rows`) exists but is inert on HIP. Supporting fused
      `kv_rows`/row-list on HIP is potentially the largest scratch saving and
      generic enough to upstream, but it is the riskiest kernel work: planner/
      prior-art and capability validation first. Alternative: fuse
      mask→indices to avoid the full mask allocation.
- [ ] **Free/offload mmproj compute buffer after encoding.** The ROCm mmproj
      compute buffer is 248.10 MiB (+ CPU 24.93 MiB) and lives for the model
      lifetime; there is no release path today. Measure peak/plateau GTT first;
      release/re-reserve may cost per-image warmup or multi-turn images. Rule
      11 applies (≥100 MB).
- [ ] **HIP pool retention.** `GGML_HIP_NO_VMM` defaults ON, so the legacy
      pool caches up to 256 freed buffers until context destruction or
      allocation-failure flush. Compare sysfs GTT against logged buffers
      (`GGML_CUDA_POOL_DEBUG=1`) over the request lifecycle; ties into the 128K
      breakdown.

### 6. Benchmarks

- [ ] **Gate-on KLD table.** Rerun the main KLD table on the current series at
      shapes that actually exercise the decode-only gates (`_fq`, A1 sparse
      quant, A1b), after fixing task 2's runner env inheritance; true 12K
      decode-path full-vocab KLD also needs the streaming log-softmax patch.
- [ ] Once §4 exists: **one `-np` aggregate row** via `run.py server` (entry
      exists; no server-mode measurements yet).

### 7. Harness and tooling (remaining)

- [ ] **Doc-drift check and audit cleanup.** Add `check_docs.py` so README and
      `BENCHMARKS.md` cannot drift; clean observed drifts (TUNING-ROLES A1
      withdrawn memory example, DECODE-BUDGET engram attribution vs iter14
      trace, manifest "453 launches deleted" vs 292/token, old "patch 9"
      references).

### 8. Upstreamables — one `pr/<name>` branch each

- [ ] **Clamping / f16-saturation audit before upstreaming.** PR #34371 added
      the ±65504 clamp in `dequant_transpose.comp`'s shared `store4()` for all
      six transpose KV types, including both layouts and the zero-fill path;
      the merged commit `51071835c` has it and upstream still uses
      `packHalf2x16(clamp(..., ±65504))` in the packed-store version. The GDN
      chunk patch has the NaN-safe `gdnc_f32_to_f16_sat()` helper. This is
      consistent in the new transpose path, but **not repo-wide**: pre-existing
      generic Vulkan dequant/`get_rows_quant` and other f16 casts do not
      systematically clamp, and no dedicated overflow-input regression test was
      added. Before upstreaming remaining patches, audit the f16/f16-scratch
      cast/store paths each patch touches (including shared helpers) for
      overflow/NaN behavior, add overflow tests or document why not applicable,
      and do not claim repo-wide consistency from #34371 alone.
- [ ] **Prepare `_fq` first** (self-contained, largest decode win): strix credit,
      compile-time/shipped-stage gate instead of the 0/1/2/3 env matrix,
      current-base gate-on decode-shaped KLD/PPL + gfx1151 datapoint.
- [ ] **A1**: open only after `#32741` lands for RDNA3.5; needs the `61-virtual`
      float-sibling compile check, gate dropped/made compile-time, decode-shaped
      PPL/KLD, check `#30792` overlap.
- [ ] **A1b (`get-rows-raw-idx-k`)**: accepted locally 2026-12-15 (evidence
      `bench/results/TUNING-EVIDENCE-iter16.md`); new generic `GGML_OP_GET_ROWS_RAW`
      needs a cross-backend story before an upstream PR — queue after `_fq`/A1.
      Optional Vulkan raw-shader stage 2 remains unstarted (needs its own op
      pre-gate).
- [ ] **GDN chunk**: strix credit + reconcile with upstream's existing chunked
      GDN gates (≥2048, skips `n_head == 4`); KLD shape `--chunks 1 --ub 512`.
- [ ] **After those**: isolate/re-measure `dsv4-hc-post`; `gdn-nofuse` needs a
      second AMD part; decode-tile asks the `#32741` author and re-measures after
      `#31234`. Do not open over `sparse-prefill` (f0ld's gist/issue) or `#32741`
      (author's PR). Full assessment: `bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`.

### 9. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-14).**
      Lower bpw changes every weight, so no equivalence proof exists. Re-open
      only as a *separate* GGUF with a documented trade, never as a tuning patch;
      same-bits relayout does not fall under this block.
- [ ] **Engram page-fault diagnostic (low priority).** Lazy file-backed mmap is
      already the base default (`TENSOR_READ_LAZY`, `-lm mmap -lzm on`);
      file-backed reclaimable page cache is not RSS. Measure major/minor page
      faults before any footprint decision; do not quote the old ~1.9 ms/token
      (4.3 %) engram attribution — iter14 trace assigned those kernels to
      indexer K gather and sparse-tile listed rows.

### 10. Misc / look at later — reference only

- [ ] **vLLM/SGLang**: not a near-term lever (no PyTorch ROCm wheel for
      gfx1152; FA kernels are CDNA-shaped). Revisit only if serving on this box
      matters more than single-stream.
- [ ] **Video/audio (mmproj)**: capacity-bound, not kernel-bound; low priority.
- [ ] **NPU offload (XDNA) — queued reference only.** Amdahl at pp2048@16K:
      dense non-expert matmuls are 32 % of the step; 4–6× on that share gives
      **+31–36 % prefill** (infinite NPU +47 %; experts needed for more).
      Caveats: Zest duplicates weights into BFP16 (~5 GB dense subset; IQ4_XS
      falls back to BFP16, experts need ~34 GB 9-bit copies); copies must fit on
      this UMA box without hurting the engram page cache; Zest is **Vulkan-only**
      (cannot sit next to HIP — would require a Vulkan path); zero-copy shared
      allocation unverified; cross-backend KLD is judged against the same-config
      baseline (owner 2026-12-15), not the 0.000000 same-binary gate. Not
      adoptable as-is; queued bring-up: XRT on this host (amdxdna present, XRT
      absent) → reference plugin against our headers or pin b12109 → paired
      Vulkan+NPU prefill vs Vulkan on Qwen4 (`-ub 2048`, `ZEST_MAX_COPY_GB`
      1/2/4, `ZEST_TRACE=1`) → cross-backend KLD drift. Kill criteria and
      details: `bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`.
