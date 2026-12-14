# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

_State 2026-12-15: iter14 (decode A1) **measured** — +2.1 % at 8K, +1.2 % at 16K
and 64K, 18/18 estimates non-negative; accepted on consistency + work removed +
memory (AGENTS rule 11), with the trace/numerics/GTT chain still running. **Decode
is capping out**; next is **prefill (iter15)**, then multi-stream serving.
Benchmarks deferred (§10)._

## 0. Shipped

`_fq` as patch 8 (`fb7c8e979`, `patches/hip-mmvq-fq-rdna35.patch`, `no-pr`,
`GGML_CUDA_MMVQ_FQ=2`): decode +9.9 / +10.6 / +8.0 % at 8K/16K/64K, bit-exact,
prefill null. Series is 8 patches on upstream `467be7e230`; details in
`bench/docs/STACK.md` and `HISTORY.md`.

Pending as patch 9: **A1** (`GGML_CUDA_FA_SPARSE_QUANT_KV`) — see §1.

## 1. Decode — capping out

16K is 44.9 ms/token against a ~33–36 ms byte floor. The block ledger
(`TUNING-EVIDENCE-iter14-step0.md`): **matvec 36.83 ms (82 %) at 92 GB/s = 90 % of
the 102 measured**, non-matvec 8.1 ms. Every matvec is depth-flat (ratio 1.00
8K→16K), so there is no locality win to chase: 1 MB of L2 against 3.4 GB/token.

- [x] **A1 — q8_0 K/V read in the sparse tile.** Reviewed, accepted, **matrix
      done**: 36/36 arms, 3 order-reversed rounds, 8K/16K/64K, 2 single-axis
      pairings.

      | depth | range over 6 estimates | pooled | non-negative |
      |---|---:|---:|---:|
      | 8K | +1.37 … +3.24 % | **+2.09 %** | 6/6 |
      | 16K | −0.50 … +2.28 % | **+1.17 %** | 5/6 |
      | 64K | +0.00 … +2.47 % | **+1.18 %** | 6/6 |

      The shipped-configuration pairing never went negative at any depth. The
      `_fq` control reproduced at **+8.5…9.6 %** in every round, which is what
      certifies the session. The effect does **not** grow with depth, so nothing
      here looks like scratch pressure.

      **Decision (owner, 2026-12-15): keep and ship.** Consistent up, strictly
      removes work (20 conversions + 40 launches per token), and by AGENTS rule 11
      a bit-exact patch returning **≥100 MB** of GTT is worth carrying on its own.
      Still owed before the verdict is written: the trace pair
      (`dequantize_block_q8_0_f16` **absent**, not reduced), `ppl --ub 1 --ctx
      12288` in full digits (this, not `4536/4536`, is the bit-exactness
      evidence), and the 128K off/on pair with 1 Hz `mem_info_gtt_used` — which
      decides whether the freed scratch is one buffer (~134 MB, still worth it) or
      all ten sparse layers (~1.34 GB).
- [ ] **After A1 there is no ≥2 % decode kernel item left.** The survivors are
      sub-bar and recorded, not shipped: `_fq` at k=4096 (ceiling 0.3–1.0 %; **A2
      was never implemented** — `MMVQ_FQ=4` clamps to stage 0), norm-in-matvec
      (0.4 ms, killed: iter10 found no eligible norm edge on Qwen4), rope/cpy
      folding (~80 % already upstream).
- [ ] **A1b — the indexer's K gather is F32-only by construction.** Two
      `ggml_get_rows` per attention layer on the q8_0 indexer K cache
      (`llama-memory-hybrid-idx.cpp:587-610`, `qwen4exp.cpp:925-961`); only the
      pooled half scales (`n_pool = ceil(n_kv/kpool)`): 1.07 ms/token at 16K,
      ~4.3 at 64K, i.e. the 8K→16K depth delta is 98 % this. `ggml_get_rows` is
      F32-only by design (`ggml.c:4084`), so the fix is a type-preserving block
      copy (34 B/row instead of 34 read + **512 write**) or a row-index list in
      `lightning_indexer` — **core `ggml`**, own CPU reference. The one
      depth-scaling decode item; needs its own plan.
- [ ] **128K decode exists now** (r=1, two samples): **15.65 / 16.27 t/s**
      (63.9 / 61.5 ms), no OOM, clocks up. Depth growth +7.9 ms (16K→64K) and
      +4.6 ms (64K→128K) — no knee, and the matvec stays flat by subtraction
      (traces cap at 16384). Provisional row for §10.
- [ ] vLLM/SGLang: not a near-term lever (no PyTorch ROCm wheel for gfx1152; FA
      kernels are CDNA-shaped). Revisit only if serving on this box matters more
      than single-stream.

## 2. Prefill — the next iteration (iter15)

`pp2048@16K` = **296.3 t/s** at `-ub 512` (3.375 ms/token), 256.8 at 1024, 241.3
at 2048. Ledger: attention 0.85 (25 %), other matmuls 1.08 (32 %, ~90 % of roof),
**expert matmul 0.48 (14 %, ~30 % of the 5.8 TF ceiling)**, GDN 0.25 (7 %), rest
0.7.

**`-ub` is not at its natural optimum — one config row is in the way.** Bigger
ubatch = the same weight bytes serve more tokens; that *does* happen (the dense
`Q8_0` tile gains 0.123 → 0.092 ms/token, and the rest of the graph gains
0.211 ms/token at 1024). It loses because `IQ4_XS J = 32` costs **+0.470**
ms/token. So `-ub 512` is best *today because of that row*, not because of the
hardware. Real ceilings are `-b` (default 2048, so `-ub` cannot exceed it) and
memory (compute buffer 510 MiB at 512 → 2039 at 4096).

- [ ] **Step 1 (10 min, op-level, no model load): the `J = 32` config row.**
      `MUL_MAT_ID` at ncols 16/32/64 with the 256-thread/I=128 row substituted for
      IQ4_XS. **Target ≥1.8× at ncols 32, no loss at 16; below 1.5× do not carry.**
      Evidence: `results/UBATCH-PENALTY-2026-12-14.md` — 3120 calls at 3.12 ms
      become 1560 at 12.50 ms for the same token count (2× per column), 176 → 248
      VGPRs, no spills.
- [ ] **Prediction to falsify:** with the row fixed, **`-ub 1024` is ~6 % *faster*
      than 512**, not 13 % slower, and `-ub 2048` (64 cols/expert, the same tile
      serving 4× the tokens) may be better still. If it does not come out that
      way, the ladder explanation is wrong and the ubatch work must be re-derived
      before any kernel work.
- [ ] **Then the expert-tile access pattern (§3a)** — 16 rows loaded in one
      coalesced sweep. Recoverable at `-ub 512` is ~+9 % (0.48 → 0.16 ms/token);
      more at larger ubatch. This is the only structurally deficient block.
- [ ] **What is *not* worth it:** the concat (0.083 → 0.112 ms/token, 9.5 % of the
      ubatch gap; perfect fix caps at 1 % — iter13 rejected, tile deleted), and
      `-ub 512` has no other ≥2 % item (`results/CONCAT-TILE-2026-12-14.md`).
- [ ] **Vision-side prefill (only if image throughput matters): image tokens
      prefill at 4.78 ms/token vs 3.38 for text** (209 vs 296 t/s) — ≈1.4 s per
      image, *bigger than the whole ViT attention* (0.78 s) and it is our FA code.
      Unknown split between the 2D non-causal mask and the 1024-vs-2048 batch
      size: one arm (text prefill at ~1024 tokens, with and without a mask)
      settles it.

## 3. Kernel layout and instruction work (math-neutral, no model change)

- [ ] **(a) Expert-tile access pattern** — 16-row expert tile loaded in one
      coalesced sweep (vector loads + LDS staging) instead of strided per-row
      walks. Pure code, bit-identical, so throughput and equality are the gates.
      **This is iter15's second step** (see §2).
- [ ] (b) load-time repack into a blocked layout, and (c) an on-disk tiled format,
      only if (a) proves the layout is binding. (c) is the only one that touches
      the model file and cannot go upstream as-is.
- [ ] **Library knobs** (cheap, no build): rocBLAS/Tensile is 5.1 % of prefill
      kernel time at `-ub 512`. A/B `ROCBLAS_USE_HIPBLASLT=1`,
      `GGML_CUDA_FORCE_CUBLAS=1`, `GPU_MAX_HW_QUEUES`.
- [ ] **Codegen is not the first lever**: hot matvecs show VGPR 16–72, `wg_x = 32`,
      no LDS/scratch — not occupancy-starved. `__launch_bounds__` only after
      tile/access work.

## 4. Vision / mmproj — measured 2026-12-15 (`results/MMPROJ-PROBE-2026-12-15.md`)

On GPU by default and worth it: encode **2050 ms** vs 6617 ms on CPU
(`--no-mmproj-offload`); prefill 209 vs 102 t/s. Encode is **2.0 ms/image token**
and the model floor is **1024 tokens** (cap 2116 by default). `-ub 4096` is
unusable on this box (clamped to 2048 by `-b`; compute buffer 510 → 2039 MiB, then
the 861 MiB mmproj allocation OOMs).

- [ ] **Encoder is at 12 % of its own roofline**: ~1.01 TFLOP per image ⇒ ~233 ms
      floor at the measured 4.34 TF, vs **1962 ms** measured. Composition: ViT
      attention `flash_attn_ext_f16<72,72,64,1>` 780 ms (40 %), rocBLAS `Cijk_*`
      489 (25 %), conv-as-`k_bin_bcast op_add` 205 (10.5 %), `rope_vision` 156
      (8 %), **f32→bf16 narrowing 133 (6.8 %)**, gelu 77, norm 30.
- [ ] **D=72 → tile attention.** The tile kernel *has* a D=72 F16/F16 instance
      (`fattn-tile.cu:129`), but the selector sends 40/72 to `NONE`→vec
      (`fattn.cu:863`, MMA needs `DKQ % 16 == 0`) and TILE on HIP is sparse-only.
      A selector change (dense, masked, `ncols2 = 1`) is the cheapest real win:
      attention is at ~3 % of peak. Risk: that D=72 config may be untuned, and the
      2D mask walk could eat the gain.
- [ ] **bf16-native graph** (`mtmd-graph.cpp:355` builds F32 while the checkpoint
      is BF16, so every `mul_mat` narrows): saves the 133 ms conversions plus
      ~half of rope/gelu/norm ≈ **250 ms**. Not free numerically — the GEMMs
      already narrow to bf16, so the delta is the f32 intermediates (residuals,
      norms). Gate: greedy token equality on a fixed image set + embedding cosine,
      not an assumption.
- [ ] The mmproj file itself (0.9–1.2 GB BF16 accessory) is a **separate** decision
      from the main-model re-quant: upstream-supported, low blast radius.
- [ ] **Video is supported** (`MTMD_VIDEO=ON`, ffmpeg 9.0.3): `--video`,
      `--video-fps` (default 4.0), `--video-timestamp-interval` (5000 ms). At
      1024 tokens/frame the defaults need a 40k-token context for a 10 s clip —
      **capacity-bound on this box, not kernel-bound.**

## 5. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-15).**
      A lower bpw changes every weight, so no equivalence proof exists — and
      "prove mathematical equivalence" is the stated bar. Re-open only as a
      *separate* GGUF with a documented trade, never as a tuning patch. The only
      model-side work that survives the bar is **same-bits relayout**, which is
      provably identical (memcmp) — see §3(b).
- [ ] **Engram**: 20.27 GiB, file-backed lazy mmap (not anonymous RAM, not `-ot`),
      ~8.8 KB/token ⇒ its 4.3 % decode cost is random-access latency. A file
      footprint decision only; last.

## 6. Multi-stream serving — after prefill

All published numbers are single-stream latency. With `-np N` one decode step
reads the weights once for N tokens, so *aggregate* throughput should scale ~N×
while per-stream latency stays ~45 ms; KV is ~364 MB/slot at 16K (≈5 slots in the
~3.2 GB left after 19.1 GB of weights), and the crossover to compute-bound is
around N = 8 (the `n=8` op case is 1.19 TF).

- [ ] **Needs a server-mode harness entry first** (§7) — nothing in `bench/`
      measures aggregate throughput today.
- [ ] **The `-kvu` question, measured not assumed**: 4 arms, `np=4` ×
      `{per-slot, --kv-unified}` × `{repeated prefix, distinct prefixes}` —
      aggregate t/s, per-stream latency and prefix-hit time are three different
      metrics and one t/s number conflates them.
- [ ] **Same enabler as §2**: batching raises columns/expert on its own, which is
      exactly where the `J = 32` row is bad — so a serving rollout today pushes
      prefill onto the worst config. Fixing the row is a prerequisite, not a
      parallel job.
- [ ] Model choice: `gemma-4 E4B` (QAT Q4_K_XL) is the intended multi-stream model.
      Q4_K is dp4a-eligible and `_fq` stage 2 already covers it; **#34122
      (producer-side q8_1) is a no-op on Qwen4 but real on gemma4** (+2.7–6.1 % in
      prior art) — a candidate once a serving model is fixed. Verify the E4B GGUF
      loads in this tree before planning anything.

- [ ] **`--fit` is dead in practice, twice over.** (a) It aborts whenever a tensor
      override is set: the serving configs pass `-ot per_layer_token_embd=CPU`, and
      every Qwen log carries `W common_fit_params: failed to fit params to free
      device memory: model_params::tensor_buft_overrides already set by user,
      abort` — so the 176K / 225K contexts are *literal*, hand-tuned to fit, not
      fitted. (b) On this APU it would be wrong anyway: `hipMemGetInfo` reports
      22.35 GiB free while >21 is in use (AGENTS rule 2), so the honest source is
      `mem_info_gtt_used` in sysfs. Fix = honour `-ot` in the fit pass and read GTT
      on UMA. **Trigger: multi-slot serving** — N slots cannot be hand-sized.

## 7. Harness and tooling

- [ ] **Server-mode entry** (`-np`, `--cache-reuse`, `-kvu`): the prerequisite for
      §6.
- [ ] **Vision entry** (`mmproj.py`): import `run.py`'s `package_busy()`/PACKAGE_HOGS
      so the one-owner rule is enforced in code, not by instruction — the ad-hoc
      `llama-mtmd-cli` path bypasses it (a real overlap happened on 2026-12-15).
- [ ] `run.py p` on models without an indexer exits 0 with a header-only trace;
      fail loudly or fall back to gap binning.
- [ ] `-r` default of 5 for suite arms (3 for `b`, 5 for `suite`).

## 8. Upstreamables — one `pr/<name>` branch each

| patch | class | action |
|---|---|---|
| `vulkan-fa-kv-dequant-transpose` | Vulkan-generic | #34371 open, **CLEAN / APPROVED**, 32 CI green; waiting on a maintainer. Do not push or comment. |
| `hip-fa-sparse-quant-kv` (A1) | CUDA/HIP-generic | the combination #31234 left out ("sparse stays FP16 only") and #33682 did only for MMA. Ports `fe1563f36` + the sparse branch; needs a compile-only `61-virtual` check for the float sibling first, and the env gate dropped or made compile-time. |
| `sparse-prefill` | Vulkan-generic gate | f0ld's gist on issue #33836; do not open over it. |
| `hip-sparse-tile-rdna` | RDNA2/3/4 | tracked as #32741. |
| `hip-gdn-chunk-rdna35` | RDNA3.5 | PR-able (upstream chunked MMA needs ≥2048 tokens and skips `n_head == 4`). |
| `hip-mmvq-fq-rdna35` | RDNA3.5 | local port of strix's `_fq`; propose only after a full-suite run. |

## 9. Closed — do not re-propose without new evidence

- **Main-model re-quant** (owner decision, §5): value-changing, no equivalence.
- **Concat tile (#28303 port)**: −1.4…−5.9 % at 512, −9.0 % at 1024; admits 1 of 31
  calls; tile 1.7× not 3×. Deleted (`CONCAT-TILE-2026-12-14.md`).
- **A2 / `_fq` at k=4096**: never implemented (`MMVQ_FQ=4` clamps to 0); ceiling
  0.3–1.0 %, sub-bar. Recorded as not built, not as a null.
- **MTP speculative decode** (`926afc576`) and **n-gram speculation**: closed.
- **#34122 producer-side q8_1**: no-op on Qwen4; tracked upstream.
- **§2a GDN chunk prologue fusion** (−1.6 %), **§2b norm+scalar folding** (+1.4 %
  ceiling): under the bar.
- **`GGML_HIP_NO_MMQ_WMMA`**: wash; WMMA is compiled in and not the lever.
- **`-ub` as a free win**: 512 is best today **because of the `J = 32` row** (§2),
  not because the hardware says so.
- **ROCm itself**: 95 % of prefill/closing time is our kernels compiled by clang;
  rebuilding ROCm has no lever, and hipBLASLt is one env A/B.

## 10. Benchmarks — deferred (bottom on purpose)

- [ ] **Do not re-run the suite yet.** Refresh at a good stopping point (after the
      next tag), then update `BENCHMARKS.md`, the README headline and the HANDOFF
      table in the same session (AGENTS rule 9).
- [ ] Include: decode 8K/16K/64K stock vs project, the **128K decode row**
      (probe exists: 15.65/16.27 t/s r=1), prefill at 0/16K/64K/128K, and — once
      §6 exists — one `-np` aggregate row.
