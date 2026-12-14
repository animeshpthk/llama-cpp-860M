# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

_State 2026-12-14: iter14 (decode A1) **shipped as patch 9** — +1.1–2.5 % decode,
bit-exact, memory not demonstrated (`FA-SPARSE-QUANT-KV-2026-12-14.md`). Rebase
onto the new upstream is in flight (§Overnight). **Decode is capping out**; next is
**prefill (iter15)**, then multi-stream serving (out of tonight's scope). Benchmarks
deferred (§10)._

## Overnight order (owner, 2026-12-14) — do these in order, then stop

1. **iter14 / A1 — DONE**: shipped as patch 9 (`patches/hip-fa-sparse-quant-kv.patch`),
   verdict `results/FA-SPARSE-QUANT-KV-2026-12-14.md`. +1.1–2.5 % decode, bit-exact,
   memory not demonstrated.
2. **Rebase onto current upstream** (`330962f16d`) — **in flight**: `hip-sparse-tile-rdna`
   conflicts with the upstream FA refactor (`6b6061a68`, #34513 moved ~840 lines out
   of `fattn-common.cuh`), and A1 must shrink because the dense tile-quant commit is
   now upstream. Resolve faithfully, rebuild, re-run `FLASH_ATTN_EXT`/`CONCAT` tests.
   Then **rebuild `llama-upstream-dual` at the same new base** — the refresh compares
   ours vs base and the base has moved a long way (including our merged Vulkan patch).
3. **iter15 prefill**: `J = 32` op-level (10 min) → if ≥1.8×, `-ub 1024` e2e →
   expert-tile access pattern (§3a).
4. **Harness work, before the refresh** (§7): server-mode entry, `mmproj.py` with
   `package_busy()`, the `run.py p` fix for models without an indexer, the `-r` default.
5. **Bench refresh** — full suite, `-r 5`, **on both the rebased fork build and the
   upstream reference build at the same base**, including the **128K decode row**
   (add it to `tg_depths`; ours-hip + upstream-hip at least). Update `BENCHMARKS.md`,
   the README headline and the HANDOFF table in the same session (AGENTS rule 9).
6. **Upstreamability assessment** — a subagent reviews every passed patch and
   produces a plan naming which are worth pushing upstream, why, what each needs
   (gate removed / compile-time, tests, credit), and in what order. Output as a
   results doc; no PRs opened.
7. **Stop.** Leave HANDOFF/CHECKLIST reviewable. No multi-stream work and no
   follow-on benchmark: §6 is open and its bottlenecks are unknown.

Cost note: free models on `opencode` / `openrouter` and Copilot `auto` for
mechanical work (docs, tables, transcription) — TUNING-ROLES "Model assignment";
kernel work, reviews and measurements stay on the default model.

Failure policy: if a measurement fails or a gate refuses, record it verbatim, mark
the arm compromised if another job overlapped, continue with the rest.

## 0. Shipped

Series is **7 patches** (the Vulkan FA KV dequant+transpose merged upstream —
`UPSTREAMED.md`); the **shipped build is the 8-patch `fb7c8e979`**, last patch
`_fq` (+9.9 / +10.6 / +8.0 % decode, bit-exact). Provenance `STACK.md`, numbers
`BENCHMARKS.md`. A1 is pending as patch 9 (§1).

## 1. Decode — capping out

16K is 44.9 ms/token against a ~33–36 ms byte floor. The block ledger
(`TUNING-EVIDENCE-iter14-step0.md`): **matvec 36.83 ms (82 %) at 92 GB/s = 90 % of
the 102 measured**, non-matvec 8.1 ms. Every matvec is depth-flat (ratio 1.00
8K→16K), so there is no locality win to chase: 1 MB of L2 against 3.4 GB/token.

- [x] **A1 — q8_0 K/V read in the sparse tile** (`GGML_CUDA_FA_SPARSE_QUANT_KV`).
      Matrix done: 36 arms, 3 order-reversed rounds, 2 pairings → **+2.1 % at 8K,
      +1.2 % at 16K and 64K**, 18/18 estimates non-negative, `_fq` control
      +8.5…9.6 % every round (the session certificate). Trace accounting per token:
      **−1.086 ms** of conversion, **+0.404 ms** of in-tile dequantisation → the
      0.68 ms net is why it is 1.5 % and not the predicted 2.4 %. Accepted on consistency +
      work removed + memory (AGENTS rule 11). Owed: trace pair
      (`dequantize_block_q8_0_f16` **absent**), `ppl --ub 1` in full digits, and
      the 128K GTT sample. Tables: `results/TUNING-EVIDENCE-iter14.md`.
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

## 4. Vision / mmproj

Measured 2026-12-14; composition, per-lever sizes and the CPU/GPU comparison are in
`results/MMPROJ-PROBE-2026-12-14.md`. Two facts to carry: the encoder runs at
**12 % of its own roofline** (~233 ms floor against 1962 ms measured), and **image-
token prefill costs 4.78 ms/token against 3.38 for text** (209 vs 296 t/s) — bigger
than the entire ViT attention, and it is our FA code.

- [ ] **D=72 → tile attention.** The tile kernel has a D=72 F16 instance
      (`fattn-tile.cu:129`) but the selector sends 40/72 to vec (`fattn.cu:863`),
      so vision towers run at ~3 % of peak. A selector change, not a new kernel.
- [ ] **bf16-native encoder.** `mtmd-graph.cpp:355` builds the graph in F32 while
      the checkpoint is BF16, so every matmul narrows (~250 ms/image). Perturbs
      values — gate on greedy token equality over a fixed image set, not on faith.
- [ ] **Image-token prefill**: split the 4.78 vs 3.38 ms/token gap between the 2D
      non-causal mask and the 1024-vs-2048 batch size. One arm.
- [ ] Video runs (`MTMD_VIDEO=ON`, ffmpeg present) and is capacity-bound, not
      kernel-bound; audio modality is the same cost model. Both low priority.

## 5. Model experiments

- [ ] **Dense re-quant to ~4.5 bpw: BLOCKED by owner decision (2026-12-14).**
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
      `llama-mtmd-cli` path bypasses it (a real overlap happened on 2026-12-14).
- [ ] **Perplexity tool: stream the log-softmax per batch instead of buffering the
      window.** Upstream `tools/perplexity/perplexity.cpp` accumulates f32 logits for
      the last half of the window whenever `num_batches > 1` (`n_ctx > n_batch`):
      `n_ctx/2 * n_vocab * 4` = **6.1 GiB at 12,288 ctx** on Qwen4 (measured 5.8 GiB
      resident, plus a 2x `reserve` of virtual). Moving `process_logits` inside the
      batch loop would cut it to `n_batch/2 * n_vocab * 4` (~1 GiB) and lift the
      full-vocab context cap — the same "streaming/per-batch tool patch" the AGENTS
      KLD note already asks for to make a 16K full-vocab gate possible. Tool-only,
      ~50-80 lines, must leave PPL bit-identical; upstreamable.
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

## 11. NPU offload (XDNA) — separate track, reference only, after the overnight run

**Direction (owner, 2026-12-14):** Zest is a *reference implementation* for tying
the XDNA NPU into our pipeline, **not** something we adopt as-is — its plugin is
pinned to llama.cpp b12109 and plumbed through Vulkan buffers, so it is unusable
with our builds. The NPU is also far more power-efficient than the GPU, so it is
not a package-power contention concern in the 65 W budget (only the add-on's CPU
orchestration threads are; keep that in mind when measuring).

What of it is worth reading / reusing (all permissively licensed):
- `kernels/bfp16_gemm/` (Apache-2.0 + LLVM exceptions): one program serves every
  matrix size; `prebuilt/{bfp16,bfpq}_gemm.xclbin`, design and `aie2p` ker.
- `src/npu/{bfp16_insts,bfpq_insts,bfp16_pack,qtile_pack}.cpp`: instruction-stream
  generation per shape, BFP16 packing, Q4_K-on-NPU kernel (`bfpq`) — about half
  the weight-copy memory but slower.
- `src/ggml-zest.cpp` + `specs/xdna-backend/spec.md`: backend policy (`supports_op`
  whole policy, blocks/norm/rope claiming, row split, memory budget, failure
  hand-back to GPU), and the dispatch/scheduling lessons.
- `src/npu/{xrt_load.cpp,xdna-npu.cpp}` + `vendor/xrt`: XRT load shim and the
  locked-memory / driver checks. Host has the NPU (`/dev/accel0`, `amdxdna` on
  7.3.8; `c3:00.1 Strix/Krackan NPU rev 20`), but **XRT is not installed** and
  `ulimit -l` is 8 MB (needs `memlock unlimited`). Krackan Point is untested by
  the author.
- `tools/bench.py` / `linux-npu-check.sh`: paired measurement shapes.

Why not as-is / what our own integration must solve:
- **In-tree backend or HIP-side integration** instead of an out-of-tree plugin
  pinned to b12109; our measured path is HIP (`ROCm0`), not Vulkan. Buffer
  sharing on APU is the first design question (how the NPU reads/writes our HIP
  tensors without copies: shared host-visible memory vs explicit staging; Zest's
  answer was Vulkan buffer type + async tensor get/set).
- **MoE:** Zest has no `MUL_MAT_ID`, so Qwen4's expert step (14 % of the
  `pp2048@16K` ledger, 0.48 ms/token at `-ub 512`) stays on GPU; the claimable
  dense non-expert matmuls are 32 % (attention 25 %, GDN 7 % stay too). A real
  Qwen4 gain needs either dense-only offload measured first, or an NPU
  grouped-GEMM/`MUL_MAT_ID` path of our own.
- **Numerics:** NPU math is BFP16/quant blocks; Zest measured mean KLD ~0.001–0.010
  dense, 0.005–0.037 MoE vs GPU — fails our routine gate (mean KLD 0.000000 /
  top-p 100 %, resolution 0.0114 / 2.5 %) and is a larger numeric change than the
  requant the owner blocked → opt-in profile with explicit owner sign-off only.
- **Memory:** BFP16 weight copies ~9 bits/weight (~1.1 GB per B params) on top of
  the 19.1 GiB model on a 30 GiB / 22.35 GiB GTT box; budget = free − 4 GB;
  `quant` only helps Q4_K (Qwen4 is IQ4_XS). Need to quantify fit.
- **Batch gate:** claims only ≥ 1024-token chunks, so `-ub 2048` (we ship 512).

Queued probe after the overnight order (not during it): first check whether the
NPU can be brought up at all on this host (XRT install on Fedora/secureblue +
memlock), then an op-level `MUL_MAT`/`MUL_MAT_ID` feasibility and a paired
Vulkan/HIP prefill measurement vs GPU alone, recording layers/weights that fit,
claimed-op share, and KLD drift. Kill criteria: XRT/plugin can't come up, 0
layers fit or OOM, < 2 % prefill gain, or the owner rejects the drift. Do not
wire it into the harness or series before that probe is positive.
