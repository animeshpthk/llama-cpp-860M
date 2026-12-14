# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

_State 2026-12-14: `_fq` is shipped as patch 8 (`fb7c8e979`); iter13 (concat tile)
was rejected and deleted — prefill at `-ub 512` has no remaining ≥2 % item; **iter14
(decode stack, §1) — A1 reviewed and accepted, perf matrix next** — two decode traces before any code, because the
K/V-conversion cost the plan rests on is attributed three ways in our documents; benchmarks deliberately deferred._

## 0. `_fq` shipped (2026-12-14)

`fb7c8e979`, `patches/hip-mmvq-fq-rdna35.patch`, manifest row `no-pr`, stage 2
(`GGML_CUDA_MMVQ_FQ=2`). Decode +9.9 / +10.6 / +8.0 % at 8K/16K/64K, bit-exact,
prefill null. Details in `bench/docs/STACK.md` §8 and `HISTORY.md`. Benchmarks
refresh (bottom of this file) still owes the full-suite rows.

## 1. Decode — the stack, measured as one unit with leave-one-out

After `_fq`, a 16K token is 44.9 ms against a ~33–36 ms byte floor (≈3.4 GB/token
at 88–100 GB/s). Remaining items are each 1–4 %, i.e. at the noise floor
individually. Method: one binary, all gates on, **one leave-one-out arm per
candidate** (N+1 arms), 3 order-reversed rounds, keep only if the marginal effect
is ≥ 2× the paired sd with a stable sign; KLD per numeric change.

- [ ] **`_fq` at k = 4096** (currently declined by the `ne10 > 2048` rule). Stage 1
      showing *zero* gain says the big Q8_0 attention calls are exactly the
      declined ones. ~+2–3 %, bit-exact, one-line threshold test.
- [ ] **KV read natively in the *tile* kernel.** `fattn-tile.cu:73-74` is
      f16/f16-only and falls back to converting K/V (`dequantize_block_q8_0_f16`
      ≈1.07 ms/token at 16K), while `fattn-vec.cuh` already instantiates **Q4_0
      and Q8_0** for both K and V with on-the-fly dequant. Port those
      instantiations to the tile path. q8_0 is quality-neutral; q4_0 halves bytes
      again and is a **separate arm with its own gate: our q4_0 vs stock q4_0**
      (never q4_0 vs q8_0 — AGENTS rule 1: the KV type is part of the config, and
      the 0.0307 q8->q4 row is context, not a gate). This is the item that
      *improves with depth*.
- [ ] **Norm into the matvec prologue** (strix `mmvq_kq_group_rms_norm_ok`):
      0.4 ms/token of norm + ~100 launches. ~+1.3 %.
- [ ] **rope/cpy/`k_bin_bcast` into consumers**: ~+1–2 %.
- [ ] **A1b — the indexer's K gather is F32-only by construction.** Two
      `ggml_get_rows` per attention layer on the q8_0 indexer K cache
      (`llama-memory-hybrid-idx.cpp:587-610`, `qwen4exp.cpp:925-961`); only the
      pooled half scales with depth (`n_pool = ceil(n_kv/kpool)`), 1.07 ms/token
      at 16K → ~4.3 at 64K. `ggml_get_rows` is F32-only by design
      (`ggml.c:4084-4088`), so the fix is a type-preserving block-copy gather
      (34 B/row vs 34 read + 512 write) or a row-index list in
      `lightning_indexer` — core `ggml`, own CPU reference. The depth-scaling
      item on the decode side.
- [ ] **Multi-slot throughput is untested, and it is a different question.** All
      numbers above are single-stream latency. With `llama-server -np N`, one
      decode step reads the weights once for N tokens, so *aggregate* throughput
      should scale ~N× while per-stream latency stays ~45 ms. Cost is KV only:
      ~22 KB/token/slot (41 layers x 2 KV heads x 128 x 2 x 1.06 B), i.e. 182 MB
      per 8K slot, 364 MB per 16K slot; with ~19.1 GB of weights in a 22.35 GiB
      pool that is ~10 slots at 8K or ~5 at 16K. Crossover to compute-bound is
      around N = 4-8 (the `n=8` op case is 1.19 TF). Needs a server-mode
      benchmark, which the harness does not have yet (see §5).
- [ ] vLLM/SGLang: not a near-term lever. Both need PyTorch built for ROCm with
      `PYTORCH_ROCM_ARCH=gfx1152` (no official wheel) and their FA kernels target
      CDNA, not RDNA3.5. Revisit only if serving throughput on *this* box ever
      matters more than single-stream.

- [ ] Measurement note: HIP graphs **are** replaying (no "disabling CUDA graphs"
      line; on 20.51 vs off 20.31), so the residual per-launch gap is GPU-side and
      only kernel-count reduction helps.

## 2. Prefill — what is actually left (iter13 closed, negative)

`pp2048@16K` on the shipped 8-patch binary: **296.3 t/s** at `-ub 512`, 256.8 at
1024 (−13.3 %), 241.3 at 2048 (−18.6 %). Per-token 3.408 → 3.712 ms at 1024.

**The concat was not the problem, and the tile is deleted.**
`results/CONCAT-TILE-2026-12-14.md` has the evidence: PR #28303's tile is 1.7×
on the one call per ubatch it admits (not 3×), even perfect coverage caps at
**1.0 %** of `-ub 512`, and at `-ub 1024` it makes the 30 remaining old-path
copies 4.8× slower, for **−9.0 %** e2e. The old attribution (concat = 57 % of the
penalty) came from the pre-`_fq` trace and does not reproduce: the copy is
0.083 → 0.112 ms/token, **9.5 %** of the +0.304 ms/token gap.

- [ ] **`-ub 512` has no remaining ≥2 % prefill item in the trace.** The largest
      line is the dense MoE tile, which already improves per token with ubatch;
      concat 2.4 %; attention/GDN/norm/quantize flat. Treat "prefill is done at
      `-ub 512`" as the current position until a new profile says otherwise.
- [ ] **IQ4_XS `J = 32` is the whole ubatch penalty** (why, with the call counts:
      `results/UBATCH-PENALTY-2026-12-14.md` — 3120 calls at 3.12 ms become
      1560 at 12.50 ms, i.e. 2× the time per column for the same work, at
      176 → 248 VGPRs with no spills; the rest of the graph *gains* 0.211
      ms/token) (0.475 → 0.945 ms/token,
      +155 % of the net gap). It is iter13's Change B: a config row giving
      `J = 32` the 256-thread/I = 128 tile instead of the 128-thread/I = 64 one,
      or capping `J` at 16 for IQ4_XS. Op-level only, target ≥1.8× at
      `ncols = 32` with no loss at 16. **It cannot move the shipped `-ub 512`
      number**, so it is only worth doing if larger ubatches are ever wanted —
      and raising ub is worth 13-19 % today, so the ceiling is a *recovery*, not
      a gain.
- [ ] Eliminating the concat (conv reads state + x with an offset) has a **1.0 %**
      ceiling at `-ub 512` and a §2a failure precedent: not worth the interface
      change. Do not re-propose without a new profile.

## 3. Kernel layout and instruction work (math-neutral, no model change)

These reorder or re-address the same values; the output stays bit-identical, so
throughput and an equality check are the gates, not KLD.

- [ ] **Expert-tile layout — three different things, all math-neutral** (the same
      values, reordered; the output stays bit-identical, so KLD is not the gate,
      throughput is):
      - **(a) kernel access pattern.** Have the matmul load a 16-row expert tile
        in one coalesced sweep (vector loads + LDS staging) instead of strided
        per-row walks. Pure code, no format change, bit-identical. **Try this
        first** — it is instruction work, exactly as it sounds.
      - **(b) load-time repack** into a blocked layout (the pattern `repack.cpp`
        uses on CPU). Still no new file, but costs load time and, unless done
        in place, RAM for the copy.
      - **(c) on-disk tiled format** (quantizer + new ggml type) only if (a) and
        (b) show the layout is the binding constraint. This is the only one that
        touches the model file, and the only one that cannot go upstream as-is.

- [ ] **Library / runtime knobs** (cheap, no build; the share is small but real):
      rocBLAS/Tensile (`Cijk_*`) is **5.1 %** of prefill kernel time at `-ub 512`
      (3053 of 59 361 ms, 5600 kernels) and 4.5 % at 1024. A/B
      `ROCBLAS_USE_HIPBLASLT=1` (the tree's own `mmq.cu:472` comment notes
      rocBLAS/Tensile performs poorly and hipBLASLt better on CDNA3) and
      `GGML_CUDA_FORCE_CUBLAS=1` (does the library beat our kernels at the dense
      f32 shapes?). Also `GPU_MAX_HW_QUEUES` for submission.
- [ ] **Codegen is not the first lever**: the hot decode matvecs already show
      VGPR 16–72, `wg_x = 32`, no LDS and no scratch in the traces (e.g.
      `mul_mat_vec_q<Q8_0>` 16 VGPR, `_fq<8,16>` 40, `kq_wide<Q14>` 72), i.e. not
      occupancy-starved. Try `__launch_bounds__` only after the tile/access work,
      and read VGPR/LDS from the trace to check the effect.

## 4. Model experiments (they change the file, and they multiply with the kernels)

- [ ] **Dense re-quant to ~4.5 bpw**, experts and engram untouched. Decode time is
      linear in bpw (measured: 79 µs per bit-per-weight, R² 0.998), and the dense
      set is ~2.7 GiB/token, so ~**+20–25 % decode**. Grade KLD against the
      shipped file's logits with the repo anchors: 0 (`-0.000009` control),
      0.0114 (re-batching), 0.030 (q8→q4 KV). `llama-quantize` with tensor
      overrides; needs its own window (it is CPU-heavy and now blocked by the
      package guard during measurements).
- [ ] **Engram**: 20.27 GiB, `[128 × 160 M]`, file-backed via mmap (not RAM),
      ~8.8 KB/token demand ⇒ its ~4.3 % decode cost is random-access latency, not
      bandwidth. Q4_K (~10.7 GiB) or **bf16 (~38 GiB, affordable in bandwidth)** is
      a disk-footprint / page-cache decision only. Do it last; no speed argument.
- [ ] **mmproj (vision projector): measured 2026-12-15, `results/MMPROJ-PROBE-2026-12-15.md`.**
      On GPU by default, and offload is worth it: encode 2050 ms (GPU) vs 6617 ms
      (CPU, `--no-mmproj-offload`), prefill 209 vs 102 t/s. The encode is
      **2.0 ms per image token** and the model's floor is **1024 tokens**
      (`Qwen-VL models require at minimum 1024 image tokens`; default cap 2116).
      Composition of the 1962 ms vision window: ViT attention
      `flash_attn_ext_f16<72,72,64,1>` 780 ms (40 %), rocBLAS `Cijk_*` 489 ms
      (25 %), conv-as-`k_bin_bcast op_add` 205 ms (10.5 %), `rope_vision` 156 ms
      (8 %), **bf16↔f32 convert 133 ms (6.8 %)**, gelu 77, norm 30. No
      `mul_mat_q`/`mul_mat_vec_q` anywhere — dense f16/bf16 only.
      **`-ub 4096` is not available on this box**: `-b 2048` clamps it, the main
      compute buffer goes 510 → 2039 MiB, and the 861 MiB mmproj allocation then
      fails (`cudaMalloc failed: out of memory`), i.e. weights + KV + compute +
      mmproj already sit at the edge of the 22.35 GiB pool. Any "raise the image
      token budget" plan has to free memory first.
- [ ] mmproj lever, if it is ever worth optimising: the three removable shares are
      the conv-as-bcast-add (10.5 %), `rope_vision` (8 %) and the bf16→f32
      conversion (6.8 %) — each ~100-200 ms per image, i.e. below the bar for a
      single image but real for a video/multi-image workload. Quantising the
      mmproj file itself is the other lever and is **not** the main-model re-quant
      decision (separate 0.9-1.2 GB accessory, upstream-supported).

## 5. Harness and tooling

- [ ] `run.py p` on models without an indexer exits 0 and writes a header-only
      trace (`trace_bins.py` cannot cut bins; hit on gemma4/qwen35moe). Make it
      fail loudly or fall back to gap-based binning.
- [ ] `run.py op --test` and `--ub` on `b`/`p` and the package guard are in; keep
      them exercised.
- [ ] Consider a `-r` default of 5 for the suite arms (currently 3 for `b`,
      5 for `suite`), so single arms stop needing the flag.

## 6. Upstreamables — one `pr/<name>` branch each

| patch | class | action |
|---|---|---|
| `vulkan-fa-kv-dequant-transpose` | Vulkan-generic | #34371 open; do not push or comment. |
| native q8_0/q4_0 in the tile FA kernel | CUDA/HIP-generic | gate each KV type against the same KV type on the reference build. |
| `sparse-prefill` | Vulkan-generic gate | PR-able as a host gate (issue #33836). |
| `hip-sparse-tile-rdna` | RDNA2/3/4 | tracked as #32741. |
| `hip-gdn-chunk-rdna35` | RDNA3.5 | PR-able (upstream chunked MMA needs ≥2048 tokens and skips `n_head == 4`). |
| `hip-mmvq-fq-rdna35` (new) | RDNA3.5 | local port of strix's `_fq`; propose only after it ships and gates here. |
| native q8_0/q4_0 in the **tile** FA kernel | CUDA/HIP-generic | the tile kernel being f16-only is a general gap; candidate after §1. |

## 7. Closed this session — do not re-propose without new evidence

- **MTP speculative decode**: cheap in memory (draft context is the MTP block
  alone, ~9 MB at 16K; head is 8.7 MB), but the draft context reserves its own
  `n_ctx`, acceptance collapses at depth, and creative text can *lose* t/s.
  Closed on cost/benefit (`926afc576`).
- **n-gram speculative decode**: not pursued — rarely helps outside highly
  repetitive output.
- **#34122 (producer-side q8_1)**: no-op on Qwen4 (no eligible edge), real on
  `gemma4`/`qwen35moe`. Tracked upstream; do not carry (`6708a67a`).
- **§2a GDN chunk prologue fusion**: −1.6 % at 16K (`GDN-CHUNK-FUSION-2026-12-14`).
- **§2b norm + scalar folding**: +1.4 % ceiling, under the bar (`TUNING-PLAN-iter11`).
- **`GGML_HIP_NO_MMQ_WMMA`**: no measurable effect; WMMA is compiled in for
  gfx1152 (`__GFX11__` → `RDNA3`) and is not the lever.
- **`-ub` as a free win**: 512 is the best of 512/1024/2048 today; §2 is the
  reason, not a preference.

## 8. Benchmarks — deferred (bottom on purpose)

- [ ] **Do not re-run the suite yet.** It takes hours and upstream moved today;
      refresh at a good stopping point, then update `BENCHMARKS.md` rows, the
      README headline and the HANDOFF published table in the same session
      (AGENTS rule 9). Until then the published matrix describes the 7-patch
      binary, and the `_fq` rows above are provisional.
- [ ] When the refresh happens, include: decode at 8K/16K/64K for **stock vs the
      project build** (which now *is* the 8-patch series — no "previous project"
      column), one 128K decode row (currently missing everywhere), and the
      prefill pair at 0/16K/64K/128K to confirm no regression.
