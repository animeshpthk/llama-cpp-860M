# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

_State 2026-12-14: `_fq` is shipped as patch 8 (`fb7c8e979`); iter13 (concat tile,
PR #28303) is the next implementation; benchmarks deliberately deferred._

## Ceilings, as estimated today (16K, this APU)

Arithmetic from the measured components, not forecasts.

**Decode** — 44.9 ms/token now (22.3 t/s), ~3.4 GB/token of weight traffic at the
measured 88–100 GB/s.

| step | ms/token | t/s | basis |
|---|---:|---:|---|
| now (8 patches) | 44.9 | 22.3 | measured |
| + stack (native KV, `_fq`@k4096, norm/cpy fusions) | ~42 | ~24 | −1.1 ms KV, ~1 ms fusions |
| **hard floor, current file** | **~34** | **~29** | 3.4 GB at 100 GB/s, zero overhead |
| + dense re-quant to 4.5 bpw | ~34–36 | ~28–30 | −0.8 GB/token, same overheads |
| hard floor with that file | ~26 | ~38 | 2.6 GB at 100 GB/s |

Decode is a **bytes** problem: today's file cannot exceed ~29 t/s, and the
re-quant is the only thing that moves the floor itself.

**Prefill** — 3.38 ms/token now (295.7 t/s); kernel time 3.21 ms/token split
matmul 1.56 / attention 0.85 / GDN 0.25 / scalar 0.15 / quantize 0.13 / copy 0.09
/ norm 0.09 / other 0.10.

| step | ms/token | t/s | basis |
|---|---:|---:|---|
| now | 3.38 | 296 | measured |
| + concat tile (PR #28303) | ~3.30 | ~305 | concat is 2.9 % at `-ub 512` |
| + MoE tile at the kernel's n=512 rate | ~2.6 | ~385 | matmul 1.56 → ~1.0 (3.2 → 5.77 TFLOPS) |
| + attention/KV trim | ~2.45 | ~410 | native q8_0 in the tile kernel |
| hard compute bound | ~2.1 | ~480 | every matmul at 5.77 TFLOPS |

Prefill is a **MoE-tile** problem: the matmul runs at 3.2 of the kernel's
5.77 TFLOPS because each expert sees 16 rows. 5.77 is a big-matrix number, so
treat it as an upper bound on what our shapes can reach.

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
- [ ] Measurement note: HIP graphs **are** replaying (no "disabling CUDA graphs"
      line; on 20.51 vs off 20.31), so the residual per-launch gap is GPU-side and
      only kernel-count reduction helps.

## 2. Prefill — the ubatch scaling anomaly (iter13, planner in flight)

`pp2048@16K`: 304.7 / 294.7 at `-ub 512`, **227.4 at 1024**, 241.5 at 2048.
Per-token 3.213 → 3.946 ms at 1024, localised to two kernels while the *dense*
MoE tile improves 25 %/token:

- [ ] `concat_non_cont<uint, 0>` (conv-state concat): 40.7 → **510.9 ms/ub** for
      2× rows (5.5× per token). Fix by not materialising the concat, if the
      chunked-prefill equality can be preserved (the §2a history is the warning).
- [ ] `mul_mat_q<IQ4_XS, 16>` → `<IQ4_XS, 32>`: 236 → **923 ms/ub** for 2× rows.
      A tile/config problem in `get_config_rdna3_5`, not a new kernel.
- [ ] Goal: make `-ub 1024/2048` a net win — that is the weight reuse the MoE
      wants (dense tile already shows −25 %/token at 2× ub). If both are fixed,
      `pp2048@16K` has real headroom above 300 t/s.

**iter13 plan** (`results/TUNING-PLAN-iter13.md`, 2026-12-14) — adopt, do not
invent:

- [ ] **Port upstream PR #28303** (Casten-Wang, `HIP: shared-memory tiled
      transpose for F32 concat on RDNA3.5`, +144/−1, `concat.cu` + tests) behind
      `GGML_CUDA_CONCAT_TILE=0/1`. It is the measured prior art: +5.54 / +7.79 /
      +9.92 % `pp2048` at ub 512/1024/2048 on gfx1151 with `tg128` unchanged and
      272/272 CONCAT tests. Strix carries the same kernel
      (`concat_transposed_src1_dim0`). Expected here: **+2.3 % at `-ub 512`**
      (the shipping config, concat 2.9 % of prefill) and ~+13.6 % at `-ub 1024`.
- [ ] **IQ4_XS `J=32` is a config-row experiment only** — `J=16` is stock
      upstream and strix's RDNA3.5 table is byte-identical to ours, so there is
      nothing to port; test a tile-row change, do not write a kernel.
- [ ] Trap the plan recorded: the standard `-c 512 --chunks 4` KLD packs 4×128
      tokens, so `src1->ne[0] = 128` and the tiled kernel never fires — gate with
      `--chunks 1 --ub 512` plus `test-backend-ops -o CONCAT` (memcmp-exact).
- [ ] Falsifier: if the tiled kernel is **not ≥3× faster** than
      `concat_non_cont` on the same ubatch, the copy was not the cost (cache
      interference instead) — stop and re-rank.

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
