# CHECKLIST — working list

**Scratchpad, not a record.** Durable facts live in `HISTORY.md`, `HANDOFF.md`,
`BENCHMARKS.md`, `AGENTS.md` and `bench/results/*.md`; this file holds what is
open, what is blocked, and what we decided not to revisit.

Rules: `AGENTS.md`. Method and traps: `bench/docs/METHOD.md`. Loop contract:
`bench/docs/TUNING-ROLES.md`. Current state: `bench/HANDOFF.md`.

_State 2026-12-14: `_fq` measured and accepted pending one prefill pair; iter13
(prefill ub scaling) planning; benchmarks deliberately deferred (suite ~hours)._

## 0. Ship `_fq` (decode) — blocked only on one measurement

Measured 2026-12-14, `src/llama-fq` @ `14c8f565c` + port, gate
`GGML_CUDA_MMVQ_FQ=0` vs `2`, 3 order-reversed rounds, `-r 5`:

| depth | off | on | delta |
|---|---:|---:|---:|
| 8K | 20.38/20.41/20.61 | 22.55/22.40/22.51 | **+9.9 %** |
| 16K | 20.12/20.19/20.12 | 22.22/22.28/22.35 | **+10.6 %** |
| 64K | 18.68/18.66/18.75 | 20.26/20.27/20.07 | **+8.0 %** |

Numerics **bit-exact**: `ppl --ub 1 --ctx 12288` reads 6.3359 ± 0.10017 on both
arms with identical per-chunk values. Mechanism proven by trace: `quantize_q8_1`
57 946 → 20 595 launches, kernels/token 2204 → 1912, matvec mean 75.9 → 68.2
µs/call. Evidence `results/TUNING-PLAN-iter12.md` + `results/runs/fq-*`.

- [ ] **Blocked on**: reversed 16K prefill pair + one 64K pair (in flight,
      `fq-16r-*`, `fq-64-*`). Prefill declines by construction here, so the bar
      is "within noise", not a win.
- [ ] Then ship: apply `/tmp/opencode/fq-port.diff` (930 lines, 4 files, applies
      clean to `src/llama-fork-dual`), build, `patches/hip-mmvq-fq-rdna35.patch`
      + `patches/manifest.tsv` row (`no-pr`; prior art is strix's `_fq`, not an
      upstream PR), `patches/series`, HISTORY entry.
- [ ] **Ship stage 2 only** (`GGML_CUDA_MMVQ_FQ=2`): stage 1 measured 20.02
      (no gain over 20.12 off), stage 3 22.12 (no gain over stage 2).
- [ ] **Revert `GGML_HIP_NO_MMQ_WMMA`** from `common.cuh` before committing —
      E4 says on/off is a wash (64K 266.96/265.41 vs 275.38/266.42, tg 20.29/20.91
      vs 20.25/20.36). Do not carry a dead knob.
- [ ] Decide later whether the kernel itself (not the gate) is worth proposing
      upstream: it is RDNA3.5-gated and derived from strix, so it would be a new
      patch, not a rebase of someone else's PR.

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

## 3. Model experiments (orthogonal to the kernels, multiply with them)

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
- [ ] **Custom layout** (16-row tiled expert blocks, SoA scales, dp4a-friendly
      packing): only after both of the above pay, and only for prefill's
      small-tile regime. It is a quantizer + kernels + a new ggml type: not
      upstreamable as-is, so it is a local branch, not a series patch.

## 4. Harness and tooling

- [ ] `run.py p` on models without an indexer exits 0 and writes a header-only
      trace (`trace_bins.py` cannot cut bins; hit on gemma4/qwen35moe). Make it
      fail loudly or fall back to gap-based binning.
- [ ] `run.py op --test` and `--ub` on `b`/`p` and the package guard are in; keep
      them exercised.
- [ ] Consider a `-r` default of 5 for the suite arms (currently 3 for `b`,
      5 for `suite`), so single arms stop needing the flag.

## 5. Upstreamables — one `pr/<name>` branch each

| patch | class | action |
|---|---|---|
| `vulkan-fa-kv-dequant-transpose` | Vulkan-generic | #34371 open; do not push or comment. |
| native q8_0/q4_0 in the tile FA kernel | CUDA/HIP-generic | gate each KV type against the same KV type on the reference build. |
| `sparse-prefill` | Vulkan-generic gate | PR-able as a host gate (issue #33836). |
| `hip-sparse-tile-rdna` | RDNA2/3/4 | tracked as #32741. |
| `hip-gdn-chunk-rdna35` | RDNA3.5 | PR-able (upstream chunked MMA needs ≥2048 tokens and skips `n_head == 4`). |
| `hip-mmvq-fq-rdna35` (new) | RDNA3.5 | local port of strix's `_fq`; propose only after it ships and gates here. |
| native q8_0/q4_0 in the **tile** FA kernel | CUDA/HIP-generic | the tile kernel being f16-only is a general gap; candidate after §1. |

## 6. Closed this session — do not re-propose without new evidence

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

## 7. Benchmarks — deferred (bottom on purpose)

- [ ] **Do not re-run the suite yet.** It takes hours and upstream moved today;
      refresh at a good stopping point, then update `BENCHMARKS.md` rows, the
      README headline and the HANDOFF published table in the same session
      (AGENTS rule 9). Until then the published matrix describes the 7-patch
      binary, and the `_fq` rows above are provisional.
- [ ] When the refresh happens, include: decode at 8K/16K/64K for stock / project /
      project+`_fq`, one 128K decode row (currently missing everywhere), and the
      prefill pair at 0/16K/64K/128K to confirm no regression.
