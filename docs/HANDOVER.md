# Handover

State as of 2026-12-09 12:50 IST. Read this, then `AGENTS.md`, then
`patches/manifest.tsv`. Raw data lives in `results/*.jsonl` here (`bench/results/` in the fork); every table
below is derived from it.

## Status 2026-12-09 20:35 — sparse prefill is exact; the metric was wrong

Earlier tonight a KLD of 0.669 suggested sparse prefill changed the model. That
was an artefact of the estimator (top-20 lists with a 1e-9 floor, which charges
every top-20 boundary swap ~20.7 nats). Full-vocabulary Jensen-Shannon, teacher-
forced through growing prefixes, on the same builds:

| 32 teacher-forced positions, full vocab, q8_0 | KLD mean | KLD median | KLD p95 | JSD mean | top-1 |
|---|---:|---:|---:|---:|---:|
| **sparse vs stock** | **0.001079** | **0.000000** | 0.001452 | 0.000266 | **32/32** |
| `-ub` 128 vs 512 (30-position floor, 12-09) | 0.003714 | 0.000266 | 0.011532 | 0.000943 | 30/32 |
| keeper vs final (control, 1 pos) | 0.000000 | 0.000000 | — | 0.000000 | 1/1 |

Sparse is 3.4x below the re-batching floor on the mean and exactly zero at the
median; the whole mean is one near-tie position (KLD 0.022) where the floor also
spikes (0.047). It is numerically inert. The +14-21% stands; `igpu/core` carries two patches
(sparse + #30738) and `igpu/full` carries seven.

Working noise floor for this box: **KLD mean ~4e-3, p95 ~1.2e-2** (JSD ~1e-3).
Positive control: q8_0 vs q4_0 KV at 8K-16K is KLD mean ~4e-3 — i.e. KV
quantisation is itself only at the floor, because most layers here are GDN, not
full attention. Subtle long-context regressions therefore need a task probe
(NIAH), not a numeric divergence.

Metric rules learned the hard way:

- the legacy top-k KLD with a 1e-9 floor is **deleted**; it counts boundary
  swaps, not divergence, and is asymmetric;
- the gate is **upstream** `llama-perplexity --kl-divergence` via
  `kld_upstream.sh`: save base logits, compare, same `-c`/`--chunks`/corpus. The
  custom `kld_full.py` is archived and is not a gate;
- **noise floor on this box is JSD ~1e-3**; below that is indistinguishable;
- top-1 agreement is discontinuous (MoE routing plus near-ties) and must never
  be a gate — it flipped 0/8 on changes whose JSD was 1e-4;
- the archived `kld_corpus.py` labelled depth in chars with `CPT=4.5`, but
  this corpus is **~3.0 chars/token**, so every old "16K" label was really
  ~24.5K tokens.

## TL;DR

- Upstream base: **`f7c9e791e`**; `master` tracks upstream 1:1 and all seven
  patches apply. The night-2 tables were measured at `3a4d30417`, and the older
  performance tables at `aa16847d7`; both are labelled.
- **Carried set is 7 patches** (`igpu/full`): sparse prefill, #30738, p33976,
  p34015, p34092, p34011, p32585. `igpu/core` is **2**: sparse + #30738.
- **#33651 and #33170 merged upstream** on 09 Dec and are no longer carried.
  `p33288` no longer applies to the new base (was neutral).
- **Sparse prefill is numerically inert**: full-vocab JSD **2.66e-4** / KLD
  **1.079e-3** (night 2; the earlier run measured 2.4e-5/1.08e-3), below the
  re-batching floor (1.203e-3 / 5.105e-3), median exactly 0, top-1 32/32.
- **Patched vs stock:** +13.3% at 64K on `aa16847d7`; on `3a4d30417` **+14.8% at
  64K** (208.2 -> 239.0) and **+21.3% at 128K** (165.0 -> 200.2), decode +1.3%.
- **#30738 makes q4_0 KV usable** (135 -> 206 t/s, +52%): a real long-context
  option at 2.6x the context of q8, ~2% below q8 speed.
- Quality policy: full-vocab JSD/KLD against the measured re-batching floor.
  The old top-k KLD is deleted (it counted boundary swaps). top-1 is not a gate.

### Night 2 addendum (measured at `3a4d30417`, 2026-12-10)

- Attribution, keeper q8_0: dense 312.0 / 267.2 / 248.6 / 210.0 at 8K/16K/32K/64K;
  sparse 313.5 / 282.2 / 263.8 / 238.8. Sparse **+0.5/+5.6/+6.1/+13.7%**.
  Dense fit `ms/token = 36.306 + 1.296 us per 1k depth`; attention ~70% at 64K.
- Break-even (f16 KV, forced sparse): -11.5% at 4K, -7.0% at 8K, -0.3% at 12K,
  **+6.7% at 18K**; crossover ~12.5K. The default 6x gate lands on it.
- KV transpose, dense tree at 64K: q8_0 210.5, iq4_nl **208.5 (99%)**, q5_1 208.6,
  q5_0 208.5, q4_1 207.4, q4_0 206.2. `iq4_nl` is now q8-class, not ~138.
- **Upstream KLD (the gate):** `llama-perplexity --kl-divergence`, `-c 512
  --chunks 4`. Control and full-vs-base are **identical**: Mean KLD -0.000000,
  max 4.3e-5, top-p 100.000%, PPL 1.992636. Re-batching (ub 128 vs 512):
  Mean KLD **0.011436**, max 0.465, top-p 97.549%. The build is at the control
  floor, ~10,000x below the noise.
- Custom KLD harness archived in `archive/kld-custom/`. Its 200-position
  diagnostic read JSD 6.28e-4 / KLD 2.66e-3; the 1000-position 0.000000 was a
  harness artifact (retracted).
- NIAH: the old `digits` checker joined every digit, so repeated passkeys failed.
  Corrected (dedup): sparse-on 4/4, sparse-off 3/4 (genuine 64K miss).
- KV x sparse matrix (64K, sparse ON, keeper+transpose): steady pp q8_0 236.6,
  q4_0 238.3, iq4_nl 238.8, q5_1 238.7, q4_1 239.7, q5_0 240.2 — all within
  ~1.5%, ~12% above the dense q8_0 (210.5). KV type is free at this depth.
- **Vulkan attribution, 64K prefill, median block (36 blocks):** FA 20.3% at
  13.3 TFLOPS dense-equivalent (time-weighted 66% sparse / 53% dense of the
  12.3 FP16 roofline; 67% at the deepest dense block; the old 87% was the
  last 4-token block, 10.7/12.3); LIGHTNING_INDEXER 11.8%; MoE gate_up 11.1%; dense
  MUL_MAT q5_K 9.8%; MoE down 6.6%; GDN 4.8%. MoE is 17.7%, bandwidth-bound
  (142.6/151.0 MB at 56.8/46.3 GB/s), not 1.5% of int8. The earlier 27.4%/FA
  4.9% was the final 4-token block.
- **Decode 64K:** MUL_MAT_VEC q8_0 19.9%, q6_K 16.5%, q5_K 10.7%; indexer 8.5%,
  get_rows 8.1%, MoE 13.7%, FA 2.9%. Same matvec class.
- **Sparse vs dense prefill:** FA 19.1% at 7.26 TFLOPS vs 22.5% at 5.75 (median
  block = 59%/47% of 12.3; time-weighted 66%/53%). Sparse cuts FA time 20%
  overall and 39% at the deepest block; its reported TFLOPS is dense-equivalent
  (skipped blocks counted), so it is not a literal utilisation. The matvec/MoE
  class stays the bottleneck.
- **Iteration 1 (vk-tune):** MMQ ID dead-row skip; MoE gate_up -11.2% (single-op
  -14%), prefill +0.5% (noise), GPU time -1.2%, KLD control-identical.

## Measured (Vulkan, balanced, q8_0 unless noted)

| Arm | 64K +2K | 64K +4K | cold 67K | 128K +2K | cold 131K |
|---|---:|---:|---:|---:|---:|
| stock `aa16847d7` | 203.9 | 200.5 | 254.1 | 167.9 | 215.9 |
| sparse only (#33836) | 233.4 | 233.6 | 270.0 | 197.1 | 243.6 |
| `final` (9 patches) | 239.0 | 239.0 | 280.8 | 201.3 | 249.2 |
| `final2` (+#33710) | 239.6 | 239.5 | 276.6 | 198.5 | 247.2 |

q4_0 KV, after #30738:

| Arm | ctx | pp | cold |
|---|---:|---:|---:|
| q4_0 | 256K | 239.0 / 239.1 | 277.9 |
| q4_0 | 343K | 238.1 / 238.8 | 276.2 |
| q8_0 control, same binary | 128K | 239.3 / 238.4 | 276.0 |

q4 before the patch: 135.2 / 133.2 at 64K. The F16 scratch fits at 343K
(GTT 22.17 / 22.35), so the top of the context is usable.

Note on sparse prefill + q4: the sparse-prefill gate requires
`k_type_eff == F16`. Without #30738, q4_0 keeps `k_type_eff = q4_0`, so sparse
prefill could never fire — the old "0% for q4" result was structural, not a
speed measurement. With #30738 the KV is dequantized to F16, so sparse becomes
eligible. `run_sparse_q4.sh` measures the control at runtime via
`GGML_VK_FA_SPARSE_PREFILL_DISABLE=1`.

Quality history: the original top-k KLD harness was vacuous (it asked for
`n_probs` without `post_sampling_probs` and parsed the wrong keys, so every
comparison printed 0.000000). It was fixed, then replaced entirely: the top-k
metric with a 1e-9 floor measures boundary swaps, not divergence. The current
gate is upstream `kld_upstream.sh` with a measured control and floor. See
the Status section at the top for the numbers.

## keeper vs keeper-min (3 vs 9 patches)

Prefill q4_0 256K, 64K depth, balanced A/B/B/A: **tie** (+0.34% for min; the
earlier -2.6% was thermal drift).

Decode q8_0, gen 128:

| depth | keeper (9) | keeper-min (3) | delta |
|---|---:|---:|---:|
| 4K | 23.37 / 23.29 / 23.17 | 22.57 / 23.07 / 23.04 | ~-1%, noisy |
| 64K | 19.02 / 19.00 | 18.73 / 18.73 | **-1.5%, reproducible** |

So the six "neutral" patches are neutral for prefill and worth ~1-1.5% decode at
depth. Not enough to justify rebasing six patches upstream, easily enough to
keep them in the build we actually run. Hence the split: `igpu/core` (3) is the
upstreamable set, `igpu/full` (9) is the recommended binary.

## Patch tiers

`patches/manifest.tsv` is authoritative.

- core: `sparse-prefill.patch` (issue #33836, **no PR**), `p33651.diff`,
  `p30738.diff`
- neutral: #33976 #34015 #34092 #33170 #34011 #32585 #33288, plus #33710
  (dropped after final2 measured neutral)
- quality: #33472, #33725
- hip: #31746 #33167 #33992 #31761 #31751 #32741 #33482 #33582 #31234
- rejected: #33912 (Vulkan abort), #33745 (conflict + decode-side), #21029
  (merged, stale diff), #34076 (merged, HIP GDN)

## Queue (current)

The live queue is in `HANDOFF.md` and runs as the `bench-night` unit: sparse-PR
validation (build, tests, depth sweep, break-even curve, PPL, JSD) -> NIAH ->
KV-transpose build/bench -> depth attribution -> compact master-vs-full table.
Stages are skipped after 06:20.

`run_1530.sh` is the historical 2026-12-09 chain and is no longer the queue. It
still references `run_vulkan_extra.sh`, `run_sparse_q4.sh`, `run_fit_extra.sh`,
`run_decode_extra.sh`, `run_wave32.sh`, `run_kld_corpus.sh`,
`run_quality_ref.sh`, `run_agentic.sh` and `run_hip.sh` (the last exits unless
`HIP_FORCE=1`; HIP is parked). Its KLD stages and `run_kld_corpus.sh` /
`run_wave32.sh` are archived under `archive/kld-custom/`.

The noise floor is measured with `kld_upstream.sh --floor`, or by generating
base logits with `-ub 128` and comparing with `-ub 512`. That spread is the floor
every quality verdict is quoted against; run it once per keeper, or whenever the
FA/kernel path changes. Output: `results/kld-<tag>-summary.txt`.

Not in the chain by design: `run_kvsweep.sh`, `run_hiptune.sh`, and
`run_quality_tasks.sh` (NIAH etc., optional and affordable). Routine work is
**KLD + PPL + the toy agentic smoke**; no long-context or task benchmarks.
matching the same-binary control means no further testing; a claimed quality
*improvement* needs a
scheduled deep-test session (hours, booked in advance), not the routine gate.

Optional NIAH cost (`quality_tasks.py --only niah`): **lite** = 4 probes per KV
(2×8K, 1×32K, 1×64K) ≈ 9–10 min per KV, ≈ 20 min for q8+q4. **full** = 23 min
per KV without a 128K probe, ≈ 35 min with it.

The HIP build is pre-built at 14:30 by a systemd timer (`llama-hip-prep.timer`),
outside the LLM window. If the machine rebooted, the timer is gone and the HIP
stage builds inline (~25 min).

## Tuning backlog (untouched so far)

Tonight went to correctness — sparse, the metric, fit, keeper-min. No kernel
tuning was attempted. Ranked by expected value, all **untested** unless noted:

| # | change | where | est. | risk |
|---|---|---|---|---|
| 1 | force **subgroup 32** on the FA coopmat1 pipeline. Today FA runs wave64 while MMQ runs wave32 (`subgroup_min_size<=32 -> 32`), and `gpu_pipeline_configs` has entries only for RDNA1/2, so RDNA3.5 falls through to the driver default 64 | `ggml-vulkan.cpp` FA pipeline creation + `gpu_pipeline_configs` | +4-8% prefill @64K, more at 343K | medium: changes summation order, needs the JSD gate |
| 2 | `Bc` 16 -> 32 at hsk 256 on UMA | FA tuning params | +-3% | low |
| 3 | `split_k` target is `shader_core_count*2` = 16 workgroups at 8 CU; sweep 1x/2x/4x | split_k heuristic | +-3% | low |
| 4 | sparse-prefill tile: the sparse path retunes to `Br=16`, quartering the workgroup count | sparse path retune | +2-5% @128K+ | medium |
| 5 | decode: MMVQ rows-per-block / split are fixed constants, not tuned for 4 WGPs. Decode sits at ~25% of practical bandwidth, so the headroom is real | mul_mat_vec tuning | unknown | medium |
| 6 | RDNA3.5 entry in `gpu_pipeline_configs` for softmax/im2col (closes the table gap) | table | <1% | none |
| 7 | KV transpose for q4_1/q5_0/q5_1/iq4_nl — patch written and shader-validated, never benched | `apply_kv_transpose.py` | unlocks options; ~0% on q8/q4 | low |

Measurement rules for tuning:

- prefill: `prefill_ab.py`, same-batch A/B, reps 3, 64K and 128K; thermal drift
  is +-2-3%, so anything under ~2% needs repetition or interleaving;
- decode: `decode_bench.py` 4K and 64K, gen 128. At 64K a 1.5% difference
  reproduces (19.00 vs 18.73 twice); at 4K the same nominal gap did not;
- quality: `kld_upstream.sh` (upstream full-vocab KLD). Control floor is
  Mean KLD -0.000000 / max 4.3e-5 / top-p 100%; re-batching floor is Mean KLD
  0.011436 / top-p 97.549%. Below the control floor a change is not measurable. For long-context
  behaviour use NIAH, not a divergence number.

## Gotchas that invalidate numbers

- `hipMemGetInfo` is blind on this APU (reports all 22.35 GiB free). No `--fit`
  on HIP.
- `--fit` on UMA overfills shared RAM upstream (#34080); use explicit `-c` for
  benchmarks.
- Thermal drift ±2–3 °C·%: only same-batch comparisons are trustworthy.
- `prompt_per_second` is prefill throughput, not TTFT.
- Check `prompt_n≈2052` on every append arm; anything near the full depth means
  the prefix cache failed.
- `-ot per_layer_token_embd=CPU` is in the benchmark harness but not in the
  recommended config (measured neutral).

## Next steps

Done on 2026-12-09: sparse prefill validated (KLD mean 0.00108 vs 0.00371 floor),
keeper-vs-keeper-min decided (prefill tie, decode -1.5% at 64K), fit audited
(#34080 rejected, fit accurate to ~0.5 GiB), public fork created at
`animeshpthk/llama-cpp-860M`.

Open, in order:

1. ~~Tuning backlog #1, subgroup 32 on FA~~ — **measured and rejected**: -4.9%
   at 64K, quality within the floor. Wave64 is correct for the coopmat pipeline,
   which matches `0cc4m/vulkan-subgroup-size-control-amd` (forces max subgroup
   size for coopmat). Do not retry.
2. **NIAH at depth**, sparse on vs off. The numeric gate cannot see long-context
   damage on this model (q4-vs-q8 KV is itself at the noise floor), so this is
   the only real check for the +13-16%.
3. **Upstream the sparse patch** on issue #33836, now with the JSD evidence and
   the mechanism explanation (it unlocks the existing compact row-list FA).
4. Tuning candidates are exhausted for now: `fa-flip-rdna4-ub-tune` is already
   in f7; `mmq-bk-step-tuning` is a 6k-commit port with no published numbers;
   #33412 is rejected on KLD (0.0125 mean, above the 0.0114 floor) despite
   +2.4% at 64K and in decode, because it loses 0.5% at 128K;
   `cm1_magic_bias=1` reverses a merged fix.
5. KV transpose for q4_1/q5_0/q5_1/iq4_nl — built and queued; depends on #30738,
   which is still open.
6. HIP stays parked unless a specific question needs it.
