# History

Append-only project history. **Paths under `bench/archive/` and
`bench/results/archive/` mentioned below were deleted on 2026-12-13**
(the repo does not keep an archive; git history does). Recover with
`git log --diff-filter=D --name-only` then `git show <sha>^:<path>`.
 Current state is in `HANDOFF.md`; method is in `bench/docs/METHOD.md`.

## Project handover (pre-iter4)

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

## Fork plan (historical)

# Fork plan — llama-cpp-860M

Decided 2026-12-09: create **after** the `keeper-min` result, **private**.

## Priorities (set 2026-12-09)

Vulkan only. HIP is parked until it earns its place; no fork work targets it.

1. **Maximise prefill on gfx1152.** The shipped path; everything else is
   secondary.
2. **Minimise memory / make `--fit` honest on UMA.** Shared GTT makes the
   upstream device-free-memory check wrong (#34080); over-allocation is the
   failure mode that costs a run.
3. **Maximise decode on gfx1152.** Currently ~16.5 t/s against a ~110 GB/s
   practical bandwidth ceiling — i.e. latency-bound, not streaming-bound.
4. **Track patches upstream.** Every carried patch is a rebase cost:
   `sync_upstream.sh` weekly (`> results/upstream-status.txt`), retire on merge,
   rebase on a schedule.
5. **Contribute upstream.** Sparse prefill (issue #33836, no PR), #33651,
   #30738 (+ the transpose generalisation folded into it), and eventually the
   gfx1152 FA tuning entry.

No quality-dipping tricks: a speed patch that moves KLD beyond the noise floor
goes through paired PPL, and a claimed *improvement* still needs a booked deep
test.

## Shape

Private **mirror**, not a GitHub fork (GitHub cannot make a fork of a public
repo private). `upstream` remote points at `ggml-org/llama.cpp`. When we want to
send a patch upstream we push a branch to a small **public** fork and open the PR
from there; the private repo stays the working tree and the benchmark record.

## Branches

| Branch | Contents |
|---|---|
| `upstream/master` (remote ref) | pristine mirror, never commit |
| `igpu/core` | only the patches with measured wins: sparse prefill + #30738 (#33651 merged upstream) |
| `igpu/full` | core + neutral/experimental, for benchmarking |
| `bench` | harness + results only (lives on `main`) |

HIP is parked: there is no `hip/tuned` branch while the fork is Vulkan-only. The
ROCm patch set stays in `patches/manifest.tsv` (`hip` tier) and a branch can be
rebuilt from it if the question becomes live.

`main` = upstream pinned SHA + `bench/` + `docs/`. Patches live on branches and
are exported to `patches/` via `git format-patch`, numbered, with the manifest.

## Layout

```
bench/            prefill_ab.py decode_bench.py kld_upstream.sh archive/
bench/results/    *.jsonl (raw), summaries
patches/          format-patch series + manifest.tsv
docs/FINDINGS.md  stock vs patch set, per context, with deltas
docs/METHOD.md    validity caveats (pp != TTFT, thermal drift, n=1..3)
docs/DEVICES.md   gfx1152 now; 1150/1151/1153 later
docs/CONTRIBUTING.md  "upstream first; no patch without a PR or a written reason"
```

`docs/HANDOVER.md` exists now. FINDINGS/METHOD/DEVICES/CONTRIBUTING are written at
the first release, generated from `bench/results/`.

## Release rules

- Tag: `r<N>-<upstream-sha>`, e.g. `r1-aa16847d7`.
- Each release ships: binaries per device, `patch-series.tar.gz`, `results/`,
  and the rendered table in `docs/FINDINGS.md`.
- Never publish a perf table without the raw JSON and the METHOD caveats.

## Quality gate (hard policy)

The gate compares **our build against the master build at the same KV type**.
That is the only pass/fail criterion:

| Comparison | Requirement |
|---|---|
| `control-*` same binary, twice | JSD/KLD exactly 0 (determinism check) |
| `gate-*` patched vs master, same KV type | **at or below the re-batching floor** (JSD 1.203e-3, KLD 5.105e-3) |
| `info-*` q4_0 vs q8_0, same binary | informational only — a known quantisation trade |
| any delta | must be quoted against `results/noise-floor.txt` (KLD/PPL movement from `-ub` alone) before it is called a change |

Coverage: a seeded slice of `results/corpus-large.txt`, `gate-q8` at 16K and 64K, `gate-q4` at 16K,
plus `info-q4-vs-q8` at 16K/64K for the record.

Evidence (2026-12-10): the primary gate is upstream
`llama-perplexity --kl-divergence` (`-c 512 --chunks 4`). Control (base vs its
own logits) and full-vs-base are **identical**: Mean KLD -0.000000, max 4.3e-5,
top-p 100.000%, PPL 1.992636 both. Re-batching (`-ub` 128 vs 512) gives **Mean
KLD 0.011436, max 0.465, top-p 97.549%**. The archived custom full-vocab JSD is a historical
second view: 2.66e-4 mean / 0 median over 32 positions (earlier 4K-16K run 2.4e-5).
The +14-21% is quality-neutral. Note what this replaced:
It requested `n_probs` without `post_sampling_probs`, so the parser saw empty
probability lists and every comparison printed `KLD 0.000000` with
`top1 = positions`. Any older "KLD 0" in this repo is an artefact. `kv_kld.py`
now requests post-sampling probabilities and parses `top_probs`/`prob`/`token`;
the gate is now upstream `llama-perplexity --kl-divergence` via
`kld_upstream.sh`. The old custom KLD scripts (`kld_full.py`,
`kld_recompute.py`, `kld_corpus.py`, `quality_gate.py`, `rerun_kld.sh`) are in
`archive/kld-custom/` and are not a gate.

The comparison is against the **measured re-batching floor**, not against zero:
below the floor a change is indistinguishable from an implementation detail,
and the patch may ship.

Consequence: **q8_0 stays the default KV**. q4_0 is an explicit opt-in for
contexts above ~178K; its delta to q8 is reported, not policed.

Honest limit: this is a 96-token, top-20-probability sample, so KLD 0 means
"identical to six decimals on these positions", not a proof over all inputs.

### Policy: cheap tests only, and only when needed

Cost is a hard constraint, so the default is **KLD + PPL, nothing else**:

- **At or below the floor → no further testing.** Numerically inert; it ships.
  No PPL run, no task suite. Below the floor only a task probe (NIAH) can add
  information.
- **KLD non-zero → paired PPL** on the same seeded sample, `Δln(PPL)` with a
  95% CI. CI contains 0 → neutral, may ship if it buys something. CI worse →
  rejected.
- **A PR claiming a quality *improvement*** goes to a **scheduled deep-test
  session**, not the routine gate. That means booking machine time for
  long-context/task suites; it never happens automatically on a whim. Until then
  the claim is `[citation needed]` and does not change a default.
- **No long-context / task suites by default.** NIAH, RULER, LongBench, MMLU are
  out of scope for routine work. Expensive, and the sampling policy below keeps
  the actual question honest: did the kernel change the model's distribution?

Two tiers, deliberately different:

| Tier | What | Cost | Trigger |
|---|---|---|---|
| 0 routine | KLD gate + paired PPL on a seeded slice | minutes | every patch, automatic |
| 1 deep | long-context/task suites, multi-corpus PPL | hours | only for a claimed improvement, booked in advance |

Sampling: the corpus is never used for training, so it is always held out.
`results/corpus-large.txt` is ~2.5 MB (wikitext-2 test + llama.cpp sources);
each run draws a random slice with a recorded seed, and both arms of a
comparison use that exact slice. The seed lands in `results/quality-seed.txt`.

CI reality: a tiny-model KLD/PPL job on GitHub Actions is *theoretically*
possible without a GPU, using Mesa **lavapipe** as a software Vulkan device. It
is not equivalent to this hardware: lavapipe has no coopmat and limited int8
dot, so the cm1/FA paths we actually care about would not be exercised. That
makes it a smoke test for host-side and generic-shader changes, not a substitute
for the RDNA3.5 gate. Build-only CI (Vulkan + glslc, HIP configure) is the
honest automated check until then.

### Direction of a non-zero delta

KLD is a distance, not a verdict: `D(A||B) != D(B||A)`, and a non-zero value
does not say whether the change is better or worse. Direction needs an absolute
metric or a reference:

1. **Paired perplexity** (`run_quality_ref.sh`): f16 / q8_0 / q4_0 KV on the same
   400 KB seeded slice, per-chunk PPL parsed from `llama-perplexity`, paired
   `Δln(PPL)` with a 95% CI. Lower is better on held-out text.
2. **KLD to the f16 reference**: distance from each quantisation to the model's
   highest-precision computation. Faithfulness, not generalisation.

Optional smoke tests (never gates): NIAH via `quality_tasks.py --only niah`
(~10 min per KV lite) and the 6-task agentic smoke (`run_agentic.sh`, ~2–4 min).
vLLM is **not** used as a reference: different kernels, accumulation order and
quant loading, and our GGUF + engram PLE would not load there as-is. Another
engine is a third opinion, not truth.

Caveat: quantisation can lower PPL by accident (regularisation). A "better PPL"
result is only believed if the CI excludes zero *and* it reproduces on another
sample. Anything inside the CI is reported as indistinguishable.

## Maintenance

1. `sync_upstream.sh` before every rebuild (merged → retire, changed → refresh).
2. `igpu/core` is 2 patches (sparse + p30738); #33651 merged upstream. Anything else needs a written case in
   `docs/FINDINGS.md`.
3. Rebase weekly, not daily. Build ~6 min, smoke ~20 min.
4. Build-only CI (Vulkan + HIP configure). No benchmark CI; results are manual.

## The one thing that matters most

Sparse prefill (+16–21% here, +27–56% on an 890M per the author) has **no PR** —
it is a gist attached to issue **#33836** and the author is waiting for
maintainer direction. Getting that merged removes the biggest maintenance
liability and is the most valuable contribution this work can make. Attach the
gfx1152 numbers and the KLD evidence.

## Setup

`./fork_setup.sh` — idempotent; refuses to run if the repo directory exists.
It clones upstream at the pinned SHA, creates the branches, replays the patch
series as individual commits (author = PR author via `@users.noreply.github.com`),
copies `bench/` and `docs/`, then creates the private repo and pushes.

Run it only after `keeper-min` decides the core set.

## PR scan (historical)

# PR scan — Qwen4-35B-A3B on Radeon 860M / gfx1152 (RDNA3.5, UMA, 8 CU / 4 WGP)

Last updated: 2026-12-09 12:50 IST
Scope: 729 open llama.cpp PRs updated since 2026-11-15, keyword-bucketed;
~25 read in full. Base for all Vulkan work: **`f7c9e791e`** (branches rebased 2026-12-10; the night-2 numbers were measured at `3a4d30417`).
`master` on the fork tracks upstream 1:1 via the `sync-master` workflow. HIP is parked.

This file exists so the applicable/deferred reasoning survives a context
compaction. HANDOFF.md points here.

## Status after the 2026-12-10 rebase (base `f7c9e791e`; master tracks upstream)

- **#33651 MERGED** (9fb86cce2) — and note it merged as *"disable cm1 MMQ magic
  bias on RDNA3 with RADV"*, i.e. the opposite direction from the patch we
  carried (which added the bias). The +1.6-3.4% we measured is now free in the
  base; the patch must not be re-applied.
- **#33710 MERGED** (afb813765) — qwen4exp hc_post fuse. We had dropped it as
  neutral; now free.
- **#33170 MERGED** earlier — topk_moe. Free.
- **#33286** still a **draft** (+3/-0, "keep a UNARY next to the MUL"). We measured
  it neutral; not carried.
- **#33412** open, **+4125/-401**, "vulkan: generated epilogue fusion". Tested 2026-12-10: +2.4% prefill at 64K and +2.4% decode, but -0.5% at 128K and **KLD mean 0.0125 / max 0.42 / top-p 97.94%**, above the 0.0114 re-batching floor. Not quality-neutral; rejected for the keeper.
  Fusing post-matmul ops into the matmul shader is exactly the kind of change
  that helps a bandwidth-starved iGPU, but 4k lines is a branch to test, never a
  patch to carry.
- **#33288** no longer applies to the new base (context drift). Neutral in our
  tests, so dropped rather than re-ported.

So the carried set is 7 patches: sparse, p30738, p33976, p34015,
p34092, p34011, p32585.

## Queued for the 2026-12-09 15:30 run (historical)

| PR | What | Stage |
|---|---|---|
| #33836 (issue) | sparse prefill, core host-side gate — **no PR**, gist on issue | keeper build |
| #30738 | q4_0 KV dequant+transpose (already measured: q4 == q8 speed) | keeper build |
| #32529 | cm1 int8 MMQ shader-compiler gap, part 2 (32-bit A loads) | vulkan-extra |
| #33286 | keep UNARY next to the MUL in graph_optimize (+1.3–3.6% tg, pp neutral on A3B) | decode-extra |
| #33488 | uniform mul_mat_vecq trip count | decode-extra |
| #34080 | fit: count host buffers against iGPU free memory | fit-extra |
| #34153 (shader hunk only) | exp2 scalar FA; wave32 block is `!uma` | wave32-exp2 |
| — | sparse prefill ON vs OFF on the same binary | sparse-vs-q4 |

## Applicable — decisions and plans (queued or deferred)

| PR | Why it matters | Why not yet | Plan |
|---|---|---|---|
| #34080 common/fit iGPU host buffers | `--fit` only checks device buffers vs backend-reported free memory; on UMA the host buffers (PLE, token_embd, compute) come from the same pool, so fit overfills shared RAM. Author reports 2x prefill after the fix on a 32 GB APU. Our fit probes sat at 22.35/22.35 GiB — exactly this trap. | Changes chosen n_ctx, so it needs its own probe+bench, not a 5-min arm | `run_fit_extra.sh` (probe 1024/2048 + 64K depth, keeper vs keeper+#34080) |
| #34087 server: capture checkpoints during prefill | Multi-turn TTFT for hybrid models; would let the server keep filling across checkpoint boundaries. Our append metric depends on checkpoint behaviour. | Changes server semantics; needs a multi-turn A/B, not a single arm | Test after the keeper is locked; measure append+2K with 2 turns |
| #25592 hybrid/recurrent checkpoint correctness | A checkpoint must only be restored at its exact saved position. Our model is hybrid (GDN + QSA). | Correctness fix; our exact-prefix appends are the safe case | Verify with a diverging-prompt test, not a perf arm |
| #33706 kv-cache head after whole-cache restore (SWA) | Restored SWA cache could overwrite slot 0 | Our QSA path is not SWA; unclear reach | Only if we see post-restore corruption |
| #33472 q4_0 fitted-step KV writer (q4u32) | Better KLD tail at the same 18-byte block; **quality gain, no size/speed cost** | 40 files, 2 hunks fail on `aa16847d7` | Route to **KLD benches** once built from master |
| #33725 FA O accumulator in ACC_TYPE for GGML_PREC_F32 | Numerics of FA accumulation | Applies cleanly, but only matters if we see precision drift | Route to **KLD** (keeper vs keeper+#33725 at q8_0) |
| #33779 scalar FA narrow KV tiles | Correctness for narrow KV tiles | Our HSK/HSV are 256; likely unreachable | Keep as a watch item |
| #33243 Q2_0M KV (CPU + Vulkan) | Extreme-context KV (Q2) | PPL +2.6% in the author's own wikitext numbers → trades quality | Excluded by the quality rule; revisit only for >343K |
| #27183 Vulkan device-lost → graph failure instead of abort | Stability: a lost device becomes a clean error | No perf effect; needs a fault-injection test | Adopt when we touch stability |
| #33923 pinned host buffers per device | PLE / host-buffer upload path | Unknown gain; low risk | Measure cold-67K after the keeper |
| #33287 fuse RMS_NORM + SCALE | Same family as #34092 (neutral for us) | Expected ~0 | Bundle with a future fusion test, not alone |
| #34153 **shader part only** | exp2 instead of exp on the scalar FA path (gated only on `LOGIT_SOFTCAP == 0`, so it is live for us) | The wave32 tuning block cannot trigger: it needs `n_rows >= 64` + hsk 64/128 and is `!uma`; we run coopmat1 FA in prefill at hsk 256, and decode already asks for subgroup 32 (`n_rows < 4 ? 32`) | `run_wave32.sh`: keeper vs keeper+shader at 4K/64K decode + KLD |

## Confirmed not applicable

| PR | Gate / reason |
|---|---|
| #34153 wave32 tuning block (full PR) | `!uma` + `n_rows>=64` + hsk 64/128; only the shader hunk is queued |
| #33937 LIGHTNING_INDEXER f32 path | only for devices without `shaderFloat16`; we have fp16 |
| #32521 FA decode latency | CUDA-only |
| #34096 IQ1/IQ2 integer-dot matmul | our weights are IQ4_XS |
| #34121 MMVQ for iq2/iq3/iq4_nl | only if we adopt those quant types |
| #34072 q_in_regs above head 64 | `!uma` |
| #33784 large tile for i-quant/K-quant | GCN only |
| #32919, #32395 cm1 parts 3/1 | fail to apply on `aa16847d7` (only part 2 applies) |
| #34028 bf16 ROPE/FILL | our GPU reports `bf16: 0` |
| #34027 AMD allreduce | single GPU |
| #30680 metal qwen4exp hc_post | Metal only |
| #34111 `--kv-ssd` sparse KV | Qwen4-specific but 2475 lines and SSD-tiered → slower by design |

## Validity threats to our own numbers

1. `pp` is `prompt_n / prompt_ms` from server timings, **not TTFT**: it excludes
   tokenization, queueing, HTTP and checkpoint-restore work. It measures
   warm-prefix prefill throughput.
2. If a checkpoint restore silently fails, `prompt_n` jumps 2052 → 67K and pp
   collapses. Guard: every arm logs prompt_n; it has stayed 2052/2048.
3. `--fit` on UMA is structurally wrong (#34080) and our fit probes ran at zero
   headroom.
4. Thermal drift is ±2–3%: same-batch comparability only. The fake "+2%" for
   every patch was session drift.
5. Arms are sequential, not counterbalanced.
6. Cold arms read 9.3 GB from NVMe with inherited page-cache state; `-lzm on`
   lazy mmap amplifies this.
7. n = 1–3, medians only, no confidence intervals.
8. `-ot per_layer_token_embd=CPU` is in every benchmark but not in the
   recommended config (measured neutral).
9. GTT numbers are instantaneous watchdog samples, not true peaks.
10. HIP: `hipMemGetInfo` reports the full 22.35 GiB free while 21.6 GiB is in
    use (verified). Never use `--fit` on HIP here.

## Maintenance: how this stays alive

The patch set is the liability, not the binary. Rules:

1. **Tier the patches** (`patches/manifest.tsv`):
   - `core` — sparse prefill, #33651, #30738. Carried always.
   - `neutral` — the eight that measured inside noise (#33710 dropped after final2). Carried only while the
     keeper needs them; `keeper-min` (3 patches) is being measured to decide.
   - `quality` — evaluated in the KLD stage, never in perf arms.
   - `hip` — the ROCm stack, tracked separately on master.
   - `rejected` — recorded with the reason so they are not re-tried.
2. **`./sync_upstream.sh`** checks every manifest PR against upstream:
   `MERGED` → retire and use master, `CHANGED` → re-download with `--refresh`,
   `MISSING` → flag. Run it before every rebuild; exit 1 means act.
3. **Retire aggressively.** Every carried patch is a rebase cost. The keeper
   should trend toward `core` only.
4. **Version the binary, not the tree.** Build to
   `src/llama-<name>/build-<name>/bin/llama-server` and point a stable symlink
   (`~/.local/bin/llama-server-current`) at it from llama-swap. Keep the stock
   binary beside it as a fallback.
5. **The real exit path is upstream.** Sparse prefill has **no PR at all** — it
   lives in a gist attached to issue #33836, rebased on master `f10ff3b6a`, and
   the author is waiting for maintainer direction. That is the single biggest
   win (+16–21% here, +27–56% on an 890M per the author) and the least
   maintainable artefact we carry. #30738 and #33651 are normal open PRs and can
   merge; when they do, `sync_upstream.sh` says so.
6. **Rebase on a schedule, not on demand.** Weekly: `sync_upstream.sh`,
   re-download changed diffs, rebuild the keeper, rerun 64K + KLD + q4 arms.
   The build is ~6 min with ninja; the smoke is ~20 min.
7. **Do not chase master daily.** llama.cpp lands several commits a day; pin a
   master SHA, keep the vendor diffs, and move when a core patch merges or a
   regression appears.


## Tuning iterations (from the old handover)

## Where the time goes now

64K prefill, keeper, stock, `GGML_VK_PERF_LOGGER=1`, median block over 36
blocks. The last block is the final 4-token step, not the prefill; the parser
now groups by op type and uses the median block.

| op | time | achieved | roofline | fraction |
|---|---:|---:|---:|---:|
| `FLASH_ATTN_EXT` | 20.3% | 13.3 TFLOPS* | 12.3 TFLOPS FP16 | 66% sparse / 53% dense, time-weighted |
| `LIGHTNING_INDEXER` | 11.8% | | | |
| `MUL_MAT_ID iq4_xs` (MoE gate_up) | 11.1% | 3.04 TFLOPS | 128 GB/s stream | ~45% of achievable |
| `MUL_MAT q5_K` (dense FFN) | 9.8% | 3.5 TFLOPS | 24.6 TOPS int8 | 14% |
| `MUL_MAT_ID q4_K` (MoE down) | 6.6% | 2.57 TFLOPS | stream | |
| `GATED_DELTA_NET` | 4.8% | | | |
| `MUL_MAT q8_0` variants | ~8% | 3.3-5.0 TFLOPS | | |
| `MUL_MAT q6_K` | 3.1% | 2.7 TFLOPS | | |
| `MUL` / `TOP_K` / `RMS_NORM_MUL` / `HC_POST` | ~9% | | | |

The MoE is **17.7%** of prefill and streams 142.6/151.0 MB per op at
56.8/46.3 GB/s (128 peak). It is **bandwidth-bound**, not 1.5% of int8.

*The FA reported GFLOPS is dense-equivalent: sparse skips blocks but the
logger still counts them, so 13.3 TFLOPS is an overcount (it exceeds the 12.3
peak). Time-weighted over the 137 prefill blocks: sparse 8.14 TFLOPS (66%),
dense 6.49 (53%); median block 7.26/5.75 (59%/47%); deepest dense block 8.21
(67%). The old 87% was the 4-token last block (10.7/12.3). **FA is back in
scope.**

Decode 64K is the matvec class: `MUL_MAT_VEC q8_0` 19.9%, `q6_K` 16.5%, `q5_K`
10.7%, indexer 8.5%, get_rows 8.1%, MoE 13.7%, FA 2.9%. Sparse vs dense
prefill: FA 19.1% at 7.26 TFLOPS vs 22.5% at 5.75; sparse reduces the FA cost,
the matvec/MoE class stays the bottleneck.

Iteration 1 (committed on `vk-tune`): MMQ ID dead-row skip; MoE gate_up
-11.2% (single-op -14%), q4_K down -2.4% (single-op -11%), end-to-end +0.5%
(noise), GPU time -1.2%, KLD control-identical, 1518/1518 tests.

Iteration 2 (rejected, no code): `amdgpu_top` during the single iq4_xs MoE op
reads 24.1 GB/s at 66% duty, ~36 GB/s duty-corrected, against the 29.8 GB/s the
op needs if every weight byte is read once. The 64-byte-burst hypothesis is
falsified; a cross-type sweep shows time tracks unpack cost, not bytes. The
narrow-BN ID tile (BM=128, BN=32/64, own `BK_STEP`, `constant_id 13`) builds and
is numerically inert, but the server says BN=32 is 12-14% slower and BN=64 is
-4.1% gate_up / +6.6% down: a wash. MoE **tile** tuning is plateaued; the gap
to the matvec rate (57/46 vs ~105 GB/s) is a barrier/latency limit.



## iter4 (2026-12-11): FA sparse direct gather — archived, instruction-bound

The direct q8_0 gather removed the f16 scratch on the sparse prefill path and
halved logical gather I/O: 2.15 -> 1.14 GB/layer-call (1.9x). Numerics were
clean (16K PPL identical 1.3573, ctx-512 KLD mean 0 / max 4.6e-5 / top-p 100%,
FLASH_ATTN_EXT 6159/6159). Performance failed: FA 36.7-37.2 -> 40.8-41.1 ms at
16K (+10-12%), pp512 -2%; 64K 49.09 vs 45.29 (+8.4%) and 128K 53.52 vs 48.42
(+10.5%) from the earlier probe.

Root cause, measured at 16K: the gather is not DRAM-bandwidth-bound. q4_0 (47%
fewer bytes) is only 5% faster than q8_0, while f16 (88% more bytes) is 8%
faster. The q8_0 dequant path costs two 16-bit `qs` loads plus a scale per 4
elements against one 8-byte f16 load; the 34 B block also makes 16-element
strips cross 32 B sectors. `amdgpu_top` DRAM reads stayed flat (~29-30 GB/s,
diluted by the 16K context fill), consistent with the byte cut not reaching
DRAM. A whole-row `SHMEM_STAGING=1` probe fixed the sectors but needed ~58.5 KB
LDS, collapsed occupancy to one workgroup per CU, and regressed to 74.4 ms /
225.6 pp512.

Closed as a documented negative, not deleted: the implementation is kept on
`archive/iter4-direct-gather` (`fda2f760a`) and as `iter4-direct-gather.patch`;
the failed probe is `archive/iter4-staging-probe` (`dc48e3749`). It is a strong
candidate again if a future dequant path (packed LDS, 16 elements/lane) makes
the per-element instruction cost cheap. Revisit at 16K first; ask before any
64K/128K run. Root cause: `bench/results/archive/iter4/ROOT-CAUSE.md`.


## 2026-12-11: roofline correction — 8 CU, not 16

`METHOD.md` carried FP32 6.144 TF / FP16 12.3 TF / int8 24.6 TOPS, exactly 2x the
real 8 CU / 512 SP part (3.072 / 6.144 / 12.3 at 3.0 GHz). The error came from
using 16-CU (890M-class) numbers. Consequence: dense int8 MMQ is at ~30% of this
device's int8 peak, not ~14%; the absolute deficit is unchanged but the headroom
is 3.3x, not 6.5x. `amdgpu_top` reports a generic 6144 GFLOPS FP32 table value;
the measured f32 GEMM (2.31 TF = 75% of 3.072) corroborates the lower peak. The
iter5 planner caught this from the 16K perf log; the fix is canonical now.


## 2026-12-11: peak-op measurement corrects the roofline again

`peak_ops` (burn + one case, ~2.9 GHz) measured f32 3.23–3.61 TF, f16 4.26–4.34
TF, q8_0 MMQ 4.89–5.47 TF, DRAM add 102.3 GB/s. The 3.072 FP32 peak is
disproven by f32 >3.072 at 2.9 GHz; the vendor/third-party peaks are FP32 6.14,
FP16 12.29, INT8 12.29, INT4 24.58 (TechPowerUp). The kernels sit at 52–59%
FP32, 35% FP16, 40–44% int8-class. Balanced vs performance is within 2%, so
stock balanced stays the evidence config. Size sweep: 4096³ is representative
for q8_0 (5.47), 2048³ is too small (4.35), 8192³ is not better (5.36); q5_K FFN
throttles inside the case (1.79 GHz) and must be clock-normalized.

## 2026-12-12: igpu moves to `igpu-20261212` (first dual Vulkan+HIP release)

`igpu` had been frozen at `63dea6ee9` (Vulkan only, base `a48159cd9`). It now
tracks the doc's model: upstream `0528f5a21c` + the five patches in
`patches/series` + one CI commit that adds `.github/workflows/build-igpu.yml`.

| check | dual | single-backend | delta |
|---|---:|---:|---:|
| 16K pp512 Vulkan0 | 258.86 | 260.74 | −0.72 % |
| 16K pp512 ROCm0 | 258.89 | 258.20 | +0.27 % |
| 8K PPL Vulkan0 | 1.8378 | 1.8378 | 0 |
| 8K PPL ROCm0 | 1.8425 | 1.8425 | 0 |
| FA ops Vulkan0 | 6156/6156 | 6156/6156 | equal |
| FA ops ROCm0 | 4532/4532 | 4532/4532 | equal |

64K pp512 (record only): Vulkan 232.56, ROCm 145.55. The single-backend
baselines were built from the same tree so the 1 % gate is not confounded by the
24 upstream commits since `a48159cd9`. Evidence
`results/igpu-CHECKLIST-20261212.md`.

Two findings worth keeping:

- **The workflow commit is load-bearing.** GitHub only runs a workflow that
  exists on the pushed ref, and the base is upstream `master`, which has no
  `build-igpu.yml`. The previous release had it as a branch-only commit, so the
  next autobuild would have silently shipped a branch with no CI. Now
  `igpu_update.sh` copies and commits it every time.
- **HIP skips FA cases instead of failing them.** `test-backend-ops -o
  FLASH_ATTN_EXT` reports 4532/4532 on HIP and 6156/6156 on Vulkan; 1678 HIP
  cases are `not supported`. The gate is equality with the single-backend build,
  not a fixed denominator, and dual matches single exactly. The older
  "6155/6155 per device" note was the total case count of that revision.

Tooling added: `bench/check_igpu_release.sh` (serially runs the runbook
checklist, device-bounded, writes `summary.txt`/`verdict.txt`).

CI: `Build igpu` green on `bf20001a4` (run 48994277278), artifact
`llama-igpu-gfx1152-bf20001a4d…` with both `libggml-vulkan.so` and
`libggml-hip.so`. `igpu-rebase-check` replayed the series 5/5 on upstream
`5b65817405` while the release was shipping — drift is currently zero.
The upstream push-triggered workflows that exist on the branch also run green
(python type-check, pre-tokenizer hashes, ops docs); they are cheap, and
removing them would break the rebase-first contract.

## 2026-12-13: moved out of HANDOFF (historical, superseded by CHECKLIST.md)

These sections were the working plan of earlier iterations. They are kept as
record only; the live plan is `CHECKLIST.md` and the live state is `HANDOFF.md`.

## Next

1. **Bottleneck analysis is done and reconciled:
   `results/BOTTLENECK-ANALYSIS-2026-12-12.md` (§14) +
   `results/RECONCILE-2026-12-12.md`. Pick iter8 from it.** Ranking (share of wall
   16K/64K, expected e2e): (1) **FA long-KV efficiency**, 20.5%/49.7%, **22.4% of
   decode** (top decode kernel, 12.68 ms/token), +2.1..4.1%/+5.0..9.9%, med-low
   confidence, high risk (256 VGPR + spills; iter4's FA attempts regressed);
   (2) **`concat_non_cont`** 2.0%/1.2%, +1.1..1.4%, **high** confidence, 1 day,
   bit-exact; (3) **q8_0 `m=260 k=8192`** 4.0%/2.2%, +1.0..1.4%, med.
   `dsv4_hc_pre` is at 1.11x Vulkan parity (~10% left) and is **dropped**; the
   host/PLE gap (H1) is **demoted**: 1.1% steady state, backend-independent
   (VK 110 ms vs HIP 115 ms), boundary-only on the sync-bracketed pass, no PLE
   transfer. MoE, dense GEMMs, iter4 FA gather and iter7 LDS are closed with
   measured reasons.
   **Trace rule:** no rocprofv3 deeper than 16K on this host (a 64K trace
   hard-crashed the machine on 2026-12-12 08:32); the runbook is capped and
   refuses >16384 (`b5a3a07911`). 64K/128K are e2e-only, bounded, `UM=0`.
   Remaining safe probe for rank #7 (f16 KV sparse): one **16K f16 trace** plus
   a **64K f16 e2e with no profiler**, then `r16`/`r64`; do not run the old 64K
   trace.
2. **iter7 is landed locally; iter6 is closed and also kept local. No PRs for
   either** (user chose iter7 over a PR for iter6). Evidence:
   `results/TUNING-VERDICT-iter7.md`, `results/iter7-gdn-unfuse.patch`,
   `results/TUNING-VERDICT-iter6.md`, `results/iter6-dsv4-hc-post.patch`.
   Worktrees `src/llama-hip-iter7` (`hip/iter7`, working tree clean) and
   `src/llama-hip-tune` (`hip/iter6`, uncommitted). If a PR is wanted later the
   diffs are ready; CUDA is CI-only. Do not rebuild either number without
   `UM=0`.
3. Vulkan iter5 (dense int8 A-prefetch) is queued as a ~1% prefill win; implement
   only if ROCm stalls or as a small safe follow-up. iter5.5 SoA FA is queued
   behind it; E0 is the first gate.
4. **#34371 is updated and awaiting review/CI** (rebased onto `a48159cd9`,
   2 commits, reply posted 2026-12-12). No further push or comment until the
   reviewer or a maintainer responds.
5. `main` has the `igpu-release` workflow (rebase, Vulkan build, release,
   failure issue); enable Actions and run it once manually to seed the release.
6. Keep the forced 4K sparse KLD for sparse changes; a 16K full-vocab KLD is
   not feasible on this host.
7. Keep using the target repo's `skills/code-review/SKILL.md` on the committed
   tip before any PR.

## Measurement build-out (before iter5 implementation)

- `bench/tools/peak_ops.cpp`: f32/f16 GEMM, q8_0/q5_K/q6_K MMQ, DRAM stream,
  FA. Settles the open int8 question (12.3 vs 6.144 TOPS) and refreshes the
  measured peaks with date/driver/clocks.
- `bench/tools/vk_pipeline_stats.cpp`: VGPR/SGPR/LDS/spills/occupancy from
  `VK_KHR_pipeline_executable_properties`, keyed to shader/spec constants.
- `bench/tools/vk_counters.cpp`: enumerate `VK_KHR_performance_query`; enable
  around one dispatch if the counters are useful.
- `peak_ops` is built and measured (2026-12-11): f32 3.23–3.61, f16 4.26–4.34,
  q8_0 4.89–5.47 TF, DRAM add 102.3 GB/s at ~2.9 GHz. Vendor peaks: FP32 6.14,
  FP16 12.29, INT8 12.29, INT4 24.58 (TechPowerUp). Balanced vs performance
  within 2%; keep stock balanced.
- `VK_KHR_performance_query` + pipeline properties are the profiling path.
  debugfs is not feasible here, so umr/RGP are out.
- Update `HARDWARE-gfx1152.md`/`ROOFLINE.md` with measured values and have the
  user spot-check the official citations.

## HIP spike (2026-12-11) — depth and phase change the ranking

ROCm 10.2 stack (`hipconfig --version` reports HIP 7.17.0; clang 24) in the Arch `steambox` distrobox sees gfx1152;
hipBLAS/hipBLASLt work. Built `hip/spike` from `igpu` `63dea6ee9` with the
documented HIP args.

**Runtime correction (2026-12-11): use `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`.**
Unified memory was wrong for Qwen4 on this APU. Serialized arms:
`UM=0` 16K = 16.6 GiB RSS (0.4 anon / 15.6 file), 20.8 GB GTT, 267 t/s;
Vulkan 16K = 19.8 GiB, 20.6 GB, 262 t/s; `UM=0` 64K = 19.1 GiB, 21.5 GB,
153.9 t/s; `UM=1` 64K = 28.2 GiB (21.7 anon), 0.32 GB GTT, 145.3 t/s. With
`UM=0`, HIP uses GTT like Vulkan, `amdgpu_top` shows it, 64K is 5.9% faster,
and 128K fits in the 24.0 GB GTT. An earlier "cudaMalloc failed" was an
overlapping run, not a GTT limit. All iter6 numbers below were collected with
`UM=1` and must be re-validated with `UM=0`.

All HIP runs were bounded by `timeout` because of the ROCm GTT spin bug; Qwen
at 8K and 16K completed cleanly.

Toy ops, HIP vs Vulkan (burn + one case, ~2.8–3.0 GHz):

| op | HIP | Vulkan |
|---|---:|---:|
| f32 4096³ | **0.484** | 3.232 |
| f16 4096³ | 4.703 | 4.261 |
| q8_0 4096³ | 5.471 | 5.386 |
| q5_K 4096³ | 4.714 | 3.778 |
| q6_K 4096³ | 4.455 | 4.133 |
| q8_0 FFN | 5.324 | 4.845 |
| q5_K FFN | 4.756 | 3.668 |
| q4_0 4096³ | 5.860 | 5.683 |
| q4_0 FFN | **6.098** | 5.302 |
| DRAM add | 93.9 GB/s | 102.3 GB/s |

**Case-separated, profiled, -r 3:**

| run | Vulkan | HIP | winner |
|---|---:|---:|---|
| Gemma pp16384 @ d0 | **347.82 ± 0.68** | 230.30 ± 0.31 | Vulkan +51% |
| Qwen pp16384 @ d0 | 287.98 ± 0.82 | **287.46 ± 0.40** | parity |
| Gemma tg512 @ d0 | **29.34 ± 0.10** | 29.29 ± 0.54 | parity |
| Qwen tg512 @ d0 | 21.33 ± 0.20 | **24.13 ± 0.47** | HIP +13% |
| Qwen tg512 @ d16384 | **20.06 ± 0.13** | 18.69 ± 0.11 | Vulkan +7.3% |

At 8K (`pp2048 + tg128 @ d8192`) Qwen HIP was +10% pp; at 16K it is parity.
Gemma is the opposite: Vulkan +54% at 8K and +51% at 16K. The d0/pp128 ranking
(Qwen HIP -32%) was short-batch/engram overhead, not representative.

Per-op, pp16K (full logs in `results/logs/hip-perop/`):

- Gemma: Vulkan total 185 s vs HIP 283 s. HIP's `mul_mat_q<q4_0,32>` is 135 s
  vs Vulkan's `MUL_MAT_ID q4_0` 66 s, and HIP FA is 80 s vs Vulkan 53 s. Vulkan
  wins both the q4_0 MoE and FA at 16K.
- Qwen: Vulkan 212 s vs HIP 214 s. HIP wins the MMQ paths (IQ4_XS 33 vs 40 s,
  q5_K 22 vs 26 s, q4_K 20 vs 23 s, q8_0 ~26 s vs ~27 s), but loses
  `gated_delta_net` (20 vs 12 s), `dsv4` (15 vs 8 s), `concat` (5.4 vs 3.2 s)
  and is level on FA (26 vs 27 s). That offsets the MMQ gain at 16K.
- tg512: both are matvec-dominated. Gemma is parity (q4_0 `mul_mat_vec_q` 43 s
  vs Vulkan 40 s). Qwen HIP wins q8/q6 matvec but loses q5_K; net +13%.

The q4_0 toy is **higher** on HIP (FFN 6.10 vs 5.30, square 5.86 vs 5.68), so
Gemma's q4_0 loss is the MoE/`MUL_MAT_ID` dispatch, not the q4_0 ceiling. That
is a concrete, upstreamable HIP fix.

Qwen decode does not survive depth: HIP is +13% at d0 but -7% at d16384; the
depth penalty is -22.5% (HIP) vs -6.0% (Vulkan). Vulkan wins 16K decode.

Conclusion: no switch. Qwen4 is parity at 16K prefill, Vulkan wins 16K decode,
Gemma is a Vulkan prefill win, and HIP's MMQ advantage is offset by
GDN/dsv4/concat and the MoE/ID path. No 64K/128K run.

HRX is not applicable: `docs/build.md` targets TinyStories-15M and supports
only MUL_MAT q4_0 x f32, SET_ROWS/CPY/DUP/CONT/FILL; it is not a Qwen/Gemma
path and has no NPU device selection. Dropped.

## HRX spike (2026-12-11) — experimental, not usable for the target

The old `docs/build.md` HRX section is stale. The current general backend is the
AMD-Ecosystem `llama.cpp` branch `hrx-integration` (4c6ce60, June 2026) against
`ROCm/hrx` `e8275fbb` (June 2026); it has kernels for q4_K/q5_K/q6_K/q8_0,
FA decode/prefill, GDN, MoE and SwiGLU. Built the HRX SDK and `llama-bench` for
gfx1152; `--list-devices` shows only `HRX0` (GPU). No NPU device is exposed:
the HRX runtime has XDNA/NPU support, but the llama backend enumerates
`hrx_gpu_device_count` only.

Results on HRX0:
- TinyStories-15M q4_0 (backend validation): pp128 6702 t/s, tg32 508 t/s.
- Gemma4 QAT Q4_K_XL: pp128 **41.3** t/s, tg32 **13.9** t/s (Vulkan/HIP are
  ~300 pp / ~25 tg). The HRX path is experimental and far from competitive.
- Qwen4 IQ4_XS + CPU engram: **failed to load** ("failed to load model");
  IQ4_XS/split/engram is not supported by this backend path.

HRX is not a switch candidate. It also needs an exact llama-branch/HRX-SDK
pairing; the ROCm/llama.cpp CI pin and the HRX source do not agree on the API
(`constant_count`, stream flags, `hrx_gpu_shutdown`), and the docs are behind.
No PR; keep it as a research note only.

## iter5.5 (queued after iter5): Vulkan SoA gather

Revisit the q8_0 sparse gather with a **structure-of-arrays row layout**, not a
change to `block_q8_0` (34 B: f16 scale + 32 int8, 8.5 bpw). A 256-element row is
still 272 B as `f16 d[8]` + `int8 qs[256]`, but `qs` is 16 B aligned and one
16 B load covers 16 elements. This attacks the actual instruction bottleneck
without changing the file format.

Three tests, in order:

1. **E0 timing diagnostic (throwaway):** replace `dequantize4` with a plain load
   (garbage math) and measure at 16K. If FA falls to the f16 floor (~37.8 ms),
   dequant instruction cost is the target; if it stays ~41 ms, the layout
   rewrite will not pay.
2. **E1 SoA scratch (upstreamable):** convert the q8 KV cache to an SoA q8
   scratch once per layer/ubatch (same 272 B/row, half the bytes of the f16
   scratch), then gather with 16 B/lane loads and dequantize 16 elements/lane.
   Same dequant formula and f32 accumulation; KLD gate unchanged.
3. **E2 global KV SoA layout (fork-only, `igpu`):** store the KV cache directly
   in the SoA layout, removing the conversion pass. This is a homegrown
   performance patch for the `igpu` release, not an upstream proposal: it
   changes the KV representation seen by other ops. Still generic across models,
   still KLD-gated, documented and reversible.

Rules: 16K first; no 64K/128K until a clear 16K win and explicit approval. Keep
E1 on a PR-shaped branch; keep E2 off upstream branches and only merge it into
`igpu` with a manifest entry and task tag after evidence. iter4 stays archived and
untouched.


## 2026-12-13: harness finished, power profile found, first master-vs-master matrix

- **Harness**: `bench/run.py` became the only measurement entry point
  (`b abs|pair`, `suite --plan`, `p`, `op`, `k`, `logits`, `bundle`); the five
  bash runners were deleted. Three real bugs surfaced while validating it: the
  bundle copied `libggml-hip.so` and shadowed the freshly built backend (env
  gates looked inert), `op` parsed the first case row instead of the `--case`
  match, and `b abs` lost its `bin` argument. `bundle` now prints ROCm0 under
  `env -i` and HIP runs need no container (bundle == container to 0.4 %).
- **Host power**: the APU shares one package budget. `balanced` caps it at ~30 W
  and 8 CPU spinners pin the GPU to 600 MHz; `platform_profile=performance`
  lifts it to ~65 W. The `gpu-first` TuneD profile (performance + CPU boost
  capped at 3.5 GHz + `balance_power`) keeps the GPU at 2.71 GHz under full CPU
  load at 50 W, and is mapped onto PPD `balanced`. Prefill +9-15 % over
  `balanced`; decode -1.6 %, inside noise. `bench/host/` has the profile.
- **Suite**: `bench/suite.json` defines the full bench - upstream master vs ours,
  both dual-backend, `pp2048` at 0/16K/64K/128K, `tg128` at 8K/16K/64K, KLD
  pairs from saved logits. Homebrew 1.1.1 retired as a reference; master is the
  only one. Suite runs `-r 5` because the median of 3 lands in the clock ramp
  (same row: 283.7 +/-19.0 at r3, 298.7 +/-0.7 at r5).
- **First matrix** (`cfg1214r5`, base `d6affb538`): +12.6 / +8.8 / +71.5 / +137 %
  HIP at 0/16K/64K/128K over upstream; KLD at the control floor on both backends
  (-9e-6 HIP, -0 Vulkan, top-p 100 %). Published in `BENCHMARKS.md`.
- **Memory bandwidth**: the `amd_df`/`amd_umc` PMUs are present but need
  CAP_PERFMON (EACCES unprivileged; `/usr` is read-only so setcap needs a copied
  interpreter). Reader `bench/tools/dram_counters.py`; calibrated against the
  `dram_add` proxy (88.8 vs 89.6 GB/s). 16K prefill moves 38 of ~89 GB/s, so it
  is instruction-bound, not bandwidth-bound.
- **Decode**: HIP collapses with depth (18.2 -> 8.6 t/s at 64K) and upstream HIP
  does the same without #32741, so sparsity is ruled out. Evidence
  `results/DECODE-DEPTH-2026-12-13.md`.
- **Cleanup**: agentic suite, private-mirror setup, tester/workingset drivers
  deleted; `kld_upstream.sh` and `check_igpu_release.sh` ported to
  `tools/kld_gate.py` and `tools/igpu_release.py`. strix kept as branch
  `gfx1152-retune` (`src/llama-strix`) for decode mining.

## 2026-12-13: the HIP decode collapse was the quantized-KV dense fallback

- **Trace**: `run.py p --tg` (new) at 8K and 16K plus `GGML_VK_PERF_LOGGER=1` at
  the same depths. Only attention grows with depth: HIP `flash_attn_ext_vec`
  767 -> 1492 us/call (7.7 -> 14.9 ms/token), Vulkan `FLASH_ATTN_EXT` 173 -> 272,
  every matmul/GDN class flat. With **f16 KV** HIP switches to
  `flash_attn_tile` at 68.5 us/call, so the kernel exists and is 21x cheaper.
- **Cause**: `#32741`'s `fattn.cu` keeps a quantized K/V decode on the vector
  kernel unless GQA >= 12 (tuned on gfx908/gfx1100/gfx1201). This model is GQA 8,
  so q8_0 decode ran the dense O(n_kv) kernel, re-reading shared K/V 8x.
- **Fix** (7th patch): on RDNA3.5 the threshold is 8. Same-binary A/B
  (`GGML_CUDA_FA_TILE_DECODE=12` control): `tg128` 8K 18.22 -> 20.33, 16K 15.78
  -> 20.03, 64K 8.58 -> 18.32 t/s. Prefill unchanged (294.8 vs 295.7 at 16K).
  12K decode-shaped PPL (`run.py ppl --ub 1`) 4.7780 -> 4.7672, the tile arm
  being the more accurate one.
- **Harness**: `run.py p` gained `--tg`/`--kv`/`--env`; `trace_bins.py --decode`
  sums the trailing per-token bins; `tools/vk_perf.py` parses the Vulkan logger;
  `run.py ppl` runs perplexity with an explicit ubatch for decode-path checks.
  `run.py p` now picks `*_kernel_trace.csv` (rocprofv3 also emits agent info).
  Evidence: `results/DECODE-FA-GATE-2026-12-13.md`.

## 2026-12-14: GDN chunk-prefill fusion attempted and rejected on performance

- Folded the GDN conv + SiLU + q/k L2 norm + gate/beta into
  `gdn_chunk_prep_kernel` (graph gather + skip, raw `x`/state/taps passed in,
  gate `GGML_CUDA_FUSE_GDN_CHUNK`). Same-binary A/B, `-r 5`: **16K -1.6 %**
  (two orders: -2.44 / -0.72), **64K +0.6 %**. Below the >=2 % rule -> reverted.
- Numerics were not the problem: chunk-vs-sequential 0.0119 mean KLD, fused-vs-
  chunk 0.0117, fused-vs-sequential 0.0086 (ctx 512, chunks 1, ub 512). The
  fusion adds no drift beyond the chunk path it accelerates.
- Cause of the slowdown: the fused conv has no LDS staging, so `x` is read from
  global once per tap (4x the bytes) and the conv+norm work sits on the prep
  kernel's critical path. The launches saved ~0.5 % of kernel time; the reads
  cost more.
- Prior art (checked after implementing, which was the process failure): upstream
  #33868 already fuses the prologue into the sequential kernel, excludes the
  chunk path, and matches `rms_norm_f32`'s sum order exactly; strix already has
  the chunk-path version via an override map plus the output norm. A future
  attempt starts from those, with LDS-staged `x` or only norm/gate fused.
- Methodology: the standard `-c 512 --chunks 4` KLD packs 4x128 tokens and never
  exercises the chunk path; chunk-path changes need `--chunks 1 --ub 512`.
- Also found: `-ub 2048` with the 4-sequence batch caused a global OOM (sway was
  an OOM victim, not a GPU hang). Perplexity stays at `-ub 512`.
- Evidence: `results/GDN-CHUNK-FUSION-2026-12-14.md`.

## 2026-12-14: project-local OpenCode setup, and the loop contract enforced

- The session now runs from the repo root (`.opencode/opencode.json`): `git
  push` and `gh pr create/comment/review/merge` ask before running.
- Skills moved project-local: `llama-bench-workflow` (prior art, loop, run.py
  only, memory caps, KLD shape per path), `vk-tuning-loop`, `vk-pr-gate`; the
  global `vk-*` copies were deleted (course/study skills stay global).
- Loop agents added under `.opencode/agents/`: planner and reviewer read-only,
  implementer edits/builds/correctness only, tester owns the GPU. `planner`
  smoke-tested; config reloads live.
- Reason: the 2026-12-14 GDN fusion iteration skipped prior art until after the
  implementation and benchmarked before a reviewer accept. The contract in
  `bench/docs/TUNING-ROLES.md` is now also encoded as skills/agents so the next
  iteration starts from a plan and a fresh-context review.

## 2026-12-14: iter10 producer-side q8_1 (#34122) - no effect on Qwen4, real on gemma4/qwen35moe

- Planned §2c through the loop (planner -> implementer -> reviewer -> tester).
  Prior art verified: #34122 (am17an, +333/-19, 7 files), #33426 (draft, +1315,
  no prefill number), #30489 (GLU into q8_1). #34122 applies cleanly on
  `14c8f565c` and is self-gated (`GGML_CUDA_CONVERT_SCRATCH`, default on).
- Split the iteration: stage A = port #34122 verbatim (norm*w -> q8_1 for MMVQ,
  decode only), stage B = our MMQ emitters (`dsv4_hc_pre` + shared copy). The
  reviewer accepted the code and caught four measurement-contract errors in the
  plan (wrong gate name -> both arms identical; prefill arms null by construction
  because the reservation is 8 rows and MMVQ needs ne11 <= 8; a census arm that
  did not exist; accept criterion had to be the decode branch).
- Measured on Qwen4 (8K/64K tg, 16K pp null-check, ppl --ub 1): paired deltas
  -0.2 % / -0.8 % / -0.2 %, PPL identical to 4 dp. The trace showed why: the
  emitter instantiation never runs, per-ubatch kernel counts are identical, and
  `quantize_q8_1` is 58509 in both arms. Qwen4 has no eligible edge - the
  hyper-connection and PLE norms merge `n_embd x hc` into one row (ne0 5120 vs
  20480) and the GDN gated norm has a sigmoid node between norm and mul.
- Re-screened on the qualifying topologies: gemma4 (Gemma4-26B-A4B) and
  qwen35moe (Groot-19B-A3B) both launch the convert instantiation (2281 / 2029
  calls) and cut MMVQ quantize launches per token 236->90 and 311->120. Decode
  `tg128@8K`: gemma4 +2.7/+1.1 % (two order-reversed rounds), groot +6.1/+0.7 %
  (its second off round read 6 % high, so magnitude uncertain). Reproduces
  #34122's 266->90 and 311->120.
- Decision: revert stage A (a no-op on the published model does not ship), track
  #34122 upstream, keep the mechanism evidence in
  `results/Q8-PROD-QUANT-2026-12-14.md`. §2c for Qwen4 is stage B only, ceiling
  ~1.1-1.4 % with the head-of-chain risk that sank 2a.
- Harness bug found: `run.py p` on models without an indexer exits 0 and writes
  a header-only trace file (`trace_bins.py` cannot cut bins); recorded in
  CHECKLIST.

## 2026-12-14: `_fq` - fused-quantize matvec ships as the 8th patch (decode +10 %)

- Ported strix's `mul_mat_vec_q_fq`: the per-matvec q8_1 activation quantization
  moves inside the matvec block, so the separate launch and its global write+read
  disappear. Two corrections were needed for this tree: the block sum must be the
  integer sum `quantize_q8_1` uses, and the K-quant wide kernel must replay HIP's
  DPP order (strix's is CUDA-ordered).
- Measured `tg128`, 3 order-reversed rounds, same binary, gate 0 vs 2: 8K 20.4 ->
  22.5, 16K 20.1 -> 22.3, 64K 18.7 -> 20.2 t/s (+9.9 / +10.6 / +8.0 %). That
  takes HIP decode past Vulkan (21.28 / 20.92 / 19.18) for the first time.
- Mechanisms proven by trace: `quantize_q8_1` 57946 -> 20595 launches,
  kernels/token 2204 -> 1912, matvec mean 75.9 -> 68.2 us/call. Bit-exact:
  `ppl --ub 1 --ctx 12288` reads 6.3359 +/- 0.10017 on both arms with identical
  per-chunk values.
- Prefill unchanged, as designed (the path declines at `ncols_dst != 1`): two
  order-reversed pairs at 16K and one at 64K; the sign flips with run order, so
  the difference is drift.
- Stage sweep: stage 1 (Q8_0/Q6_K) gives no gain, stage 2 (Q4_K/Q5_K wide) is the
  win, stage 3 adds nothing. Ship stage 2.
- Prefill lead handed to iter13 from the ubatch traces: `concat_non_cont` costs
  12.5x for 2x the rows and the IQ4_XS 32-column tile 3.9x, while the dense MoE
  tile improves 25 %/token. Upstream PR #28303 (Casten-Wang, RDNA3.5 tiled
  transpose for F32 concat) is the prior art for the first half.

## 2026-12-14 — the engram is lazy-mmap, not an anonymous `-ot` buffer

The perplexity `-ub` cap was recorded with a mechanism: "the 20.7 GiB
`per_layer_token_embd` is an anonymous CPU buffer (`-ot`), leaving ~9 GiB of
headroom". The mechanism is wrong. `TENSOR_READ_LAZY` is in this base
(`llama-model-loader.h:70`), `llama-model.cpp:2015` marks the PLE tensor, and the
harness runs `-lm mmap -lzm on`, so the tensor is read on demand out of the
mapped file and the loader says so: `per_layer_token_embd.weight (size = 20752
MiB) lazy read enabled`, `enabling prefetch for 'per_layer_token_embd.weight'`.
It costs reclaimable page cache, not RSS, and `-ot per_layer_token_embd=CPU` is
ignored for lazy tensors (`lazy_read::buft()` forces the host buffer).

Consequence: the 2026-12-14 `-ub 2048` global OOM was *anonymous* memory (KV plus
the packed 4-sequence batch working set), not the engram. The rule (stay at
`-ub 512`) is unchanged because it rests on that measurement, but the budget
reasoning behind it is withdrawn. `AGENTS.md` and `bench/HANDOFF.md` updated.

## 2026-12-14 — iter13: the concat tile is rejected, and the ubatch story was misattributed

Ported upstream PR #28303 (Casten-Wang, 32x32 LDS-tiled transpose for F32 concat
on RDNA3.5) behind `GGML_CUDA_CONCAT_TILE`, with the plan's test additions. It is
a **regression**: same binary, `pp2048@16K`, off->on 296.29 -> 278.91 (-5.87 %),
on->off 296.67 -> 292.57 (-1.38 %), 64K -0.59 % / -1.36 %, `-ub 1024`
256.80 -> 233.59 (**-9.04 %**), tg128 unchanged. The sign is negative in both
orders and both depths, so it is not the noise floor. Deleted, not archived:
#28303 stays open upstream and is the right shape for a tree where the copy is
the cost.

Two mechanisms, both from the paired traces in the same session:

- The guard admits **1 of 31** transposed copies per ubatch (39/39 bins at
  ub 512, 19/19 at 1024; 41 concat calls total = 31 transposed + 10 cont). The
  plan assumed all 42.6 ms/ub was the pathological pattern.
- The tile is **1.7x** on the call it does take (0.803 vs 1.374 ms), not the 3x
  the falsifier demanded and not the 5.5x the PR measured on gfx1151. With all 31
  calls tiled the ceiling is 0.032 ms/token = **1.0 %** of `-ub 512`, below the
  2 % bar. At `-ub 1024` the tile makes the 30 remaining old-path calls 4.8x
  slower (3.70 -> 17.71 ms each) and the ubatch total +16 %; that interaction is
  unexplained and is the reason not to try a second copy variant.

Corrected attribution (gate-0 traces, shipped binary): the ubatch penalty is
+0.304 ms/token (+8.9 % in the trace, +15.4 % e2e) and **the IQ4_XS J=32
instantiation is the whole of it** (0.475 -> 0.945 ms/token, +155 % of the net
delta). The concat is 0.083 -> 0.112 ms/token, 9.5 % of the gap, and 2.4 % of
`-ub 512`. The plan's 510.89 ms/ub figure (from the pre-`_fq` trace) is 114.87
ms/ub here, 4.4x smaller, and the ubatch penalty itself shrank from -34 % to
-13.3 %: `-ub 1024` was 227.4 t/s in that session, 256.80 now.

Correctness was never the problem: 357/357 CONCAT both gate states (incl.
`state_width 9`, `channels 8192`, `ne[2] 2`, `ne[3] 2`), KLD at the floor on all
three arms including the history arm (`--ctx 2048 --chunks 1` -0.000011, max
4e-6, top-p 100 %), chunked-vs-single-shot 7.1085 vs 7.0754. Evidence:
`results/TUNING-EVIDENCE-iter13.md`, verdict `results/CONCAT-TILE-2026-12-14.md`.

Also this session: `tuned.service` had been OOM-killed since 04:31 (the
`-ub 2048` perplexity OOM) and was restarted before the matrix; the profile was
already applied and sticky, so the arms are comparable, but `tuned-adm active`
must be checked before any future session.

## 2026-12-14 — #34371 merged upstream, the series drops to 7 patches

`vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache`
merged as **`51071835c`** (jeffbolznv, 14:39Z / 20:09 IST), after jeffbolznv and
0cc4m approved and all 32 CI checks passed. It ran from 2026-12-11 with one
revision (the per-type shader edits collapsed into a single
`dequant_transpose.comp`).

Consequences, done immediately in the harness repo: the patch file and its
`manifest.tsv` row are **deleted** (AGENTS "upstream first"; git history is the
archive) and `patches/series` drops to **7 patches**. `STACK.md` marks the row
merged. The worktree rebase is **deferred until the iter14 matrix finishes** —
the tester is measuring on the current build, and rebuilding under it would
invalidate the run.

Why the patch was worth carrying: +64-72 % prefill at 64K on Vulkan, PPL
identical, 6155/6155 — the largest single Vulkan number in the project, and the
reason Vulkan prefill at 128K is +46.9 % over upstream.

## 2026-12-15 — rebase onto 330962f16d, iter15 closes at -ub 512, harness §7, refresh cfg1215r5

- **Upstream moved.** Our Vulkan dequant+transpose patch merged (`51071835c`,
  PR #34371) and was dropped from the series; dense tile-quant (`fe1563f36`) is
  now upstream, so entry 8 `hip-fa-sparse-quant-kv` (numbered 9 at the time, before A1b
  became entry 9) shrank to the sparse-only
  delta (5 files, +169/-18); #34513 moved `flash_attn_combine_results` to
  `fattn.cu`, so 4 of `hip-sparse-tile-rdna`'s 9 commits were re-applied there
  (same 27 hunks, +335/-224). Series rebased to `fork-dual` `bb24a6211` (16
  commits on `330962f16d`); patches regenerated and apply clean via
  `igpu_update.sh` on upstream/master `4897f07624`; reference
  `llama-upstream-dual` rebuilt at the same base. Build rc=0; `FLASH_ATTN_EXT`
  4546/4546 both gate arms (was 4537; +9 upstream cases), `CONCAT` 253/253.
- **iter15 (prefill) closed — `-ub 512` stands.** Step 1 op-level: cap J at 16
  for routed-MoE IQ4_XS ncols<=32 gave 2.588x (qwen4-like) / 2.385x
  (qwen3-like) at ncols 32, ncols 16/64 null; trace showed J=32 248-VGPR
  replaced by J=16 176-VGPR (grid Y 2048->3072); wide 256t/I=128 row 1.06x,
  dropped. Step 2 e2e rejected: ub1024 gate 1 vs ub512 was +5.45 % f / -8.56 %
  r at 16K, +5.28 % / +1.30 % at 64K (the gate removes the J=32 penalty 1.21-
  1.26x same-order, but no larger ubatch reliably beats 512 in both orders);
  gate-null/decode/PPL guards passed. Step 3 coalesced IQ4_XS loader (LDS
  staging, 30,784 B) was 1.78x SLOWER op-level (3.58 vs 2.01 ms, trace per-call
  3.89->6.24 ms) and its runtime branch raised gate-0 VGPR 176->232; math was
  exact (1561/1561 both gates, PPL 7.1085 identical) but performance failed.
  Both patches reverted; evidence `TUNING-EVIDENCE-iter15.md`.
- **Harness §7.** `run.py server` (private llama-server, -np/--kvu/--cache-reuse,
  concurrent /completion, aggregate/per-stream metrics + jsonl), `bench/mmproj.py`
  (llama-mtmd-cli under run.py's package_busy/gpu_busy guard), `run.py p` now
  fails loudly on a model without indexer (no header-only txt/summary),
  `-r` defaults confirmed (b=3, suite=5), suite.json gained 128K decode; fixed
  `cmd_suite` missing `args.ub` exposed by the first refresh launch.
- **Bench refresh `cfg1215r5`** (full suite 02:50-05:36 + shipped-gate decode
  arm, both builds on `330962f16d`): prefill pp2048 HIP 391.1/298.4/267.1/236.6
  vs upstream 350.9/269.2/153.1/96.1 (+11.5/+10.9/+74.5/+146.3 % at
  0/16K/64K/128K); Vulkan 356.4/281.7/254.6/226.8 vs 360.2/278.5/188.7/154.6.
  Decode tg128 shipped gates (`MMVQ_FQ=2` + `FA_SPARSE_QUANT_KV=1`) HIP
  23.12/22.65/20.49/17.96 vs upstream 20.72/19.78/15.62/12.39 (new 128K row);
  Vulkan 21.99/21.14/19.62/17.40 vs 22.05/21.13/19.58/16.96. KLD vs upstream
  at the control floor on both backends; HIP-vs-Vulkan 0.023563 / top-p 93.039 %
  identical in ours and upstream.
- **NPU / Zest reference assessment** recorded in
  `results/NPU-ZEST-REFERENCE-2026-12-15.md`; `METHOD.md` notes that backend
  changes inherently shift KLD (Vulkan vs HIP too), so a new backend is judged
  cross-backend, not on the same-binary 0.000000 gate.

## 2026-12-15 (evening) — A1b accepted: generic `GET_ROWS_RAW` + raw indexer K gather

- **What landed.** `patches/get-rows-raw-idx-k.patch` (3 commits, 16 files
  +397/−5, series entry 9) adds generic `GGML_OP_GET_ROWS_RAW` /
  `ggml_get_rows_raw` (row-byte copy preserving type; CPU reference + meta
  split + CUDA/HIP kernel with alignment/occupancy gates), and wires the Qwen4
  QSA pooled K gather to it behind `LLAMA_IDX_K_RAW=1` when the indexer cache
  is quantized and `resolve_fused_ops` confirms the raw gather + quantized
  `lightning_indexer` stay on the layer device. Default gate 0 (off path
  identical); shipped config enables `=1` in `bench/suite.json` alongside
  `_fq=2` and `GGML_CUDA_FA_SPARSE_QUANT_KV=1`. Reviewer verdict: revise
  (exact comparison, uint4 case) then accept on `4245fa2a5`.
- **Evidence** (`results/TUNING-EVIDENCE-iter16.md`; raw runs `i16-*`).
  Correctness `GET_ROWS_RAW` 9/9, `LIGHTNING_INDEXER` q8_0 1/1 vec + 1/1 tile,
  full 294/294, `GET_ROWS` 242/242. Ops: raw gather 21.22 µs (74.1 GB/s),
  q8_0 indexer 13.82 µs vs F32 27.84 µs. HIP decode shipped-gate pairing:
  64K **+6.4–7.8 %** over 3 order-reversed rounds; 16K 5 rounds all positive,
  **mean +2.24 %** (median +1.77 %, pre-registered 3 rounds +0.31/+1.62/+3.28
  %, two added +1.77/+4.22 %); 8K no regression over 7 rounds (median +0.69 %,
  side means equal, one isolated outlier); prefill `pp2048` +0.97 % @16K and
  +1.16 % @64K; F16 flat. Trace 16K: pooled dequant gather 137.3→43.6 ms and
  q8_0 indexer 46.2→24.2 ms over 128 bins, median bin 40.1→39.2 ms (+2.3 %
  kernel rate), chain 1.434→0.558 ms/token. Quality: KLD −0.000009 mean /
  1e-6 max / top-p 100 % (control floor), PPL ub1 12288 4.7690 identical.
  Vulkan stage-1 probe logs not supported/disabled, 16K pair flat.
- **Acceptance note.** 64K clears the 2 % bar; 16K weaker order pairing is
  below 2 % (mean +2.24 % over 5 rounds), accepted under the plan's
  pre-registered exception: exact quality, bytes/work strictly removed,
  prefill no loss, smaller pooled activation (not a serving-slot capacity
  claim; the ~6 MB/layer at 64K saving is below the 100 MB rule). Vulkan
  stage 2 (raw shader) is optional follow-up. Test-only commit `89504443d`
  removed duplicate `lightning_indexer` perf registrations so `run.py op`
  selects one row.
- **Docs.** `BENCHMARKS.md` A1b section + notes, `README.md` payload/headline
  row, `STACK.md` row 10 + section, `suite.json` third gate; published
  `cfg1215r5` matrix remains the pre-A1b baseline and the next suite refresh
  measures the three-gate shipped config.

## 2026-12-15 (late) — patch replay context refresh for upstream/master `603610e1d6`

The `igpu rebase check` failed on the A1b commit because upstream/master had moved
past `330962f16d`: `hip-gdn-chunk-rdna35.patch` conflicted on the
`ggml-cuda/common.cuh` include split (`#34725`, `ca230f755`), and
`hip-fa-sparse-quant-kv.patch` conflicted with newly added FA test cases at its
insertion point (`tests/test-backend-ops.cpp`). The whole chain from patch 5
through patch 9 was regenerated with fresh context on upstream/master
`603610e1d6`, keeping semantics unchanged (GDN chunk now includes
`common-context.cuh` and `common-reduce.cuh` for the functions split out of
`common.cuh`; the sparse quant-KV test additions are placed after the new
upstream FA block; later tests patches carry the cumulative test-file context).
Validated exactly like the workflow in a fresh `--no-local` clone with no old
blobs: full series replay (9 patches, 19 commits) passes on `603610e1d6`. The
measured baseline remains `bb24a6211` on `330962f16d`; only the patch files'
replay context moved.

## 2026-12-15 — closed candidates register (moved out of CHECKLIST scratchpad)

These are recorded as closed/do-not-repropose without new evidence (the open-work
scratchpad in `CHECKLIST.md` no longer carries a closed section):

- **Main-model re-quant** (owner decision 2026-12-14, CHECKLIST §5): value-changing,
  no equivalence proof; re-open only as a separate GGUF with documented trade.
- **iter15 / prefill at `-ub 512`**: cap-J16 lost the both-orders e2e accept;
  wide row below bar; coalesced IQ4_XS loader 1.78× slower. Evidence
  `bench/results/TUNING-EVIDENCE-iter15.md`.
- **Concat tile** (#28303 port): rejected, deleted (`bench/results/CONCAT-TILE-2026-12-14.md`).
- **A2 / `_fq` at k=4096**: never implemented (`MMVQ_FQ=4` clamps to 0); sub-bar.
- **MTP speculative decode** and **n-gram speculation**: closed.
- **#34122 producer-side q8_1 on Qwen4**: no-op; tracked upstream (gemma4 is the
  open case, CHECKLIST §6).
- **GDN chunk prologue fusion**, **norm+scalar folding**: under the bar.
- **`GGML_HIP_NO_MMQ_WMMA`**: wash; WMMA is compiled in and not the lever.
- **ROCm rebuild**: 95% of prefill/closing time is our kernels compiled by clang;
  no lever there; hipBLASLt is the env A/B in CHECKLIST §3.
- **Zest as an adoptable plugin**: b12109-pinned/Vulkan-only; reference only
  (`bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`).

## 2026-12-15 — docs audit cleanup, chart axes, suite config snapshots

- **Charts:** depth charts regenerated as `-v3` SVGs with true linear token
  x-axis (0/16K/64K/128K prefill; 0/8K/16K/64K/128K decode for the published
  matrix) and both axes starting at 0 with a 0 tick at the origin; renderer has
  `--suffix`; style/offline workflow documented in `bench/charts/README.md`.
  Next live suite (`bench/suite.json`) drops 8K decode for 0 so decode ticks
  align with prefill; `bench/suite.cfg1215r5.json` archives the published
  two-gate plan.
- **Audit fixes:** restored `.github/workflows/build-igpu.yml` to `main` and
  made `igpu_update.sh` fail if it is missing; refreshed `RELEASE-igpu.md`,
  `TUNING-ROLES.md`, `STACK.md` numbering/sections, `HARDWARE-gfx1152.md`
  (gpu-first/65 W standard + fixed FP32 note), `HIP-RESOURCES.md` (bf16,
  paths, PPL cap, removed stale plan lists), `METHOD.md`/`PROFILING.md`
  (current `tools/vk_perf.py`, server multi-stream caveat, 27G guard), host
  README uninstall/profile paths, path conventions (`$BENCH_SRC`/`$BENCH_ROOT`),
  KLD/PPL logits memory wording (capacity vs written rows), CHECKLIST scratchpad
  cleanup (closed register moved to HISTORY; §2-retired note), `UPSTREAMED.md`
  historical note, stale stock-1.1.1 example/env comment, `peak_ops`/
  `peak_ops_hip` binaries untracked, and skill/agent alignment (`vk-tuning-loop`/`vk-pr-gate` renamed
  `tuning-loop`/`pr-gate`; acceptance criteria point to TUNING-ROLES; tester
  preflight includes `llama-server`/`llama-mtmd-cli`).

## 2026-12-15 (later) — iter17 library knobs closed null/inert

- CHECKLIST task 0 (formerly §3): runtime knob screen on `iter16-a1b` at
  `89504443d`, HIP `pp2048` with shipped gates fixed, order-reversed A/B/B/A at
  depth 0, `-r 5` (`bench/results/TUNING-EVIDENCE-iter17.md`,
  `TUNING-PLAN-iter17.md`).
- `ROCBLAS_USE_HIPBLASLT=1`: −0.03 % mean paired (no literal in rocBLAS 5.8 /
  hipBLAS; bundle has no hipBLASLt) -> inert. `GPU_MAX_HW_QUEUES=1`:
  −0.39 % (consistent slight loss); `=2`/`=8` screen null; `=8` mean +0.85 %
  but only one direction ≥1 % and above the documented max 4 -> rejected.
  `GGML_CUDA_FORCE_CUBLAS` is compile-time CMake only, not an env knob; env arm
  inert, no separate build made.
- No 16K/64K/decode confirmation needed (pre-registered stop), no config or
  suite env change; CHECKLIST task 0 removed; next task is llama-swap
  integration.

## 2026-12-15 (evening) — llama-swap HIP root cause: TEMP env collision

- **Root cause:** llama-swap config used `TEMP=1.0` (sampling temperature) as
  a model env key; the wrapper passed it to `llama-server`, where `TEMP` is a
  standard temp-directory variable seen by libstdc++/ROCm (`libamdhip64`,
  `libLLVM`). Every profile with `TEMP=` set failed on HIP with `ROCm error:
  out of memory`: text profiles at `ggml_backend_cuda_buffer_init_tensor` /
  `hipMemsetAsync` in `load_tensors`; multimodal profiles at
  `hipStreamCreateWithFlags` inside `mtmd_subcontext::warmup`. QwenJudge and
  GrootChat (no `TEMP=`) worked. Direct A/B: minimal env + `TEMP=1.0` fails;
  config env minus `TEMP` or `TEMP=/tmp` loads. Evidence:
  `bench/results/LLAMA-SWAP-HIP-2026-12-15.md`.
- **Fix (machine-local config/wrapper):** renamed config keys
  `TEMP=` -> `SAMPLING_TEMP=` (temperature values preserved), wrapper passes
  `--temp "${SAMPLING_TEMP:-${TEMP:-1.0}}"` then `unset TEMP`; also added
  third gate `LLAMA_IDX_K_RAW=1`, fixed wrapper `health()` to `curl -fsS`,
  set all 10 profiles `DEVICE=ROCm0`, and removed stale bundle
  `libmtmd.so.1` (deny `libmtmd` in `bench/tools/rocm_closure.py`).
- **Smoke 2026-12-15:** all 10 llama-swap profiles text HTTP 200 sequentially
  (plus GemmaE4B reload), real image requests through llama-swap on HIP 200
  (QwenVisionShort returned "pattern"; GemmaE4B image prompt exercised image
  tokens, 8-token cap went to reasoning). QwenCasual logged non-fatal stale
  slot restore fallback; QwenVision logged 248 MiB mmproj warmup alloc warning
  yet loaded/served. Remaining CHECKLIST §1: near-200K prompt smoke and
  `--fit` smoke/RCA. Machine backups pre-fix in `/tmp/opencode/`.

## 2026-12-15 (late) — llama-swap `--fit` smoke/RCA closed; hand-sized flags kept

- **Fit as-is without `-ot`/`-c` (`-lm mmap -lzm on`)** on Qwen4-35B-A3B IQ4_XS:
  `llama-fit-params --fit on --fit-target 512` chose `-c 207872 -ngl -1` (no
  `-ot`) from `n_ctx_train 1048576`; projection 22,228 MiB use / 513 MiB free.
  Actual server load with those args: 21.1 s, health 200, `n_ctx_slot 207872`,
  peak GTT 22,360.98 MiB, incremental 22,233.57 MiB -> **+5.57 MiB (+0.025 %)
  overshoot** vs projection; sysfs headroom 527.20 MiB vs 512 target. Host
  `VmHWM` 19,775.3 MiB under MemoryMax=27G.
- **`-ot` abort**: `llama-fit-params` with `-ot per_layer_token_embd=CPU -c
  225280` exits 1 (`model_params::tensor_buft_overrides already set by user,
  abort`; fit.cpp:571 / common.cpp:1720, same array is scratch). Server
  `--fit on` with exact QwenAgentLong flags logs the warning and continues as
  a no-op with hand-sized flags: health 200, `n_ctx_slot 225280`, peak GTT
  22,884.48 MiB / 22.348 GiB, headroom only 3.70 MiB at a 366 MB desktop GTT
  baseline (211 MiB at 133 MB baseline). Fit never changes explicit `-c`.
- **UMA memory reporting corrected**: under cross-process GTT occupancy,
  `hipMemGetInfo` does see the load. GrootChat 4096 (~11.25 GiB used, sysfs
  free 11,662.82 MiB): fit reported `using device` 11,884 MiB / breakdown
  11,741 MiB (+221.18/+78.18 MiB optimistic vs sysfs). QwenChat 131072 (~21.35
  GiB used, sysfs free 1,533.30 MiB): fit reported 1,724 / 1,581 MiB
  (+190.70/+47.70 MiB optimistic) and tiny fit still returned no changes.
  The old blanket "`hipMemGetInfo` reports the full 22.35 GiB free while in
  use" note was not reproduced; real optimism is ~0.05–0.22 GiB and sysfs
  `mem_info_gtt_used` remains ground truth. Source: non-HIP UMA
  `/proc/meminfo` fallback is compile-disabled on HIP
  (`ggml-cuda.cu:3376`), but raw `hipMemGetInfo` subtracts GTT use here.
- **mmproj/spec accounting**: GemmaE4BChat adds mmproj worst-case 1,101.80 MiB
  (1,091.41 ROCm0 + 10.40 CPU) to `fit_params_target`, giving margin `>=2115
  MiB` (1024 base + 1091.41 GPU); fit projected 2970 MiB, actual incremental
  4,387.29 MiB (mmproj runtime + draft). External draft model measurement
  fails (`Gemma4Assistant requires ctx_other to be set`) and logs "fitting
  without it" then success fallback. GrootChat shared-model MTP extra context
  measured at `n_ctx 262144`: main 16,909 + MTP context+compute 812 = 17,721
  MiB projected; actual incremental 17,936.59 MiB (+215.6 MiB / +1.2 %);
  margin `>=1024 MiB` logged. No ROCm errors; both served 200.
- **Decision**: keep wrapper `--fit off` on ROCm and hand-sized `-c`; no
  fit-pass code change for llama-swap. Optional upstreamable fit fixes:
  preserve user `-ot` while appending fit overrides, fix external-draft
  `ctx_other` measurement fallback, optionally use sysfs GTT for HIP UMA.
  Evidence: `bench/results/LLAMA-SWAP-FIT-2026-12-15.md`; raw artifacts
  ephemeral under `/tmp/opencode/fit-smoke/` and `/tmp/opencode/fit-smoke2/`.

## 2026-12-15 (night) — Task 1 long-context HIP smoke passed; llama-swap complete

- Direct `llama-server` exact profile flags under `MemoryMax=27G`, minimal env
  (no TEMP), fresh slot dirs, `gpu-first`/`performance`, baseline GTT
  111,267,840 B / 24,000,000,000 B, cold prompt from `corpus-large.txt` sized via
  `/tokenize`, `max_tokens=8` streaming off. All three HTTP 200, no ROCm
  errors/OOM, GTT returned to baseline after TERM.
- **A QwenAgentLong** (`-c 225280 -ub 256 --cache-ram 0`, q8_0 KV, `-ot
  per_layer_token_embd=CPU`, `-lm mmap -lzm on`): 199,515 prompt tokens in
  827.19 s (241.20 tok/s) + 8 decode in 382.1 ms (18.32 tok/s); load 16.19 s;
  peak GTT 23,817,220,096 B = 22,713.87 MiB (22.182 GiB), headroom **174.31
  MiB**, VmHWM 19,685,876 kB. Configured context 225,280 is viable but tight
  (at a 366 MB desktop baseline load alone left 3.7 MiB headroom).
- **B GrootChat** (`-ctx 262144`, bf16 KV, `-np 2 --kv-unified`, `draft-mtp,
  ngram-mod`, `--spec-draft-n-max 2`): 199,503 prompt tokens in 1541.72 s
  (129.40 tok/s) + 8 decode in 762.6 ms (9.18 tok/s); load 7.07 s; peak GTT
  18,170.45 MiB (17.745 GiB), headroom **4,717.73 MiB**, VmHWM 1,727,200 kB.
- **C QwenChat 128K control** (`-c 131072 -ub 512 --cache-ram 1024`, q8_0 KV,
  same tuning/override): 125,524 prompt tokens in 453.67 s (276.68 tok/s) + 8
  decode in 349.9 ms (20.01 tok/s); load 19.10 s; peak GTT 21,415.02 MiB
  (20.913 GiB), headroom **1,473.16 MiB**, VmHWM 19,671,020 kB.
- All `cached_tokens=0` / `cache_n=0` (cold), finish `length` with 8 tokens in
  reasoning_content; prompt_n matched usage. Max viable contexts recorded:
  225,280 QwenAgentLong, 262,144 GrootChat, 131,072 QwenChat.
- Task 1 llama-swap work is complete (root cause/TEMP fix, 10-profile+image
  smoke, `--fit` RCA, long-context smoke). Evidence:
  `bench/results/LLAMA-SWAP-LONGCTX-2026-12-15.md`; raw ephemeral
  `/tmp/opencode/longctx-smoke2/`.

## 2026-12-16 — iter18 BF16 vision graph measured; kept experimental default-off

- **Mechanism:** env-gated `MTMD_BF16_GRAPH=1` in `mtmd-graph.cpp` (vision +
  CUDA/HIP + BF16 linear weights + FA + preflight fallback), HIP BF16 MUL_MAT
  dst, BF16 NORM/fusion, Q/K/V attention boundary casts; off path byte-identical
  (base == off embeddings sha). Branch `iter18-bf16-mmproj` at `784d22660`
  (production `0e20ba4dd` + revise `784d22660`, test-only `e1bf075c3`
  `MTMD_DEBUG_TOKENS`; baseline-dbg `7d5bc543d`).
- **Quality:** exact greedy 64-token equality against baseline-dbg FAILS on
  all four fixed images (`img1024` diverges at token 5), while off == base
  exactly. On-embeddings finite/BF16-representable, mean abs 0.00109, max abs
  0.051, per-token rel L2 median 2.8 %, overall rel L2 3.64 %, cosine 0.99934
  (literal final BF16 round would be 0.17 %). Text KLD control floor
  −0.000009/max 1e-6/top-p 100 % is text-only (perplexity does not load
  mmproj). Ops: NORM 108/108, NORM_MUL_ADD 102/102, BF16 MUL_MAT 22/22,
  FA 4546/4546; mtmd impl/C-API pass.
- **Clock finding / harness (`c59f075c8`):** single-image cold encode starts
  after ~18–20 s load on the clock ramp (~2.3 GHz mean, max ~2.7 during encode;
  decode reaches ~2.9). `--warmup-images 1` puts the second image at steady
  ~2.95–2.97 GHz; `--clock-trace` records timestamped 0.1 s sclk. Cold encode
  +4.33 % (3 rounds, noisy; total flips sign R3); hot max-clock encode **+2.78 %**
  (2.62–2.98 % positive both directions); hot two-image total ~0.3–0.6 %
  (fails 2 % e2e bar; expected 13–16 % encode did not materialize).
- **Decision:** under plan gates not accepted. Keep patch **experimental,
  default-off**, not in suite/series/manifest/upstream. Official Qwen4 weights
  are BF16 but cannot be run here; F32 baseline is not proven gold standard
  (upstream #34457). Validate before drop/upstream with 20–50 PIL synthetic
  images of known ground truth (colors/shapes/counts/text), temp=0 gate off/on,
  scoring correctness; drop if not equal/better. Evidence
  `bench/results/TUNING-EVIDENCE-iter18.md` (plan/verdict alongside).

## 2026-12-16 (early) — Task 2 quality infrastructure + Task 7 doc checker

- **Task 2 harness fix:** `bench/run.py` `run_pairs`/`cmd_suite` quality paths
  now inherit each build's gate env on base/test and merge pair `env`
  overrides (`merge_env`); `logits`/`k` gained `--ub`. Real suite pair
  `task2-envfix` summary note records all three gates on both sides; KLD mean
  0.000001, max 0.000042, top-p 100 %.
- **Task 2 tool patch:** `tools/perplexity/perplexity.cpp` streams log-softmax
  and KLD per batch when `num_batches > 1`, removing the `n_ctx * n_vocab * 4`
  f32 reserve (11.4 GiB at 12,288) and the full-chunk `log_probs` buffers in
  PPL/save-logits and KLD paths; per-batch workers capped at `n_token`.
  Branch `tools/kld-stream` at `fca76e14b` on `iter16-a1b` (`89504443d`);
  `llama-fork-dual` now on that branch with `build/bin` rebuilt at tip.
  Verification (tester, old preserved prestream binary): PPL identical old/new
  at `-c 512 --chunks 4 --ub 512` (5.9506), `--chunks 2 --ub 64` (4.5767),
  `--chunks 1 --ub 1` (4.0502); `--save-all-logits` ub64 byte-identical
  (253,294,596 B, sha256 `dfe1a164...`); new KLD reads old base at ub64 with
  mean −0.000000 / max 0.000055 / top-p 100 %. Evidence
  `bench/results/TOOL-PERFLEXITY-STREAM-2026-12-16.md`. Docs updated:
  METHOD stock-vs-streaming cap, README hard limits.
- **Task 7 docs (`d03728881`):** added `bench/tools/check_docs.py` and AGENTS
  rule; checks README headline/prefill/decode/A1b/quality/base vs
  BENCHMARKS.md and payload list vs series/manifest/STACK. Cleaned drifts:
  TUNING-ROLES A1 withdrawn memory example, DECODE-BUDGET engram attribution
  correction, manifest/STACK `_fq` 292 launches/token (was 453), old patch 9
  references now entry 8. Task 1 (iter18 BF16) deferred to CHECKLIST §10 by
  owner until manual override.

## 2026-12-16 (early) — iter19 prefill sparse-tile break-even: default change dropped

- **Plan correction:** the 2026-12-15 `pp2048` d16K profile's `trace_bins.py`
  n_kv labels were shifted by 4 warmup bins (actual n_kv = label-2048 for bins
  >=4); the HIP dense->sparse flip is at n_kv 8192->8704 (`4*n_kv_max=8204`),
  not 10.24K->10.75K. Profile doc corrected.
- **Implementation:** branch `iter19-fa-sparse-prefill` at `2c940ef` on
  `fca76e14b` (`tools/kld-stream`) added `GGML_CUDA_FA_TILE_PREFILL_RATIO`
  (default 9 on RDNA3.5 prefill `Q->ne[1]>8`; `=4` old predicate, `=1000`
  dense) in `fattn.cu` +12/-1; reviewer accepted for matrix.
- **Tests:** `FLASH_ATTN_EXT` 4546/4546 at default and ratio 4; 16K traces
  confirm dense/ctrl/cand kernel selection (dense/cand 400 dense
  `flash_attn_ext_f16`, ctrl 200 dense fill + 200 sparse tile/combine/mask).
- **Sweep (pp2048 `tg0 -r5`, dense ratio1000 vs sparse ratio4):** d12288
  301.67 vs 314.71 t/s (**dense +4.32 %**); d14336 301.75 vs 319.36
  (**+5.84 %**); d16384 299.41 vs 293.50 (**dense -1.97 %**); d20480 289.10
  vs 272.53 (**dense -5.73 %**). Crossover is between d14K and d16K, not the
  ~19.1K linear extrapolation.
- **Paired 16K (3 order-reversed rounds, ctrl ratio4 vs default9):** r1
  -1.65 %, r2 -0.68 %, r3 -0.72 % (mean -1.01 %, all negative). 16K dense
  fails both the >=2 % bar and direction; pre-registered 1.5-2 % exception not
  applicable. 64K/decode guards and 16K PPL/KLD were not run per plan stop rule
  (no candidate to ship).
- **Outcome:** closed no-win at the 16K headline; default change dropped, not
  added to series/manifest/STACK/suite/BENCHMARKS; worktree restored to
  `tools/kld-stream` (`fca76e14b`, rebuilt). Evidence
  `bench/results/TUNING-EVIDENCE-iter19.md`; plan/implement/verdict alongside.
  A ratio-8 heuristic would capture the 12K/14K gains but gives no 16K gain and
  is not shipped; remaining 16K cost is the sparse-tile plateau + indexer/top-k.

## 2026-12-16 (early) — Task 5 memory diagnostics + Patch A mmproj compute release

- **D1 128K breakdown (`run.py server ... --ctx 131072 --lv 4`):** ROCm model
  18,655.56 MiB; QSA q8_0 KV 1360.00 + indexer KV 340.00; RS 63.09; rotation
  5.16; sched compute 571.20; baseline 115.7; CPU_Mapped 333.44+20,752.42
  host mmap (not GTT); accounted 21,110.71 vs sysfs peak 21,387.9 MiB (277.2
  unaccounted HIP runtime/allocator). `GGML_CUDA_POOL_DEBUG=1` vs default:
  peak -31.0 / hold tail -41.0 MiB (small; no text pool patch).
- **D3 mmproj (8K ctx, ub512):** weights 860.98; mtmd compute 248.10 + CPU
  24.93; main compute 509.95; peak GTT 21,443.8; post-encode plateau 21,044.7.
  Pool debug tail 20,927.5 (-117.2) but encode +15.5 %, total +41.1 % (not a
  perf option). 128K+mmproj arithmetic 22,497.0 of 22,888.2 MiB before encode
  scratch; combined 128K ub512 load not attempted.
- **Patch A (`MTMD_RELEASE_COMPUTE=1`, branch `iter19-mem-mmproj-release`
  `c78c33b48` on `fca76e14b`, 7 files +80/-4):** reviewer accept; adds
  `ggml_gallocr_free_buffers`/`ggml_backend_sched_free_compute_buffers`,
  release after top-level public encode; default off. Matrix: embeddings
  img1024 sha256 `eb42c835...` identical off/on (8,388,616 B, cmp 0), greedy
  responses identical on all 4 fixed images, `--no-mmproj-offload` identical,
  text KLD control floor -9e-6/max 1e-6/top-p 100 %. GTT post-encode plateau
  drops **250.0 MiB** in every clean-baseline round (21,044.7 -> 20,794.7;
  matches 248.10 MiB compute buffer), A/A null 0.0. Hot encode mean +0.38 % /
  median +0.32 % (mixed signs); hot total_ms mean +1.47 % / median +2.04 % at
  the pre-registered 2 % boundary, driven by prompt-eval drift (null A/A
  round means +1.24/-0.66 %, per-rep spread ~5 %); cold encode -5.8 %.
  Disposition: bit-exact + 250 MiB idle return proven; kept
  experimental/default-off pending owner confirmation of the capacity
  exception (re-reserve means not literally "strictly removes work"); not in
  series/manifest/STACK/upstream. **Owner decision 2026-12-16: rejected and
  dropped** — does not drop peak allocation and makes image loading slightly
  slower; branch `iter19-mem-mmproj-release` deleted, worktree restored to
  `tools/kld-stream` (`fca76e14b`) and rebuilt. Evidence
  `bench/results/MEMORY-EVIDENCE-2026-12-16.md`; plan/implement/verdict
  alongside.
- **D2 full 128K prompt fill:** `mem128-fill` (`--pp 125500` -> 103,492 actual
  tokens, 285.77 t/s, 362.6 s) and `mem128-fill-full` (`--pp 156000` ->
  128,642 tokens, 276.60 t/s, 465.5 s) both peaked at **21,433.4 MiB** GTT
  (steady 21,431.3), only +45.5 MiB over D1 load/2K peak 21,387.9; compute
  buffer stayed 571.20 MiB; no separate multi-hundred-MiB F16 mask spike
  beyond the reserved compute buffer; no ROCm error/OOM. SERVER_CPT=4.5
  under-estimates SHARED_TEXT ~5.46 chars/token.
- **Harness:** `GttSampler`/`--gtt-trace` on run.py b/server + mmproj.py,
  server `--hold-s` and `--lv N` (`d91b0c70f`, `a38025629`).

## 2026-12-16 (09:30 block) — Task 5 Patch B PR #33992 HIP kv_rows arm: numeric reject

- **Implementation:** fetched upstream PR #33992 head `4fa283ed4` ("hip :
  support kv_rows flash attention on RDNA3/4", 2 files +81/-55) and
  cherry-picked it cleanly onto `fca76e14b` (`e0092a6de`) on branch
  `iter19-mem-pr33992-kvrows`; added local default-off gate
  `GGML_HIP_KV_ROWS=1` in `fattn.cu` (`8f9fcda8e`). Built dual-backend rc 0
  (log `/tmp/opencode/pr33992-kvrows-build-final.log`).
- **Correctness/review:** `FLASH_ATTN_EXT --test --dev ROCm0` 4546/4546 gate 0
  vs 4692/4692 gate 1 (146 previously unsupported kv_rows cases OK);
  `ggml_internal_top_k_rows` 57/57 both. Reviewer accept
  (`bench/results/MEMORY-VERDICT-B-2026-12-16.md`, commit `d83b9d0b7`), noting
  the env arms must be `GGML_HIP_KV_ROWS=0/1` with `LLAMA_KV_ROWS_DISABLE`
  unset and PPL `--dev ROCm0`.
- **Measurements (tester, `gpu-first`):** KLD same-binary `-c 4096 --chunks 1
  --ub 512` q8_0 base gate 0 -> test gate 1: **mean 0.015634 ± 0.000763,
  median 0.007511, 99.9 % 0.496727, max 0.635719, top-p 93.405 ± 0.549 %**,
  PPL(Q) 8.059838 vs base 8.086957. Decode-shaped PPL `--ctx 12288 --ub 1`:
  off **4.7690 ± 0.14651**, on **4.7654 ± 0.14644**. Gate-off logs show the
  existing `Flash Attention over K/V rows not supported, set to disabled`
  warning; gate-on logs have no mismatch/disabled warning and numerics moved
  strongly (enabled INFO line is not emitted at perplexity default verbosity).
- **Outcome:** far above the same-binary control floor -> **numeric reject**;
  no Tier 2 speed runs per pre-registered stop rule; not added to
  series/manifest/STACK/suite/BENCHMARKS. Branch deleted; worktree restored to
  `tools/kld-stream` (`fca76e14b`) and rebuilt after the Patch A decision
  below. Patch C closed with the memory plan (D2 shows no separate mask GTT
  spike). Evidence appended to `bench/results/MEMORY-EVIDENCE-2026-12-16.md`;
  raw runs `memB-*`.

## 2026-12-16 — Owner decision: Patch A (mmproj compute release) rejected/dropped

- Owner declined the capacity exception for Patch A: the release only lowers
  the post-encode idle plateau and **does not drop peak allocation**, and makes
  image loading slightly slower (+2.04 % median total_ms). Patch A is dropped.
  Branch `iter19-mem-mmproj-release` (`c78c33b48`) deleted; worktree restored
  to `tools/kld-stream` (`fca76e14b`) and rebuilt; CHECKLIST §5 removed.
  Evidence/verdict updated (`MEMORY-EVIDENCE-2026-12-16.md`,
  `MEMORY-VERDICT-A-2026-12-16.md`).

## 2026-12-16 — Streaming perplexity upstream prep (owner-requested)

- Chunk-size/equivalence sweep (tester): public `-c 512 --kv q8_0 --dev ROCm0`:
  old pre-streaming vs new `tools/kld-stream` PPL identical at `--ub 64` for
  `--chunks 1/2/4` (4.0042 / 4.5767 / 6.0579); `--ub 512` non-streaming
  chunks 1/2/4 = 4.0692 / 4.6176 / 5.9506; same-binary KLD `--ub 64` chunks
  1/2/4 control floor mean ~0, max 0.000055, top-p 100 %. Absolute PPL changes
  with chunk/ubatch shape, so shapes must be compared like-for-like.
- PR setup: branch `pr/perplexity-stream` in `/tmp/opencode/llama-pr-perplexity`
  off current upstream master `3f4c934b9`, commit `4e86887af` (1 file
  `tools/perplexity/perplexity.cpp`, sha matches verified `fca76e14b`),
  `Assisted-by` trailer, no issue/PR numbers; upstream code-review skill run
  in self-review (no blocking findings; evidence/nits documented in
  `TOOL-PERFLEXITY-STREAM-2026-12-16.md`); private PR draft
  `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-body.md`; no upstream push/PR yet (owner
  approval required).

## 2026-12-16 11:21 — Streaming verification correction + PR tip update

- **Correction:** `num_batches` in `llama-perplexity` comes from `-b` (`n_batch`), not `-ub`; with default `-b 2048` and `-c 512`, the earlier `--ub 64/1` runs had `num_batches == 1` and exercised only the non-streaming branch. Real streaming-path tests (`memD-*`) at `-c 2304 --chunks 1 --ub 512` (2 batches, partial second) and `-c 4096 --chunks 1 --ub 512` (2 full batches): PPL old == new (7.0939 and 8.0882), save-all-logits old/new `cmp` 0 byte-identical 571,651,084 B sha `3a95dbda...`, same-binary and old-base KLD control floor (mean -0.000009/max 0.000039/top-p 100 %; ctx4096 mean -0.000012/max 0.000004). Optional old logits ctx4096 run interrupted by server restart after file write; excluded.
- **PR tip:** code-review nits fixed; commit `1dc57773b`; fresh-context rerun of `skills/code-review/SKILL.md` no blocking / no will-slow findings (only optional `seq=0` clean nit); evidence/PR/issue drafts updated (`/tmp/opencode/pr-perplexity-{body,issue}.md`), new harness docs commit.

## 2026-12-16 11:20-11:24 — llama-swap service note

- During the optional old-binary `-c 4096` save-all-logits test (~11:20:31),
  `user@1000.service` failed (signal) and the user systemd bus/socket became
  unavailable; the test was interrupted after writing its file. `llama-swap`
  was restored immediately via `/home/fine/llama-swap/start-llama-swap.sh`
  supervisor (the machine's active login mechanism); `/health` returns 200.
  `systemctl --user start user@1000.service` requires interactive auth, so the
  systemd user unit is not active until the owner logs in/restarts the session.
  No benchmark/build/GPU jobs are running; `gpu-first` active.

## 2026-12-16 15:30-15:42 — F16 clamp audit; `_fq` PR branch prep; runtime notes

- **F16 clamp/overflow audit** for all 9 carried patches written to
  `bench/results/F16-CLAMP-AUDIT-2026-12-16.md`. Audit result: only the GDN
  chunk patch introduces unclamped f32→f16 internal WMMA casts (finite >65504
  overflows; documented out-of-domain; q/k L2-normalised/model bounded;
  optional `on_out16` saturating output helper currently passed `nullptr` at
  `gated-delta-net-chunk.cu:646`), while the other patches add no narrowing
  conversion or match upstream formulas bit-for-bit (BF16-only DSV4, raw copy
  GET_ROWS_RAW, mask bit tests, mmvq-fq `make_half2(d, d*sum)` parity with
  `quantize_q8_1`, sparse q8_0 loader parity with row converter). The merged
  dequant_transpose ±65504 clamp (`51071835c`) is not repo-wide; this tree has
  no `packHalf2x16(clamp)` variant. CHECKLIST audit item removed.
- **`_fq` (PR #8 / patch 7) upstream prep branch** created at
  `/var/home/fine/llama-swap/pr-worktrees/llama-pr-mmvq-fq`, branch
  `pr/mmvq-fq-rdna35` at `5a632d826` on master `3f4c934b9`. Cleaned gate:
  removed `GGML_CUDA_MMVQ_FQ` env stage matrix and unshipped IQ stage-3
  dispatch; path is always-on for eligible RDNA3.5 decode (Q8_0 plain;
  Q4_K/Q5_K/Q6_K wide), other devices/types/shapes fall back to two-launch
  path. Tests cover served types + Q4_K MUL_MAT_ID negative ids; commit cites
  strix credit and Assisted-by trailer, no upstream issue/PR numbers. Not
  built or re-gated yet (owner model server actively serving, no build/GPU).
- **Workspace/runtime:** `/tmp/opencode` was cleaned; `pr/perplexity-stream`
  branch at `1dc57773b` intact, worktree recreated durably at
  `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` (clean, build
  artifacts gone; earlier CPU build was rc 0). `llama-swap.service` active via
  systemd since 15:23, health 200; owner's QwenVision `llama-server` (PID
  684878) continuously serving. `tuned.service` failed (oom-kill) at 14:29;
  `systemctl start tuned` blocked by polkit timeout; gpu-first sysfs settings
  still applied (platform_profile performance, boost 1, epp balance_power,
  max 3500 MHz).

- **`_fq` branch review fixes (15:50):** fresh-context review found blocking
  issues in the prepared branch: PR base header split removed transitive
  includes needed by `mmvq-fq.cu`; wave64 static_assert would fail upstream
  HIP CI (gfx908/gfx90a/gfx942/gfx950); Q8_0 plain path prefetched weights
  before the negative-id guard (OOB pointer for skipped experts); q8_1 block
  sum was zeroed for Q8_0/Q6_K instead of matching `quantize_q8_1`; missing
  weight block-size gate check; test gaps. Amended branch to `5a632d826`:
  added common-launch/reduce/fastdiv includes, guarded the wave64 wide kernel
  body with `NO_DEVICE_CODE`, moved Q8_0 negative-id zeroing before prefetch,
  always compute integer block sum, added `ne10 % ggml_blck_size` check, and
  added Q8_0 rows/id/fused decode tests. Still unbuilt/unmeasured pending
  owner server idle.

## 2026-12-16 16:10-16:21 — Streaming 16K containment test

- Added diagnostic `BENCH_MEMORY_MAX` scope-cap override (`76627f723`, default
  27G unchanged for published measurements) and `--batch N` (`-b`) to
  ppl/logits/k (`134776b68`).
- First attempt at `BENCH_MEMORY_MAX=8G`, default `-b 2048`, `-c 16384 --ub 512`:
  stock current base `3f4c934b9` llama-perplexity OOM-killed in its scope
  (rc=-9, 8G peak), but kernel OOM also killed unrelated
  `app-trivalent-685573.scope` (collateral; llama-swap stayed healthy).
  Streaming fork-stream `fca76e14b` completed PPL 4.1109 ± 0.10419 (MAXRSS
  8,359,396 KiB near cap because llama-context output buffers scale with `-b`).
- Safe retry at `BENCH_MEMORY_MAX=4G --batch 512` (`-ctx 16384 --chunks 1 --ub 512`,
  q8_0, ROCm0): streaming rc=0 **PPL 4.1109 ± 0.10419** (82.40 s, 4G journal
  peak); stock rc=-9 cgroup-killed only in its own transient scope (4G peak),
  no unrelated unit kills, health OK, GTT back to baseline, no leftover process.
  Evidence appended to `TOOL-PERFLEXITY-STREAM-2026-12-16.md`.
- Also `_fq` PR branch minor `cx=nx` fix amended to `a866e028a` (review accepted
  pre-fix `5a632d826`); build of `5a632d826` succeeded HIP-only rc=0; baseline
  `3f4c934b9` build succeeded rc=0; rebuild/tests/re-gate pending.

## 2026-12-16 16:25-16:42 — Streaming perplexity issue and PR opened

- Issue `#34897` was created at
  https://github.com/ggml-org/llama.cpp/issues/34897 before explicit owner
  approval (harness/AGENTS violation); owner flagged it and then edited the
  issue body/title to follow the `Eval bug:` model-use template. No PR had
  been created at that point.
- After owner approval of the PR draft (footer removed; AI usage disclosure
  kept in Requirements), branch `pr/perplexity-stream` was rebased onto
  current master `7b923e60af99239b876f33c192b736623ab573cf` (commit
  `ef35ec7d8`, only `tools/perplexity/perplexity.cpp`, +88/-49; CPU build
  rc 0) and pushed to the `animeshpthk` fork. PR
  https://github.com/ggml-org/llama.cpp/pull/34900 opened 16:40 IST from
  `animeshpthk:pr/perplexity-stream` to `ggml-org/llama.cpp:master`, linked
  to issue `#34897`. No comments posted.

## 2026-12-16 16:45-16:47 — `_fq` branch rebased and parked on fork

- Owner instruction: check clean rebase onto master; if clean, push to fork and
  stop; put tests in CHECKLIST for later; upstreamability backburnered while
  streaming PR #34900 open.
- `pr/mmvq-fq-rdna35` cleanly rebased onto current upstream master
  `864f14b86adb3bd42e318de97f8ffbe37f6d5293` at commit `7d1bce3b3` (4 files,
  +876 lines: `mmvq-fq.cu`, `mmvq-fq.cuh`, `mmvq.cu`, test-backend-ops; same
  diff as pre-rebase `a866e028a`), pushed to fork
  `animeshpthk/llama-cpp-860M` branch `pr/mmvq-fq-rdna35`. No tests or builds
  run after rebase; no `_fq` PR/issue/draft. CHECKLIST marks `_fq` parked/test
  later and §8 backburner.

## 2026-12-16 17:00-17:10 — CHECKLIST §4 serving: Gemma-4 E4B load check + `-kvu` matrix

- Owner deferred §6.1 gate-on KLD table to tonight's full benchmark refresh and
  moved focus to §4 multi-stream serving.
- Gemma-4 E4B QAT Q4_K_XL (`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`) load smoke in
  `llama-fork-dual` (`fca76e14b`) via `bench/run.py server` passed (ROCm0,
  rc=0, load ~4.4 s, single-stream decode 27.3 t/s; tag
  `serv4-gemma-load-smoke`).
- First four-arm `-kvu` matrix (`serv4-gemma-kvu*`, `np=4`, `-c 16384`,
  `pp512/tg128`, `--cache-prompt`) confounded: distinct prompts hit EOG after
  ~2 tokens while shared generated 128. Added `bench/run.py server
  --ignore-eos` (and README/docstring; commit `2f3ad1054`) to force fixed
  `--tg` generations.
- Tester reran four arms `serv4-gemma-ie-kvu{0,1}-{distinct,shared}` with
  shipped gates fixed on (`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1
  LLAMA_IDX_K_RAW=1`). Warm active decode 88.9-92.5 t/s (per-stream
  22.1-23.1 t/s); `kvu0` shared all 4 slots hit prompt cache (2048 cache_n,
  ~56-80 ms prompt eval, warm wall 5.65 s); `kvu1` shared only 2/4 slots hit
  (1020 cache_n, ~1.2 s prompt, warm wall 7.07 s). `--kvu` is a capacity knob
  (`n_ctx_slot` 16384 shared vs 4096 per slot), not a throughput win.
- Evidence `bench/results/SERVING-KVU-2026-12-16.md`; raw runs
  `$BENCH_ROOT/results/runs/serv4-gemma-ie-kvu*/`. CHECKLIST §4 removed; one
  `-np` serving row remains for tonight's benchmark refresh. Host caveat:
  `tuned.service` still down from earlier OOM, sysfs `gpu-first` persisted and
  verified; llama-swap healthy; no builds.

## 2026-12-16 17:15-17:30 — Gemma-4 draft/mmproj memory accounting; harness GTT fix

- Downloaded BF16 Gemma-4 MTP `mtp-gemma-4-E4B-it-BF16.gguf` (164 MiB, 23 BF16
  + 26 F32 tensors) and BF16 dspark `gemma-4-E4B-it-dspark-BF16.gguf` (1.1 GiB,
  33 BF16 tensors); deleted old 57 MiB Q4_0 `mtp-gemma-4-E4B-it.gguf` and
  updated `GemmaE4BChat` config `SPEC_DRAFT_MODEL` to the BF16 MTP.
  `GemmaE4BDspark` stays on Q8_0 pending cost-benefit.
- `bench/run.py server` extended with `--draft-model`, `--spec-type`,
  `--spec-draft-n-max`, `--mmproj` and JSONL `draft_n`/`draft_n_accepted`
  capture (`9c216d16d`). GTT/SCLK sysfs paths resolved via glob because the
  GPU is `card1`, not hardcoded `card0` (`bf643584b`).
- Tester memory sweep (`serv4-gemma-mem2-*`, ctx32768 np1 q8_0, pp64/tg16):
  clocks stayed low (avg 885-1199 / max 1525-1928 MHz), so timing is not
  evidence. GTT footprint (tail - pre-load baseline) target-only ~3148 MiB,
  target+BF16 mmproj ~4212 MiB, +MTP BF16 +~216 MiB, +dspark Q8_0 +~1879 MiB,
  +dspark BF16 +~2400 MiB (+~522 over Q8). Server `-lv 4`: target GPU model
  2493.32 MiB, KV 293.25, compute 140.09; mmproj worst-case 1101.80; MTP model
  148.77 + KV 71.19 + compute 53; dspark model 554.11/1042.73 + KV 158 +
  compute ~1030-1040. First `serv4-gemma-mem-*` sweep discarded for GTT
  (card0 bug, logs kept).
- Evidence `bench/results/GEMMA4-DRAFT-MEMORY-2026-12-16.md`; CHECKLIST adds
  Gemma-4 dense profiling + sustained draft cost-benefit open item. Owner
  feedback: short runs do not ramp clocks; timing/profile runs must use
  sustained warmed workloads and report ramped `sclk`.

## 2026-12-16 17:40-17:58 — Gemma-4 E4B dense prefill profile ladder

- Owner asked to profile base Gemma-4 E4B prefill (no draft/mmproj) at depths
  0, 8K, 16K, 32K, and beyond; noted the old Qwen 64K rocprof crash limit does
  not apply down to this small dense model. Harness support added in
  `7b106b950`: `run.py p --model`, `-r/--reps`, `--allow-deep-trace`, and
  `trace_bins.py --marker/--marker-count` for models without a lightning
  indexer (`softcap_f32` once per 2048-token llama_decode batch).
- Tester ran `pp=2048`, `-r 3`, marker `softcap_f32` at 0/8192/16384/32768/
  65536/131072 (shipped gates on, q8_0 KV, ROCm0); all rc 0, no OOM/errors,
  sclk avg/max 2408/2994, 2711/3000, 2814/3000, 2891/3000, 2955/3000,
  2980/3000 MHz. 128K rocprof elapsed 513.7 s, CSV 287,764 rows / 128 MB.
- Last 3 timed 2048-token bins per depth: total ms 2122/2841/3534/4863/7454/
  12593 and pp2048 t/s 955.2/715.5/575.7/419.1/273.8/162.2. Class split:
  matmul ~1575 ms flat (`mul_mat_q<Q4_0>` 73.6% at d0), flash_attn 249/946/
  1621/2959/5556/10694 ms (`flash_attn_tile<512,512,8,4>` 16 calls = 127->
  10547 ms, ~linear with depth; SWA `flash_attn_ext_f16<256,...>` flat
  ~124-127 ms), elemwise ~240 ms flat, quant ~83 ms flat.
- Verdict: ≤8K matmul-bound (Q4_0 mul_mat_q); crossover at ~16K; ≥32K
  full-attention tile bound (75-85% at 64-128K). Evidence
  `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`; raw runs
  `$BENCH_ROOT/results/runs/gemma4-prof-d*/`. CHECKLIST updated with next
  targets (draft cost-benefit sustained, decode profile, 512-dim q8_0 FA tile
  prior-art/optimization).

## 2026-12-16 18:02-18:21 — Profile charts; SWA audit and exact attention ideas

- Added profile charts for the Gemma-4 E4B prefill ladder:
  `bench/docs/plots/gemma4-e4b-prefill-depth-throughput-v1.svg` and
  `gemma4-e4b-prefill-depth-breakdown-v1.svg`, rendered by
  `bench/charts/plot_gemma4_profile.py` (same seaborn/Okabe-Ito/zero-origin
  style, 3-rep 95 % CI, linear depth), embedded in
  `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`; commit `aa22a4553`.
- Owner asked whether SWA is properly implemented or merely attending to all
  tokens through a mask. Source audit:
  - SWA is genuinely windowed: `llama_kv_cache_iswa` builds a separate SWA cache
    `GGML_PAD(min(size_base, n_swa + n_ubatch), 256)` = 1024 cells for
    `n_swa=512, n_ubatch=512` (log confirms 1024 cells/20 layers), and SWA
    kernel time is flat ~124-127 ms/2048 tokens across depth.
  - Inside that cache, masked slots are still processed: each query's valid
    window is ~512 of 1024 cells (and a 512-token prefill ubatch shifts the
    window across tokens), while `scan_mask` (`fattn-common.cuh:924-954`,
    `fattn.cu` `flash_attn_mask_to_KV_max`) only computes a trailing `KV_max`
    and is disabled unless `Q->ne[1]>=1024 || Q->ne[3]>1 || kv_rows`; our
    prefill is Q->ne[1]=512, one stream, `kv_rows` off. `kv_rows` /
    `get_kv_rows_slices` has SWA `p_min` but is slice-union-wide, enabled only
    for unified/QSA models, and the HIP rows arm was rejected earlier (Patch B).
- Exact ideas recorded in CHECKLIST for immediate work: (1) per-tile
  `KV_min`+`KV_max` masked-block skipping and enabling scan at 512-token
  prefill (SWA ~2× reduction, ~60 ms/2048; full-attn causal skip at d0 only;
  exact semantics + KLD/PPL/edge tests); (2) enable/validate existing RDNA WMMA
  path for head_dim=512 (currently gated off at `fattn.cu:1145`; RDNA
  `fattn-mma-f16.cuh` configs exist for 512; tile fallback runs ~1.66 TF vs
  4.3 measured FP16 GEMM); (3) tune RDNA Q8_0 tile config for head_dim=512
  (Q8_0 configs only up to 256; 512 falls back to F16 config); (4) quick
  `-ub 256/512/2048` SWA accounting check.
- Owner explicitly rejected all approximate work reduction (top-k/block-sparse/
  KV eviction/linear/low-rank/SWA substitution/precision reduction). Recorded
  as OUT in CHECKLIST; MTP/dspark do not help prefill and remain a separate
  draft cost-benefit/decode-profile item. HANDOFF compaction block updated for
  fresh-context start.


## 2026-12-16 18:26-18:27 — SWA/cache ubatch accounting check

- Tester ran `gemma4-ub{256,512,2048}-d0` via `run.py p` (d0 pp2048 `-r 3`,
  marker `softcap_f32`, q8_0 KV, `gpu-first`, clocks max 2996–2997 MHz; all
  rc 0). Evidence `bench/results/GEMMA4-SWA-UB-2026-12-16.md`, raw runs
  `$BENCH_ROOT/results/runs/gemma4-ub{256,512,2048}-d0/`.
- Timed mean per 2048-token prefill: SWA `flash_attn_ext_f16<256,256,16,4>`
  92.60/114.73/135.02 ms for SWA cache 768/1024/2560 cells and ub 256/512/2048;
  full `flash_attn_tile<512,512,8,4>` 120.79/126.65/118.14 ms; total kernel sum
  2099.0/2146.3/2203.9 ms (llama-bench 957.09/940.87/906.28 t/s). Confirms SWA
  scans masked-out cache cells; at production ub512 `scan_mask` is off
  (Q->ne[1]=512<1024), and even at ub2048 (scan on) leading masked cells still
  cost. Side observation: `mul_mat_q` Q4_0 also slower with larger ub (1549.6→
  1626.2 ms). Next: per-tile `KV_min`+`KV_max` bounds and enable scan at
  Q->ne[1]=512 (iter20 plan). Tester started `tuned` daemon (was failed from
  earlier OOM); `gpu-first` now active.


## 2026-12-16 19:30-21:05 — iter20 exact mask bounds: tested, rejected

- Plan `bench/results/TUNING-PLAN-iter20.md` (planner), implement/review
  `iter20-fa-mask-bounds` at `0b3736cf2` on `89504443d` (implementer +
  reviewer accept after should-fix `f9e1236d3`/`0b3736cf2`), worktree
  `llama-iter20`; harness gained `run.py b|p --batch N` + README note
  (`39a745262`, retained).
- Change: gated `GGML_CUDA_FA_MASK_BOUNDS` (default off); per-tile leading
  `KV_min` + trailing `KV_max` 256-block bounds and scan threshold 512;
  tile/MMA(non-rotate)/vec consumers; sparse index semantics preserved; new
  mask/bounds/SWA-wrap/stream-K/vec test cases.
- Correctness `FLASH_ATTN_EXT --test` ROCm0: 4583/4583 both gate arms.
  Same-binary KLD gates (q8_0): mean -0.000000, max 0.000050/0.000051/
  0.000056, top-p 100 % on Gemma ctx1536/chunks1, Gemma ctx512/chunks4, Qwen4
  ctx512/chunks4.
- Speed `pp2048 -r5` Gemma q8_0: d0 off 940.10/941.97 vs on 949.77/951.37 t/s
  = **+1.01 %**; d16K off 574.38/577.71 vs on 579.36/579.74 = **+0.61 %**.
  Owner-requested `-ub` sweep at d0 (`--batch 4096`): ub256 -0.10 %, ub512
  +0.94 %, ub1024 +0.73 %, ub2048 +1.62 % (sclk max 2979-2983), ub4096
  +0.94 %; fastest overall still off ub256 ~962.6 t/s. Below plan's 2 % d0
  bar; no deep 64K/128K or tg128 phase 2 run.
- Traces prove exact removed work: d0 SWA 117.45->103.13 ms (-12.2 %), full
  tile 127.21->117.19 ms (-7.9 %), scan +2.07 ms -> net flash -22.38 ms;
  d16K SWA 127.70->117.07 ms, tile 1494.82->1474.98 ms, scan +2.15 ms -> net
  flash -28.29 ms; d0 ub4096 SWA 137.68->101.61 ms (-26.2 %). Evidence
  `bench/results/TUNING-EVIDENCE-iter20.md`.
- Owner rejected 2026-12-16. Branch/worktree deleted; KLD base logits and
  /tmp scratch removed; raw logs/traces/summaries kept. Next active target:
  CHECKLIST #2 deep full-attention head_dim=512 WMMA validation (iter21).


## 2026-12-16 21:05-21:40 — iter21 head_dim 512 WMMA validation: rejected

- Plan `bench/results/TUNING-PLAN-iter21.md`; implementer branch
  `iter21-wmma-512` at `27a387044` on `89504443d` (3 files +32/-1; gate
  `GGML_CUDA_FA_WMMA_512` default off; dispatch Q/K/V 512 even-GQA prefill
  threshold; device guard permits only D=512/512 total cols 16/32; reuses
  whole-cache q8_0->f16 conversion; 15 new D=512 tests). Reviewer accepted
  source diff.
- Tester Tier 1: `FLASH_ATTN_EXT --test` ROCm0 4561/4561 both gates.
  Decisive op perf `kv=33280,nb=512` D=512 GQA4 q8_0 off/on/on/off:
  off 171632.33/169707.00 us/run (mean 170669.67, 1.63 TFLOPS); on
  310445.00/317287.75 (mean 313866.38, 0.899 TFLOPS) = **+83.9 % slower**
  (pair1 +80.9 %, pair2 +87.0 %), backend OK no fallback. Matches prior-art
  issue #30838 RDNA4 direction.
- Plan decisive gate failed -> **reject/no-ship**; no KLD/Tier2 run. Worktree
  `llama-iter21`/branch `iter21-wmma-512` deleted; raw runs kept; evidence
  `bench/results/TUNING-EVIDENCE-iter21.md`. Next target: shallow Q4_0
  `mul_mat_q` ubatch sensitivity (CHECKLIST active #3). Overnight directive
  continues (rebase igpu to master + benchmark; see OVERNIGHT-PLAN).


## 2026-12-16 22:24 – 2026-12-17 04:35 — overnight rebase, Qwen4+Gemma matrix, igpu-20261217

- Owner overnight directive: finish iter21, rebase igpu to master, run full
  benchmark before 2026-12-17 06:30 IST. Iter21 head_dim=512 WMMA was rejected
  earlier (op gate-on 1.84x slower than q8_0 tile; evidence
  `TUNING-EVIDENCE-iter21.md`, branch/worktree deleted) and excluded.
- Fetched upstream master **`98c03e148c`**; refreshed two patch contexts for
  clean replay: `hip-gdn-chunk-rdna35.patch` (`test_gated_delta_net` gained
  `type_qkv`; kept beside `max_nmse_err`) and `hip-mmvq-fq-rdna35.patch`
  (`mmvq-fq.cu` now includes `common-{arch,context,launch,reduce,fastdiv,math}.cuh`
  after upstream `common.cuh` split). All 9 patches + CI workflow apply cleanly
  on `98c03e148c` (20 commits).
- Built same-base dual binaries: ours `build-igpu` (source
  `/var/home/fine/gitclones/igpu-build`), stock upstream
  `llama-upstream-dual/build`; same-tree single-backend `build-igpu-vk` and
  `build-igpu-hip` for release checklist. Harness fixes this session:
  `--batch N` for `run.py b|p` (`39a745262`), `cmd_suite` Namespace `batch=0`
  fix (`6e3c66286`).
- Overnight driver (tester only, `bench/run.py`, `-r 5`, q8_0, `gpu-first`,
  27G guard, clocks maxed 2986-3000 MHz) completed 13/13 stages rc=0 at
  03:23 IST: Qwen4 + Gemma-4 E4B `pp2048` and `tg128` at 0/16/32/64/128K for
  ours/upstream × HIP/Vulkan; quality pairs; Gemma ctx1536 KLD; Gemma server
  np1/np4 kvu0/kvu1 distinct/shared. Evidence
  `bench/results/IGPU-REBASE-2026-12-17.md`; raw
  `$BENCH_ROOT/results/runs/ovn-20261216-{qwen,gemma}/`, logs
  `$BENCH_ROOT/results/overnight-*.log`.
  - Qwen4 HIP prefill ours/upstream: d0 +15.1 %, 16K +13.9 %, 32K +34.8 %,
    64K +76.9 % (269.0 vs 152.1 t/s), 128K +154.7 % (249.1 vs 97.8); Vulkan
    parity (−1.4 % d0, +0.1..+1.0 % rest). tg128 HIP +11.2/+17.7/+25.7/+41.0/
    +64.3 %; Vulkan −0.3..−1.3 %.
  - Gemma prefill parity both backends (−0.4..+0.4 %); tg128 Vulkan parity,
    HIP gated arm slower at depth (−1.8 % @16K → −9.3 % @128K). Same-binary
    gate off/on attribution: 64K 20.55 off vs 20.66 on (+0.54 %), 128K 15.66
    vs 15.58 (−0.51 %) → shipped gates not the cause; carried-code dense Gemma
    HIP decode gap recorded as follow-up.
  - Quality: Qwen HIP ours vs upstream mean −0.000009/max 0.000001/top-p
    100 %, Vulkan mean 0.000001/max 0.000054/top-p 100 %; Gemma HIP −0.000000/
    0.000051/100 %, Vulkan 0.000000/0.000063/100 %, ctx1536 −0.000000/0.000050/
    100 %; cross-backend and q4_0 pairs are context and identical in ours and
    upstream (Qwen 0.024050/0.980039/94.020 %; Gemma 0.001108/0.094732/98.627 %).
  - Serving: ours vs upstream parity — np1 distinct 28.74/28.87 summary decode
    (30.0/30.1 warm), np4 distinct kvu0 83.58/83.51 (91.0/91.5 warm), np4
    shared kvu0 82.50/82.75, ours np4 kvu1 distinct 80.02, kvu1 shared 70.38.
- Release checklist `bench/tools/igpu_release.py` PASS
  (`bench/results/igpu-CHECKLIST-20261217.md`; raw
  `$BENCH_ROOT/results/igpu-checklist-20261217/`): 16K pp2048 dual vs single
  Vulkan −0.08 %, HIP −1.49 % (within ±3 % box); 64K dual Vulkan 228.17, HIP
  275.94; 8K PPL identical (1.8332/1.8385); FLASH_ATTN_EXT 6194/6194 Vulkan
  and 4560/4560 HIP dual=single 0 fails. `bench/igpu_update.sh --push` with
  `BASE=98c03e148c` force-pushed `origin igpu` to `3bbb570ad9` and tagged
  **`igpu-20261217`**.
- Docs refreshed: `BENCHMARKS.md`, `README.md`, four Qwen/Gemma depth charts
  `bench/docs/plots/ovn-20261216-{qwen4,gemma4}-depth-{pp2048,tg128}-v1.svg`,
  `bench/charts/plot_depth.py`, `bench/charts/README.md`, `check_docs.py`
  extended to validate all four headline tables, `STACK.md` replay notes,
  `RELEASE-igpu.md`, `HANDOFF.md`, `CHECKLIST.md`.

## 2026-12-17 05:05–06:05 — Gemma HIP decode KV-type attribution, Q4_0 ubatch trace check

- Gemma-4 E4B HIP decode gap narrowed by bounded tester same-binary/upstream
  runs (`tg128 -r 5`, ROCm0, q8_0 vs f16 KV at 64K/128K):
  64K q8_0 ours 20.63±0.07 vs upstream 21.48±0.14 (−3.96 %), f16 18.73±0.07 vs
  18.67±0.05 (+0.32 %); 128K q8_0 15.53±0.04 vs 17.08±0.10 (−9.07 %), f16
  14.14±0.04 vs 14.13±0.05 (+0.07 %). Gap is **q8_0 KV only**, not general
  matvec/combine and not shipped env gates; points at carried q8_0 attention
  path (patch 8 dense tile loader template / carried FA changes). Raw
  `$BENCH_ROOT/results/runs/gemma-kvdiff-*`; recorded in
  `IGPU-REBASE-2026-12-17.md` and CHECKLIST follow-up.
- Q4_0 `mul_mat_q` ubatch trace check (existing `gemma4-ub{256,512,2048}-d0`
  traces, no GPU): same `mul_mat_q<Q4_0,128>` kernel/VGPR232/WG32; total Q4_0
  time per 2048 prefill 1533.5→1565.0→1612.5 ms (+4.9 % ub256→ub2048), with
  grid X scaling 64→128→512 and per-call time superlinear; evidence
  `GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`.

## 2026-12-17 09:30–11:20 — iter22 Gemma q8_0 decode bisect (cutoff shutdown)

- Fixed harness `b pair` parser (nested abs/pair subparsers, `4ef514a65`).
- Stage 1: patch-8 revert restores Gemma q8_0 HIP decode parity: 64K −0.56 %
  mean (21.57/22.48 vs 22.00/21.78), 128K 0.00 % (17.22/17.16 vs 17.12/17.26).
- Stage 2: separate sparse q8_0 loader + dense loader restored to upstream
  (`b7eb02a2a`) passed reviewer and `FLASH_ATTN_EXT` 4560/4560 both gates, but
  Gemma 64K q8_0 with shipped gate1 stayed 20.24 ± 0.19 t/s; 128K stopped by
  hard cutoff. Fix candidate not accepted; next isolate gate1/host predicate/
  same-TU sparse codegen. Evidence `TUNING-PLAN-iter22.md`,
  `TUNING-EVIDENCE-iter22.md`, `TUNING-VERDICT-iter22-stage{1,2}.md`.
- Host shut down at owner-requested 11:25 cutoff.

## 2026-12-18 — iter22 patch 8 rejected (split TU failed 128K Gemma bar)

- Stage-2 fix (dense loader upstream-exact + separate sparse loader) built and
  passed ops 4560/4560 but stayed 6.45 % behind Stage-1/H1 at 64K; H1 diagnostic
  (`may_use_sparse` q8 dispatch reverted only) restored 22.48 vs 22.52 t/s.
- Stage-3 split TU (`fattn-tile-sparse-quant.cu`, separate from dense head-size
  instances) restored 64K parity (22.54 gate0; 22.52/22.40 gate1), passed
  `FLASH_ATTN_EXT` 4560/4560 both gates and Qwen4 16K gate1-vs-gate0
  +3.38/+2.53 % (mean +2.95 %). Gemma 128K q8_0 pairs vs upstream failed:
  pair1 mean +2.75 % behind (A 16.67/17.52 vs B 17.51/17.60), recheck pair2
  mean +1.52 % (A 17.10/17.10 vs B 17.21/17.51, one order +2.40 % >2 % bar).
  Final verdict: reject split fix and drop patch 8 from series; evidence
  `TUNING-EVIDENCE-iter22.md`, `TUNING-VERDICT-iter22-final.md`.
- Patch 8 removal executed: deleted `patches/hip-fa-sparse-quant-kv.patch` and
  its `patches/series` + `patches/manifest.tsv` entries; renumbered
  `get-rows-raw-idx-k` to entry 8 in `STACK.md`, `README.md` and
  `RELEASE-igpu.md`; removed `GGML_CUDA_FA_SPARSE_QUANT_KV=1` from
  `bench/suite.json` `ours-hip` env; remaining 8 patches replay cleanly on
  `98c03e148c` (`git apply --3way`); `check_docs.py` OK. `igpu-20261217` tag is
  unchanged and still contains patch 8; published `BENCHMARKS.md` remains the
  9-patch `igpu-20261217` record until the next release matrix.
- Checklist rerank after Gemma roofline review (before starting another
  iteration): profile shows full D=512 q8_0 attention tile at ~1.66 TF
  (1.49 s/42 % @16K, 5.42 s/73 % @64K, 10.55 s/84 % @128K) vs measured
  4.3 TF FP16 GEMM / ~5.5–5.8 TF MMQ roofs; no validated solution yet (iter21
  WMMA rejected, iter20 mask bounds only ~1 % d0). New urgent prerequisite
  `current-base-rebuild` (8-patch build + Gemma decode parity/KLD) and urgent
  `gemma-d512-tile`; `q4-mulmat-ubatch` downgraded to high with
  ~+2.3 % d0 measured ceiling and op-roof probe first; new low backlog
  `shallow-nonmatmul-overhead`, `gemma-serving-uncached`; `gemma-swa-mask-bounds`
  parked bundle-only; updated `gate-on-kld-table` and `next-igpu-release`.
  Evidence `GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
  `GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `ROOFLINE.md`.
- CI replay failure after patch-8 removal diagnosed: the workflow replayed the
  series on then-current upstream/master `c000059b`; upstream had merged #34421
  (Vulkan `ggml_internal_top_k_rows`) which supersedes f0ld's `sparse-prefill`
  gist patch, and #35075 split `tests/test-backend-ops.cpp` into
  `tests/test-backend-ops/*.cpp`, moving all test hunks. f0ld closed issue
  #33836 on 2026-12-17 and will drop the patch, continuing row-list grouping in
  #34958/#34959 draft. Removed `patches/sparse-prefill.patch` and its
  series/manifest/STACK/README/RELEASE entries; recorded #34421 in
  `UPSTREAMED.md`. Rebased the remaining 7 patches' test hunks into
  `tests/test-backend-ops/{attention,fusion,gemm,other,recurrent}.cpp` and
  verified all 7 apply cleanly via `git am --3way` on upstream master
  `c000059b` (17 commits total). Series is now 7 patches; `check_docs.py` OK.

## 2026-12-18 19:20–20:15 — baseline rebuild fix, ISA roofline audit, iter24 plan

- **Baseline patch/build fix:** canonical 7-patch build on `c000059b` first
  failed in `tests/test-backend-ops/common.h` (`GGML_OP_COUNT == 101` after
  upstream test split); `GET_ROWS_RAW` raises count to 102. Updated
  `patches/get-rows-raw-idx-k.patch` first commit to assert 102; full replay
  verified (17 commits), committed `8a1de0227`, pushed. Incremental build in
  `steambox` rc 0; `igpu-build` HEAD `98ab422e0`; binary SHAs recorded in
  `bench/HANDOFF.md`.
- **Baseline verification:** raw runs `$BENCH_ROOT/results/runs/base-rebuild-*`:
  same-binary Gemma HIP q8_0 KLD control mean `-0.000000`, max `0.000051`,
  top-p 100 %; `FLASH_ATTN_EXT --test` 4715/4715 passed. Single 64K decode
  parity pair vs upstream `98c03e148c` mean `-2.44 %` (`-5.58 %/+0.71 %`,
  one noisy order, sclk 2896/3000); 128K skipped by owner to focus on patch
  work. Checklist build item demoted to low-priority parity spot-check.
- **ISA/objdump roofline diagnostic:** CPU-only audit on current build,
  documented in `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md` (commit
  `a403e303e`), interpreted by ISA section numbers only. Gemma D512 Q8_0 tile
  is spill-free (167 VGPR, 59,392 B LDS, 0 WMMA, scalar `v_dot2_f32_f16` +
  `v_pk_fma_f16`); F16 sibling shows ~17 % fewer static instructions with
  identical dot/FMA/LDS counts. Shared D256 WMMA dense kernels (Gemma SWA
  `<256,256,16,4>`, Qwen dense `<256,256,8,8>`) sit at 256 VGPR with heavy
  spills (246/273 VGPR spills, 676/812 B private segment). Q4_0 MMQ, IQ4_XS
  MMQ, sparse tile, indexer and GDN are spill-free or minor (10 spills sparse
  tile). Checklist additions: `isa-kernel-audit`, `isa-cache-policy-probe`,
  `wmma-d256-spill-probe` (medium; smaller ncols still spills, not a drop-in).
- **Plan:** `bench/results/TUNING-PLAN-iter24.md` prepared for D512 Q8_0
  full-attention tile config/occupancy Stage-0 probe; owner directive: skip
  128K/full matrix now, proceed with the iter24 patch/probe loop. No probe
  worktree or new production code yet.

## 2026-12-18 20:20–20:50 — iter24 D=512 tile config probe rejected

- **Stage-0b test-only probe:** fresh `llama-iter24-probe` worktree from
  `98ab422e0`; reviewer accepted the test-only diff (`TUNING-VERDICT-iter24.md`)
  after correcting the plan's `--case` filters (contiguous vars substring for
  perf; eval siblings use `kv=512,nb=8`); canonical dual build rc 0. Probe env
  `GGML_CUDA_FA_TILE_512_CFG=0..3` selected configs for Q8_0/Q8_0 D=512
  ncols=32 (cfg0 baseline F16 fallback `(256,2,128,64)`; cfg1 `(256,2,64,64)`;
  cfg2 `(256,2,64,32)`; cfg3 `(256,3,64,32)`).
- **Correctness/static:** `FLASH_ATTN_EXT --test --dev ROCm0 --case kv=512,nb=8`
  4/4 passed all cfg0–3. Probe metadata: cfg0 167 VGPR/0 spills/59,392 B LDS;
  cfg1 222 VGPR/0 spills/46,080 B LDS; cfg2/cfg3 256 VGPR/448 spills/1,768 B
  private/41,984 B LDS. cfg3 occupancy hint did not reduce spills/registers.
- **Decisive op** (`kv=33280,nb=512`, D=512 GQA4 q8_0, order-reversed
  `0,1,2,3,3,2,1,0`, us/run means): cfg0 **169,036.59** (matches iter21 control
  170,669.67 within 1 %); cfg1 **188,407.59** (0.897×, +11.46 % slower);
  cfg2 **1,042,250** (6.17× slower); cfg3 **1,065,140** (6.30× slower). F16
  HIP 173,693; Vulkan q8_0 172,088 (HIP cfg0 1.8 % faster); Vulkan F16
  143,811 (1.21× faster than HIP F16). No variant reaches ≥1.08×; config
  sensitivity falsified in the positive direction (cfg1 still 2 blocks/WGP by
  LDS and halves `nbatch_fa`; `nbatch_K=32` spills).
- **Verdict/cleanup:** reject/no production patch; no Stage 1/KLD/PPL/e2e.
  Probe worktree and branch deleted; raw runs `$BENCH_ROOT/results/runs/s0-*`
  retained; evidence `TUNING-EVIDENCE-iter24.md`. Re-rank: q4-mulmat-ubatch
  (shallow high) vs wmma-d256-spill-probe (deep-adjacent medium) vs fresh
  non-config D512 hypothesis; no further config retune in this branch.

## 2026-12-18 21:05 — OpenCode `/compact` prep hook

- Added `.opencode/plugins/compaction/index.ts` and `tui.ts`; `.opencode/opencode.json`
  loads both repo-guardrails and compaction plugins.
- TUI plugin overrides the built-in `session.compact` command (`slash: compact`)
  at keymap priority 100: waits for the session to be idle, sends the prep prompt
  (HANDOFF/HISTORY/checklist/docs/commit+push), then calls native
  `session.compact` only if prep succeeds; failures/interruption leave the
  session uncompacted.
- Smoke attempt created a temporary `/compaction` command, then switched to the
  built-in `/compact` hook; temp session/cleanup completed and server plugin
  `local.compaction` reports active. Full TUI `/compact` path not yet manually
  exercised (`/reload` if old behavior persists). Commit `d2c1b66e5`.

## 2026-12-18 21:30 — OpenCode `/compact` hook removed

- Tested `/compact` in TUI after loading the repo TUI plugin through
  `~/.config/opencode/cli.json`: the 21:26:53 manual compaction ran the built-in
  path directly with no prep prompt, no doc/checklist update, and no commit.
- Removed `.opencode/plugins/compaction/` and its entry in
  `.opencode/opencode.json`; restored `~/.config/opencode/cli.json` `plugins` to
  empty; deleted the `verify-compact-hook` checklist item; removed live hook
  references from HANDOFF. Net effect reverses commits `d2c1b66e5` and
  `0c3427822`.

## 2026-12-18 21:54 — iter25 coalesced Q8_0 tile loader approved; np scaling flat

- Quick one-rep `run.py server` `-np` scaling at pp8192@d0 on baseline
  `build-igpu` (Gemma-4 E4B Q4_K_XL, q8_0 KV, distinct prompts, ~6663 prompt
  tokens/stream): aggregate prompt t/s **824.3 / 827.4 / 846.9** for np 1 / 2 /
  4 (+0.4 % / +2.7 %, with mean sclk 2100→2687 MHz). Flat scaling: single-stream
  prefill already saturates the issue/occupancy slots; adding streams raises
  latency without lifting throughput. Raw under
  `$BENCH_ROOT/results/runs/np-scale-d0-pp8192-np{1,2,4}/`.
- iter25 plan `bench/results/TUNING-PLAN-iter25.md` selects a warp-coalesced
  32-bit Q8_0/Q8_0 half2 tile loader behind `GGML_CUDA_FA_TILE_Q8_COALESCED`
  (default off, exact magic-bias conversion, same KV_tmp layout/LDS/math) as a
  non-config instruction/load reduction mechanism. Checklist
  `gemma-d512-tile` updated with plan and diagnostic; implement/review/test next.

## 2026-12-18 23:55 — iter25 coalesced Q8_0 tile loader rejected at Stage-0

- Reviewer accepted the iter25 probe diff for measurement only
  (`bench/results/TUNING-VERDICT-iter25.md`, commit `0d294c973`): baseline
  `flash_attn_tile` body restored verbatim for gate=0; coalesced path is a
  separate kernel symbol; gate0 static metadata exact baseline (167 VGPR,
  0 spills, 0 B private, 59,392 B LDS, 12,999 static instructions, 0 WMMA),
  gate1 `flash_attn_tile_q8_coalesced` 179 VGPR, 0 spills, 0 B private,
  59,392 B LDS, 12,974 instructions, 0 WMMA.
- Tester correctness: full `FLASH_ATTN_EXT --test` **4717/4717 both gates**
  (3/3 backends each) and targeted D512 GQA-4 eval 2/2 both gates.
- Stage-0 decisive op (`kv=33280,nb=512`, Q8_0/Q8_0, interleaved
  off1/on1/on2/off2): gate0 **170,610.00** / gate1 **173,707.50** us/run
  (0.9822×, +1.82 % slower); gate1 **173,209.17** / gate0 **169,387.67**
  (0.9779×, +2.26 % slower); paired means 0.9801× (~2.0 % slower). F16 control
  also read ~2.2 % slower on the on arms (not flat to 1 %), indicating ~2 %
  op-run drift/noise; despite that, gate1 is far below the required ≥1.07×.
  Optional `kv=8192` filter matched an unrelated unsupported case; no row.
- **Rejected/no production patch:** no KLD/PPL, no e2e matrix, no patches/
  manifest entry; worktree `llama-iter25` and branch `iter25-q8-coalesced`
  deleted, raw runs `$BENCH_ROOT/results/runs/iter25-{tier1,stage0}-*` retained.
  Evidence `bench/results/TUNING-EVIDENCE-iter25.md`. Checklist
  `gemma-d512-tile` parked low: iter20 SWA mask bounds sub-bar, iter21 WMMA
  rejected, iter24 config rejected, iter25 coalesced loader rejected. Owner
  direction: pivot to multi-instance serving optimizations and/or other models.

## 2026-12-19 00:37 — Phase-1 multi-model static ISA audit

- Completed CPU-only static audit of the baseline `98ab422e0` HIP build: 172
  `.cu.o` objects (162 with gfx1152 device code, 10 host-only), 10,340 kernels
  (7,595 non-stub), validated exact match to the existing D512 q8_0 tile numbers
  (167 VGPR, 0 spills, 59,392 B LDS, 12,999 static instr, 2,048 dot2 / 4,096
  pk_fma / 0 WMMA). Artifact `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`;
  temp scan/results `/tmp/opencode/model-isa-audit/{scan.py,results.json}`.
- Key static leads: Nanbeige recommended K=q8_0/V=q5_1 has no compiled native FA
  kernel (Q5_1 absent from `GGML_CUDA_FA_QUANTS`; fallback dequantizes both K/V
  to F16 + `flash_attn_ext_vec<128,1,F16,F16>`), D128 GQA6 prefill MMA
  `<128,128,32,2>` spills 70 VGPR/18 SGPR, Q6_K/Q8_0 MMQ clean. Groot prefill
  dense D256 GQA8 `<256,256,8,8>` has 273 VGPR/10 SGPR spills, 812 B private;
  BF16 KV runs whole-cache BF16->F16 conversion before FA; GDN/SSM/MoE clean.
  Gemma4-26B actual GGUF weights are Q4_0/F32 (not Q4_K); SWA D256 GQA2
  `<256,256,32,2>` spills 270 VGPR/10 SGPR, global D512 GQA8 tile
  `<512,512,4,8,Q8_0>` 168 VGPR/0 spills/59,392 LDS/13,033 instr/0 WMMA.
  Inkling actual tensors Q8_0/NVFP4/BF16/F32 (layers 0-19 experts NVFP4, 20-23
  Q8_0; no Q4_K); indexed relative bias + GQA3 forces TILE `<128,128,8,1,bias>`
  with 65 spills F16 KV / 23 Q8_0 KV; decode vec clean; shortconv/rel_bias/
  depth_mix/loop_ctrl/situ spill-free but scalar/control-heavy.
- No GPU work yet. Checklist `multi-model-isa-audit` updated with Phase-1
  results and Phase-2 plan; next add `run.py --ctk/--ctv` mixed-KV plumbing and
  run per-model d0/16K traces with production/recommended KV before selecting a
  Stage-0 candidate.

## 2026-12-19 01:20 — Phase-2/3 multi-model runtime trace audit; Nanbeige/Inkling leads

- Phase-2 tester ran nine baseline `run.py p` traces (all rc 0; gpu-first):
  Groot bf16 KV d0/d16k `--no-bins`; Gemma4-26B q8_0 d0/d16k softcap marker;
  Inkling-2-Mini q8_0 d0/d16k marker; Nanbeige recommended q8_0/q5_1 d0/d16k
  no-bins plus q8_0/q8_0 d0 comparison. Raw under
  `$BENCH_ROOT/results/runs/phase2-*`. Harness gained mixed `--ctk/--ctv`
  overrides and `trace_bins.py --no-bins` (commit `3e325e339`).
- Runtime findings: **Nanbeige** d0 62.9% `Cijk` hipBLAS + 10.7%
  `dequantize_block_q6_K` + 3.8% half/float convert (Q6_K `should_use_mmq`
  threshold `ne11<=256` at `mmq.cu:502`; ub512 takes dequant+Cijk) + 12.4%
  D128 GQA6 FLASH_ATTN `ext_f16<128,128,32,2>`; d16k whole trace attention
  51.2% (106.108 s), Cijk 34.3% + dequant 5.8% + convert 2.1%; q8_0/q5_1 KV
  fallback dequant only 0.3% d0/1.2% d16k (prefill small; decode untraced).
  Interleaved ub sweep d0 q8_0/q5_1: ub512 406.62/393.42 t/s, ub256
  377.50/372.19, ub128 312.17/309.79 (smaller ub slower; not an easy
  ub-threshold win). **Inkling** timed d0 matmul 69.3%, flash 10.9%; d16k
  flash 30.2%, matmul 53.4%; actual prefill attention kernel is MMA
  `flash_attn_ext_f16<128,128,64,1,false,true,...>` (90 VGPR spills, 224 B
  private, 33,621 static instr; smaller 32/16-col compiled variants 29/4
  spills); NVFP4 MoE `mul_mat_q<(ggml_type)40,32>` is 51.9% d0 /44.0% d16k
  (0 spills, 2,180 instr, 96 `v_perm`, 6 WMMA); rel_bias/depth_mix/situ/conv
  ~8%, spill-free. **Groot** d16k whole trace dense D256 GQA8 attention 20.7%
  (11.456 s, 273/10 spills); BF16 KV conversion falsified (0.07% d0/0.46%
  d16k); GDN/SSM clean; Q6K BLAS path ~10%. **Gemma4-26B** timed d0 flash
  15.8%, matmul 66.1%; timed d16k flash 52.3% dominated by global D512 tile
  (closed route), SWA flat ~7.4% whole trace; lower priority.
- Audit doc `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` updated with Phase-2
  tables and Phase-3 ranking: (1) Nanbeige D128 GQA6 attention spill, (2)
  Nanbeige Q6_K forced-MMQ threshold at ub512, (3) Inkling indexed-bias
  attention spill + NVFP4 MoE MMQ, (4) Groot D256 spill/Q6K path, (5)
  Gemma26B lower. Checklist `multi-model-isa-audit` updated; no production
  code/patches started.

## 2026-12-19 10:14 — iter26 plan approved: Nanbeige D128 GQA6 attention width probe

- Planner wrote `bench/results/TUNING-PLAN-iter26.md`: generic host-only
  RDNA3.5 env gate `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3` (default off; 1/2
  select existing compiled `<128,128,16,2>` / `<128,128,8,2>` MMA, 3 dense
  tile fallback; no new kernels/config rows/model constants; identical
  off-path kernel/launch/codegen). Stage-0 decisive op D128 GQA6
  `kv=33280,nb=512` q8_0 >=1.08x both directions; strict same-binary KLD
  control floor (mean 0.000000, max <=~4.3e-5, top-p 100 %, identical PPL; no
  wider numeric exception). Prior-art search and risks in plan.
- Checklist `nanbeige-d128-attn` added; Q6_K forced-MMQ probe at ub512 is the
  independent fallback. Next implementer -> reviewer -> tester Stage-0.

## 2026-12-19 10:20 — iter26 numeric gate revised to measured re-batching floor

- Replaced the strict bit-identical control floor for iter26 with the
  pre-registered upstream full-vocab re-batching floor
  (`bench/results/kld-upstream-summary.txt` §floor; AGENTS.md rule 1):
  mean KLD <=0.0114, top-p >=97.5%, PPL relative drift <=1.06% with no
  systematic sign, full mean/median/99.9%/max/top-p/PPL reported per shape.
  Rationale: changing `ncols1` changes `np` and re-associates the same exact
  f16 MMA/dot2/softmax arithmetic, analogous to `-ub` re-batching; the strict
  control floor is kept only for gate-off vs gate-off determinism. Exceeding
  the re-batching floor remains a numeric reject; next candidate is Nanbeige
  Q6_K forced-MMQ at ub512.
- Added an explicit floor-selection table to `TUNING-PLAN-iter26.md` and the
  accept criteria: binary control floor for gate-off determinism, bit-exact
  paths, decode guard, or any claimed non-re-associating change; measured
  re-batching floor only for mathematically exact reduction-grouping
  re-association (`ncols1`/`np`, tile VKQ grouping); approximate work reduction
  or changed math rejected regardless. Lighter floor is bounded by the
  measured `-ub` 128-vs-512 values (mean KLD ≤0.0114, top-p ≥97.5 %, PPL
  relative drift ≤1.06 %), not an arbitrary intermediate tolerance.

## 2026-12-19 11:10 — iter26 implement + review: verdict revise, fixture/cmp rework

- Implementer built the iter26 host-only gate in `llama-iter26` (fattn.cu +106,
  test fixture +10): canonical build rc0, 172 objects same names, full
  FLASH_ATTN_EXT --test 4717/4717 gates 0/1/2/3, static target metadata equal.
- Reviewer verdict **revise** (`bench/results/TUNING-VERDICT-iter26.md`):
  production dispatch conforms (no code defect), but (1) the new targeted
  D128 GQA6 eval fixture used `nb=8`, below the gate's `Q > 32/ncols2 = 16`
  threshold, so it did not exercise arms 1/2/3; (2) the exact-cmp static
  script compared raw disassembly lines and unstripped `__hip_cuid` symbols,
  producing unexplained `len-diff`/symbol-set mismatch despite metadata/counter
  equality. Plan Tier 0/Tier 1 erratum: eligible `kv=512,nb=32` fixture and
  normalized disassembly/symbol comparison requiring zero executable diffs.
- Implementer follow-up launched to fix fixture and redo normalized static
  comparison, rebuild, and rerun targeted gates 0-3 + full --test; no Stage-0
  GPU timing until re-review accepts.

## 2026-12-19 11:35 — iter26 re-review accept; ready for tester Stage-0

- Implementer fixed revise blockers in llama-iter26: eval fixture nb=8 -> nb=32
  (eligible Q=32 > 32/ncols2=16) for f16/f16 and q8_0/q8_0; normalized exact
  static comparison strips addresses/paths/__hip_cuid, shows 0 target-kernel
  executable diffs across MMA D128 32/16/8, tile F16/Q8, and all 16
  fattn.cu.o flash_attn_ext_f16 targets, no added/removed device symbols; a
  controlled -fmacro-prefix-map build of unchanged baseline reproduces probe
  .text SHA f653a24a..., proving residual path-only offsets are non-codegen.
- Correctness rerun on new test-backend-ops SHA 53cecd30...: targeted eligible
  D128 GQA6 2/2 gates 0/1/2/3; full FLASH_ATTN_EXT --test 4717/4717 gates
  0/1/2/3; ineligible 4/4. Reviewer re-review verdict **accept**
  (`bench/results/TUNING-VERDICT-iter26.md`). Next: tester Stage-0 Tier-2
  interleaved single-op perf on exact perf rows; no KLD/e2e until stop gate.

## 2026-12-19 12:10 — iter26 D128 GQA6 attention width probe rejected at Stage-0

- Tester Stage-0 interleaved matrix (`kv=33280,nb=512`, D128 GQA6, exact
  printed rows, binary test-backend-ops SHA 53cecd30..., two 0,1,2,3,3,2,1,0
  blocks) on probe gate `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3`:
  q8_0 gate0 mean 147,192.39 us/run (2.845 TF); gate1 183,823.00 (1.249x
  slower); gate2 330,188.75 (2.243x slower); gate3 275,587.00 (1.872x slower);
  F16 control consistent (gate1 1.261x, gate2 2.291x, gate3 1.876x slower);
  gate0 drift 1.26% q8 / 0.90% f16. Stop gate >=1.08x both directions failed;
  no KLD/PPL/e2e run, no production patch. Evidence
  `bench/results/TUNING-EVIDENCE-iter26.md`.
- Conclusion: spill reduction on narrower ncols1 variants is not a win; width
  advantage/overhead balance dominates; tile (no WMMA) also slower. Worktree
  `llama-iter26` and branch `iter26-fa-d128-width` removed; raw runs retained.
  Next: Nanbeige Q6_K forced-MMQ threshold probe at ub512; then Inkling
  indexed-bias attention spill / NVFP4 MoE MMQ.
- NVFP4 note (exploratory, no code/plan yet): gfx1152 has no FP4 hardware; the
  active NVFP4 MMQ kernel is already a fused on-the-fly E2M1->int8 LUT decode
  + int8 WMMA (0 spills, 2,180 instr, 96 v_perm, 6 WMMA; ~1.76 TF effective
  in trace). A separate dequant-to-F16/BF16 + hipBLAS path does not solve it:
  full F16 weights ~40.8 GB > 22.35 GiB GTT, and per-ubatch/per-layer dequant
  adds ~hundreds of GB of traffic (all 128 experts active at ub512) far above
  the measured ~6.5 s NVFP4 time. Plausible direction is optimizing the fused
  decode/unpack in MMQ after prior-art/Stage-0 probe, not adding a dequant
  stage; no claim of large headroom yet.

## 2026-12-19 12:35 — checklist atomized; multi-model audit outcome split

- Retired the broad `multi-model-isa-audit` checklist item after Phase 1-3
  completion; outcome now lives in `MODEL-ISA-AUDIT-2026-12-19.md` Phase 3 and
  atomic checklist items: `nanbeige-q6k-mmq-ub512` (active/high; next),
  `inkling-attn-indexed-spill` and `inkling-nvfp4-moe` (backlog/high),
  `wmma-d256-spill-probe` (Groot/Qwen/Gemma SWA), `nanbeige-q5-1-kv-decode`
  (backlog/low). D128 GQA6 width probe recorded closed/rejected from iter26.
- Cleaned stale/completed items: removed `current-base-rebuild` (folded
  verification into `next-igpu-release`), trimmed `gemma-d512-tile` to closed
  state, split `upstream-followups-dsv4-gdn` into three parked follow-ups
  (`dsv4-hc-post`, `gdn-nofuse`, `decode-tile-followup`), moved
  `q4-mulmat-ubatch` to medium backlog, tightened notes/actions on serving,
  cache-policy, release, and gate-on KLD items. Active list is now one task:
  Nanbeige Q6_K forced-MMQ threshold probe at ub512.


## 2026-12-19 12:30 — HANDOFF refreshed for compaction; next task iter27 Q6_K

- Rewrote HANDOFF live state/compaction block to match current truth after iter26
  rejection and checklist atomization: baseline 98ab422e0, only active item
  `nanbeige-q6k-mmq-ub512`, audit outcome and atomic backlog, NVFP4/dequant
  conclusions, attention ceiling/floor strategy, and iter27 planner contract.
- Next task: Nanbeige Q6_K forced-MMQ threshold probe at ub512
  (`bench/results/TUNING-PLAN-iter27.md`), with prior art first, generic
  host-only default-off env gate, Stage-0 MUL_MAT shapes, and explicit numeric
  floor classification (MMQ q8_1 vs dequant+hipBLAS is not merely re-association).


## 2026-12-19 12:55 — iter27 plan ready: Nanbeige Q6_K forced-MMQ at ub512

- Planner wrote `bench/results/TUNING-PLAN-iter27.md`: one host-only default-off
  RDNA3.5 dense Q6_K env gate `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE` in `mmq.cu`
  extending the `ne11 <= 256` threshold to ub512, with no new kernels/templates
  or model constants. Prior art checked (upstream #18666/#18537/#32224/#28195
  and strix `bb030af`); no existing dense Q6_K forced-MMQ-at-ub512 gate.
- Stage-0 op gate requires both Q6_K MUL_MAT shapes (gate/up 10752x512x3072,
  down 3072x512x10752) >=1.08x with Q8_0 drift control <=1%. Numeric floor
  classified as the same-binary control floor (not the re-batching floor)
  because F16 dequant+hipBLAS vs q8_1 MMQ is a different activation-precision/
  compute path; pre-registered binary control + KLD/null/decode guard and
  gate0-vs-gate1 checks at ub512 shapes. Next: implementer worktree
  `$BENCH_SRC/llama-iter27` from `98ab422e0`.

## 2026-12-19 13:15 — iter27 Q6_K forced-MMQ rejected at Stage-0; cleanup; decode trace next

- Implementer/reviewer accepted and built the iter27 probe (host-only
  `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE` in `mmq.cu` over existing Q6_K MMQ kernels;
  Tier-0 172 objects / 10,340 device kernels unchanged metadata). Tester Tier-1
  correctness passed all gates 0/1 (Q6_K up/down eval 1/1 each, MUL_MAT_ID Q6_K
  12/12 each, Q8_0 eval 1/1 each).
- Tier-2 Stage-0 interleaved MUL_MAT: Q6_K up 1.1017x faster (paired 1.1021x,
  CI 1.0482–1.1560) but Q6_K down 0.8824x (13.3% slower; all 4 adjacent pairs
  <1.0, paired 0.8836x, CI 0.8093–0.9579); Q8_0 down control drift +0.37%,
  Q8_0 up had r1-g0 outlier (all-sample -12.35%, block2 +0.03%). Dual-shape
  >=1.08x stop gate failed; no KLD/e2e/trace/patch. Evidence
  `bench/results/TUNING-EVIDENCE-iter27.md`, reviewer acceptance
  `TUNING-VERDICT-iter27.md`.
- Closed/rejected: blanket forced-MMQ hurts half of dense Q6_K matmuls (large-k
  down shape favors baseline dequant+F16 hipBLAS). Worktree `llama-iter27` and
  branch deleted; raw runs `i27-*` and `/tmp/opencode/iter27.diff` retained.
- Checklist: removed closed `nanbeige-q6k-mmq-ub512`; promoted
  `nanbeige-q5-1-kv-decode` to active/high (next task: decode tg128 traces with
  q8_0/q5_1 vs q8_0/q8_0 at 16K/64K); added `groot-bf16-kv-decode-trace`
  high backlog. Audit header/outcomes and HANDOFF refreshed.

## 2026-12-19 14:05 — Nanbeige decode diagnostic: d0 at memory roof, GQA6 q8 attention next

- Baseline `b abs` tg128 q8_0/q8_0 d0/16K/64K = 15.21/7.39/1.75 t/s;
  q8_0/q5_1 = 15.04/1.68/0.38 t/s; f16/f16 = 15.44/4.09 t/s.
- Active decode weight bytes ~5.81GB/token despite 3.72GB file: 22 physical
  blocks looped twice (Q6_K 4.823GB + Q8_0 block 0.445GB + output 0.542GB).
  d0 decode 63.80ms/tok: Q6_K matvec 50.89ms = 94.8GB/s, Q8_0 matvec 10.45ms
  = 94.4GB/s, total ~91GB/s vs 102GB/s DRAM roof -> **d0 ceiling is
  bandwidth-bound, no kernel headroom**; E4B comparison is not active-byte
  comparable.
- 16K q8_0/q8_0 129.38ms/tok: matvec 63.35ms at roof + native
  `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` 63.92ms (49.4%), ~4x its 1.57GB
  single-read KV floor (GQA6 reread vs sparse-tile cutoff GQA>=8). 16K
  q8_0/q5_1 568.56ms/tok: whole-cache F16 conversion 93.45ms (q5_1 68.94 +
  q8_0 24.51) + F16/F16 vec 410.57ms = 4.39x slower; 64K 4.6x slower.
  Immediate mitigation: switch production KV to q8_0/q8_0 (+0.14GiB GTT 16K /
  +0.9GiB 64K). F16/F16 uses slow flash_attn_tile (181ms/tok).
- Evidence `bench/results/NANBEIGE-DECODE-KV-2026-12-19.md`; raw
  `diag-nanbeige-*`, scratch `/tmp/opencode/diag-tester/`. Checklist removed
  closed `nanbeige-q5-1-kv-decode`; active `nanbeige-gqa6-decode-attn` (next
  planner target: generic GQA-sharing/tile q8 decode attention); added medium
  `native-q5-1-fa-vec`. HANDOFF refreshed; no code changes yet.

## 2026-12-19 — owner constraint: keep trained q8_0/q5_1 KV; native FA pair first

- Owner noted Nanbeige was trained with q8_0/q5_1 KV, mixed KV takes ~1GiB
  less at64K enabling more slots, and Nanbeige has no vision (route multimodal
  to Gemma/Qwen). Published suite shows Nanbeige far ahead of ≤4B/9B peers,
  so retain it for text/agentic work rather than defaulting to q8_0/q8_0.
- Reprioritized checklist: `native-q5-1-fa-vec` promoted to active/high
  (iter28 candidate: generic q8_0-q5_1 FlashAttention vec pair; baseline
  `FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)` exists but excluded from default
  `GGML_CUDA_FA_QUANTS`); `nanbeige-gqa6-decode-attn` remains high backlog
  next (GQA6 sharing after native pair, applies to both KV schemes). Expected
  native pair removes whole-cache F16 conversion + slow F16 vec: ~7.4 t/s
  16K / ~1.7 t/s 64K at q5_1 memory. HANDOFF refreshed.

## 2026-12-19 — owner ordering: optimize q8_0/q8_0 GQA6 first, q5_1 pair afterwards

- Owner clarified order: optimize q8_0/q8_0 GQA6 decode attention FIRST, then
  enable native q8_0-q5_1 pair afterwards (expected easy). Checklist restored
  to active `nanbeige-gqa6-decode-attn`; `native-q5-1-fa-vec` high backlog next
  after iter28. HANDOFF compaction block updated for iter28 plan.

## 2026-12-19 15:25 — iter28 plan ready: GQA-grouped q8_0/q8_0 decode attention

- Planner wrote `bench/results/TUNING-PLAN-iter28.md`: default-off RDNA3.5
  host gate `GGML_CUDA_FA_GQA_VEC=0/1` in `fattn.cu`, new generic GQA-grouped
  decode vector kernel specialization (one new TU) for D128 Q8_0/Q8_0: one
  block per KV head group ≤8 query heads, stages raw q8_0 K/V tile once in LDS,
  preserves each head's exact baseline fattn-vec arithmetic; no existing kernel
  bodies edited; ineligible shapes fallback exact baseline.
- Stage-0 FLASH_ATTN_EXT GQA6 Q=1 q8_0/q8_0 kv=16384/65536, both >=1.08x
  interleaved, GQA4/GQA8 dispatch-invariant controls, F16 drift control.
  Numeric floor classified as same-binary control floor (per-head arithmetic
  preserved). KLD --ub1 ctx4096 + prefill guard + 12K PPL, then e2e tg128
  d0/16K/64K/128K and trace. Prior art checked (#31234 already baseline,
  #35041 Q=1 unchanged, Metal/CPU/OpenCL GQA vec precedent; no HIP vec GQA
  implementation). Implementer next: fresh `$BENCH_SRC/llama-iter28` from
  `98ab422e0`, Tier0 ancestry/build/off-path static checks; tester GPU only.
  Native q5_1 pair remains next immediately after iter28.

## 2026-12-19 18:40 — iter28 rejected at Tier4; catalogue shift away from Nanbeige/Groot

- iter28 implemented/reviewed/built (new grouped-vec kernel 125 VGPR/56 SGPR,
  0 spills, 23808 B LDS, occupancy5; 173rd object). Fixture blocker fixed via
  test-only `iter28_tag=1..5` tags. Tier1 4720/4720 at gates0/1; Tier2
  Stage0 passed: tag1 16K 1.1557x, tag2 64K 1.7774x, controls within1%.
  Tier3 passed at same-binary control floor (dec4096 meanKLD0/max0.000059
  byte-identical to null; prefill mean0; 12K PPL identical43.2350).
  Tier4 d16K e2e failed: paired -1.16% (7.30→7.21 t/s both negative); trace
  new kernel attention +5.39% slower (67.14→70.76ms/tok), matvec unchanged,
  total +3.28%. Stage0 microbench did not transfer. Stopped before64K/128K/
  prefill guard; no patch; worktree/branch deleted, raw i28-* and
  `/tmp/opencode/iter28.diff` retained. Evidence `TUNING-EVIDENCE-iter28.md`.
- Checklist: removed `nanbeige-gqa6-decode-attn`; parked `native-q5-1-fa-vec`
  and `groot-bf16-kv-decode-trace` (owner likely deletes Nanbeige/Groot);
  added high backlog `muse-glimmer-15-bringup` and waiting-external
  `cascade-3-gguf-watch`. Catalogue direction: Muse Glimmer1.5 master
  candidate (AA34, vision/video, baseline arch supported, GGUF absent, dense
  ~5t/s), Qwen4 fast generalist, Gemma4-26B-A4B swarm; Cascade watch (no GGUF,
  maybe faster but likely below Qwen4 overall); Mistral5 Nano 95B-A7B ~50GB
  not feasible on22GiB GTT/30GiB host even with NVMe streaming; Inkling
  squeezed. HANDOFF refreshed; no GPU work running.

## 2026-12-19 18:50 — HANDOFF refreshed for compaction

- Rewrote HANDOFF to current truth: repo pushed through 69e287b1f, baseline
  source/worktree vs build path correction, no active GPU/code iteration,
  atomized checklist state (Cascade waiting-external, Muse high backlog,
  Inkling backlog, q5_1/Groot parked), catalogue direction (Muse master
  candidate/GGUF absent, Gemma A4B swarm, Qwen4 fast, Cascade watch, Mistral5
  Nano impractical, Nanbeige/Groot likely deleted).
- Preserved measured truth (Nanbeige d0 memory roof, q8/q5_1 fallback, iter26/
  27/28 rejections including Tier4 e2e reversal lesson), artifacts/raw paths,
  trees, and traps including Stage-0-not-sufficient and op case regex/literal
  constraints. Next moves: bounded Muse/Gemma bring-up when files available;
  no Nanbeige work; Cascade only when GGUF exists.

## 2026-12-19 19:15 — model files/config clean-up: Muse+Gemma added, Nanbeige/Groot deleted

- Owner supplied Muse Glimmer 1.5 files under `/var/home/fine/gitclones/llama.cpp/models/`:
  `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (~15.69GB Unsloth INT4 QAT),
  `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (~1.66GB QAT vision projector),
  `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (~1.88GB DFlash-2 drafter);
  Gemma4-26B-A4B-Q4_K_XL/mmproj plus `mtp-gemma-4-26B-A4B-it.gguf` (~241MB).
- Deleted `Nanbeige4.3-3B-Q6_K.gguf` and `Groot-19B-A3B-Q4_K_M.gguf`.
- llama-swap config (`/home/fine/llama-swap/config/config.yaml`): removed
  GrootChat (no Nanbeige entry existed); added MuseChat with Q4_K_XL + Q4
  mmproj + draft-dflash2 Q4_K_M n_max7, CTX131072, batch2048/ub512, q8_0 KV,
  cache_ram1024, checkpoints8, temp1.0/top_p0.95/top_k64, reasoning xhigh,
  slot MuseChat.slot; GemmaChat gained MTP draft path + draft-mtp N_MAX4.
  Wrapper OPTIMIZED_BIN updated to current baseline
  `build-igpu/bin/llama-server` (98ab422e0); YAML/wrapper checked; llama-swap
  restarted and `/v1/models` lists MuseChat without GrootChat/Nanbeige.
- opencode global config `/home/fine/.config/opencode/opencode.json`: added
  MuseChat (default local model, ctx131072/out32768, text+image, low/medium/
  high/xhigh variants), removed GrootChat.
- Checklist: Muse bringup ongoing; added gemma-26b-swarm-serving high;
  removed native-q5-1-fa-vec and groot-bf16-decode items. Backups under
  `/tmp/opencode/{config.yaml,llama-slot-wrapper.sh,opencode.json}.before-20261219`.
  Next: quick smoke pp2048@d0 and tg128@d16K for Muse/Gemma configs (base
  llama-bench then server/draft/mmproj load smoke); no full matrix yet.

## 2026-12-19 19:35 — Muse/Gemma smoke results; Muse vision blocked on projector support

- Base llama-bench smoke reps1 q8_0/q8_0 batch2048 ub512: Muse pp2048@d0
  102.91 t/s, pp2048@d16384 91.75 t/s, tg128@d16384 5.23 t/s (GTT peak
  ~15355MiB); Gemma pp2048@d0 453.61, pp2048@d16384 258.48, tg128@d16384
  25.09 t/s (GTT peak ~14969MiB). Runs `smoke-muse-*`, `smoke-gemma-*`.
- Muse server text+DFlash2 (ctx131072 pp512 tg32, no mmproj) PASS: prompt
  82.33 t/s timings, predicted 8.094 t/s, draft acceptance0.35 (21/60, mean
  len3.10), block16 n_max7, GTT peak18213MiB. Gemma server mmproj+MTP PASS:
  predicted18.56 t/s, draft acceptance0.212 (14/66), mean len1.82, GTT
  peak16302MiB.
- Muse vision server failed: baseline 98ab422e0 lacks `muse-glimmer-1.5`
  projector (`unknown projector type`). Upstream PR #35153 merged after
  baseline at b4db4eb (1.5 image position encoding + video). Temporarily
  commented MMPROJ_FILE in MuseChat and set opencode MuseChat input text-only;
  added high backlog `muse-vision-projector-support`; Muse bringup ongoing.
  Need separate server build including b4db4eb (audited benchmark baseline
  untouched unless owner approves); re-enable mmproj/image after.
- HANDOFF/checklist updated; no GPU job running. Next: server projector build,
  Gemma MTP vs no-draft/np scaling, then broader use.

## 2026-12-19 20:05 — baseline rebased to upstream 075e6c75d9 (Muse 1.5 vision support)

- Upstream fetch advanced master c000059b -> 075e6c75d9 (48 commits); includes
  merged #32741 (`9eb67f8fe`, sparse tile FA RDNA2/3/4) and #35153 (`b4db4eb`,
  Glimmer 1.5 vision/video projector `muse-glimmer-1.5`), #35195 BF16
  accumulation.
- Patch series 7->6: retired `hip-sparse-tile-rdna.patch` (#32741 now upstream;
  deleted file/manifest row; added UPSTREAMED row; STACK/README updated).
  Rebased contexts for `hip-fa-decode-tile-rdna35.patch` (upstream tile_kernel
  guard + RDNA3.5 GQA8 heuristic) and `get-rows-raw-idx-k.patch`
  (resolve_fused_ops return placement); regenerated both patch files.
- Replay: `bench/igpu_update.sh` inside steambox; 6 patches + CI workflow apply
  cleanly; canonical dual build rc0 (SKIP_DEVICE_CHECK=1) into main repo
  `build-igpu/bin`; source worktree igpu-next HEAD `d830ee1d3` (9 commits over
  upstream); version build13526. `libmtmd` strings include muse-glimmer-1.5.
  Executable SHA changes: test-backend-ops `964b2235...`; other launchers
  unchanged but impl libs changed (libllama-bench-impl `89a1f27c...`,
  libllama-server-impl `14e6e6db...`, libggml-hip `1db9ef3d...`, libmtmd
  `d28910f2...`, libllama `a5e93c8d...`). `igpu` origin branch not pushed;
  baseline KLD/test revalidation pending (`baseline-revalidate-upstream-075e`).
- Re-enabled MuseChat `MMPROJ_FILE` and opencode MuseChat input image; wrapper
  already points build-igpu server; llama-swap restarted. Removed resolved
  `muse-vision-projector-support` checklist item; Muse bringup ongoing; Muse
  vision smoke next. HANDOFF refreshed; no GPU job running.

## 2026-12-19 20:02 — Muse vision smoke PASS on rebased baseline; IMAGE_MAX_TOKENS=4096

- Tester ran `run.py server` on rebased build (source d830ee1d3, bench repo
  HEAD 6a7712971) with Muse Q4 + Q4 mmproj + DFlash2 Q4 n_max7, np1,
  pp512/tg32, reps1, q8_0/q8_0, env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`.
  Both ctx32768 (`smoke-muse-vision-ctx32k`) and ctx131072
  (`smoke-muse-vision-ctx128k`) healthy rc0 (note: .env BENCH_MODEL is Qwen4,
  tester passed `--model Muse...`). Logs confirm `loaded multimodal model` and
  no `unknown projector type`.
- ctx32K: decode 3.53 t/s wall (per-stream 7.998, prompt83.21; run.py wall
  prompt47.45), draft acceptance 0.35 (21/60, mean len3.10), GTT peak19363MiB.
  ctx128K: decode 3.52 t/s wall (per-stream 8.027, prompt82.48; run.py wall
  47.29), acceptance 0.35 (21/60), GTT peak20084MiB (~2.8GiB headroom).
- Image path via `llama-mtmd-cli`: without `--jinja` aborted
  `this custom template is not supported, try using --jinja`; with `--jinja`
  loaded and encoded 1 image chunk in 3072ms using `--image-max-tokens 4096`,
  described red circle/blue square/green rectangle and `HELLO 42`. Log
  `/tmp/opencode/smoke/muse-vision-mtmd-jinja.log`.
- Server log noted default image max tokens cap 1024 while model supports
  4096; added wrapper passthrough `IMAGE_MAX_TOKENS` -> `--image-max-tokens`
  and set MuseChat `IMAGE_MAX_TOKENS=4096`; llama-swap restarted and empty.
  Updated HANDOFF/checklist; no GPU job running. Next:
  baseline-revalidate-upstream-075e, then Muse draft n_max7-vs15/no-draft and
  Gemma MTP scaling.

## 2026-12-19 20:11 — rebased baseline revalidation PASS (075e6c75d9 + 6 patches)

- Tester revalidated built binaries (`test-backend-ops` SHA 964b2235...,
  `llama-perplexity` bc31b673...) on source d830ee1d3.
- Full `FLASH_ATTN_EXT --test --dev ROCm0`: **4715/4715 passed**, 3/3 backends,
  no trap/NO_DEVICE_CODE both default (`baseline075e-fa-test`) and shipped gates
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` (`baseline075e-fa-test-gates`).
- Gemma Q4_K_XL q8_0 ctx512 chunks4 ub512 same-binary KLD control
  (`baseline075e-gemma-kld-control`, gates on both arms): mean **-0.000000**,
  max **0.000038**, 99.9% 0.000038, median 0.000000, top-p **100%**, PPL
  2409.2726 both arms.
- Gemma gates-off base vs gates-on test (`baseline075e-gemma-kld-gates`):
  identical mean **-0.000000**, max **0.000038**, top-p 100%, PPL 2409.2726;
  saved base logits sha256 `d75dcb8c...` identical across both runs. Shipped
  gates verified on the rebased build.
- Removed completed `baseline-revalidate-upstream-075e` checklist item;
  HANDOFF updated. No GPU job running. Next: Gemma MTP vs no-draft and
  np1/np4/np8 scaling, Muse draft n_max tuning, then orchestration/release.

## 2026-12-19 20:25 — Gemma MTP/np matrix: no-draft faster; synthetic prompt caveat

- Tester ran clean matrix via `run.py server`: Gemma Q4_K_XL + BF16 mmproj,
  ctx32768, pp512/tg64, reps3, `--ignore-eos`, q8_0 KV, gates on, np1/4/8,
  MTP draft-mtp N_MAX4 vs no-draft (tags `gemma-{mtp,nodraft}-np{1,4,8}-ie`).
  All streams predicted_n=64; all exit0.
- Wall decode t/s: np1 MTP 15.80±1.74 vs no-draft 18.49±1.99; np4 MTP
  28.70±0.38 vs 30.10±1.49; np8 MTP 29.43±4.20 vs 31.66±0.75. Prompt
  t/s lower with MTP at all np. GTT peak MTP 16273/16761/17377MiB vs
  no-draft 16049/16517/17153MiB. MTP slower at every np on this prompt.
- MTP acceptance np1 0.309 (34/110, mean len2.21); np4/np8 per-stream varied
  widely (0.26–0.92; np8 some streams 0/242 accepted). Noted caveat:
  `run.py server` uses raw `/completion` on rotated synthetic `SERVER_WORDS`
  prose (no chat template), so draft acceptance/benefit is prompt-dependent.
  GemmaChat still has MTP configured pending representative chat/code check;
  if it still loses, remove draft. HANDOFF/checklist updated; no GPU job
  running.

## 2026-12-19 20:37 — real-chat draft A/B: Gemma MTP and Muse DFlash both win

- Added `run.py server --prompts-file bench/server_prompts.json --chat`
  (+`--chat-template-file`), commit 0e447c3ec: 8 coding/agent prompts sent via
  `/v1/chat/completions` with `--jinja`; shape includes `ppfile`/`-pf`/`-chat`.
- Tester ran 9 arms on rebased params (`ctx32768` Gemma, `ctx131072` Muse,
  reps3, tg64, ignore-eos, q8_0/q8_0, env gates, Q4/BF16 mmproj, GTT trace):
  - Gemma MTP vs no-draft wall decode: np1 31.68±7.29 vs23.89±3.14 (+32.6%);
    np4 51.11±6.52 vs44.53±3.67 (+14.8%); np8 66.44±6.63 vs51.11±2.85
    (+30.0%). Acceptance by prompt 0.566-0.842 consistent across reps; GTT
    peak +0.2-0.4GiB. Keep MTP n_max4.
  - Muse DFlash vs no-draft np1: 4.52±0.12 -> n_max7 9.14±0.75 (2.02×,
    acceptance0.646=51/79, mean len5.25, GTT peak20073MiB) -> n_max15
    10.49±1.03 (2.32×, acceptance0.435=54/124, mean len7.00, GTT peak20079MiB).
    Changed MuseChat `SPEC_DRAFT_N_MAX` 7->15, restarted llama-swap.
  - All exit0, predicted_n64/cache_n0; raw `$BENCH_ROOT/results/runs/{gemma-real-*,
    muse-real-*}`; verdict doc `bench/results/DRAFT-BENEFIT-2026-12-19.md`.
- Synthetic raw SERVER_WORDS prompt reversed the Gemma conclusion (MTP slower
  all np due erratic 0-0.92 acceptance), so real chat prompts are now the
  draft-acceptance method. HANDOFF/checklist updated; no GPU job running.

## 2026-12-19 20:51 — Gemma E4B audio works; Gemma 26B np2 context capacity

- E4B mmproj is the only local audio encoder (`clip.has_audio_encoder=1`,
  `gemma4a`, 12 blocks/128 mel bins); 26B/Muse/Qwen4 mmprojs vision-only.
  Tester audio smoke via `llama-mtmd-cli --jinja --audio` on 16k mono espeak
  speech PASS: n_chunks1, encoded 928ms, reproduced "742"; upstream warns audio
  experimental/reduced quality. Doc `bench/results/GEMMA4-E4B-AUDIO-2026-12-19.md`;
  log `/tmp/opencode/smoke/gemma-e4b-audio.log`. Keep one E4B config if audio
  wanted, else prune; added `gemma-e4b-audio-role` checklist item.
- Gemma 26B np2 capacity probe (`gemma-np2-262k-full`, doc
  `bench/results/GEMMA4-NP2-CONTEXT-2026-12-19.md`): `--np 2 --ctx 524288`
  loaded/served with `n_ctx_slot=262144`, GTT peak 21,764MiB (1,124MiB
  headroom). Main model metadata `gemma4.context_length=262144`; the
  n_ctx_train131072 warning comes from MTP draft metadata
  (`gemma4-assistant.context_length=131072`), not main. Use total ctx262144
  for np2/131072 per slot if keeping MTP inside metadata.
- HANDOFF/checklist updated; no GPU job running.

## 2026-12-19 21:13 — production capacity configs and Qwen fit probe

- Capacity smokes: Gemma `--np 4 --ctx 524288` loaded with n_ctx_slot131072,
  GTT peak 21,890.9MiB, peak headroom997MiB/tail1.20GiB; Muse `--ctx 393216`
  loaded n_ctx_slot393216, GTT peak22,174.0MiB, peak headroom714MiB/tail
  833MiB. Updated llama-swap `GemmaChat PARALLEL=4 CTX=524288` and `MuseChat
  CTX=393216` (backup `/tmp/opencode/config.yaml.before-capacity-roles-20261219`);
  restarted, both listed, running empty. Doc
  `bench/results/CAPACITY-ROLES-2026-12-19.md`.
- Role guidance: Muse master/vision/long; Qwen4 technical/programming
  specialist (stronger technical than Gemma, tightest headroom); Gemma 4×128K
  parallel breadth worker; E4B only for audio/lightweight. Muse image request
  at 384K still needs smoke.
- Qwen `--fit` probes (doc `bench/results/FIT-QWEN-2026-12-19.md`): main-only
  `llama-fit-params` with `-ot` but no `-c` succeeds, fits ctx183552 at target
  512 (not the earlier assumed blanket no-op); `-ot` + user `-c225280` aborts
  with deficit319MiB. Server fit with Qwen mmproj+embedded MTP auto np4/kvu
  picks ctx78848, loads healthy with actual GTT headroom289MiB (below target,
  optimistic); without mmproj/MTP fit picks192256, actual headroom360MiB.
  Qwen embedded MTP+mmproj both initialize; memory is the limiter. HANDOFF
  updated; no GPU job running.

## 2026-12-19 21:25 — Qwen configs pruned to QwenChat/QwenVision; Unsloth sampling

- Active llama-swap Qwen models reduced from 6 to 2: QwenChat (text-only,
  CTX131072) and QwenVision (mmproj BF16, CTX98304, UB256, override tensor CPU);
  removed QwenJudge, QwenAgentLong, QwenVisionShort, QwenCasual.
- Set/confirmed Unsloth-recommended sampling: thinking temp1.0/top_p0.95/
  top_k20/min_p0/presence0/repeat1 with REASONING=on EFFORT=high; non-thinking
  variant temp0.7/top_p0.8/top_k20/min_p0/presence1.5/repeat1.
- Opencode active config now lists only QwenChat/QwenVision plus MuseChat/
  GemmaChat; Qwen variants carry full recommended thinking/non-thinking params
  and default thinking body; `agents.chat` uses `llama.cpp/QwenChat#off` as
  the casual example. `describe_image.py` default model updated to QwenVision.
- Backups `/tmp/opencode/config.yaml.before-qwen-shrink-20261219` and
  `/tmp/opencode/opencode.json.before-qwen-shrink-20261219`; llama-swap
  restarted, model list 6 models, running empty.

### 2026-12-19 21:35 — QwenChat raised to fit-estimated context; QwenVision UB256 rationale

- Set QwenChat `CTX=183552` (previously 131072) matching `llama-fit-params`
  max at 512 MiB target; opencode QwenChat limit raised to 183552. Backups
  `/tmp/opencode/{config.yaml,opencode.json}.before-qwen-chat-fitctx-20261219`;
  llama-swap restarted, running empty. Actual sysfs smoke at 183552 not yet run.
- QwenVision keeps `UB=256`: at 128K q8 UB512 main peak is 21,388 MiB; adding
  mmproj (861 MiB weights + 248 MiB compute) gives 22,497 MiB and image-encode
  transient ~399 MiB crosses the 22,888 MiB GTT ceiling. 98K context saves
  ~425 MiB KV, and UB256 shrinks compute buffer further to leave room for
  mmproj/image work.

## 2026-12-19 21:42 — model directory cleanup; GemmaE4BDspark removed

- Deleted unused model files: `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17G),
  `Qwen4-35B-A3B-DFlash2-BF16.gguf` (765M), E4B dspark Q8_0 (570M) and
  BF16 (1.1G), `stories15M-q4_0.gguf` (19M): ~20.7GB freed (models dir ~97G
  -> ~78G).
- Removed `GemmaE4BDspark` llama-swap profile (its model removed); active
  models list now GemmaChat, GemmaE4BChat, MuseChat, QwenChat, QwenVision.
  Backup `/tmp/opencode/config.yaml.before-model-cleanup-20261219`;
  llama-swap restarted, running empty.
- Kept GemmaE4BChat as the audio/lightweight profile (only local audio
  encoder), Gemma 26B MTP, Muse Q4+mmproj+DFlash, Qwen4 IQ4_XS (both shards)
  + mmproj.

## 2026-12-19 21:58 — Muse --fit smoke target512 (with/without vision and DFlash)

- Tester ran four Muse `--fit on --fit-target 512` no-user-`-c` server probes
  (np1, q8 KV, ub512, cache-ram1024, lv4), logs `/tmp/opencode/muse-fit/`,
  doc `bench/results/FIT-MUSE-2026-12-19.md`:
  - base no mmproj/no draft: fit chose ctx903936, but load OOM at compute pp
    buffer allocation 1823MiB.
  - vision only: fit added mmproj1900MiB margin, chose ctx688896, loaded
    health200; actual GTT headroom only395.5MiB (below512 target).
  - draft only: fit ignored DFlash because extra-model measurement fails
    (`dflash requires ctx_other`), chose903936, OOM loading draft model
    1784MiB.
  - both: fit ignored draft, chose688896, OOM at mmproj allocation1587MiB
    after main+draft loaded.
- Verdict: fit recommendations at target512 are too optimistic for Muse;
  draft fit measurement still broken; keep hand-sized393216 for DFlash+vision
  (measured714MiB headroom) or use larger fit target/validate sysfs for
  text-only. No config change.

### 2026-12-19 22:05 — Muse compensated fit targets

- Tested `--fit-target 1024` (base/vision) and `2309=512+DFlashfile` (draft/
  both), np1 no user -c: all four loaded health200; fitted ctx/headroom:
  base844544/912MiB; vision629248/932MiB; draft695040/109MiB; both480000/
  127MiB. Logs `$BENCH_ROOT/results/runs/muse-fit-*-t*`, doc updated.
- Target1024 works for base/vision (fit optimistic ~90-115MiB vs target).
  Target2309 only covers draft file, not ~528MiB draft context/compute; use
  fit-target~2837 (=512+total draft cost2325) for DFlash to target512.

## 2026-12-19 21:42 — next focus: Muse ISA decompile then runtime profiling; compaction prep

- Added high-priority sequence to checklist: `muse-isa-decompile` (CPU-only
  gfx1152 ISA/objdump pass on Muse Q4_K/Q6_K mats, 13 global D128 GQA16 full
  attention, 39 SWA-2048 layers, DFlash as needed) followed by
  `muse-runtime-profile` (depth profile 0/64K/256K/384K, global-vs-SWA vs
  matmul/KV read + DFlash pipeline breakdown via tester/run.py).
- Compaction state refreshed in HANDOFF: baseline d830ee1d3/6 patches verified,
  active llama-swap models 5 (MuseChat, GemmaChat, GemmaE4BChat, QwenChat,
  QwenVision), Qwen profiles consolidated + Unsloth sampling, model cleanup
  (~20.7GB freed), capacity/fit facts, pending small smokes (QwenChat183552,
  Muse image@384K, orchestration).
- Parked Inkling optimization checklist items as low after weights deleted.
- DFlash caching review: draft SWA KV (50MiB) already injected incrementally;
  prompt cache/slot checkpoints save+restore draft/spec state; target features
  use device buffer. Extra 714MiB headroom likely won't beat draft weight-read
  cost; DFlash pipeline breakdown added to muse-runtime-profile.

### 2026-12-19 21:45 — checklist tidy for compaction

- Moved `muse-isa-decompile` and `muse-runtime-profile` into Active/ongoing
  (high), both with detailed ISA/profile scope and DFlash pipeline breakdown.
- Removed completed `muse-glimmer-15-bringup` and `gemma-26b-swarm-serving`;
  added `capacity-config-smokes` (QwenChat183552/QwenVision smoke, Muse image
  @384K, llama-swap time-slicing). Parked `gemma4-draft-cost-benefit`,
  parked/removed Inkling items after deleting weights.

## 2026-12-19 22:05 — Muse Glimmer 1.5 ISA decompile complete (CPU-only)

- Ran the gfx1152 ISA audit on baseline `igpu-build` HEAD `d830ee1d3` /
  build13526 using `llvm-objcopy`/`clang-offload-bundler`/`llvm-objdump` on
  `.hip_fatbin` objects; raw scan `/tmp/opencode/muse-isa-audit/results.json`.
  Result doc `bench/results/MUSE-ISA-2026-12-19.md`. No GPU run, no source or
  patch change.
- GGUF header: Muse Q4_K_XL has 418 Q4_K + 313 F32 tensors, **no Q6_K**;
  52 layers = **39 SWA-2048 + 13 global**, 32 Q/2 KV (**GQA16**), D128,
  embedding6656/FFN19968; SWA cache size2560, global up to393216. DFlash
  draft metadata: 5 SWA layers, GQA4 D128, block16, target layers
  `[2,14,26,38,50]`, Q4_K/BF16/F32 mix.
- Dense Q4_K static result: prefill MMQ
  `mul_mat_q<Q4_K,128,false,Q8,false,false>` 239 VGPR/39 SGPR, 0 spills,
  37.5 KiB dynamic LDS (nthreads128/occ2/I64×J128), 2,689 static instr,
  32 WMMA, 256 `v_fma_mix_f32`, 138 cvt; fallback variant for LM-head
  202048 rows (not %128) is 254/42, 0 spills, 4,131 instr. Decode
  `mul_mat_vec_q<Q4_K,1,false,false,false>` 25/34 VGPR/SGPR, 0 spills,
  0 LDS, 379 instr, 8 `v_dot4_i32_i8`; `MMVQ_FQ=2` declines Muse geometry
  (`ne10` 6656/19968, `wo` 4096×6656 rows>2048) so `quantize_q8_1<float>`
  + standard MMVQ is active. No matmul spill lever.
- Attention static result: decode selected quantized tile
  `flash_attn_tile<128,128,1,8,false,false,Q8_0,Q8_0,false,false>` 93/41,
  0 spills, 12,288 B LDS, 2,574 instr, 256 `v_dot2` + 256 `v_pk_fma_f16`,
  0 WMMA; vector fallback exists but is not reached because KV cache pads
  `n_kv` to 256. Prefill declines quant tile at `Q*GQA>64`, converts whole
  q8_0 K/V views to F16 (`dequantize_block_q8_0_f16`, 64/8, 0 spills, 617
  instr) and runs WMMA `flash_attn_ext_f16<128,128,8,8,F16,F16>` (256/107,
  **72 VGPR + 19 SGPR spills, 292 B private, 166 scratch**, 19,264 instr,
  384 WMMA, 1,905 LDS ops). At 384K, per global layer conversion is 384 MiB
  F16 writes + ~204 MiB q8_0 reads per ubatch (13 layers ≈5.2 GB write /
  ~2.8 GB read); SWA views ≤2560 cells (~2.5 MiB K+V F16 per layer). Direct
  q8_0 tile sibling `<128,128,8,8,Q8_0,Q8_0>` is spill-free 216/41, 33,792 B
  LDS, 6,071 instr but not selected. All D128 WMMA variants spill except
  8×2/16-col. No cache-modifier operands in targeted kernels.
- Verdict: no Q4_K matmul spill/cache lever; candidate rank for
  `muse-profile-depth` = (1) prefill q8_0→F16 conversion + WMMA spill cost
  (measure share vs global/SWA and decide tile/smaller ncols1 probes),
  (2) decode quantize/launch only if trace shows material share. Stage-0
  synthetic passes are not sufficient; exact KLD/PPL + real trace/e2e gate.
- Checklist updated: removed `muse-isa-matmul`, `muse-isa-attention`,
  `muse-isa-verdict`; promoted `muse-profile-depth` to ongoing/high with ISA
  candidates; kept `muse-profile-dflash` backlog high. HANDOFF refreshed.


## 2026-12-19 23:07 — Muse depth profile (measured d0/16K/64K; d256/384 projected)

- Tester-only GPU profile through `bench/run.py p`, baseline build13526 /
  source `d830ee1d3`, gpu-first, q8_0/q8_0 KV, ub512/batch2048, `-r 3`,
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, marker `softcap_f32` (observed once
  per 2048-token batch / decode token; `--tokens 2048` labels fill chunks).
  Runs: `muse-prof-explore-d0` (r1 inventory 55.6s), `muse-prof-d0` (99s),
  `muse-prof-d16k` (277s), `muse-prof-d64k` (924s, --allow-deep-trace),
  `muse-prof-tg-d0` (97s), `muse-prof-tg-d16k` (270s), `muse-prof-tg-d64k`
  (901s, --allow-deep-trace). Doc `bench/results/MUSE-PROFILE-2026-12-19.md`;
  raw runs under `$BENCH_ROOT/results/runs/muse-prof-*`. No source/config
  change; no GPU job active after.
- Prefill pp2048 trace-log: **101.08±0.73 t/s d0, 90.13±0.01 d16K, 69.33±0.13
  d64K**; timed batch 20,226.3 / 22,676.3 / 29,483.9 ms. `mul_mat_q<Q4_K,
  128,false>` flat 18,154/18,097/18,108 ms (89.8/79.8/61.4%);
  `flash_attn_ext_f16<128,128,8,8,F16>` 713.6/3,186.2/9,938.4 ms
  (3.5/14.1/33.7%); q8_0→F16 dequant 4.01/21.94/66.19 ms (0.02/0.10/0.22%).
  SWA 39 layers flat ~0.95 s/batch; global 13 layers 43.12→172.92 ms/call
  (2.24→8.99 s/batch, 4.01× for 4× context). Projection from measured linear
  global slope ≥16K: flash≈935.5+0.13737*depth ms per batch, giving ~36.3 t/s
  at256K and ~27.5 t/s at384K (~65/74% flash) — not measured (depth fills
  ~85/156 min). Conversion is sub-0.3%; ISA conversion concern is second-order
  vs spilled WMMA global-attention compute.
- Decode tg128 trace-log: **5.34±0.03 t/s d0, 5.25±0.01 d16K, 5.00±0.00
  d64K**; kernel 182.55/186.87/196.46 ms/tok. `mul_mat_vec_q<Q4_K,1>` flat
  179.4 ms/tok (98.2/96.0/91.3%; fused gate/up `has_fusion=true` 52 calls/tok
  1,777.9µs =92.45 ms; other 313 calls/tok 277.8µs =86.94 ms); active bytes
  14.9167 GB/tok ⇒ 83.2 GB/s effective (memory roof; no FQ wide kernel,
  `quantize_q8_1` 0.388 ms/tok=0.2%). Tile `flash_attn_tile<128,128,1,8,
  Q8_0,Q8_0>` 0.731/4.857/14.374 ms/tok (0.4/2.6/7.3%; SWA 39 calls flat
  ~1.60 ms/tok, global13 calls 3.12→12.63 ms/tok). Projected no-draft wall
  decode ~4.2 t/s at256K, ~3.8 t/s at384K (projection).
- Verdict: shallow prefill Q4_K MMQ-bound, deep prefill global WMMA attention
  bound; decode Q4_K matvec bandwidth-bound through64K; conversion/FQ/quantize
  overheads sub-0.3%. Checklist: removed `muse-profile-depth`, added
  `muse-prefill-attn-plan` (ongoing/high; planner/prior-art for WMMA spill
  vs direct q8_0 tile, deep+shallow Stage-0, trace/e2e, exact KLD/PPL), kept
  `muse-profile-dflash` high backlog. HANDOFF updated.


## 2026-12-20 00:50 — iter29 Muse D128 GQA16 prefill attention probe rejected at Stage-0

- Planner wrote `bench/results/TUNING-PLAN-iter29.md` for the active
  `muse-prefill-attn-plan` item; reviewer accepted the host-only probe
  (`bench/results/TUNING-VERDICT-iter29.md`), no new kernels/templates/config
  rows. Prior art anchored on iter26 rejected D128 GQA6 width/tile
  (1.25–2.24× slower), upstream #28102 dispatch, #31234 direct-tile
  64-Q-column cutoff/R9700 negative, #30792/#32930/#34629/#35041 and strix.
- Probe `GGML_CUDA_FA_RDNA35_D128_CFG` (default off, RDNA3.5 only, generic
  D128 dense GQA mask eligibility, from `d830ee1d3`):
  0 baseline `8×8` (64 cols; 72 VGPR+19 SGPR spills, 292 B private);
  1 `16×4` 64 cols (49/18 spills, 200 B);
  2 `32×2` 64 cols (70/18 spills, 232 B);
  3 direct q8_0 tile `8×8 Q8_0/Q8_0` (0 spills, 33,792 B LDS; q8_0/q8_0 only);
  4 `8×4` 32 cols (18/8 spills, 76 B; half-width control).
  Implementer built canonical dual in fresh worktree `llama-iter29`;
  `test-backend-ops` SHA-256 `f1ccf14f...`, build rc 0. Static off-path:
  174/174 CUDA objects, 10645/10645 device kernel metadata equal, 0 symbol/
  function diffs; target `.text` reproduced by controlled prefix-map, and
  candidate `fattn.cu` device `.text` byte-identical to baseline
  (`38f67e4c...`). No source/device template change; baseline untouched.
- Tester (`run.py op` only, gpu-first, requested env `MMVQ_FQ=2
  IDX_K_RAW=1`): 127 unique runs, all rc 0, **23647/23647 case executions
  passed**; full `FLASH_ATTN_EXT --test` gates 0–4 each **4717/4717**, 3/3
  backends; new `iter29_tag=1/2` eval 1/1 each; invalid `-1/999/abc` warn once
  and behave as 0 (6×1/1); 46 ineligible-shape reps 1/1. Existing
  `test_flash_attn_ext_kv_rows` rows are `not supported [ROCm0]` (184/gate);
  supported `kv_rows=1` covered via indexed-bias fixture.
- Tier2 `FLASH_ATTN_EXT` perf on D128 GQA16 Q=512 (`nh=2,nr23=[16,1]`,
  nb=512, mask=1, sinks=0, softcap=0, prec=f32), one interleaved cycle
  `0,1,2,3,4,4,3,2,1,0` per K/V depth. Decisive q8_0 kv65536 gate0
  **150,863.93 us/run**: g1 163,620.08 (**+8.5% slower**, 0.922× speed; fwd
  1.073×/rev 1.096× slower), g2 186,352.75 (+23.5%; 1.239/1.231 slower),
  g3 direct q8_0 tile 339,668.83 (**+125.1% slower**, 0.444×), g4 216,040.30
  (+43.2%; 1.428/1.436 slower). q8_0 kv16384: 36,011→38,629 (+7.3%),
  44,329 (+23.1%), 84,844 (+135.6%), 49,538 (+37.6%). q8_0 kv2560:
  6,115→6,421 (+5.0%), 7,261 (+18.7%), 14,513 (+137.3%), 7,932 (+29.7%).
  F16 controls consistent: kv65536 147,390→159,705 (+8.4%), 182,676 (+23.9%),
  g3 no-op 149,475 (+1.4%; gate3 is q8_0-only), 209,736 (+42.3%).
  No arm met pre-registered Stage-0 ≥1.08× faster bar (best arm 8.5%
  slower). Stop before KLD/PPL/e2e; no production patch; no below-bar
  exception. **D128 GQA16 prefill attention spill/width/direct-tile
  hypothesis falsified; do not reopen without a new mechanism.**
- Cleanup/bookkeeping: saved diff `/tmp/opencode/iter29.diff`; deleted worktree
  `/var/home/fine/llama-swap/bench/direct/src/llama-iter29` and branch
  `iter29-muse-prefill-attn`; baseline `igpu-build` d830ee1d3 and binaries
  unchanged (`test-backend-ops 964b2235...`, `libggml-hip 1db9ef3d...`); raw
  runs `$BENCH_ROOT/results/runs/iter29-*`. Result docs
  `bench/results/MUSE-PREFILL-ATTN-2026-12-20.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter29.md`; removed checklist
  `muse-prefill-attn-plan`, promoted next high `muse-profile-dflash` to
  ongoing (no GPU job started); next shallow `q4-mulmat-ubatch`;
  HANDOFF/CHECKLIST updated.

## 2026-12-20 04:25 — iter30 Muse DFlash2 pipeline/slot profile: no patch; shallow+64K measured

- Planner/reviewer approved host-only default-off `LLAMA_DFLASH_PROFILE` probe
  in worktree `llama-iter30` branch `iter30-dflash-profile` at `d830ee1d3`
  (host timers only; diff `/tmp/opencode/iter30.diff`) plus harness extensions
  in `bench/run.py`, `bench/tools/server_profile.py`, `bench/README.md`
  (`server --spec-profile`, `--slot-dir/--slot-cycle` shallow/deep,
  `--depth-prompt/--prompt-source`, `--trace` Unix-socket TCP relay with
  shallow guard). Static proof: 174/174 common objects; 164/164 device
  metadata/symbols; 82 raw + 82 controlled prefix-map-match device `.text`
  =164/164 combined; 174/174 outer `.text`; `non_path_disasm_diffs=0`.
  Candidate `llama-server 3baf8b80...`, impl `19d8797c...`,
  `libggml-hip ff78ab66...`. Tier0: Gemma KLD controls baseline/off/on and
  same-bin off/on all mean -0.000000, max0.000038, 99.9%0.000038, top-p100%,
  PPL2409.2726; E4B safe ctx4096 ub1 PPL both45.9449±3.84970 (12K stock PPL
  remains unsafe/OOM); greedy Muse digest identical and probe overhead ~-0.35%
  within noise; invalid env warn once /0 probe lines; trace dry run rc0.
- Tier1 shallow real-chat interleaved (`tg64 r3 np1`): no-draft
  **4.56±0.07/4.56±0.09**, DFlash7 **9.30±0.77/9.38±0.76**, DFlash15
  **10.50±1.19/10.27±1.57** t/s. Steady probe stage shares of generation wall
  (probe wall): D15 target verify **84.2%**, draft **13.8%** (submit20.5 +
  sync434.7 ms per 9 rounds; build/walk~0.1 ms), residual **1.8%**; D7 target
  **85.3%**, draft **13.0%**, residual1.6%. Trace (`iter30-s1-trace-d15`,
  tg32; 15,750 events, 6 softcap windows + startup windows): target prompt
  kernels ~2.55 s vs DFlash injection ~29 ms; async probe raw
  `prompt_feat=2478.6 ms` absorbs pending target prefill because unsynced
  prompt batches block the following draft-context call. Decode per round:
  target graph ~312.5 ms (417 Q4_K MMQ +52 attention + output lm-head14.6 ms),
  injection ~3.6 ms (11 Q4_K calls), draft block ~49 ms (36 Q4_K calls incl
  shared lm-head14.6 ms + 11 conv/selector +5 attention); lattice
  **425,984 B/round**, host walk ~0.005 ms/round; draft sync bracket is draft
  GPU compute wait, not readback. No-draft trace control: 32 per-token windows
 1,266 kernels/~180.1 ms; reconcile1.056 warning from startup/host gaps.
- Slots: shallow DFlash15 **55/55** checks (2 cycles, files55.7/66.4 MB,
  save16/18 ms, erase6/8 ms, restore22/25 ms, replay cache_n257 vs live183,
  total262, digest/counters identical, bad400 healthy, GTT growth0); shallow
  no-draft control **55/55** (files29.4/34.8 MB, replay257/live183).
- Tier2 deep d64K (`iter30-s2-deep-d15`, `--depth-prompt 65504
  --prompt-source corpus-large.txt`, actual prompt_n **65503** in ±131 band,
  fill **804,957 ms / 65503 =81.37 t/s**, 13.4 min; context check
  65503+64=65567<=393216). Measured decode predicted64/11.313 s, draft321/39
  accepted (**12.15%**, mean2.70) on corpus; steady slot replay prompt
  5+cache65498=65503, prompt_ms657.071 (0.000816×; no refill), predicted
  10.700 s, identical digest/counters. Probe generation wall measured
  11.501 s: target verify9.531/82.9%, draft1.694/14.7%, residual.252/2.2%;
  steady replay 10.832 s: target9.444/87.2%, draft1.176/10.9%, residual
  .192/1.8% (first request includes ~563 ms one-time draft graph setup).
  Raw prompt target592.7 s/feat212.1 s has same async caveat; injection volume
  65848 tokens source/trace-calibrated ~10 s (~1%), target prefill dominates.
  Slot **26/26** checks: file **727,942,416 B** (3 checkpoints168.781 MiB +
  draft40.774 MiB), save333.8/erase94.7/restore208.1 ms, partial reused cache
  65498 vs total-1=65502 diagnostic only; bad400 healthy; GTT growth0.
  GTT base73.5, peak **22,845.4 MiB / total22,888.2** (headroom **42.7 MiB**
  peak; tail21,109.1, headroom1,779.1 MiB); no OOM. 384K unmeasured.
- Verdict: **no production cache/pipeline patch**; target verify dominates
  (84-87% gen) and draft block is the only ≥10% stage (11-14% steady) with no
  source-identified generic exact change removing ≥50% (shared lm-head ~30%
  needed by selector; 5 draft Q4_K layers ~53%); injection/readback/walk
  sub-1%; residual≤2.2%; slots correct/fast; no ≥100 MB capacity return shown.
  Prior art #30196 sync not material, #33379 residual <5%, #34109 adaptive
  draft length is a separate possible deep-policy follow-up (not tested),
  #33537 reserve not evidenced here (draft shares parent compute buffers;
  device feature path #35226 active). Deep 64K+vision+DFlash peak headroom
  42.7 MiB recorded as serving-capacity caution. Result doc
  `bench/results/MUSE-DFLASH-PIPELINE-2026-12-20.md`,
  `TUNING-EVIDENCE-iter30.md`, plan/verdict iter30. Cleanup: probe
  worktree/branch deleted, candidate/dist removed; baseline `d830ee1d3` and
  binaries unchanged; raw runs `$BENCH_ROOT/results/runs/iter30-*` retained.
  Checklist `muse-profile-dflash` removed; next target `q4-mulmat-ubatch`
  (medium, shallow Q4_K MMQ scheduling/L2); keep pending small ops smokes.

## 2026-12-20 10:55 — iter31 Gemma Q4_0 MMQ ubatch/grid probe: rejected at Stage-0b, no patch

- Planner/reviewer approved probe in worktree `llama-iter31` branch
  `iter31-q4-dense-grid` at `d830ee1d3`; two files (`mmq.cuh` +337/-2 default-
  off cached gate `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER` dense Q4_0 J128
  fallback=false !fusion !stream_k HIP RDNA3.5 row-innermost grid swap; new
  compile-time `mul_mat_q_dense_rowinner` only; `gemm.cpp` +37 removable
  `iter31_tag` fixture). Prior art #32344/#31599/#29948/#28195/#28925,
  stream-K/JIWZ unavailable on RDNA3.5, strix dense row-innermost commit
  `6db0c538` tested as arm. Build canonical dual rc0, 174 objects; static
  174/174 equal, metadata diffs0, controlled `-fmacro-prefix-map` remap proof
  81/81 non-q4_0 raw device `.text` bit-exact and q4_0 existing 131/131 funcs
  equal (only new symbol extra); new kernel metadata 229 VGPR/40 SGPR/0
  spills/0 private/2483 instr same; candidate `test-backend-ops`
  `f44e51d3...`. Reviewer verdict accept for probe only.
- Stage-0a baseline singleton sweep (24/24 rc0): per-token `us/N` means
  N2048/N256 penalties ffnup +3.27%, ffndown +2.28%, attnq +8.15%; N512
  vs N256 flat +0.009% ffnup / +1.05% ffndown => D1-partial amendment (N2048
  effect real, N512 shape-dependent); proceeded with original absolute
  >=1.03x N512 bar unchanged.
- Tier-1 correctness PASS 33 invocations rc0: full Q4_0 `MUL_MAT` 134/134
  both gates, 3/3 backends; 22 eval siblings 1/1; Q8_0 129/129, Q4_K 159/159,
  `MUL_MAT_ID q4_0` 146/146 equal; invalid `-1/999/abc` warn once/behave off;
  no markers.
- Stage-0b 64/64 rc0 (cycle1 48 all points, cycle2 16 ffnup/ffndown
  N512/2048; arm order 0,1,1,0). Paired gate1/gate0 speed: N512 ffnup
  1.0012x (+0.12%, mixed), ffndown 0.9938x (-0.62% slower); N256 ffnup
  0.9831x (-1.69%), ffndown 0.9869x (-1.31%); N2048 ffnup 1.0497x (+4.97%)
  but ffndown 1.0082x (+0.82%) with N2048/N256 penalty +1.50%; attnq N256
  0.9758x (-2.42%); stop gate fails (N512 bar, N256 guard, ffndown N2048,
  attnq guard). Clock caveat: short op runs/sysfs sclk 600-2465 MHz (`run.py
  op` summary sclk empty). Reject/no-ship: no KLD/PPL/e2e/trace, no
  BENCHMARKS/README change. Result doc `bench/results/Q4_0-MMQ-UBATCH-2026-12-20.md`,
  plan/evidence/verdict iter31; probe worktree/branch deleted, build/dist/
  object/remap copies removed; baseline `d830ee1d3` and binaries unchanged;
  raw runs `$BENCH_ROOT/results/runs/iter31-*` (121 dirs) retained; checklist
  `q4-mulmat-ubatch` removed; added `muse-adaptive-draft-length` (medium) as
  next queued target. Do not reopen dense row-innermost/Q4_0 ubatch grid
  tuning without a new mechanism.

## 2026-12-20 11:20 — strix/upstream info sweep: Qwen4 decode/prefetch + PLE high targets, profiling gaps

- Read-only sweep (no GPU/source change; upstream fetched `075e6c75d9`→
  `cd2112da8` +22 commits; strix fetched `87a536be`→`0d74e79f`; PR/issue
  searches for Muse/Qwen/Gemma/RDNA3.5/HIP/dflash). Result doc
  `bench/results/INFO-SWEEP-2026-12-20.md`.
- High: strix PR #347 (`1bbb0aa4`, commits `e59e505d` small-weight L2 prefetch
  side stream for QWEN4EXP + `cf73b18e/2058da6f` fixed-grid RDNA3.5 Q8_0
  short-row matvec with bit-identical `MUL_MAT_EXACT_BATCH`) reports
  Qwen4-35B-A3B gfx1151 `tg128` 50.4→54.4 t/s (+7.9%); not in baseline.
  Qwen4 PLE host path is a profiling blind spot: baseline synchronously
  prefetches/gathers 20.27 GiB Q8_0 PLE table via `-ot per_layer_token_embd=CPU`
  with per-row madvise and CPU `get_rows`; kernel-only traces miss it. Strix
  has async ring/host threads/adaptive madvise (`LLAMA_PLE_ASYNC`,
  `LLAMA_PLE_ADVISE=2`, `LLAMA_PLE_HOST_THREADS`), strix comments cite
  100-130 ms per 2048-token ubatch warm / 550+ cold; upstream PR #33976
  (open, 36 MiB hot-row cache/direct F32) reports +14.6% gen/+32% prompt on
  RTX4070 Q3_K_XL. Muse adaptive draft length has direct strix
  `--spec-draft-adaptive` prior art (upstream #34109; deep corpus acceptance
  12.15%, draft 10.9% steady).
- Medium/watch: strix grouped decode/MoE/router/RoPE fusions (Qwen3-Coder
  metrics, eligibility on our models unverified), UMA input ring, spec-prefill
  (approximate, not policy-compatible), Gemma D256 PR #31746 (op 0.70-0.84x on
  gfx1100 but KLD differs ~0.0023; exactness check first), Gemma SWA decode
  q8_0 vec share unmeasured, upstream #35226 multi-device only, #35055 mtmd
  refactor watch. Profiling gaps: host stages/copies/graph splits invisible in
  kernel traces; async server brackets; `run.py op` empty sclk; warm-cache-only
  serving numbers.
- Checklist: added high `qwen4-decode-smallweight-prefetch`,
  `qwen4-ple-host-profile`; promoted `muse-adaptive-draft-length` to high;
  added medium `qwen4-shortrow-q8-matvec`, `strix-decode-fusion-sweep`,
  `gemma-swa-decode-profile`, `host-stage-profile-method`; updated
  `wmma-d256-spill-probe` with PR #31746 exactness caveat; HANDOFF updated.
  No GPU job started.

## 2026-12-20 12:00 — host-stage profiling method DONE + first Qwen4 PLE d0 capture

- Harness: added `bench/run.py host` (rocprofv3 runtime/kernel/sys trace +
  target-only `/proc` `HostSampler` for per-thread CPU, faults, I/O, per-GGUF
  smaps RSS and in-band sclk), `bench/tools/host_profile.py` (anchor bins at
  `qsa` indexer groups/marker; wall period, kernel+copy union, host gap split
  into GPU-idle HIP API vs host outside API; sampler-window integration),
  in-band sclk for `run.py op` (was empty), and README/METHOD host-stage
  section with tracer-perturbation/async-server-bracket caveats.
- Tester captures (baseline `d830ee1d3` build13526, Qwen4 IQ4_XS, gpu-first,
  `MemoryMax=27G`, runs `$BENCH_ROOT/results/runs/hostprof-*`; result doc
  `bench/results/HOST-STAGE-PROFILE-2026-12-20.md`): prefill `pp2048@d0`
  runtime vs kernel trace gave wall 1275.6/1281.5 ms per 512 ubatch, host
  gap mean 31.3/30.0 ms, median 12.3/11.5 ms, with periodic prompt-boundary
  gap 134.0/136.3 ms (runtime idle_host 123.9 ms; persists kernel-only);
  sampler window ~8.95 s gave ~6.5-6.9k minflt/s (~8.3-8.8k per ubatch),
  ~202-205 MiB reads (~29 MiB/ubatch), shard2 Rss +229-261 MiB, sclk median
  2970 MHz. Decode `tg64@d0` (127 complete tokens) runtime vs kernel trace:
  wall 49.29/50.56 ms, host gap 7.85/7.64 ms (15.9/15.1%; idle_api 5.42 +
  idle_host 2.44 runtime; kernel-only all in idle_host), same-session
  untraced `b abs tg128 -r3` 21.14±0.59 t/s (47.3 ms implied, r3/ramp
  limited); window reads 294.8/294.6 MiB (~2.32 MiB/token) while GGUF Rss
  grew only ~15 MiB (~120 KiB/token; ~19x readahead amplification), minflt
  70.7-77.3/token, majflt 0.33-0.34/token, sclk median 2862-2887 MHz.
  Short `tg8@d0` capture was clock-ramp limited (sclk 2215 MHz) and retained
  only as a trap. `run.py op` GDN validation returned 1089.30 us/run with
  sclk 1637/2665 MHz populated. No source/config change; depth 16K+ and
  server continuous paths unmeasured.
- Verdict: method validated; Qwen4 PLE host path is page-fault/readahead
  material (prefill exposed boundary gap; decode 2.32 MiB/token reads from
  per-row MADV_WILLNEED-like readahead, not tracer artifact). Do not
  attribute full decode gap to PLE without phase timer/ablation; next high
  `qwen4-ple-host-profile` tests default-off/adaptive madvise/prefetch or
  hot-row cache/async ring at d0/16K/64K with untraced controls + KLD/PPL.
  Checklist: `host-stage-profile-method` removed; `qwen4-ple-host-profile`
  updated with evidence. HANDOFF updated.
- Checklist: added medium `gdn-chunk-fusion-v2` (strix override-map +
  LDS-staged `x` + output norm; old graph-gather attempt -1.6% @16K/+0.6% @64K,
  target ~1-3% prefill / 0% decode).
- Checklist: `qwen4-ple-host-profile` moved from backlog to active (ongoing)
  2026-12-20; iter32 planner launched.
- iter32 plan written (`bench/results/TUNING-PLAN-iter32.md`): default-off
  `LLAMA_PLE_ADVISE` host prefetch policy probe in `llama_prefetch_rows`
  (`1`=current unconditional per-row `MADV_WILLNEED`, `0`=no-advice
  diagnostic, `2`=adaptive small-gather skip + Linux `mincore` warm skip),
  Stage-0 host-trace/ablation then tier-1 paired d0/16K/64K prefill+decode;
  strix `fd9dde00` adaptive-advice prior art adopted, async ring (`ace2e7b8`)
  and PR #33976 hot-row cache deferred as separate mechanisms.
- iter32 implemented (host-only `src/llama-impl.cpp` +112/-1 in worktree
  `llama-iter32` at `d830ee1d3`, diff `/tmp/opencode/iter32.diff`, canonical
  dual build rc0, device objects unchanged static proof) and reviewer
  accepted (`bench/results/TUNING-VERDICT-iter32.md`); tester launched for
  Tier-0 matrix.
- iter32 **REJECTED at Stage-0, no production patch** (`PLE-ADVISE-iter32-2026-12-20.md`):
  all 22 Tier-0 runs rc0; Gemma KLD at control floor (mean -0.000000, max
  0.000038, top-p 100%), E4B PPL 45.9449 both, Qwen greedy digest identical,
  GET_ROWS 258/258 both, invalid-env warning absent (anomaly). Stage-0 d0
  host ablation falsified the per-row `MADV_WILLNEED` attribution: decode
  read_bytes/token 2.32 (`=1`) vs 2.37 (`=2`) vs 2.30 (`=0`) MiB (no ≥2×
  drop); kernel decode host gap 7.55 vs 8.54 ms (+13%, runtime 7.81→8.72);
  prefill gap 26.69 vs 27.13 ms (runtime 30.32→31.28); major faults
  42→2,137 decode, 17→5,946 prefill; untraced tg128@d0 r3 order-reversed
  `=1` 23.355 vs `=2` 22.56 t/s (**-3.4%**), no GTT return. No Tier-1
  d16K/d64K matrix; probe worktree/branch deleted; baseline `d830ee1d3`
  and `build-igpu/bin` untouched; checklist `qwen4-ple-host-profile`
  removed; next queued high `qwen4-decode-smallweight-prefetch`, which was
  moved to active (ongoing) the same day with iter33 planner launched.
- iter33 plan written (`bench/results/TUNING-PLAN-iter33.md`): default-off
  generic `GGML_CUDA_DECODE_WEIGHT_PREFETCH` side-stream L2 prefetch of small
  decode weights (`ggml-cuda.cu`/`common-context.cuh` + llama-context proc
  hook; adapted from strix `e59e505d` + `28caec64`); Stage-0 d0 trace/quick
  tg128 screen with pre-registered stop rules, then exactness gates and paired
  d0/16K/64K `pp2048`/`tg128` matrix; expected +0-2% (20-25% chance ≥2%),
  no below-bar exception because prefetch adds work and returns no capacity.
- iter33 implemented (host+CUDA sources `common-context.cuh`, `ggml-cuda.cu`,
  `llama-context.cpp`, +183/-0 in worktree `llama-iter33` at `d830ee1d3`,
  diff `/tmp/opencode/iter33.diff`, canonical dual build rc0, 164/164 baseline
  device TUs unchanged, new read-only prefetch kernel only) and reviewer
  accepted (`bench/results/TUNING-VERDICT-iter33.md`). Stage-0 tester next.
- iter33 first Stage-0 stopped with no prefetch kernel: temporary direct-stderr
  diagnostics (`GGML_CUDA_PREFETCH_DEBUG`) showed `pf_on=1 plan_empty=1` at
  the per-MUL_MAT guard (`node_498 MUL_MAT nrows=16` from Qwen4 PLE heads
  flattened at decode n_tokens=1). Plan amended: when graph has MUL_MAT_ID
  nodes, guard on `src[2]->ne[1] > 4` token count; dense fallback unchanged.
  Debug removed, +194/-0 diff sha `2614ba57...`; reviewer re-review = still
  accept (`TUNING-VERDICT-iter33.md` addendum).
- iter33 Stage-0 re-run on amended debug-free binary: d0 traces off/on rc0;
  `on` trace fired `ggml_cuda_prefetch_kernel` 15,350 calls / 76.8 µs mean /
  1,179.2 ms = 18.1% traced kernel time (244,963 vs 229,613 calls; median
  49.8 vs 38.1 ms/bin); quick untraced r3 `tg128@d0` order-reversed off
  23.51/23.50 (mean 23.505) vs on 21.34/21.39 (mean 21.365 t/s) =
  **-9.10% regression both directions**; GTT 19116.9–19211.5 MiB no on-growth.
  **REJECTED at Stage-0, no production patch** (`DECODE-WEIGHT-PREFETCH-iter33-2026-12-20.md`);
  no Tier-0/Tier-1; worktree/branch deleted; raw runs `iter33-*` retained;
  baseline untouched; checklist `qwen4-decode-smallweight-prefetch` removed;
  `muse-adaptive-draft-length` moved to active (ongoing) with iter34 planner
  launched.
- Owner acceptance rule update (2026-12-20, `bench/docs/TUNING-ROLES.md`
  `What counts as an accept`): added **stackable micro-win** path below a
  plan's speed bar — bit-exact/control-floor quality, same-session
  order-reversed paired e2e with both directions positive and paired mean
  **≥0.5%** (second block if near floor), trace/source-proven strictly less
  work in changed path, no guard cell regression >0.5% mean, generic/
  default-off, measured incrementally on the current cumulative stack; no
  capacity return required. Existing speed-bar and capacity-exception paths
  kept. Rationale: large isolated jumps are scarce and exact small
  work-removal wins can compound; quality gates unchanged.
- Reviewer + planning contract update (2026-12-20): reviewer permission now
  allows edit only to its one assigned verdict file
  (`bench/results/TUNING-VERDICT-*.md`; cannot edit code/docs/other files) and
  writes the complete verdict there directly (`TUNING-ROLES.md`, reviewer
  agent, tuning-loop and llama-bench-workflow skills). Plans default to
  multi-stage proof-first structure: exploration stages use cheapest decisive
  probes (source/ISA/disasm/host/op/dispatch/ablation) with explicit
  stop/continue rules and budgets before production code; drill-down stays
  narrow with a cheap falsifier; every plan states its proof path and what
  evidence would falsify it (`TUNING-ROLES.md` new section + planner agent +
  skills).
- Orchestration lean-up (2026-12-20): `bench/tools/tuning_iter.py`
  prepares/closes an iteration (worktree from `BENCH_BASELINE`, state
  `/tmp/opencode/iter<N>/state.json`, generates scoped
  `.opencode/agents/reviewer-iter<N>.md` with edit permission exactly for
  `bench/results/TUNING-VERDICT-iter<N>.md`; base reviewer template now
  read-only); `scribe` subagent owns closeout result doc/HANDOFF/HISTORY
  bookkeeping (no code/checklist/commit); orchestrator uses short
  artifact-referencing prompts, lets files carry handoffs, updates checklist
  status and commits at closeout instead of rewriting docs between roles
  (`TUNING-ROLES.md` §Lean orchestration; `tuning-loop`/`llama-bench-workflow`
  skills). `BENCH_BASELINE` added to `.env.example`; generated reviewer files
  gitignored. Verified generated `reviewer-iter34` exists and is spawnable.
- iter34 plan written (`bench/results/TUNING-PLAN-iter34.md`): default-off
  generic per-position acceptance-EMA adaptive DFlash draft width (strix
  `--spec-draft-adaptive` scaffold, not its accepted-count EMA) with staged
  proof: Stage -1 source check, Stage 0 no-build fixed 15/5 d16K+d64K probe,
  Stage 1 build + shallow/d16K screens, Stage 2 exactness + shallow/d64K pairs;
  acceptance speed bar >=5% deep steady decode-phase or stackable >=0.5% paired
  (both directions, second block near threshold, less work proof, guard no
  regression); worktree `llama-iter34` prepared, no GPU job yet.
- Checklist: added owner-requested recovery/stack items (2026-12-20):
  high `iter14-gemma-recovery-plan` (focused plan to restore iter14 A1 sparse
  q8_0 KV tile without Gemma 128K regression; stacks with `_fq` + GET_ROWS_RAW
  decode and optional A2 threshold); medium `iter20-mask-bounds-stack`
  (revalidate exact mask bounds on current base, missing guards and stacks with
  `gdn-chunk-fusion-v2` prefill / upstream #34122 Gemma decode);
  medium `gemma-q8-producer-fq-overlap` (check whether `_fq` dispatch shadows
  upstream #34122 producer q8_1 on Gemma4-26B). Updated `gdn-chunk-fusion-v2`
  note for iter20 stack. `PROFILING.md` now records current coverage/gaps
  (host depth/phase timers, no HIP HW counters, short-op clocks, serving and
  power attribution) and reference docs.
- PERFMON enabled 2026-12-20: CAP_PERFMON Python copy at
  `/home/fine/bin/python3.15-perf` (`BENCH_PERF_PYTHON` in `.env`);
  `bench/tools/dram_counters.py --probe` opens `amd_df` channel 0 (idle
  0.5 s count 2,127,466 beats). Debugfs `/sys/kernel/debug/dri` is absent even
  for admin; UMR/RGP/shader counters closed, no VM/DKMS path (integrated APU,
  uncore PMUs in-tree). `PROFILING.md` updated: DRAM PMU usable but not yet
  wired into `run.py` summaries; next data use is real DRAM read/write bytes
  during Qwen4/Gemma/Muse decode and prefill.
- Task in focus set 2026-12-20: added high/ongoing checklist item
  `pmu-dram-byte-profile` (wire `amd_df` read/write bytes into measurement
  flow and profile Qwen4/Gemma/Muse; CAP_PERFMON via
  `BENCH_PERF_PYTHON`, debugfs unavailable). `muse-adaptive-draft-length`
  paused to backlog high with iter34 plan/worktree/state intact; HANDOFF
  updated with the task-in-focus block.
- PMU DRAM byte profiling implemented and measured 2026-12-20
  (`PMU-DRAM-PROFILE-2026-12-20.md`; harness commit `c45dccc75`):
  `tools/dram_counters.py` gained `PmuGroup`/`sample_idle`; `run.py b/suite`
  gained `--model`, `--dram read|write`, `--dram-idle` (re-execs under
  `BENCH_PERF_PYTHON` for CAP_PERFMON), cuts `llama-bench --progress` phases
  with live counter reads, samples 2 s idle before/after, and writes
  `dram-*.json` (`timed_marker_bounded` excludes teardown). README/METHOD/
  PROFILING updated. Tester ran 24 sequential commands (Qwen4 IQ4_XS,
  Gemma4-26B Q4_0/F32, Muse Q4_K_XL; pp2048/tg128 at d0/d16K; read and write
  separate passes; `-r 2`, q8_0 KV, `MMVQ_FQ=2`/`LLAMA_IDX_K_RAW=1`,
  `gpu-first`, 2266.8 s total); all exit 0, raw runs `$BENCH_ROOT/results/runs/pmu-*`.
- PMU results: prefill clean timed raw total 30.2–47.5 GB/s (net 27.4–43.7),
  well below 102.3 GB/s practical ceiling; depth cuts t/s without raising
  bandwidth; not DRAM-bound. Decode d0 net read bytes/token match GGUF active
  weights within 1.2–2.4 % (Qwen 2.690 vs 2.659 GB/tok; Gemma 2.242 vs 2.190;
  Muse 15.210 vs 14.917); Muse decode 83.3–83.7 GB/s raw read / 81.0 net
  (~80 % practical ceiling), Qwen/Gemma ~61–68 GB/s net read due host-gap/
  launch efficiency. Decode writes net 0.4–2.7 GB/s (near idle). 16K extra
  read vs d0: Qwen +0.152 GB/tok (5.7 %), Gemma +0.380 (14.5 %), Muse +0.124
  (0.8 %) — caps KV/sparse byte-removal gains. Whole-process counters are
  dominated by load+init (78–217 GB read, 51–156 GB write) and depth fill
  (704–7143 GB read), 2.1–11.0× timed traffic; phase cutting mandatory.
  Caveats: platform-wide counters (GPU+CPU+background), idle varied
  2.0–4.8 GB/s read / 0.7–2.9 GB/s write, quote raw+net; no per-kernel/GPU-only
  attribution or debugfs counters. Checklist item `pmu-dram-byte-profile`
  removed; no active GPU job; next queued high `iter14-gemma-recovery-plan`,
  `muse-adaptive-draft-length` iter34 plan/worktree/state intact. Baseline
  `d830ee1d3` unchanged; no source/patch change.
- PMU roof calibration follow-up 2026-12-20: measured the practical mixed
  DRAM ceiling with the same `amd_df` read/write method before trusting the
  roof: built `peak_ops_hip` from current baseline in `/tmp/opencode`,
  ran `dram_add` 64M f32 (768 MB/rep, 2 read:1 write) control 1 rep + target
  2000 reps with `dram_counters.py --group read|write`, idle 2 s before/after
  (inner `env LD_LIBRARY_PATH=...` required because CAP_PERFMON secure-exec
  strips outer LD_LIBRARY_PATH). Read 62.60 GB/s + write 31.13 GB/s =
  **93.71 GB/s net mixed** (96.72 raw incl 3.01 idle) over 17.075 s; net
  bytes within 0.5–0.9 % of nominal 1999×768 MiB; same-run `peak_ops` proxy
  94.38–94.61 GB/s (0.7–1.0 % apart). Corrects the earlier same-day profile
  entry's comparison to the dated 102.3 GB/s proxy: use 93.7 GB/s for this
  session. Prefill is 32–51 % raw / 29–47 % net of 93.7; Muse decode 83.3–83.7
  raw read / 81.0 net = 86–90 % of the same-session roof; Qwen/Gemma 66–73 %;
  active-weight, KV-delta and phase-cutting findings unchanged. Caveat: 2:1
  mixed roof, no pure-read roof; `peak_ops` clocks printed `?`. Updated
  `PMU-DRAM-PROFILE-2026-12-20.md`, `MEMORY-BW-SOURCES-2026-12-13.md`
  addendum, `METHOD.md`, `HANDOFF.md`; no source/model/patch change.
- PMU directional ceiling follow-up 2026-12-20: actual model read:write mix is
  not 2:1 (prefill 2.3–11:1 raw, decode ≥15:1 raw). Added `dram_read`
  (`ggml_sum_rows` [4096,16384] f32, 256 MiB) and `dram_write`
  (`ggml_fill_inplace`, 256 MiB) cases to `bench/tools/peak_ops.cpp`, rebuilt
  `peak_ops_hip` in `/tmp`, ran control 1 rep + target 2000 reps with
  `dram_counters.py --group read|write`, 2 s idle before/after. Pure read
  **101.37 GB/s net** (raw 103.49; proxy 103.64–103.84; nominal −0.56 %,
  net-vs-nominal reflects idle over-subtraction), pure write **93.02 GB/s net**
  (raw 93.79; proxy 92.28–92.34; nominal −0.12 %); mixed 2:1 93.71 GB/s net
  stands. Pure read ~8 % above mixed/write. Corrects mixed-roof comparisons:
  against pure-read 101.4 net / 103.5 raw, Muse decode 83.3–83.7 raw read /
  81.0 net = ~80 % (not 86–90 % of mixed); Qwen 60–61 % net / 62–63 % raw;
  Gemma 66–67 % net / 67–68 % raw. Prefill read ≤40 % / write ≤11 % of
  pure-direction ceilings (total ≤43 % pure-read / ≤47 % pure-write), still
  not DRAM-bound. Updated `PMU-DRAM-PROFILE-2026-12-20.md`,
  `MEMORY-BW-SOURCES-2026-12-13.md`, `HARDWARE-gfx1152.md`, `ROOFLINE.md`,
  `METHOD.md`, `HANDOFF.md`; `peak_ops.cpp` tool source changed, baseline
  `d830ee1d3` unchanged.
- Profiling-gaps follow-up implemented and measured 2026-12-20
  (`bench/results/PROFILING-GAPS-2026-12-20.md`): `run.py host --dram` +
  `host_profile.py --dram-timeline` (0.5 ms timeline busy/gap split); `run.py
  server --dram` per-rep/slot PMU windows + `--image/--audio/--image-max-tokens`;
  `peak_ops.cpp` clock scan + `dram_read`/`dram_write`/`dram_matvec_{q4k,q4_0,
  iq4xs}`; new `tools/vk_perf_query.cpp`+`vk_stream.comp`. Results: quantized
  matvec roof proxy 98.7–101.9 GB/s (PMU raw 99.7–103.4; net 94.7–101
  depending idle); host gap Qwen 16.2 % wall/
  10.5 % bytes (busy64.9/gap39.3 GB/s), Gemma 9.8 %/7.6 % (64.8/49.5); spec
  decode Gemma np1 MTP −31 % net bytes/output tok (+36 % cached speed), np4
  no-draft1.17→MTP0.74–0.76 (−36 %, +11–12 %), Muse DFlash15 15.5→3.16–3.46
  (−78 %, ~3× cached); slot restore0.926 GB/0.104 s (file380 MB), save1.499 GB/
  0.110 s; vision +25.1 GB Gemma /+55.8 GB Muse per request, audio +5.19 GB
  E4B with prompt latency +0.89/+3.84/+1.03 s; long context decode Qwen64K
  2.875 GB/tok net (+1.2 % vs16K), Gemma64K3.211 (+22.5 %), Gemma128K4.024
  (+25.3 %, 16.17±0.15 t/s, KV+other45.6 %), Muse64K16.137 (+5.2 %,5.03 t/s);
  fills 219/358/1489/800 s; 384K unmeasured. Rootless VK perf query: 16 RADV
  counters, single-counter passes1 ~0.05 s; copy stream VRAM read
  2,684,364,224 B vs expected 2,684,354,560 (+0.0004 %), write 1.50× expected
  (needs calibration), L2 hit33.33 %, cycles151.1M/waves10,485,760/VALU42.29M;
  multi-counter passes2 stalls; standalone tool not wired into Vulkan backend.
  Updated README/METHOD/PROFILING/HANDOFF; no model/source patch; no active job;
  next high `iter14-gemma-recovery-plan`; muse iter34 prepared.
- Profiling direction/checklist sync 2026-12-20: added medium
  `muse-dflash-depth-paired` (paired deep16K/32K/64K/128K DFlash vs no-draft;
  shallow2–2.3× vs unpaired deep64K ~5.57–5.9 vs5.0 t/s, acceptance12.15 %,
  draft10.9 % wall), `hip-host-gap-attribution` (named phase timers/finer PMU
  to split gap bytes CPU/PLE/copies/background), `vk-perf-query-backend-wiring`
  (calibrate write1.5× and instrument llama Vulkan dispatches), parked low
  `longctx-prefill-384k-pmu`; updated `iter14-gemma-recovery-plan` (Gemma
  KV+attention32 %→45.6 % read bytes at64K/128K; 4.024 GB/tok/16.17 t/s at
  128K), `muse-adaptive-draft-length` (adaptive upside few-% deep, bound by
  draft10.9 % wall), `gemma-serving-uncached`, `video-audio-mmproj`. HANDOFF
  adds direction readout/focus order: iter14 Gemma long-context KV first, deep
  DFlash curve before adaptive draft, Qwen host/launch/fusion, prefill exact
  work removal; no active GPU job; baseline `d830ee1d3` unchanged.
- Harness sysfs diagnostic sensor sampling added 2026-12-20 (after iter35
  Stage-1 baseline self-noise showed 64K Gemma q8_0 drift 20.51→20.63→20.90→
  21.40 t/s (+4.3 %) over 13 min with sclk flat at ~2938–2946 MHz): `run.py`
  `ClockSampler` now samples every 0.5 s GPU DPM clocks
  (`sclk`/`mclk`/`fclk`/`socclk`/`dcefclk`), amdgpu edge temp and PPT power,
  k10temp CPU temp, and CPU per-policy `scaling_cur_freq` mean/max; writes
  per-run `sys-<label>-<shape>-<run>.json` (`b`), `sys-trace/server/op-*.json`
  sidecars with summary + raw time series, and appends compact `sys=...` to
  `summary.tsv` `note`; `HostSampler` (`host`/`op`) records the same series
  (0.5 s) in `host-sampler-*.json` / `sys-op-*.json`, and `host_profile.py`
  summarizes it per trace window. Offline idle probe confirmed dynamic
  `mclk` 800–1000 MHz / `fclk` 1400–1600 MHz while `sclk` 600 MHz idle; host
  servers/GPU were idle; no model/source patch; baseline `d830ee1d3` unchanged.
  Updated `bench/README.md`, `bench/docs/METHOD.md`, `bench/docs/PROFILING.md`.

## 2026-12-21 — iter35 closed: q8_0 sparse KV tile accepted as patch 7 (Path-2 work-removal + reduced re-gate)

- **Outcome:** iter35 **ACCEPT** for series entry **7**
  `hip-fa-sparse-quant-kv.patch` (ours) under the owner-approved Path-2
  deterministic work-removal amendment and reduced re-gate. Final diff sha256
  `452f16bdfd9911a8150525dd8055d060f41a9971359d0e29803b57616871d25c`
  (6 files, +339/−3); final candidate `libggml-hip.so.1.3.0` sha256
  `148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16` on base
  `d830ee1d3`. Gate `GGML_CUDA_FA_SPARSE_QUANT_KV=1` default 0. Not pushed/
  tagged; baseline `build-igpu` build13526 and `igpu` branch remain the prior
  6-patch state until the next rebuild/tag. Result doc:
  `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`.
- **Change:** sparse-only q8_0/q8_0 RDNA3.5 decode reads q8_0 K/V directly in
  the sparse tile via `template-instances/fattn-tile-sparse-quant.cu` (separate
  top-level TU appended last for HIP+q8_0-q8_0, host launcher, predicate, four
  sparse instances), a new sparse-only loader in `fattn-common.cuh` mirroring
  F16 sparse padding/index semantics (`oob_check` false/true + float sibling),
  gate/eligibility dispatch in `fattn-tile.cu`/`.cuh` with `can_use_quant`
  allocation skip, and `attention.cpp` `n_kv_max=2051` cases (head256/head128,
  GQA8/GQA12, second capacity, `nb=4` dense twin, F16 control). Predicate
  matches gate0 selection (RDNA3.5, `Q->ne[1] <= 2`, Q8_0/Q8_0, no bias/kv_rows/
  softcap, `n_kv >= 8192` fast-convert, config/stride/GQA checks). Fast Q8
  config uses explicit trailing `launch_fattn` occupancy override (F16 table
  occupancy 6 head256 / 8 head128); dense callers pass 0; ODR fixed so each
  specialization has one linked capsule. Dense gfx1152 device
  ELFs/disassembly/metadata/symbols 28/28 identical, `fattn.cu.o` device code
  identical, baseline `.hip_fatbin` exact prefix (new bytes only appended sparse
  TU, 167,808 B).
- **History/diagnosis:** iter22 rejected the original patch for a Gemma HIP
  q8_0 dense decode regression (64K/128K) because q8 `may_use_sparse` was
  instantiated in dense head-size TUs. Iter35's first candidate showed
  +2.5–2.9 % Qwen wall but failed decode exactness; Stage-3c config parity did
  not fix it and slowed the tile ~58.5 → ~117.3 µs. Root cause: gate1 predicate
  selected TILE at `n_kv` 4352–7936 where gate0 used VEC. Stage-3e fixed the
  predicate, reverted the Q8 config, and added the explicit occupancy override
  after the ODR fix; exactness matched and the sparse tile returned to 61.5 µs.
  The 16K wall gain did not survive re-measurement (unresolved); 64K did.
  Pre-fix/old-library numbers are not final evidence.
- **Final reduced re-gate (2026-12-21, owner-approved):** streaming decode PPL
  ctx8192 `7.3911 ± 0.29910` both gates; ctx12288 `4.7690 ± 0.14651` both
  gates (identical at 4 dp); trace16 gate0 243,277 kernels / 5,218.8 ms /
  median 39.3 ms/bin with `dequantize_block_q8_0_f16<true,true>` 2,560 calls /
  140.6 ms total, F16 sparse tile 71.4 µs / LDS 21,504; gate1 240,717 kernels
  / 5,088.2 ms / median 38.6 ms/bin, conversion absent, q8 sparse tile 1,280
  calls / 61.5 µs mean / LDS 13,312 / VGPR 144 / grid `(32,48,2)`; no
  `stream_k_fixup`; full `FLASH_ATTN_EXT --test` 4721/4721 both gates;
  targeted `n_kv_max=2051` 6/6 both gates; null KLD mean −0.000009 / max 1e-6 /
  top-p 100 %; Gemma KLD mean −0.000000 / max 5.1e-5 / top-p 100 %; Qwen 64K
  gate0 21.18/21.33 vs gate1 21.68/21.82 t/s (paired +2.30/+2.36 %, mean
  **+2.33 %**); Qwen 16K gate0 23.26/22.63 vs gate1 23.12/22.11 t/s (paired
  −0.60/−2.30 %, mean **−1.45 %**, unresolved/no speed claim, g0-r2 sd 0.60);
  Gemma 16K same-binary neutral −0.11 %; Gemma 64K candidate-gate0 vs baseline
  guard spot 21.65/21.61 vs 21.73/21.68 t/s (paired +0.37/+0.32 %, mean
  **+0.35 %**); invalid-env probes clean (unset/0 no warning; 2/garbage warn
  once + disable). No OOM/service kills; no capacity/memory claim.
- **Waived cells:** long dense Gemma 128K baseline/same-binary, Gemma 64K
  same-binary, Gemma F16 64K, Qwen/Gemma `pp2048` prefill guards, Qwen 8K wall,
  GTT, reverse ctx12288 pair — waived under the reduced matrix with the dense
  device/fatbin proof. Guard-spot note: TuneD daemon was `failed` (OOM-killed
  12:41 IST) before the 15:34–15:48 Gemma 64K pair and `tuned-adm active`
  reported DBus failure; sticky sysfs matched `gpu-first` (`platform_profile
  performance`, boost 1, policies max 3.5 GHz, DPM card1 `performance`), post
  check found daemon active again (not by tester); measurement accepted with
  that note, no profile change.
- **Contract/doc updates:** `TUNING-ROLES.md` records the owner Path-2
  deterministic work-removal amendment (bit-exact/same-binary quality, strict
  trace/static work removal, drift-aware wall non-regression band ±3 % with
  cumulative e2e deferred) and the sparse-only reduced-re-gate precedent
  (exact dense device proof required; waived cells listed; invalid if dense
  device/linkage/dispatch changes). `STACK.md`, `RELEASE-igpu.md`,
  `BENCHMARKS.md`, `README.md`, `HANDOFF.md` updated; old
  `FA-SPARSE-QUANT-KV-2026-12-14.md` marked historical. Orchestrator adds
  patch file, manifest row, `patches/series` line and removes checklist
  `iter14-gemma-recovery-plan`.
- **State:** no active GPU job; harness repo HEAD `0486a007a2eb` and prior PMU/
  profiling state remain; baseline `d830ee1d3` / build13526 / 6 patches
  unchanged until next rebuild; next queued high `muse-adaptive-draft-length`
  (iter34 plan/worktree/state prepared, paused). No push/tag/PR.
- **Artifacts:** `bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter35.md`, raw runs
  `$BENCH_ROOT/results/runs/iter35f-*` and `iter35-*`, scratch logs
  `/tmp/opencode/iter35-tester/`, proof `/tmp/opencode/iter35e-proof/`.

## 2026-12-21 (late) — Muse/Gemma hybrid KV serving, switch latency, batch roadmap

- **Live serving config:** MuseChat moved to scratch native-HIP hybrid build
  `/var/home/fine/llama-swap/muse-kv/bin/llama-server` (base `d830ee1d3` +
  PR #35154 SWA-cache types + native HIP IQ4_NL vec/tile FA), `PARALLEL=2`,
  `KV_UNIFIED=1`, `CTX=393216`, `CTK/CTV=iq4_nl`, `CTK_SWA/CTV_SWA=f16`,
  `IMAGE_MAX_TOKENS=4096`, slot `MuseChat-iq4nl-swa16-np2-kvu.slot`. Measured
  peak **21,957MiB / 931MiB headroom** (np1 384K+4K 21,830MiB/1,058MiB).
  GemmaChat moved to same binary, `PARALLEL=4`, `CTX=524288` (4×128K),
  `CTK/CTV=iq4_nl`, `CTK_SWA/CTV_SWA=f16`, slot `GemmaChat-iq4nl-swa16.slot`;
  measured peak **19,824MiB / 3,064MiB headroom** (old default binary rejected
  `--cache-type-k-swa`, fixed via `SERVER_BIN`). Results:
  `bench/results/HYBRID-KV-SERVING-2026-12-21.md`; raw runs under
  `$BENCH_ROOT/results/runs/`.
- **KVU findings:** `resolve_fused_ops` on ROCm assigns `Flash Attention over
  K/V rows` to CPU and disables `fused_kv_rows`; unified cache uses dense-mask
  fallback over `used_max_p1`. Muse SWA cache grows 2560→4608 cells under
  np2+kvu (`n_swa*n_seq_max+n_ubatch`). Checklist added `kvu-hip-kv-rows`
  (high/ongoing), `kvu-swa-cache-reuse` (medium), `kvu-dense-compaction`
  (low). Wrapper `KV_UNIFIED` boolean `-kvu` bug fixed.
- **llama-swap switch optimization:** wrapper health/restore polling 50/100 ms,
  `SAVE_TIMEOUT=30`, `unloadTimeout=45`; shutdown saves slot then SIGKILLs
  actual `llama-server` `$pid` immediately (`SERVER_STOP_WAIT_MS=0`), avoiding
  TERM-wait while preserving slot save and setsid child cleanup. Unload-only
  **2.062 s → 0.103 s**; warm Muse→Gemma switches ~0.6–2.5 s faster; cold disk
  load variance noted. Added `bench/tools/llama_swap_switch.py` and
  `bench/results/LLAMA-SWAP-SWITCH-2026-12-21.md`.
- **Batch roadmap / checklist:** added `bench/results/BATCH-SERVING-IDEAS-2026-12-21.md`
  (vLLM PagedAttention/prefix-sharing, iteration-level scheduler, batched
  GEMM/graph mechanisms; upstreamable subset). Replaced parked `vllm-sglang`
  with `batch-vllm-scope`, `batch-serving-throughput` (high), plus
  `batch-scheduler-token-budget`, `batch-decode-graph-gemm`, and
  `batch-paged-kv-prefix` (low); removed closed `gemma-d512-tile`; demoted
  `muse-adaptive-draft-length` to medium behind serving/batching priorities;
  updated `gate-on-kld-table`, `llamaswap-timeslice-smoke`,
  `muse-image-384k-smoke`. Added tool row in `bench/README.md`; HANDOFF live
  state/priorities updated.

## 2026-12-21 — iter34 Muse DFlash adaptive draft rejected at Tier-1 d64K, no patch

- **Outcome:** iter34 `muse-adaptive-draft-length` closed **REJECT / no
  production patch** at Tier-1 d64K. Result doc
  `bench/results/MUSE-ADAPTIVE-DRAFT-ITER34-2026-12-21.md`; plan/evidence/
  verdict `bench/results/TUNING-{PLAN,EVIDENCE,VERDICT}-iter34.md`; diff
  `/tmp/opencode/iter34.diff` sha256 `6f8abf11...` (3 common files +135/−5:
  `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`); raw runs
  `$BENCH_ROOT/results/runs/iter34-*`.
- **Prior art/probe:** default-off generic per-sequence per-position
  acceptance-EMA adaptive draft width (`alpha=0.25`, `init=1.0`, `floor=0.10`,
  `probe=0.25`, DFlash/DSpark/DFlash2 shared batch width,
  `--spec-draft-adaptive` / `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`), adopting strix
  `--spec-draft-adaptive` option scaffold/shared-width mechanics but not its
  accepted-count EMA; upstream #34109 open feature request, #33429 ANS and
  #25726/#27210/#33352 MTP/ngram excluded. Reviewer accepted the code
  implementation with a pre-Stage-1 controlled `libggml-hip` path/CUID
  equivalence waiver (174/174 objects equal).
- **Stage 0 (no build, base `d830ee1d3`):** fixed15 vs fixed5 d16K 6.91248 vs
  7.77052 t/s (+12.4 %), d64K 5.99958 vs 5.98357 t/s (−0.27 %, noise); all
  digests identical `2e2f13fc...`.
- **Stage 1 screens:** shallow guard policy inactive (width 15), summary value
  10.535→10.645 (+1.04 %), JSONL +0.68 %, digests/lv4 identical; d16K active
  mean width 13.909→8.500, `draft_n` 306→187, accepted 40 both/digest
  identical, paired decode **+2.544 %** both directions positive, prompt
  +0.0275 %; Tier0 Gemma KLD at control floor (−0.000000/max 0.000038/top-p
  100 %/PPL 2409.272613), E4B PPL 45.9449 both.
- **Tier1 d64K FAIL:** adaptive ON decode **5.5172 vs OFF 5.8159 t/s
  (−5.135 %)**, both directions negative (−4.957 %/−5.313 %), prompt −2.15 %,
  digests identical `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`;
  ON `draft_n` 194 vs 306, accepted 37 vs 40, mean width 7.760 vs 13.909,
  rounds 25 vs 22, per-round 492.4→456.8 ms but extra rounds/acceptance loss
  dominated. No second block (not near threshold). Path1/Path2 both failed;
  constants not tuned. **Failure is shrink-induced acceptance/round loss, not
  just cold-start lag**; warm-up follow-up caveat recorded.
- **Disposition:** no patch carried; baseline `build-igpu` build13526 /
  `d830ee1d3` unchanged; probe worktree/branch
  `llama-iter34`/`iter34-muse-adaptive-draft` to be removed after diff
  preserved; raw runs retained. Checklist `muse-adaptive-draft-length` removed;
  next high backlog `kvu-hip-kv-rows`, `batch-serving-throughput`, plus
  owner-directed high `adaptive-draft-warmup-schedule` (evaluate only with
  width-stability/quality fix; keep steady-state constants).

## 2026-12-22 — iter36 closed: DFlash2 full-block + adaptive verify accepted as patch 8 (Path 2)

- **Outcome:** iter36 `dflash2-fullblock-verify-truncation` **ACCEPT** under
  Path 2 (stackable micro-win) for series entry **8**
  `dflash2-fullblock-adaptive-verify.patch` (role `core`, manifest `no-pr`,
  ours, host/common, default off). Path 1 (+5 % deep speed bar) was not met.
  Measured cumulative stack: base `d830ee1d3` = upstream `075e6c75d9` + **6
  patches**, build13526; accepted iter35 patch 7 was pending the next rebuild
  and not in the measured binary. Final accepted patch adds entry 8, so the
  **next rebuild/tag must include all 8 patches** (patch 7 + patch 8); baseline
  `igpu-build` `d830ee1d3` and `build-igpu/bin` build13526 were left untouched.
  Not pushed/tagged, no upstream PR. Result doc:
  `bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`.
- **Change/mechanism:** `common/common.h`, `common/arg.cpp`,
  `common/speculative.cpp` (+210/−11; diff sha256
  `d01cf56aec3680cedbefb99345906084ecad5cc02747241d05fc7bdda33d4de3`; no
  model/kernel/server/CMake/harness/GGUF change). Adds default-off
  `--spec-draft-full-block` (`LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK`) and
  `--spec-draft-adaptive` (`LLAMA_ARG_SPEC_DRAFT_ADAPTIVE`). With `full_block`
  DFlash2 computes its draft forward/lattice using trained `block_size` from
  `dflash.block_size` metadata (16 = anchor + 15 draft positions; generic, no
  model hardcoding) and truncates only the returned prefix to effective verify
  width; adaptive reuses iter34 per-position acceptance-EMA scaffold/constants
  unchanged (`alpha=0.25/init=1.0/floor=0.10/probe=0.25`, shared batch max
  width) and records actual returned `result.size()` in `last_draft`. `p_min`
  early stop remains inside the returned prefix; off/unset path baseline-
  identical with no new INFO/alloc/work; non-DFlash family and non-DFlash2
  `full_block` warn once and keep baseline geometry; DFlash2 adaptive without
  full-block warns about the shrink coupling. Candidate `llama-server` sha256
  `e427d4ea2beb3211c2012da19596025a407dd32d9b329778bc357df0b43370aa`; Tier-0
  static proof 174/174 objects, 164/164 device metadata/symbols/text (82 raw +
  82 exact prefix-map, 0 CUID-layout exceptions), outer `.text` 174/174; literal
  `libggml-hip.so` sha difference (`dc542233...` vs baseline `1db9ef3d...`)
  recorded as metadata path/CUID only under controlled equivalence.
- **Prior art / Stage 0 proxy:** strix `--spec-draft-adaptive` option/EMA/
  shared-width scaffold adopted, not its accepted-count EMA, and strix still
  couples `n_block_tokens = n_draft + 1`; upstream #34109 open adaptive
  DFlash-family length request, #33429 open ANS post-draft pruning, #35371
  redundant DFlash2 copies (orthogonal). Stage -1 source proof passed
  (DFlash2 `n_tokens/n_blocks` drives conv/selector geometry; `p_min` checked
  after single full-block `llama_process`; host/common-only viable). Stage 0
  baseline no-build `p_min` proxy (n_max15, baseline binary): d16K p_min 0 /
  .25 / .50 / .75 pps 6.74774/7.30610/7.36514/7.91240, draft_n
  306/195/76/52, accepted 40/41/39/39, drafted/round 13.909/9.286/3.619/2.600,
  digests identical `2e2f13fc...`; d64K p_min0 5.79785 (306/40, drafted/round
  13.909) vs p_min.75 6.62557 (+14.3 %, 40/35, 1.905), digests identical,
  prompt phase 2.6 % slower single unpaired order (noted).
- **Tier 0 / Stage 2a-c:** Gemma Q4_K_XL KLD baseline-vs-off/on and same-binary
  off-vs-on all mean −0.000000 / max+99.9 % 0.000038 / top-p 100 % / PPL
  2409.272613; E4B PPL off/on both 45.9449 ± 3.84970. Shallow guard
  `iter36-t2-shallow-*`: digests/counters identical (lv4 326 drafts/162 accept,
  mean drafted 12.074, width 15 inactive), summary value +0.33 %, JSONL
  −0.30 % (within 0.5 %), GTT p90 equal. d16K fixed full-block (`n_max 5` /
  `7`): 7.779 / 7.710 vs off 6.745 t/s (+15.3 %/+14.3 %), accepted **41 vs 40**,
  mean len 2.95, drafted/round 5.000/6.905, digests identical, reallocs 0/0.
  d16K adaptive full-block: off 6.7613 → on 7.0104 pps (+3.68 %, dirs
  +3.43/+3.94 %), drafted/round 13.909→8.522, accepted 40 both, mean len
  2.82→2.74, digests identical, reuse 17/reallocs 0, GTT p90 equal 22,044.5
  MiB. **Known tag collision:** Stage 2c off arms reused Stage 2b
  `iter36-t2-d16k-off-a/b`, overwriting gtt-trace/sys-server sidecars (JSONL/
  logs/spec-profile intact; Stage 2b decision in summary/JSONL).
- **Owner-approved exception:** Stage 2c d16K `prompt_ms` paired mean +0.674 %
  vs off (171,330→172,484 ms; on-a outlier +1.46 %, reverse on-b −0.11 %) was
  above the 0.5 % guard; owner waived it as noise (option 2) on 2026-12-21 and
  proceeded directly to Stage 2d deep (no Stage 2c rerun), as changed code runs
  only in decode draft/accept and prompt is unaffected by construction.
- **Stage 2d deep d64K paired (two blocks):** first block
  `iter36-t2-deep-{off,on}-{a,b}` off mean 5.90678 → on 6.05475 t/s
  **+2.505 %** (dirs +0.600/+4.410); block 2 `iter36-t2-deep2-*` off 5.93793
  → on 6.16383 **+3.804 %** (dirs +4.890/+2.733). **Combined blocks 1+2:**
  off 5.92235 → on 6.10929 t/s **+3.157 %**, combined directions
  **+2.745 %/+3.572 %** both positive; combined `prompt_ms` −0.047 %. All
  prompt_n 65503, all digests identical
  `2e2f13fc45c4be4bee74d4842962da4c664086f3dd112c88bfb4c65f03cb722f`;
  `draft_n` 306→194, drafted/round 13.909→8.08–8.44, accepted 40→38/39, mean
  len 2.82→2.58–2.70, rounds 22→23/24, `dur_draft_ms` similar (full draft
  geometry compute unchanged); ~34 % fewer target verify rows. Graph reallocs
  0/0 all, GTT p90 equal 22,044.5 MiB, peaks no growth/no OOM (no capacity
  claim). Path 2 conditions verified (exact greedy/KLD/PPL, both directions
  positive combined, strict work removal, guards/GTT graphs, generic default-
  off, measured on cumulative stack `d830ee1d3`).
- **Disposition/docs:** patch added as `patches/dflash2-fullblock-adaptive-verify.patch`
  with manifest role `core`/`no-pr` and series line 8; `STACK.md` (overview +
  §8), `RELEASE-igpu.md` (8 patches), `BENCHMARKS.md` (accepted patch 8
  section), `README.md` (headline/current payload 8), `HANDOFF.md` updated;
  result `DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`,
  `TUNING-{PLAN,EVIDENCE,VERDICT}-iter36.md`. Candidate worktree/branch
  (`llama-iter36`/`iter36-dflash2-fullblock-verify`) removed after patch
  extraction; diff `/tmp/opencode/iter36.diff`; raw runs
  `$BENCH_ROOT/results/runs/iter36-*` retained. No active GPU job; next high
  backlog `kvu-hip-kv-rows`, `batch-serving-throughput`,
  `adaptive-draft-warmup-schedule`; next rebuild/tag must include all 8
  patches.


## 2026-12-22 — harness reporting and distribution tools

- Added `bench/tools/report_runs.py`: canonical `show`/`pair` reporting over
  `summary.tsv` and server artifacts (weighted `decode_tps` vs wall `value`,
  paired direction deltas/spread, digest/GTT/realloc/OOM/sysfs guards,
  `--strict` and JSON output). Fixed server summary note fields
  (`decode_tps`, `prefill_tps`, `draft_acceptance`) while retaining `value`
  wall-throughput compatibility; README clarified the deep-prompt trap.
- Extended `trace_bins.py` with `--report` target table: full kernel names,
  VGPR/SGPR/LDS/Scratch/workgroup/grid from the trace CSV, call/time/share/
  growth, spill flags, warmup-bin exclusion, `n_kv` offset correction, and
  optional analytic `--targets` JSON roofline join.
- Added `kld_buckets.py` (PEP 723 numpy) for confidence-bucketed per-token KLD,
  confident top-1 agreement and optional per-token floor subtraction from
  `.kld` files, plus `kld_gate.py --buckets` integration saving test logits and
  JSON report. Validation: base vs base-ub128 mean KLD 0.011296 (matches the
  ~0.0114 re-batch floor), top-1 97.55 %, confident top-1 99.78 %, high-conf
  bucket KLD 0.000811. No GPU measurement, build, or release change.

- **Second 2026-12-22 harness batch:** added `bench/tools/batch_sweep.py`
  (sequential server np/prefix/draft-width sweep via `run.py server`, optional
  real-text prompt slices, combined JSON/TSV); fixed shared-prefix handling of
  `--prompts-file`; server JSONL now records `t0_mono`/`t1_mono` and sysfs JSON
  records `started_mono`; `host_profile.py` integrates per-bin sensor means;
  `bench/tools/phase_power.py` reports request/prompt/decode/idle power, clocks,
  temperatures and CPU frequency (synthetic validation; diagnostic only, never
  a normalization gate).


- **Third 2026-12-22 harness batch:** `server_profile.py` parses existing
  `LLAMA_TRACE=1` per-round accepted/window lines into `spec_rounds` and
  `spec_rounds_summary` (slot/task/round, note, replay, effective_accepted,
  estimated generation position, timestamp), optionally exporting JSONL;
  `run.py server --spec-rounds` enables `LLAMA_TRACE=1`, implies
  `--spec-profile`, and writes `spec-rounds-<shape>-<stamp>.jsonl`. Synthetic
  log checks cover normal/restore/replay/zero-accept rounds; GPU smoke not run.


- **Fourth 2026-12-22 harness batch:** added default-off
  `LLAMA_SERVER_PHASE_TIMELINE=1` source probe patch
  (`bench/tools/server_phase_timeline_probe.patch`) emitting `PHASE_TRACE`
  monotonic events; `run.py server --phase-timeline` + `server_profile.py`
  phase timeline summary/JSONL. Tester smoke `harness-phase-smoke2` rc0:
  132 events, 8 rounds, gen_pos 108->139. Added native
  `bench/tools/op_sweep_hip.cpp`/build script and `run.py opsweep`; tester smoke
  `harness-ops-sweep-smoke5` rc0 with 256 MB L2 flush and warm-copy batching:
  cold/warm 1.99x-3.97x, no non-monotonic cells (short smoke clocks
  881/998MHz, diagnostic only). Both checklist items removed.
