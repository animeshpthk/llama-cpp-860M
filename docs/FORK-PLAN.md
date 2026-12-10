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
