# Optimization strategy synthesis — 2026-12-17

Status: **discussion synthesis, not an adopted plan or policy**. This records
the owner's current priorities and the conclusions drawn from the discussion.
Existing rules remain authoritative: `AGENTS.md`,
`bench/docs/METHOD.md`, `bench/docs/TUNING-ROLES.md`, `CHECKLIST.md`,
`bench/HANDOFF.md`, and the evidence files linked below.

## Question

How should optimization effort be allocated across speed, peak memory,
upstream/numerical exactness, model coverage, learning, and maintaining the
patch series?

## Goals and operating constraints

The three primary outcomes are:

1. **Speed** on workloads that matter, including long-context prefill/decode
   and multistream serving.
2. **Peak memory**, especially GTT headroom at long contexts and with
   multimodal/model combinations.
3. **Upstream/numerical exactness**: prefer changes that match the same-config
   upstream/control behavior; do not silently trade output quality for speed
   or capacity.

The target is a Radeon 860M / gfx1152 integrated GPU: 8 CUs / 4 WGPs, small
on-chip cache, UMA, and a shared package power budget. Kernel work should account
for memory traffic, occupancy/register/LDS pressure, and CPU/GPU interference.
Results on this APU do not automatically predict the best configuration on a
discrete GPU.

The complete suite is costly and can run unattended overnight. Full suites
should be event-driven: establish a new model/base, promote a promising
candidate, prepare a release, or investigate a relevant upstream change. Daily
prototypes should use a focused paired test at the shapes that exercise the
idea; keep 128K in the prototype when long-context behavior is the hypothesis.
Prototype results remain probes, not published claims.

## Model and workload coverage

The current five-model portfolio covers distinct operator and serving patterns:

| Model | Coverage value |
|---|---|
| Qwen3.8 | 1:3 full-attention / GDN mix |
| Qwen4-35B | 1:3 QSA / GDN mix; indexer and selected-row attention |
| Inkling 2 Mini | Looped transformer, attention optimizations, per-loop KV |
| Gemma-4 E4B | Full attention plus SWA; compact enough for broad `-np` serving tests |
| Nanbeige 4 3B | Looped model with flat full attention and per-loop KV |

This is useful architectural coverage; adding another model solely for breadth
is lower priority than covering the actual workload dimensions: context depth,
prefill versus decode, KV type, slot count, and cached versus uncached prompts.
Plain dense models with short context windows are not compelling long-context
anchors if they do not represent a target workload.

Use the model that exercises the changed mechanism plus only the other models
that share that operator or contract. A periodic full portfolio run is a
regression/release activity, not the default cost of each iteration.

## What current evidence says

### Qwen4

The measured HIP Qwen4 long-context curve is substantially flatter than stock
upstream, especially for prefill, due to the carried GDN/QSA-related work.
This does not mean the path is fully optimized; a fresh profile on the current
base is needed before selecting the next bottleneck. Short-depth and long-depth
work may be bounded by different kernels.

The 2026-12-17 matrix reported Qwen4 HIP at 128K around 249 t/s prefill and
20.4 t/s decode versus stock upstream around 98 and 12.4 t/s respectively;
see `BENCHMARKS.md` and `bench/results/IGPU-REBASE-2026-12-17.md`. These are
dated results, not a promise that later upstream revisions retain the same gap.

### Gemma-4 E4B

Gemma has not yet received the same focused optimization effort as Qwen4. Its
existing profile identifies different targets, not a proof that Vulkan is
inherently better:

- At shallow depth, Q4_0 `mul_mat_q` is about 74% of prefill time.
- At 32K and beyond, full-attention tile time dominates; at 128K it is about
  10.5 seconds of a 12.6-second pp2048 step.
- The exact full-attention workload should continue to scale with context.
  Optimization can lower its slope, but should not be judged by expecting the
  curve to become flat.

The measured Gemma Vulkan advantage in the current comparison reflects strong
upstream Vulkan performance while Gemma itself has lacked a focused local
tuning pass. Keep the backend ranking open. HIP has received more local
attention; Vulkan has different profiling visibility (for example,
`GGML_VK_PERF_LOGGER=1` plus `bench/tools/vk_perf.py` gives per-op timing but
not the same kernel-level investigation workflow as HIP/rocprofv3).

Evidence: `bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
`bench/results/IGPU-REBASE-2026-12-17.md`.

### Multistreaming and memory

Gemma's measured four-stream decode delivered about 3x single-stream aggregate
throughput, with each stream slower than single-stream. The serving experiment
used warm cache-prompt hits, so it does not represent concurrent uncached
prefill. For future serving decisions, separate cache-hit and cache-miss
workloads and record per-stream latency, aggregate decode, prompt throughput,
and peak GTT. `--kvu` is a capacity choice, not a presumed throughput win.

At QwenChat 128K, measured peak GTT was about 21.4 GiB, leaving roughly 1.47
GiB; the near-200K profile left only about 174 MiB. Peak memory is a real
optimization axis, but proposed savings must be measured at peak, not inferred
from an idle plateau or allocation arithmetic.

Evidence: `bench/results/SERVING-KVU-2026-12-16.md`,
`bench/results/MEMORY-EVIDENCE-2026-12-16.md`,
`bench/results/LLAMA-SWAP-LONGCTX-2026-12-15.md`.

## KLD and numerical policy

Use the same-binary, same-configuration control as the acceptance gate for code
changes. Hold KV type, context, chunks, `-ub`, backend, and relevant runtime
settings fixed. A patch should match the established control floor (near-zero
mean KLD, control-level maximum, and 100% top-p agreement) unless an explicit
quality tradeoff has been approved.

The measured `-ub` change is a **measurement-resolution calibration**, not a
general error budget for a patch. If a change itself alters microbatching,
compare code at identical `-ub` to isolate its effect, then separately report
the quality change of the proposed configuration. Do not call nonzero
control-floor KLD “bit-exact” unless outputs are actually bitwise identical.

A change that alters accumulation/summation order and exceeds the same-config
control floor is a numerical change, even if it is faster or saves memory.
Treat it as a reject under the current exactness policy unless the owner
explicitly changes that policy and evaluates the tradeoff separately.

The authoritative metric, shapes, control floor, and KLD traps are in
`bench/docs/METHOD.md` and `AGENTS.md`.

## Rejected and parked experiments: revisit only on a changed premise

| Idea | What the evidence established | Reopen condition |
|---|---|---|
| Qwen4 dense/sparse FA threshold (iter19) | Dense won at 12K/14K, sparse won at 16K/20K; ratio-9 default was slower at the 16K headline and was dropped. | 12K/14K becomes a meaningful workload, or a new baseline changes the crossover. Otherwise do not spend a retuning cycle there. `TUNING-EVIDENCE-iter19.md`. |
| Exact FA masked-block skipping (iter20) | Correctness tests passed and KLD stayed at control level; measured about +1.01% at d0 and +0.61% at 16K. Deep 64K/128K and decode phases were not run. | Tock-week candidate if small exact wins are being bundled, or if a target workload suggests greater leverage. Measure the bundle and 128K directly; do not assume gains add. A sharp 128K percentage gain is not expected: most full-attention history is valid there, while SWA's skipped masked cells are a comparatively fixed amount of work. This is a hypothesis, not a measurement. `TUNING-EVIDENCE-iter20.md`. |
| GDN chunk-prologue fusion | First implementation was −1.6% at 16K / +0.6% at 64K because it increased global reads and serialized work. | Only a materially different implementation is justified: investigate Strix's override-map pattern, LDS staging, and output norm; do not revive the same graph-gather implementation. `GDN-CHUNK-FUSION-2026-12-14.md`. |
| D=512 WMMA FA (iter21) | Correctness passed, but the tested WMMA route was 1.84x slower than the existing q8_0 tile at the decisive op shape. | Do not retry that WMMA route absent a different kernel/configuration hypothesis. Gemma's full-attention tile remains an independent tuning target. `TUNING-EVIDENCE-iter21.md`. |
| BF16-native vision graph (iter18) | Greedy output changed on all four tested images; embeddings drifted; hot encode improved about 2.8%, but end-to-end benefit was about 0.3%. No trusted BF16 vision oracle established which graph is more correct. BF16 weights alone do not establish intended activation or accumulation dtype; GGUF is a weight-storage format, not a graph-precision specification. | Keep experimental/default-off. Revisit only with a credible reference or a repeatable, known-answer task evaluation that demonstrates quality is no worse/better enough to justify the trade. `TUNING-EVIDENCE-iter18.md`. |
| HIP `kv_rows` / PR 33992 | Significant KLD/top-p shift and decode PPL difference; rejected under the strict numerical gate. | Reopen only if traversal/accumulation can preserve the required numerical behavior, or the owner explicitly approves a non-exact cache/attention tradeoff. `MEMORY-VERDICT-B-2026-12-16.md`. |
| mmproj compute-buffer release | Reduced post-encode plateau, but did not reduce peak allocation and slightly slowed image loading. | Not a peak-memory candidate unless a measured overlapping/concurrent workload shows a peak-capacity benefit. `MEMORY-EVIDENCE-2026-12-16.md`. |

These are not all equally live. In particular, 12K/14K Qwen4 crossover tuning is
deprioritized because those lengths are not a target workload. An experiment
being rejected does not automatically make it a tock-week task; require a
changed premise and a plausible measured benefit.

## Proposed cadence: tick-tock

This is a proposed working rhythm, not yet a repository rule:

- **Tick / hunt week:** explore new bottlenecks and mechanisms. Keep prototypes
  narrow, state the target shape and falsifiable prediction in advance, and use
  staged stop conditions.
- **Tock / harvest week:** default to no new mechanism. Reassess a small number
  of prior sub-2% or rejected candidates against changed assumptions; improve
  a specific patch's tests, portability, clarity, or upstream readiness. Bundle
  only compatible candidates and compare the combined result to baseline.
- Each candidate ends as **promoted, parked with a reopen condition, or
  discarded**. Do not use the cadence as a reason to run the full suite weekly.

Sub-2% results should not be discarded automatically, but they are provisional:
retain only repeatable effects above measurement noise with a plausible
mechanism and no quality regression. Promote them only if a measured compatible
bundle yields material benefit for a target workload, or there is another
explicitly valued result such as a substantial exact memory saving. Percentages
must not be added on paper.

## Proposed experiment loop and skill-building

Keep the existing review-before-GPU and single-GPU-owner rules. Make the
front-end efficient by using three stages:

1. **Recon:** follow the graph op through support checks, host dispatch,
   specialization, launch config, and kernel. Check prior art. Write a short
   falsifiable hypothesis; no code or GPU run.
2. **Decisive probe:** implement the smallest testable change, build and run
   targeted correctness checks, review it, then measure the one op/shape that
   could kill the idea. Stop on failure; do not run a full matrix for a dead
   hypothesis.
3. **Acceptance:** only survivors receive the broader regression matrix,
   applicable KLD/PPL gates, performance evidence, and documentation updates.

For kernel learning, explain the ownership and data movement in plain language:
what each thread/lane/wave/workgroup computes, what it loads/reuses, where it
synchronizes, and how it stores. Compare this source model with generated ISA
and resource use (registers, LDS, occupancy); identify vector/scalar/memory/
matrix operations, waits, and barriers without requiring instruction-by-
instruction fluency. For ports, compare semantic contracts, layouts, masks,
rounding/accumulation, synchronization, dispatch, and fallback—not syntax alone.

Use agents to locate code, challenge the cost model, or review a specific
prediction. Ask for source/ISA evidence and falsifiable claims rather than
multiple unconstrained kernel rewrites. Every experiment should leave a concise
note: **prediction → observation → lesson → reopen condition**.

## Workflow friction ideas discussed

These are candidate workflow improvements, not implemented tools:

- Make structured data the source of truth for `CHECKLIST.md`, with generated,
  deterministic Markdown. Keep status distinct from priority (“ongoing” is a
  status; urgent/high/medium/low/misc are priority buckets). The tool should
  validate/render, not decide completion or replace durable evidence.
- Put a hard approval boundary around commits, pushes, and PR creation. A local
  editor-based draft can be saved to approve the draft and abandoned without
  saving to cancel; commit approval and PR-publication approval should be
  separate. Validate commit messages against upstream PR/issue references and
  require repository commit conventions.
- Keep evidence synthesis separate from the active tuning loop. After several
  experiments or a relevant rebase, read verdicts and summary rows, not every
  raw profiler line; extract only patterns that change the next experiment.
  Promote conclusions to existing document owners rather than creating a
  second archive.

## Upstreamability policy discussed

Upstream suitability is separate from target-hardware value:

- **Broad/generic:** submit when evidence, tests, and regressions are addressed.
- **RDNA-family:** use architecture/capability dispatch and test the target plus
  representative non-target behavior; only claim family-wide gains supported
  by family-level evidence.
- **gfx1152-only:** ask whether a narrowly guarded specialization is worth
  upstream-maintenance cost. If not, label it honestly as local-only or drop
  it; do not disguise a host/model hack as generic.
- **Cannot meet the numerical/design bar:** do not carry it as a perpetual
  upstream candidate. Keep a documented local tradeoff only if explicitly
  desired and quality policy permits.

Suggested lifecycle: **prototype → measured candidate → upstream-ready →
submitted → merged/removed**. Track scope, hardware tested, evidence, numerical
status, upstream decision, maintenance cost, and any waiting dependency in the
existing patch records. Local measurements must be compared with matching
upstream on the same base; upstream movement during rapid experiments is a
reason to refresh the baseline at promotion/release time, not to rerun the full
suite on every commit.

For example, `ggml-org/llama.cpp#34371` was merged: a targeted, measurable
Vulkan improvement. As of this synthesis, `ggml-org/llama.cpp#34900` is open:
streaming perplexity is enabling infrastructure rather than a speed patch, and
its value is that it makes longer-context quality checks feasible. New upstream
work should be sequenced with available review bandwidth; one open PR is a
reasonable personal limit, not a technical requirement.
