---
name: tuning-loop
description: Orchestrate the four-role plan/implement/review/test loop for RDNA3.5 llama.cpp (HIP/Vulkan) tuning in the bench repo (Qwen4, gfx1152). Use when starting, resuming or re-planning a tuning iteration, or when choosing the next kernel target.
---

# Tuning loop (plan -> implement -> review -> test)

Harness repo (rules, patches, docs): this checkout (repo root).
Measurement root (`BENCH_ROOT` in `.env`): results/runs/logs; source worktrees
(`BENCH_SRC` in `.env`, default `$BENCH_ROOT/src`).
Read first: `AGENTS.md`, `bench/HANDOFF.md`, `CHECKLIST.md`, `BENCHMARKS.md`,
`bench/docs/METHOD.md`, `bench/docs/TUNING-ROLES.md`, `bench/docs/STACK.md`.
Contract: `bench/docs/TUNING-ROLES.md` (roles, artifacts, transitions, pre-PR
gate, accept rules). This skill is the short map; that contract owns the details.

## Roles

| role | reads | writes | does |
|---|---|---|---|
| planner | handoff, method, evidence, source, prior art | `bench/results/TUNING-PLAN-<iter>.md` | target, staged proof plan, matrix, accept criteria, falsifier |
| implementer | plan, handoff, worktree | code + build + correctness | code only; no benchmark/KLD/GPU timing |
| reviewer | plan, diff, evidence | **only** its assigned `bench/results/TUNING-VERDICT-<iter>.md` | accept/revise/reject with findings |
| tester | plan matrix only | raw runs under `$BENCH_ROOT/results/runs/` + evidence | run `bench/run.py`; no analysis/verdict |
| scribe | plan/verdict/evidence + orchestrator decision | result doc + HANDOFF/HISTORY (+published docs on accept) | closeout bookkeeping only; no code/GPU/commit |

Only the tester touches the GPU, and the tester is the only GPU owner: spawn the
`tester` subagent (or one dedicated fresh context) for the approved matrix; the
main context does not run the measurements itself. Never run a bench beside
another GPU process, a build, or a CPU-heavy job.

**Staged, proof-first planning:** plans default to multiple stages. Exploration
plans start with cheap proofs (source/ISA/disasm, host-only, op-level,
dispatch/ablation probes) gated by explicit stop/continue rules before a
production build; drill-down plans stay narrow with one cheap falsifier first.
State the proof path and what evidence would falsify the mechanism instead of
speculating. For review, `bench/tools/tuning_iter.py prepare` generates a
per-iteration `reviewer-iter<N>` agent with edit permission exactly to
`bench/results/TUNING-VERDICT-iter<N>.md` (the base reviewer template is
read-only); spawn that agent and it writes its verdict directly. See
`TUNING-ROLES.md` §Lean orchestration for the minimal-work routing (short
artifact-referencing prompts, files carry handoffs, `scribe` handles closeout
docs, one commit per closeout).

**Acceptance (`TUNING-ROLES.md` §What counts as an accept):** speed bar, the
stackable micro-win path below the bar (same-binary exact/control-floor quality,
order-reversed pair both directions positive, paired mean ≥0.5%, trace-proven
strictly less work, no guard cell regression beyond noise, measured against the
current cumulative stack), or the neutral-speed capacity exception.

## Routing (state machine)

- plan -> implement.
- implement -> plan if the measurement invalidates the plan, the mechanism cannot
  be built, or the win is below resolution. Do not improvise a different change.
- implement -> review only for a built, correctness-tested diff.
- review -> test only on accept.
- review -> implement on revise (plan sound, code not).
- review -> plan on reject (target/hypothesis wrong).
- test -> plan always; the planner re-ranks from the evidence.

Commit only after reviewer accept and tester evidence meeting the accept criteria.

## Constraints to restate in every prompt

- Host standard: `tuned-adm active` = `gpu-first` (`platform_profile=performance`,
  65 W ceiling, CPU boost capped at 3.5 GHz); `MemoryMax=27G` under
  `systemd-run --user --scope`, enforced by `bench/run.py`.
- One package owner: no build / quantize / xz / zstd during a measurement (never
  set `BENCH_ALLOW_BUSY`).
- `bench/run.py` is the only measurement entry point; `pp2048` is the headline
  prefill shape, `tg128` decode, `-r 5` for suite/reportable rows, same-batch
  order-reversed pairs for A/B.
- Generic changes only: no model/layer/expert/shape hardcoding; env gate with
  off path identical to today; prior art first (`gh pr list`/`search`,
  `halo-box/strix-llama.cpp`, merged history).
- `llama-perplexity --kl-divergence` same-binary control (or the plan's
  pre-registered exception in `TUNING-ROLES.md`) is the only quality gate; pick
  the shape that exercises the changed path.
- No PRs/comments/pushes without explicit user approval; never call
  `vision_describe_image` (use native vision); scratch goes to `/tmp/opencode/`.

## Tester runbook

Use `bench/run.py` only; the approved plan names the binary/worktree, tag, env
arms, shapes, depths, reps, KLD/PPL/trace forms. Typical commands:

```bash
BIN="$BENCH_SRC/llama-fork-dual/build/bin"
bench/run.py b abs  <tag> "$BIN/llama-bench" <depth> --pp 0 --tg 128 --dev ROCm0 --reps 5 --env ...
bench/run.py b pair <tag> "$BIN/llama-bench" <upstream-bin>/llama-bench <depth>
bench/run.py op     <tag> "$BIN/test-backend-ops" <OP> --case "<params>"
bench/run.py k      <tag> "$BIN/llama-perplexity" "$BIN/llama-perplexity" --env-base ... --env-test ...
bench/run.py ppl    <tag> "$BIN/llama-perplexity" --ctx 12288 --ub 1 --chunks 1
bench/run.py p      <tag> "$BIN/llama-bench" <depth> --tg 128   # <= 16K
```

Before starting check `pgrep -af
"[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"`
is empty and `tuned-adm active` is `gpu-first`. `run.py` writes one
`summary.tsv` row per run and refuses busy packages/owners. The tester returns
commands, rows, log paths, exit status and binary sha; no verdict.

## Evidence rules

- Rank by the correct roofline (compute vs bandwidth), not raw TOPS.
- Attribution is `bench/run.py p` (rocprofv3 trace, ubatch-binned by
  `tools/trace_bins.py`) and `bench/tools/vk_perf.py LOG --steps N` for a
  `GGML_VK_PERF_LOGGER=1` log; `parse_vk_perf.py` is a legacy result-log parser.
- `llama-bench` is the single-stream e2e evidence; `llama-server` is only the
  startup smoke except for multi-stream serving measured by `bench/run.py
  server`. Prefill is `pp2048` at depth, never TTFT.
- KLD/PPL: same configuration both sides including KV quant; routine
  `-c 512 --chunks 4`, chunked-GDN `--chunks 1 --ub 512`, decode-only
  `run.py ppl --ub 1 --ctx 12288` (12K practical cap).
- Re-measure whenever the base or the op's code changes; do not reuse stale
  numbers.

## Pre-PR

When an iteration is ready to become an upstream PR, run the `pr-gate` skill.
Do not open anything without explicit approval.
