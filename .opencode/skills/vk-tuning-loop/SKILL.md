---
name: vk-tuning-loop
description: Orchestrate the four-role plan/implement/review/test loop for llama.cpp Vulkan kernel tuning on the RDNA3.5 bench repo (Qwen4, gfx1152). Use when starting, resuming or re-planning a tuning iteration, or when choosing the next kernel target.
---

# Vulkan tuning loop (plan -> implement -> review -> test)

Harness repo (rules, patches, docs): `/var/home/fine/gitclones/llama-cpp-860M`.
Measurement root (`BENCH_ROOT` in `.env`, sources/results/runs): `/var/home/fine/llama-swap/bench/direct`.
Read first: `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`.
Contract: `docs/TUNING-ROLES.md` (roles, artifacts, transitions, pre-PR gate).

## Roles

| role | effort | reads | writes | does |
|---|---|---|---|---|
| planner | high | handover, attribution, source | `results/TUNING-PLAN-<iter>.md` | target, model, change, test matrix, accept criteria |
| implementer | high | plan, handover | diff + build + correctness | code only; no benchmark/KLD |
| reviewer | high | plan, diff, evidence | `results/TUNING-VERDICT-<iter>.md` | checklists; accept/revise/reject |
| tester | low | plan only for TEST_BIN/TAG/DEEP/OP | `results/TUNING-EVIDENCE-<iter>.md` | run the scripted runbook; no analysis |

Only the tester touches the GPU. Never run a bench while another GPU process or
the tester is active.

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

## Spawning

- `subagent` with `agent: "general"`.
- Planner/implementer/reviewer: high variant. Tester: lowest variant (`#low`) and
  the prompt forbids analysis.
- Restate the constraints in every prompt: stock config only
  (`platform_profile=balanced`, `dpm=auto`), no model-shape hardcoding, one GPU
  owner, upstream `llama-perplexity --kl-divergence` is the only quality gate,
  no PRs/comments without explicit user approval.
- File handoff; fresh contexts; the artifacts are the interface.

## Tester runbook

```
BASE_BIN=src/llama-keeper-f7/build-keeper/bin/llama-server \
TEST_BIN=src/llama-vk-tune/build/bin/llama-server \
TAG=iterN DEEP=1 OP=<op> bash run_tuning_evidence.sh
```

The script refuses a non-stock profile, a busy port 18080, or another bench
process. It writes `results/TUNING-EVIDENCE-<tag>.md` and the raw log. The tester
reports exit codes and paths only.

## Evidence rules

- Rank by the correct roofline (compute vs bandwidth), not raw TOPS.
- The last `GGML_VK_PERF_LOGGER` block is the final health step, not prefill;
  `parse_vk_perf.py` handles this.
- The isolated harness over-predicts; the server/profile is the arbiter.
- Prefill = the server's `prompt_per_second` / `llama-bench pp512`, never TTFT.
- KLD must match the same-binary control (mean 0, max at the control max,
  top-p 100%). The re-batching floor is a reject for arithmetic-inert changes.
- Re-measure whenever the base or the op's code changes; do not reuse stale
  numbers (see #33937).

## Llama-bench on Qwen4 (avoid the OOM)

The model is a two-part GGUF (`split.count=2`). Name the parts
`Qwen4-35B-A3B-UD-IQ4_XS-0000N-of-00002.gguf`, symlink them into a temp dir, and
run with `-lzm on`; wrap every run in
`systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0` so a bad load
kills the bench, not the session. Without `-lzm` the PLE loads resident and
OOMs the session. See `HANDOFF.md` for the exact command.

## Pre-PR

When an iteration is ready to become an upstream PR, run the `vk-pr-gate` skill.
Do not open anything without explicit approval.
