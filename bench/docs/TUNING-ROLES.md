# Tuning roles

Four fresh contexts, file handoff, one GPU owner. Loop:
**plan -> implement -> review -> test -> plan**.

Artifacts (in `results/`):

| artifact | owner | content |
|---|---|---|
| `TUNING-PLAN-<iter>.md` | planner | target, change, test matrix, accept criteria, risks |
| the diff in `src/llama-vk-tune` | implementer | code + build + correctness |
| `TUNING-VERDICT-<iter>.md` | reviewer | accept / revise / reject with evidence |
| `TUNING-EVIDENCE-<iter>.md` + `tuning-evidence-<iter>.log` | tester | raw A/B, KLD, tests, per-op |

Only the tester touches the GPU. The tester runs a script and records; the
planner does the analysis. The reviewer checks the plan and the diff; the
planner checks the verdict and the evidence.

## Pre-PR gate: code-review skill

Before opening any PR, run the target repository's own
`skills/code-review/SKILL.md` against the **committed tip** of the PR branch,
with the evidence measured on that same tip. It is a hard gate:

- run it in self-review mode, fresh context, read-only;
- fix every blocking and should-fix finding and rerun the skill;
- the PR body may only cite evidence from the tip that was reviewed;
- do not open while a same-file PR is in flight; port onto it first.

This gate caught the #33937 merge and stopped the LIGHTNING_INDEXER tile PR,
whose gain vanished after #33937's 1D k_tile. Never skip it.

## Loop transitions

The loop is a state machine, not a one-way chain:

- **plan -> implement.** The plan is a hypothesis plus a test contract.
- **implement -> plan** (not forward) when the work invalidates the plan: the
  measurement contradicts the hypothesis, the mechanism cannot be built as
  specified, the fix requires changing shapes/arith the plan did not cover, or
  the remaining win is below the protocol's resolution. The implementer stops,
  reports the snag, and does not improvise a new direction.
- **implement -> review.** Only a built, correctness-tested diff goes forward.
- **review -> test** on **accept**. This is the only path to the GPU.
- **review -> implement** on **revise**: the plan is sound, the diff is not.
- **review -> plan** on **reject**: the hypothesis, target ranking or accept
  criteria are wrong, so a better plan is needed before more code.
- **test -> plan** always. The tester reports raw evidence and stops; the
  planner interprets it and decides the next target (including "no change,
  re-rank").

Never skip a state to save time: testing an unaccepted diff wastes the one GPU
owner, and implementing a plan the reviewer would reject wastes the next round.

## Planner (high effort)

Read, in order: `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`,
`results/vulkan-attribution*.txt`, `results/report.html`, and the latest
`TUNING-EVIDENCE-*` / `TUNING-VERDICT-*` if present.

Rank the ops by deficit against the correct roofline (compute vs bandwidth, not
raw TOPS). Write `results/TUNING-PLAN-<iter>.md` with:

- the target op and shape, and its current share / achieved / roofline;
- the proposed change, with the files and the expected mechanism;
- the expected end-to-end gain and the confidence;
- the test matrix: 64K prefill, 128K, decode, KLD, `test-backend-ops`;
- the accept criteria: op-level gain, end-to-end direction, KLD at the control
  floor, tests pass, generic key (`uma`/CU/type);
- the risks and the next target if this fails.

Do not code, build or bench.

## Implementer (high effort)

Read the plan, `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`. Work only in
`src/llama-tune4` (branch `vk/tune4`, based on `igpu`). Implement exactly the
plan, no scope creep.

- Build with the flags in the handover:
  `llama-bench llama-server llama-perplexity test-backend-ops`.
- Run `test-backend-ops test -o <op>` for correctness.
- Produce the diff and report the changed files, the build rc, the test rc, and
  the binary path.
- Do not benchmark, do not run the KLD, do not interpret the numbers. Throughput
  comes from `llama-bench`; `llama-server` is a startup smoke only.

## Reviewer (high effort)

Read the plan, the diff, `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`. Check:

1. The change matches the plan and is generic, not a model-shape hack.
2. Bounds, synchronization/barriers, specialization constants, the new pipeline.
3. The arithmetic is unchanged or the plan states the numerical risk.
4. The test coverage is adequate for the changed shape.
5. The accept criteria are measurable and the test matrix is sufficient.
6. The next target in the plan is the largest deficit, not the easiest op.

Write `results/TUNING-VERDICT-<iter>.md` with accept / revise / reject, each
issue with the evidence, and the next target. Do not code or bench.

## Tester (reasoning off/low)

Read the plan only for `TEST_BIN`, `TAG`, `DEEP`, `OP`. Do not change code,
do not analyse, do not interpret. Spawn this role with the lowest reasoning
variant the provider offers (`#low` on the current provider); the prompt must
also forbid analysis, because a low variant can still reason. Run exactly:

```bash
BASE_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-igpu/build/bin/llama-server \
TEST_BIN=/var/home/fine/llama-swap/bench/direct/src/llama-tune4/build/bin/llama-server \
TAG=<iter> [DEEP=1] [OP=FLASH_ATTN_EXT] \
bash /var/home/fine/llama-swap/bench/direct/run_tuning_evidence.sh
```

Rapid runs use 8K/16K; `DEEP=1` adds 64K/128K. Throughput is `llama-bench`;
KLD/PPL is `llama-perplexity`; `llama-server` is only the startup smoke.

KLD context cap: full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32
bytes. On this host/model the practical cap is ~4K; 16K needs 15.2 GiB and OOMs
with the 19 GiB backbone. The sparse gate needs 12,306 KV at the default ratio,
so 512/4K/8K do not fire it: the production 16K sparse path is covered by PPL
equality plus the sparse `FLASH_ATTN_EXT` cases. For a forced sparse KLD, run
`--ctx 4096 --chunks 1` with `GGML_VK_FA_SPARSE_PREFILL_RATIO=1` on both arms;
label it a forced numerics gate. q8_0 should be control-level; q4_1/q5_1 may
differ by 1 ulp.

The script refuses to run unless the platform profile is `balanced` and the GPU
DPM is `auto`, and refuses if a server is already on port 18080. It writes
`results/TUNING-EVIDENCE-<iter>.md` and the log. Report the exit status and the
artifact paths. If it aborts, report the abort and do not fix anything: a
missing/broken binary goes back to the implementer, a bad precondition or an
under-specified plan goes back to the planner.
