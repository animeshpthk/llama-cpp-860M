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

## What counts as an accept (2026-12-14)

The numeric bars in a plan ("≥2 % e2e") are **speed bars**, and they exist to stop
us carrying risk for noise. They are the wrong currency for a patch that does not
buy speed at all. A patch may be accepted **below the speed bar** when all of the
following hold, and the reason is written down in the plan and the evidence:

1. it is **bit-exact** (`ppl --ub 1` identical, or the memcmp/equality check the
   change admits), so numerics cannot have moved;
2. it **strictly removes work** — fewer kernels, fewer bytes, or less memory — so
   the speed effect can be flat but cannot be a regression at any measured depth;
3. it **frees capacity that something else is waiting on**: GTT/VRAM headroom (a
   serving slot, a context length, a larger ubatch) or launch budget.

Why: once speed is capped the remaining levers are capacity and launches, and a
neutral patch that returns memory is a free win carried at the cost of one gate and
one rebase. The A1 case (2026-12-14) is the worked example: ~1.5 % speed, but it
stops reserving a whole-cache f16 K/V scratch that is **~0.9 serving slots at any
depth** (336 MB at 16K vs 360 MB/slot; 1.34 GB at 64K vs 1.44 GB/slot).

This is an **exception with conditions**, not a lower bar: a patch that merely
fails to win, without being bit-exact, without removing work, or without returning
capacity, is still a reject.

## Subagent execution (2026-12-12)

Roles may be executed by subagents, with one hard rule: **the GPU has exactly
one owner**, and that is the tester role, run alone.

| role | who | fan-out |
|---|---|---|
| planner | 2-3 subagents in parallel + one master planner | yes, see below |
| implementer | one subagent per *disjoint* file set, master integrates | rarely |
| reviewer | one subagent, fresh context, read-only | no |
| tester | one owner, never parallel | no |

### Model assignment (2026-12-14)

Roles do not all need the same model. Free chat models exist on the `opencode`
provider (`opencode/*-free`, 11 models, zero cost) and on `openrouter` (6 free),
and a GitHub Copilot subscription adds one subscription-routed model,
`github-copilot/auto`, with `efficiency`/`balance`/`intelligence` variants and no
per-token price. The local `llama.cpp` presets also appear as models — **never use
them during a measurement**, they run on the GPU we are measuring. Good enough for
**mechanical** work:

- **free model, fine**: transcribing `summary.tsv` into a BENCHMARKS row, doc edits
  and link audits, table generation, drafting a manifest/STACK line from an existing
  diff summary, re-formatting a results file.
- **default model, required**: HIP kernel work and rebases (implementer), reviews
  that must find a defect (reviewer), and the tester's measurement matrix — a
  mis-run measurement costs hours of GPU, which is dearer than a token.

Pass the model with `"opencode/<name>-free"` on the subagent call. If a free model
returns something structurally wrong (a table with invented numbers is the usual
failure), the work is redone on the default rather than patched up — the constraints
in this repo are numeric, not stylistic.

### Fan-out planning

Use it when the **target is open**, not when the mechanism is already narrowed:

- Each planner subagent gets the same self-contained evidence pack (file paths,
  numbers, constraints) and a different mandate, e.g.
  1. roofline/Amdahl: what is the largest deficit and is the arithmetic right;
  2. structure/rebase: which change is smallest under the rebase-first policy;
  3. risk/measurement: what could make the result unprovable, and what is the
     cheapest decisive test.
- Each returns a plan in the standard shape (target, change, mechanism, expected
  gain, matrix, accept criteria, risks, next-if-fail) and must state what it
  would need to be proven wrong.
- The **master planner** (the main context) merges, resolves contradictions,
  picks one, and writes the single `TUNING-PLAN-<iter>.md`. Parallel plans are
  inputs, never shipped artifacts.

Do **not** fan out when a profile already narrows the question to one
mechanism (e.g. "is the FA kernel latency- or issue-bound"). Three planners will
mostly restate the same evidence and the merge cost exceeds the benefit.

### Subagent contract

- The evidence pack must be self-contained: absolute paths, exact numbers, the
  policy constraints. Subagents start with fresh context and cannot see this
  conversation.
- Subagents are read-only except the implementer (code) and the tester
  (artifacts). No subagent touches the GPU unless it is the designated tester.
- A subagent returns a verdict plus artifact paths; it does not "fix" upstream
  state or re-plan on its own.
- The main context validates every returned artifact before it becomes evidence.

## Prior art first (2026-12-13)

Search before you build. The cheapest win in this project is usually someone
else's merged or open patch, and the expensive mistake is reimplementing it.

Sources, in order:

1. **Upstream open PRs and issues**:
   `gh pr list --repo ggml-org/llama.cpp --state open --search "<kernel keyword>"`
   and `gh search issues --repo ggml-org/llama.cpp "<keyword>"`. Read the diff,
   not just the title. If it is open and applies to our base, test it as an arm
   before writing code; if it is merged, check whether our base has it.
2. **`halo-box/strix-llama.cpp`** (gfx1151, same ISA family). Its README lists
   the carried work per area, and its PRs/commits carry measurements on this
   ISA. Useful: FA/attention, MMQ/MMVQ tile tables, GDN, MoE fusion, Vulkan
   RDNA3.5 fixes. Not useful: anything tuned to 40 CU, its larger register file
   or its bandwidth.
3. **Merged history** of our own tree: `git log --oneline -- <file>` and
   `git log --all --grep=<keyword>`.

Rules:

- The plan names the prior art and either adopts it or states, with a number,
  why ours is better. "Not invented here" is not a reason.
- An open PR that solves it means we **test that PR as an arm**; we do not open
  a competing PR.
- If we adopt it, carry it in `patches/series` with `pr:<n>` in the manifest and
  the author in the row, the same way as the others.
- Re-check at planning time, not after implementing. iter9 lost two days to an
  MMA sparse path (231 t/s) that PR #32741 beat (245 t/s) and was exact where
  ours was not.

## Planner (high effort)

Read, in order: `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`,
`results/vulkan-attribution*.txt`, `results/report.html`, and the latest
`TUNING-EVIDENCE-*` / `TUNING-VERDICT-*` if present.

Rank the ops by deficit against the correct roofline (compute vs bandwidth, not
raw TOPS). Write `results/TUNING-PLAN-<iter>.md` with:

- the target op and shape, and its current share / achieved / roofline;
- **prior art**: upstream PRs/issues and the RDNA3.5 forks that already do this,
  with links, and either a measured comparison or the reason it does not fit;
- the proposed change, with the files and the expected mechanism;
- the expected end-to-end gain and the confidence;
- the test matrix: 64K prefill, 128K, decode, KLD, `test-backend-ops`;
- the accept criteria: op-level gain, end-to-end direction, KLD at the control
  floor, tests pass, generic key (`uma`/CU/type);
- the risks and the next target if this fails.

Do not code, build or bench.

## Implementer (high effort)

Read the plan, `HANDOFF.md`, `docs/VK-TUNING-HANDOVER.md`. Work only in
`src/llama-tune4` (branch `vk/tune4`, based on `igpu` at tag `igpu-20261212`). Implement exactly the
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
# Every arm goes through bench/run.py (see bench/README.md), never ad-hoc.
BASE=/var/home/fine/llama-swap/bench/direct/src/llama-base/build/bin
TEST=/var/home/fine/llama-swap/bench/direct/src/llama-tunex/build/bin
bench/run.py b pair <iter> "$BASE/llama-bench" "$TEST/llama-bench" 16384
bench/run.py b pair <iter> "$BASE/llama-bench" "$TEST/llama-bench" 65536
bench/run.py k      <iter> "$BASE/llama-perplexity" "$TEST/llama-perplexity"
bench/run.py op     <iter> "$TEST/test-backend-ops" <OP> --case "<params>"
```

Rapid runs use 16K; add 64K/128K when the question needs depth.

After a passing run, update `BENCHMARKS.md` and the README headline with the new
number, its date, the tag/base and the flags (`AGENTS.md` rule 9). A benchmark
file that lags the code is treated as a failure, not as a follow-up. Throughput is `llama-bench`;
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
