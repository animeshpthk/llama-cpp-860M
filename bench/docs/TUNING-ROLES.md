# Tuning roles

Fresh role contexts, file handoff, one GPU owner. Loop:
**plan -> implement -> review -> test -> plan**; `scribe` runs closeout
bookkeeping when a stage/iteration closes. The orchestrator routes roles,
makes stage decisions, and keeps the checklist; it should not be the copy/commit
typist.

Artifacts (under `bench/results/`; raw runs under
`$BENCH_ROOT/results/runs/<tag>/`):

| artifact | owner | content |
|---|---|---|
| `TUNING-PLAN-<iter>.md` | planner | target, staged plan, change, test matrix, accept criteria, risks |
| the diff in the plan's worktree (default `$BENCH_SRC/llama-fork-dual`, iteration branch) | implementer | code + build + correctness |
| `TUNING-VERDICT-<iter>.md` | reviewer | accept / revise / reject with evidence |
| `TUNING-EVIDENCE-<iter>.md` + raw `summary.tsv`/logs | tester | raw A/B, KLD, tests, per-op |
| result docs + HANDOFF/HISTORY/published docs | scribe (on close) | bookkeeping from artifacts and the orchestrator's decision; no code/GPU/commits |
| `/tmp/opencode/iter<iter>/state.json` | `bench/tools/tuning_iter.py` | worktree/branch/paths/scoped reviewer agent for the iteration |

Only the tester touches the GPU, and the tester role is run as the `tester`
subagent (or one dedicated fresh context): the main context must not run the
approved measurement matrix itself. The tester runs `bench/run.py` and records;
the planner does the analysis. The reviewer writes **only** its one assigned
verdict file (`bench/results/TUNING-VERDICT-<iter>.md`) and edits nothing else;
its per-iteration agent is generated with edit permission exactly to that path.
The planner checks the verdict and the evidence. The worktrees and current
baseline are listed in `bench/HANDOFF.md` (`## Trees`).

## Lean orchestration (2026-12-20)

The main context is the **orchestrator**: it routes roles and makes stage
decisions, not the copy/commit typist. Keep orchestration overhead small:

1. **Prepare once.** `python3 bench/tools/tuning_iter.py prepare --iter N
   --item <checklist-id> --branch <branch>` creates the iteration worktree from
   `$BENCH_BASELINE` HEAD, writes
   `/tmp/opencode/iter<N>/state.json` (worktree, branch, plan/verdict/evidence
   paths), and generates `.opencode/agents/reviewer-iter<N>.md` from the
   read-only reviewer template with edit permission **exactly** for
   `bench/results/TUNING-VERDICT-iter<N>.md`. Spawn `reviewer-iter<N>` for
   review; do not use a wildcard verdict permission.
2. **Short artifact-referencing prompts.** Tell each role the iteration number
   and state/plan path (or worktree/plan path); the role reads `AGENTS.md`,
   `HANDOFF.md`, the plan, evidence and state itself. Do not paste command
   lists, matrices, or evidence packs into every prompt when they are already
   in the plan/state file.
3. **Let files carry handoffs.** Planner writes the plan and stages/stop rules;
   implementer leaves the diff in the worktree and reports build/static proof;
   reviewer writes the verdict file directly; tester writes evidence in the
   approved form. Between stages, the orchestrator only reads the compact
   verdict/evidence outcome, makes continue/stop/re-plan decisions, and updates
   checklist item status/notes with the checklist tools. Avoid rewriting
   HANDOFF/HISTORY/BENCHMARKS or committing each intermediate artifact; batch
   narrative docs at closeout.
4. **Delegate closeout bookkeeping.** On an iteration/stage close, pass the
   decision and artifact paths to the `scribe` subagent: it writes the result
   doc and updates `HANDOFF.md`, `HISTORY.md` and (only for accepted/shipped
   changes) published docs, runs doc/lint checks, and reports files changed.
   It does not edit code/patches/checklist/plan/verdict/evidence or commit. The
   orchestrator then updates the checklist (remove dropped item, activate next),
   runs `tuning_iter.py close --iter N` (removes worktree/branch/scoped
   reviewer after checking the diff is preserved), runs the repo checks, and
   makes one commit (or the acceptance commits the contract requires).
5. **Re-plan on evidence.** Stop/continue/re-rank decisions remain the
   orchestrator/planner's; the scribe records them after the fact. If a
   reviewer verdict is revise and the implementer fixes it, keep the same
   iteration/state; if target/hypothesis is wrong, close and plan the next
   item.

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

## What counts as an accept (2026-12-20)

Large isolated speed jumps are now scarce on this part, so a patch can be
accepted by any one of three paths. Quality, generic-code, and off-path rules
are unchanged on every path:

### 1. Speed bar (default)

A plan may set a speed bar (usually `≥2 % e2e`). It is cleared only when the
same-binary order-reversed paired result meets it and no measured guard cell
regresses beyond the plan's pre-registered noise bound.

### 2. Stackable micro-win (owner decision 2026-12-20)

Below a plan's speed bar, a patch may be accepted when **all** of the following
hold; the plan must pre-register the conditions and the evidence must verify
them:

1. **Quality unchanged:** bit-exact (`ppl --ub 1` identical, or the
   memcmp/equality check the change admits) or same-binary KLD/PPL at the
   control floor on a shape that exercises the changed path.
2. **Consistent wall-clock gain:** same-session order-reversed paired e2e
   (`A,B,B,A`) on the target headline shape (`pp2048` / `tg128` or the
   plan's headline) has **both directions positive** and a paired mean of
   **≥ 0.5 %**. If the gain is near 0.5 % or the paired spread is comparable,
   run a second order-reversed block and require the combined mean to hold
   ≥ 0.5 %; report every block, direction, mean, and spread. Traced
   throughput is never e2e evidence.
3. **Strictly less work in the changed path:** trace and/or source confirms
   fewer launches, fewer bytes/instructions, or a shorter critical path — not
   merely a noisy run, and not added work that happens to trade even.
4. **No measured regression beyond noise:** every measured guard cell
   (prefill, decode, server continuous as applicable; all tested depths) stays
   within its pre-registered paired noise bound, and never worse than **0.5 %**
   in the mean; no OOM or GTT/host-memory regression. No capacity return is
   required for this tier.
5. **Generic/default-off:** no model/layer/expert/shape hardcoding; unset/off
   path identical to today.
6. **Stack incrementally:** each patch is measured against the **current
   cumulative stack**, not an old baseline; interactions are rechecked when a
   patch lands. Gains are not assumed additive; published numbers are measured
   on the cumulative stack, and per-patch contributions are reported as paired
   incremental deltas.

Small exact work-removal wins are expected to accumulate until the next
bottleneck shifts. A patch that only adds instrumentation, trades equal wall
time for more work, or has direction/spread ambiguity is still a reject. Do
not leave a below-0.5 % patch carried on "it feels like less work" without the
trace proof and paired result.

### 3. Capacity exception (below speed bar, neutral speed)

A patch may be accepted **below the speed bar on neutral speed** when all of
the following hold, with the reason in the plan and evidence:

1. it is **bit-exact** (`ppl --ub 1` identical, or the memcmp/equality check the
   change admits), so numerics cannot have moved;
2. it **strictly removes work** — fewer kernels, fewer bytes, or less memory — so
   the speed effect can be flat but cannot be a regression at any measured depth;
3. it **frees capacity that something else is waiting on**: GTT/VRAM headroom (a
   serving slot, a context length, a larger ubatch) or launch budget.

Capacity claims must be measured, not projected: A1 (2026-12-14) was
originally cited here for a reserved whole-cache f16 K/V scratch, but 128K GTT
sampling refuted the all-layers figure and the saving fell below sampler noise;
the memory claim was withdrawn (`bench/results/FA-SPARSE-QUANT-KV-2026-12-14.md`).
A1 was carried on bit-exactness plus removed conversion work, not capacity.
The A1b/iter16 precedent (16K weaker pairing accepted on control-floor KLD +
identical PPL, trace-proven removed bytes/work, prefill no loss; see
`bench/results/TUNING-EVIDENCE-iter16.md`) now also fits path 2.

### 4. Deterministic work-removal (Path-2 amendment, owner 2026-12-20; iter35 precedent)

On this shared 65 W APU, sub-0.5 % per-patch wall-clock proof is not achievable
(iter35 Stage-1 observed +4.3 % monotonic drift at 64K). A patch may be
accepted on deterministic work removal when the plan pre-registers and the
evidence verifies all of:

1. **Quality unchanged:** bit-exact or same-binary control-floor quality at a
   shape that actually exercises the changed path; any digit/logit drift
   rejects. (`ppl --ub 1` or the plan's exactness check; KLD floor where
   applicable.)
2. **Strict deterministic work removal:** trace and/or static proof that the
   changed path removes real work — fewer launches/kernels, fewer bytes or
   instructions, or a shorter critical path — and that any added work (for
   example in-tile dequantisation) is strictly less than the removed work.
   Per-token counts and mechanism are accounted.
3. **Wall-clock non-regression (drift-aware):** same-session
   order-balanced/interleaved blocks; use the **bracketed block mean** as the
   only wall-clock statistic. A block mean **< −3.0 %** is a gross regression
   and rejects. **−3.0 % ≤ mean ≤ +3.0 %** is unresolved drift: it cannot
   reject, and is not acceptance evidence by itself. There is no per-patch
   ≥0.5 % paired-mean requirement. Optional sysfs/clock diagnostics and
   preconditioning are diagnostics, not gates. Positive gains above noise are
   recorded as observed (iter35 Qwen 64K +2.33 %), not assumed additive.
4. **Guards, generic code, off path, stack:** the same gross-regression rule
   (>−3.0 % block mean) applies to guards; no model/layer/expert/shape
   hardcoding; unset/off path identical to baseline; measured incrementally on
   the current cumulative stack; no capacity/memory claim unless measured.
5. **Cumulative e2e confirmation is deferred** until accumulated exact work
   removals exceed this APU's noise floor; a single small or unresolved
   wall-clock point is not a rejection basis and not a speed claim.

A plan using this path must state the deterministic work-removal proof, the
exactness shape, the drift-aware wall rule and the deferred cumulative
confirmation before implementation.

**Owner-approved reduced re-gate precedent (iter35, 2026-12-21).** For a
sparse-only change with exact dense-device proof — every dense gfx1152 device
ELF/disassembly/metadata/symbol identical (28/28 objects), `fattn.cu.o` device
code identical, and baseline `.hip_fatbin` an exact byte prefix with appended
bytes only from the new sparse TU — the owner may approve a reduced re-gate
matrix instead of a full fresh release matrix. A reduced re-gate still must
execute and pass: path-exercising same-binary exactness at ≥2 shapes/gates
(streaming decode PPL at the shapes that exercise the changed path), mechanism
trace16 at both gates, full op correctness tests at both gates plus targeted
new cases, null and relevant model KLD controls at both gates, the target
wall-clock bracket at its headline depth(s), invalid-env probes, and a dense
guard spot. Every waived cell (for example long dense 128K/same-binary, dense
F16, prefill guards, GTT) must be listed in the plan/evidence with the dense
device/fatbin proof as the reason. The waiver is invalid if any dense device
code, metadata, linkage layout, or gate0 dispatch changes, and it creates no
capacity claim. Any post-review one-line/no-op or scratch-path note from the
reviewer must be either resolved or recorded; no old-library/pre-fix numbers
may be treated as final evidence.

These are **paths with conditions**, not a lower quality bar: every condition
must be listed before the measurement and verified in the evidence.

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

## Staged plans and proof over speculation (2026-12-20)

Plans default to **multiple stages**. Distinguish the two jobs:

- **Exploration** (open bottleneck, unproven transfer, candidate mechanism
  unknown): the early stages are cheap probes that *prove or falsify* the lever
  before implementation — source/ISA/disassembly inspection, host-only timing,
  existing-kernel dispatch probes, op-level (`run.py op`) screens, single-shape
  traces or targeted ablations. A stage should name its question, the cheapest
  decisive experiment, exact commands/flags, approximate budget, and its
  stop/continue/re-rank rule. Do not implement a full kernel on speculation when
  a smaller probe can rule the idea out.
- **Drill-down** (prior art or profile already isolates one mechanism): stay
  narrow — one candidate, one cheap falsifier first, then the acceptance matrix.
  Do not fan out into variants.

For every plan state the **proof path**: the evidence already in hand, the
unknown, what observation distinguishes the proposed mechanism from the nearest
alternative, what would falsify it, and where a stage must stop and return to
the planner. Prefer measuring a small decisive thing over arguing about a large
uncertain thing. The plan's stages feed `TUNING-PLAN-<iter>.md`, and each stage
has its own pass/stop gate; only proceed to a build when the probe justifies it.

## Planner (high effort)

Read, in order: `AGENTS.md`, `bench/HANDOFF.md`, `CHECKLIST.md`,
`BENCHMARKS.md`, `bench/docs/METHOD.md`, `bench/docs/STACK.md`, the latest
`bench/results/TUNING-EVIDENCE-*` / `TUNING-VERDICT-*`, and the worktree's
source (`$BENCH_SRC/...`, paths in `.env`). Rank the ops by deficit against the
correct roofline (compute vs bandwidth, not raw TOPS). Write
`bench/results/TUNING-PLAN-<iter>.md` with:

- the target op and shape, and its current share / achieved / roofline;
- **prior art**: upstream PRs/issues and the RDNA3.5 forks that already do this,
  with links, and either a measured comparison or the reason it does not fit;
- a **staged plan**: exploration and/or drill-down stages per the section above,
  each with proof path, commands, budget, and stop/continue rules;
- the proposed change, with the files and the expected mechanism (or the
  probe-only diff for an exploration stage);
- the expected end-to-end gain and the confidence;
- the test matrix: shapes, depths, reps, interleaved arms, the KLD shape that
  actually exercises the path (see `bench/docs/METHOD.md`), `test-backend-ops`;
- the accept criteria: speed bar, stackable micro-win (>=0.5% path), and
  capacity exception conditions from `What counts as an accept` above, plus
  KLD/tests/generic requirements;
- the risks and what would prove the plan wrong, and the next target if it fails.

Do not code, build or bench.

## Implementer (high effort)

Read the plan, `AGENTS.md`, `bench/HANDOFF.md`, and the plan's prior-art links.
Work only in the worktree the plan names (default
`$BENCH_SRC/llama-fork-dual`, on an iteration branch based on the baseline in
`bench/HANDOFF.md` Trees; never commit on `main`). Implement exactly the plan, no
scope creep.

- Build with the canonical dual-backend configuration (`bench/build_igpu.sh` /
  `README.md`; run it inside the `steambox` container when HIP is needed; report
  the exact commands).
- Run correctness tests (`bench/run.py op ... --test --dev <dev>` for
  `test-backend-ops`, or the test target the plan names).
- Produce the diff and report the changed files, the build rc, the test rc, and
  the binary path.
- Do not benchmark, do not run the KLD, do not interpret the numbers. Throughput
  comes from `llama-bench` via the tester; `llama-server` is a startup smoke
  only (multi-stream serving is a `bench/run.py server` measurement).

## Reviewer (high effort)

Read the plan, the diff, `AGENTS.md`, `bench/HANDOFF.md`, and
`bench/docs/TUNING-ROLES.md`. Check:

1. The change matches the plan and is generic, not a model-shape hack.
2. Bounds, synchronization/barriers, specialization constants, the new pipeline.
3. The arithmetic is unchanged or the plan states the numerical risk.
4. The test coverage is adequate for the changed shape.
5. The accept criteria are measurable, include the project's rules (speed bar
   or the pre-registered exception conditions from `What counts as an accept`),
   and the test matrix is sufficient.
6. The next target in the plan is the largest deficit, not the easiest op.
7. Staged plans: each stage has a proof path, a cheapest decisive experiment,
   explicit stop/continue criteria, and a budget; exploration does not jump to
   a production patch without proving the lever.

Write the complete verdict to your **one assigned verdict file**
(`bench/results/TUNING-VERDICT-<iter>.md`; the generated per-iteration
`reviewer-iter<N>` agent's permission allows edit only to that exact path and
nothing else): accept / revise / reject, each issue with the evidence, and the
next target. Do not code or bench.

## Scribe (closeout bookkeeping)

When an iteration or stage closes, the `scribe` subagent (fresh context, no
GPU, no code) receives the orchestrator's decision and artifact paths, writes
the result doc, updates `bench/HANDOFF.md`, `bench/docs/HISTORY.md` and (only
if the decision says accepted/shipped) `BENCHMARKS.md`/`README.md`/`STACK.md`,
runs the allowed doc checks, and returns files changed + check output. It does
not edit code/patches/checklist/plan/verdict/evidence or commit; the
orchestrator updates the checklist and commits.

## Tester (reasoning off/low)

The tester is the only GPU owner; the main context must not run the approved
matrix itself. Spawn the `tester` subagent with the plan's matrix (TAG, BIN(s),
shapes, depths, reps, KLD shape, env arms). Do not change code, do not analyse,
do not interpret. Use the lowest reasoning variant / a prompt that forbids
analysis. Run exactly the approved arms through `bench/run.py`:

```bash
BIN="$BENCH_SRC/llama-fork-dual/build/bin"
UP="$BENCH_SRC/llama-upstream-dual/build/bin"
bench/run.py b abs  <tag> "$BIN/llama-bench" <depth> --pp 0 --tg 128 --dev ROCm0 --reps 5 --env ...
bench/run.py b pair <tag> "$BIN/llama-bench" "$UP/llama-bench" <depth>
bench/run.py op     <tag> "$BIN/test-backend-ops" <OP> --case "<params>"
bench/run.py k      <tag> "$BIN/llama-perplexity" "$BIN/llama-perplexity" --env-base ... --env-test ...
bench/run.py ppl    <tag> "$BIN/llama-perplexity" --ctx 12288 --ub 1 --chunks 1
bench/run.py p      <tag> "$BIN/llama-bench" <depth> --tg 128          # traces <= 16K only
```

Before starting verify `pgrep -af
"[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"`
is empty and `tuned-adm active` says `gpu-first` (with
`/sys/firmware/acpi/platform_profile` = `performance`). `run.py` enforces
`MemoryMax=27G` (`systemd-run --user --scope`), the package-busy guard, and the
16K trace cap; never set `BENCH_ALLOW_BUSY`, and do not run builds or other
CPU-heavy work beside a measurement. If the daemon is down, report it and do not
silently run under a different profile.

KLD/PPL shape rules: routine KLD is `-c 512 --chunks 4`; a change gated on
`n_tokens >= 256` needs `--chunks 1 --ub 512`; decode-only needs
`bench/run.py ppl --ub 1 --ctx 12288 --chunks 1`. Full-vocab logits reserve
`n_ctx * n_vocab * 4` when `num_batches > 1` (11.4 GiB at 12,288; about half is
written); the practical `ppl --ub 1` ceiling is 12K and 16K OOMs. Forced sparse
prefill KLD uses `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096 --chunks 1` on
both arms and is labelled a forced numerics gate.

Return raw evidence only: commands, rows (`summary.tsv`), log paths, exit
status, binary sha, sclk. Do not recommend a verdict or edit `BENCHMARKS.md`;
the planner updates published numbers and `README.md` after acceptance (AGENTS
rule 9). If a run fails or a precondition is broken, report it and stop; a bad
binary goes back to the implementer, a bad precondition/under-specified plan
goes back to the planner.
