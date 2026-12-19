# AGENTS.md

Instructions for anyone (human or agent) working in this repository.

## What this repo is

A **benchmark-first** fork of llama.cpp for RDNA3.5 integrated GPUs, developed on
an AMD Radeon 860M (gfx1152, Krackan Point):

- 8 CUs (4 WGPs), 2 SIMD/CU, wave32 native, RADV reports subgroup 64
- UMA, 22.35 GiB GTT shared with the host, `uma: 1`, no fp4; **bf16 is
  supported** (`v_dot2_f32_bf16`), but the bf16 *matvec* path converts to f32
  (`HARDWARE-gfx1152.md`)
- int8 dot product yes, FP16 dot2 yes, KHR_coopmat (coopmat1) yes, coopmat2 no

It is not a distribution. It is a patch staging ground + a reproducible harness.

## Read first

`bench/HANDOFF.md` (current state + compaction block), `CHECKLIST.md`
(**scratchpad** of open work only - delete an item when it is done; durable facts
belong in `bench/docs/HISTORY.md`/`bench/HANDOFF.md`/`BENCHMARKS.md`/`AGENTS.md`),
`BENCHMARKS.md` (numbers), `bench/docs/METHOD.md` (stable method),
`bench/docs/TUNING-ROLES.md` (loop contract). **Checklist rule:** keep it
atomized — one deliverable per item, short notes, split multi-step work, and
put facts/numbers in HANDOFF/results docs; use expandable details in the
rendered list for longer context.

## Docs: one purpose each

Every markdown file owns exactly one kind of content. If a fact has no owner in
this table, the topic needs a document or the fact belongs in `HISTORY.md` - it
must never be parked "somewhere so we do not lose it".

| file | owns | must not hold |
|---|---|---|
| `README.md` | what the fork is, build/run quickstart, pointers | numbers, plans, state |
| `AGENTS.md` | rules: language, measurements, gates, roles pointer | state, plans, numbers |
| `CHECKLIST.md` | open work in priority order (scratchpad) | completed items, decisions, numbers |
| `BENCHMARKS.md` | published numbers + how each was measured | plans, pending work |
| `bench/HANDOFF.md` | live state + the compaction block | plans (CHECKLIST), history (HISTORY) |
| `bench/README.md` | harness usage: commands, flags, runtime modes, outputs | protocol, state, numbers |
| `bench/host/README.md` | host/OS configuration the published numbers assume | device facts, numbers |
| `bench/docs/METHOD.md` | measurement protocol: shapes, pairing, KLD cap, traps | command reference (bench/README), state |
| `bench/docs/TUNING-ROLES.md` | planner/implementer/reviewer/tester contract | state |
| `bench/docs/RELEASE-igpu.md` | release policy, tag contract, rebase rules | numbers |
| `bench/docs/HISTORY.md` | append-only record of what happened | anything live |
| `bench/docs/UPSTREAMED.md` | what of ours has landed upstream: merged PRs, merge commits, our role, and the numbers a merge invalidates | plans, state, per-patch mechanism (STACK) |
| `bench/docs/STACK.md` | what this fork changes vs upstream: per patch source, mechanism, env gate, measured effect, numeric status, upstream PR/status | full tables (BENCHMARKS), plans, state |
| `bench/docs/{HARDWARE-gfx1152,ROOFLINE,PROFILING,HIP-RESOURCES}.md` | device and method references | state, plans |
| `bench/results/*.md` | one question = one file: evidence and a verdict (or an explicitly marked probe/raw record) | cross-cutting plans, "current iteration" indexes |
| `bench/charts/README.md` | chart renderer usage, style rules, offline/uv note | numbers, state |

## Conventions that keep docs consistent

- **Paths:** repo docs use repo-root-relative paths (`bench/HANDOFF.md`,
  `bench/docs/METHOD.md`, `bench/results/...`). Machine paths come from `.env`:
  use `$BENCH_ROOT` for results/runs/logs and `$BENCH_SRC` for source worktrees;
  do not invent repo-relative `src/...` paths.
- **Patch numbering:** a patch's number is its position in `patches/series`
  (1-based), matching `patches/manifest.tsv` and `STACK.md`; merged patches live
  only in `bench/docs/UPSTREAMED.md`. A patch list/count in prose must match
  `patches/series` and `patches/manifest.tsv`.
- **Doc drift:** run `python3 bench/tools/check_docs.py` after editing
  `README.md`, `BENCHMARKS.md`, `STACK.md` or the patch list; it checks the
  README headline/tables against `BENCHMARKS.md` and the payload list against
  `patches/series` + `patches/manifest.tsv`.
- **One guard/profile:** every published measurement uses the `gpu-first` TuneD
  profile (`platform_profile=performance`, 65 W ceiling, CPU boost capped at
  3.5 GHz) and `MemoryMax=27G` (`systemd-run --user --scope`). `bench/host/README.md`
  owns the setup; do not restate a different number.
- **Charts:** one single-panel chart per metric with all four series (ours and
  upstream on HIP and Vulkan), seaborn theme + Okabe-Ito palette, 95 % CI error
  bars on the main curves (no separate CI chart), both axes starting at 0, and a
  linear depth axis in tokens. The renderer and its `--suffix` cache-bust knob
  live in `bench/charts/plot_depth.py`; `bench/charts/README.md` owns the
  workflow.
- **Vision tool:** never call `vision_describe_image` (denied in project and
  global opencode configs); inspect images with native vision via `read`.
- **Tester role:** the approved GPU measurement matrix is run by the `tester`
  subagent alone (the only GPU owner), through `bench/run.py`; the main context
  does not run the matrix itself.

## Language

**Python over bash.** Anything past a handful of lines is a Python script
(`bench/run.py` for measurement, `bench/tools/*.py` for analysis), runnable with
`uv run` and, when it grows dependencies, a PEP 723 inline block at the top. Bash
survives only for (a) thin release gates that already work
(`igpu_update.sh`, `sync_upstream.sh`, `build_igpu.sh`) and (b)
container-side glue that must run where `/opt/rocm` lives. Convert a shell
script when you next touch it rather than rewriting it for its own sake. Two harness bugs came from shell argument
handling (a `pkill` matching its own command line, a nested heredoc); that is the
reason for the rule.

- **Lint is part of the change:** `uvx ruff check bench` and `uvx ruff format
  bench` must pass (config in `pyproject.toml`) before committing Python.
- **Machine paths live in `.env`** (gitignored, template `.env.example`), read
  through `bench/benv.py`. Never hardcode a model, worktree or container path in a
  script; an exported variable of the same name overrides the file.

## Measurements: no throwaway scripts

Do **not** invent a benchmark script per question. That is how we ended up with
50 archived one-off drivers and numbers nobody could reproduce.

- If a measurement is needed more than once, or is a deliverable, it becomes a
  named entry in `bench/`: a subcommand of `bench/run.py` when it is a variant of
  an existing kind (`b`/`suite`/`p`/`op`/`k`/`ppl`/`logits`/`server`/`bundle`),
  otherwise a new script there.
- Every such script carries a header docstring saying what it measures, when to
  use it, what it is not for, and a usage example.
- Every published number says which script and which arguments produced it.
  `BENCHMARKS.md` rows name their `run.py` command; result docs name the driver
  and its env.
- Ad-hoc commands are for exploration only and never become evidence: re-run
  through the canonical entry point before quoting a number.
- Nothing is kept "just in case": retired scripts and superseded docs are
  **deleted**, not archived. Git history is the archive - recover a file with
  `git log --diff-filter=D --name-only`, then `git show <sha>^:<path>`.

## Non-negotiable rules

1. **Quality gate first — use the upstream tool.** Any patch that changes
   numerics is measured with **`llama-perplexity --kl-divergence`**
   (`bench/tools/kld_gate.py`, or `bench/run.py k`). Save the reference logits
   once per base build, then compare any build against them:

   ```bash
   llama-perplexity -m base.gguf -f corpus.txt -c 512 --chunks 4 \
     --save-all-logits base.kld
   llama-perplexity -m model.gguf -f corpus.txt -c 512 --chunks 4 \
     --kl-divergence --kl-divergence-base base.kld
   ```

   Keep `-c`, `--chunks` and the corpus identical between the two runs. This is
   full-vocab, reports mean/median/99.9/max and top-p agreement, and is the
   metric llama.cpp's quant PRs use.
   The gate is "matches the same-binary control": **mean KLD 0.000000, max
   ~4.3e-5, top-p 100 %**. Its resolution is **0.0114 mean KLD / 2.5 % top-p**
   (measured by re-batching `-ub` 128 vs 512), so a difference inside that is not
   a difference. Hold every config axis fixed, **including the KV quant** — never
   gate a q4_0 arm against a q8_0 reference.
   - **Pick the shape that exercises the change.** `-c 512 --chunks 4` is blind to
     chunked GDN (`n_tokens >= 256`) and to decode-only kernels (`n_tokens == 1`),
     and the sparse path needs a forced gate at 4K. The context cap, the per-path
     shapes and the `-ub 512` perplexity cap live in `bench/docs/METHOD.md` §KLD
     gate — that is the reference; this is the rule.
   - **The custom KLD harness is gone** (2026-12-13). `bench/tools/kld_gate.py` or
     `run.py k` is the only runner; the old top-k path charged ~20.7 nats per
     top-20 boundary swap. Do not reinstate it.
   - A PR claiming a quality *improvement* still needs a scheduled deep-test
     session; the routine gate only establishes non-regression.
   - Corpus: `bench/results/corpus-large.txt` (never trained on), recorded seed,
     the same sample on both arms. CI can only build — a lavapipe tiny-model run
     is a smoke test, not the gate.
2. **No `--fit` on ROCm here.** The serving profiles pass `-ot`
   (`tensor_buft_overrides`), which makes fit abort and fall back to no
   adjustment. Size `-c` explicitly and read sysfs GTT (`mem_info_gtt_used`)
   for headroom; `hipMemGetInfo` runs optimistic vs sysfs under load (evidence
   `bench/results/LLAMA-SWAP-FIT-2026-12-15.md`).
3. **Prefill metric is not TTFT.** `prompt_per_second` excludes tokenization,
   queueing, HTTP and checkpoint restore. Say "prefill", not "TTFT".
   **Headline shape is `pp2048`** at depth, with `tg128` for decode. `pp512`
   spreads the fixed per-prefill cost over a quarter of the tokens and
   over-reports the amortized rate; do not publish it as the headline.
4. **Same-batch comparisons only.** Thermal drift is ±2–3%; A/Bs must be
   interleaved or run back-to-back, and include a same-binary control arm.
   **The one-owner rule covers the whole power package, not just the GPU.** The
   CPU cores and the CUs share a 65 W budget here, so no build, quantizer,
   compressor or other CPU-heavy job may run while a measurement is active:
   `bench/run.py` refuses to start if it sees `ninja`, `cc1plus`, `hipcc`,
   `llama-quantize`, `xz`/`zstd` and friends (override `BENCH_ALLOW_BUSY=1` only
   when the interference is intentional). Unexplained 2–4 % swings in the
   2026-12-14 E4 session were exactly this: a build ran inside the window.
5. **Every patch needs a manifest entry** in `patches/manifest.tsv` with an
   upstream PR/issue ref or `no-pr` plus a one-line justification in the note
   column; the full story goes to `bench/docs/HISTORY.md`.
6. **Do not commit model files, GGUF, or binaries.**
7. **Do not commit PR or issue drafts.** Keep them in the working
   directory, not in the repo's `bench/docs/`.
8. **Prior art before implementation.** Before writing a new kernel or
   mechanism, search for an existing one: open upstream PRs and issues
   (`gh pr list --search`, `gh search issues`), the RDNA3.5 forks
   (`halo-box/strix-llama.cpp` and its PRs), and the merged history
   (`git log`). Put the links and a measured comparison in the plan. If a
   better implementation exists, port or reuse it; a homegrown version has to
   beat it by a measured margin to be worth carrying.
   - **Measured 2026-12-13 (iter9):** our homegrown sparse-MMA enablement got
     231 t/s at 64K; IMbackK's open PR #32741 got 245 t/s and was numerically
     exact where ours was not. Two days of our implementation were discarded
     because the prior-art check ran after the implementation, not before.
   - **"Already merged" is a claim to verify, not a fact** (2026-12-14, iter14):
     a plan asserted that #31234's q4_0/q8_0 tile loader was in our base, so the
     change would be ~100 lines; `git merge-base --is-ancestor fe1563f36
     fb7c8e979` says it is **not** (base `d6affb538` is one day older), and the
     diff became 5 files +248/−31 plus 8 generated TUs. Before citing a merged
     commit as present, run that check **in the worktree you will patch**; a
     document, a `CMakeCache` list or an upstream `git log` is not evidence.
9. **Benchmarks are part of the deliverable.** After any accepted change or tag,
   update `BENCHMARKS.md` and the headline table in `README.md` in the same
   session: number, date, tag/base, flags. A stale row is a bug, not a TODO.

10. **Upstream PR/issue numbers belong in docs, not in commit messages.**
    GitHub backlinks `#<n>` from commit messages into the PR/issue timeline, so a
    local commit that merely mentions someone's PR shows up as a cross-reference
    on their thread. Reference upstream work in a document instead, and write it
    plainly as `#<n>` — the one doc that tracks our own merges is
    `bench/docs/UPSTREAMED.md`. Same reasoning for `@user`: never mention a
    maintainer from this repo's history.

11. **Memory saved counts when it is not small.** A change that is bit-exact,
    strictly removes work, and returns **≥100 MB** of GTT/VRAM is worth carrying
    even when its speed effect is below the bar: it is a slot, a context step, or
    an ubatch at a pool where all three are scarce. Below 100 MB it is a rounding
    error and the speed evidence has to stand on its own.

## Layout

```
bench/run.py      THE measurement entry point (b/suite/p/op/k/ppl/logits/server/bundle)
bench/tools/      trace_bins.py and other analysis
bench/charts/     uv project for BENCHMARKS.md depth charts (matplotlib/seaborn)
bench/docs/       METHOD, TUNING-ROLES, RELEASE-igpu, HISTORY, device references
bench/results/    one markdown file per question (evidence + verdict)
patches/          format-patch series + manifest.tsv
build-igpu/       gitignored build output of bench/build_igpu.sh (live)
.opencode/        project-local agent setup: skills (llama-bench-workflow, tuning-loop, pr-gate)
                  and the loop agents planner / implementer / reviewer / tester
```

## Build

Two canonical configurations — Vulkan for the target, ROCm/HIP inside the
`steambox` container — with the exact cmake lines in `README.md`. Do not invent a
third.

## Benchmark a change

Everything goes through `bench/run.py`; commands, flags and outputs are in
`bench/README.md`. `b abs|pair` for single numbers, `suite` for the matrix, `p`
for traces (≤ 16K), `op` for one kernel, `k`/`ppl`/`logits` for quality, and
`server` for multi-stream serving. The legacy server-driven scripts
(`prefill_ab.py`, `decode_bench.py`, `kv_kld.py`) are documented as such — do
not build new evidence on them. The `tester` subagent is the only GPU owner for
an approved plan's matrix.

## Optional cheap checks (not gates)

- **NIAH / passkey** (`quality_tasks.py --only niah --scale lite`): 4 probes per
  KV (2×8K, 1×32K, 1×64K) ≈ **9–10 min per KV** including load; q8+q4 ≈ 20 min.
  `--scale full` adds positions and a 128K probe: ≈ 23 min per KV without 128K,
  ≈ 35 min with it.

## Adding a patch

1. Diff into `patches/`, one line into `patches/manifest.tsv` (upstream PR ref, or
   `no-pr` plus a one-line reason), and the filename into `patches/series`.
2. Commit on a worktree branch — never on `main`.
3. Bench it with a same-binary control, and run the KLD gate at the same KV.
4. It ships when it wins and the gate is at or below the re-batching floor;
   `igpu` is then rebuilt from the series by `bench/igpu_update.sh`
   (`bench/docs/RELEASE-igpu.md`).

## Upstream first

The point of this repo is to get changes into llama.cpp, not to outlive them.
`bench/sync_upstream.sh` reports merged/changed/missing PRs. When a patch merges,
delete it from the manifest and rebase. Rebase weekly, not daily.
