---
name: pr-gate
description: Pre-PR gate for llama.cpp changes from the RDNA3.5 HIP/Vulkan bench repo. Use when a tuning change is ready to become an upstream PR, when re-checking master/competing PRs before opening, or when deciding whether evidence is still valid. Runs the target repo's own code-review skill on the committed tip, checks AGENTS.md, and only then allows opening.
---

# Pre-PR gate

Harness repo (rules, patches, docs): `/var/home/fine/gitclones/llama-cpp-860M`.
Measurement root (`BENCH_ROOT` in `.env`, sources/results/runs): `/var/home/fine/llama-swap/bench/direct`.
Rules: `AGENTS.md`, `bench/HANDOFF.md`, `bench/docs/TUNING-ROLES.md`; upstream `AGENTS.md`,
`CONTRIBUTING.md`, `.github/pull_request_template.md`,
`skills/code-review/SKILL.md`.

## 1. Freeze the base

- Record the exact master SHA the change is based on.
- `git ls-remote https://github.com/ggml-org/llama.cpp.git master`; if it moved,
  inspect `git log <base>..<new>` and
  `git diff --stat <base>..<new> -- <touched paths>`.
- If new commits touch the same files, rebase/port; if unrelated, keep the base
  and cite the SHA.
- File-level duplicate check: scan open PRs' changed files for the exact files
  (`gh pr list --json files`). A same-file open PR is a coordinate/rebase issue,
  not necessarily a reject.

## 2. Evidence must match the tip

- Re-run the benchmark and KLD on the committed tip if the base or the change
  moved. Do not quote numbers from a sibling commit.
- Use standard tools: `llama-bench` (`pp2048` at depth / `tg128`), `test-backend-ops`
  perf/test, `llama-perplexity --kl-divergence`.
- No custom harness in the headline. If llama-bench cannot load the model,
  explain why and use the server's own timings, labelled.
- Numerics: KLD at the same-binary control (mean ~0, max at control, top-p
  100%) for arithmetic-inert changes; see `bench/docs/TUNING-ROLES.md` for any
  pre-registered exception.

## 3. Run the repo's code-review skill

- Run `skills/code-review/SKILL.md` in self-review mode on the **committed tip**,
  fresh context, read-only.
- Fix every blocking and should-fix finding; rerun the skill.
- It is a hard gate. It caught the #33937 merge and killed the indexer tile PR
  whose gain vanished after the 1D `k_tile` rewrite.

## 4. AGENTS.md compliance

- Commit: `Assisted-by: <name>`; never `Co-authored-by:`.
- PR text: template sections; 2-sentence lead; details in `<details>`; no
  bold/headings/emoji inside; footer `_Written with <name>_`; AI usage
  disclosure filled truthfully.
- Code style: no unicode (`-`, `->`, `x`), no hard-wrapped comments, comments
  only where needed.
- One logical change; no unrelated files; no docs/results/notes in the PR.
- New contributor: at most one open PR (`gh pr list --author @me`).
- Ask the user before commit/push/PR; open only on explicit approval; tick
  "allow edits by maintainers".

## 5. Branch hygiene

- PR branch contains only the source + tests for the change.
- Test the committed tip, not a dirty worktree; rebuild after any source edit.
- Note any coordination (same-file PR, merge order, device classes) in
  "Additional information".

## Red flags to stop

- Evidence from a different commit, or no re-measure after a base move.
- Gain below the protocol resolution (1.5-2%) or inside the run spread.
- An unreviewed or unreviewable shader/op change.
- A same-file PR already open; port onto it or wait.
- Any request to post a PR/review/issue comment without explicit approval.
