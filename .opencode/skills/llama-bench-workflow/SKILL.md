---
name: llama-bench workflow
description: Use for any change, measurement, release, or tuning iteration in the RDNA3.5 llama.cpp bench repo. Enforces prior-art-first, the four-role loop, the run.py-only measurement standard, the host memory caps, and the KLD shape that actually exercises the changed path.
---

# llama-bench workflow

This repo is a benchmark-first fork. The rules live in `AGENTS.md`; the loop
contract in `bench/docs/TUNING-ROLES.md`; the measurement protocol in
`bench/docs/METHOD.md`; the live state in `bench/HANDOFF.md`. This skill is the
checklist that keeps an agent from improvising around them.

## 1. Read first (in this order)

`AGENTS.md`, `bench/HANDOFF.md`, `CHECKLIST.md`, `BENCHMARKS.md`,
`bench/docs/METHOD.md`, `bench/docs/TUNING-ROLES.md`. Machine paths come from
`.env` via `bench/benv.py` (`BENCH_ROOT`, `BENCH_SRC`, `BENCH_MODEL`); never
hardcode them.

## 2. Prior art before any design

Do this *before* writing code, not after:

```sh
gh pr list --repo ggml-org/llama.cpp --state open --search "<keyword>"
gh search issues --repo ggml-org/llama.cpp "<keyword>"
git -C "$BENCH_SRC/llama-fork-dual" log upstream/master --oneline --grep="<keyword>"
```

Then `halo-box/strix-llama.cpp` (gfx1151, same ISA family) and its PRs. Read the
diff, not the title. If a better implementation exists, port or test it as an
arm; a homegrown version must beat it by a measured margin. Put the links and a
measured comparison in the plan. (iter9 lost two days to skipping this.)

## 3. The loop (do not skip a state)

1. **Plan**: write `bench/results/TUNING-PLAN-<iter>.md` with target,
   prior art, **staged proof plan**, change/mechanism (or probe-only diff),
   expected gain, matrix, accept criteria, risks, and what would prove it
   wrong. Default to multiple stages: exploration gets cheap decisive probes
   with explicit stop/continue rules and a budget before any full build;
   drill-down stays one mechanism with a cheap falsifier first. Make the proof
   path explicit (source/ISA/disasm/counter/op/trace evidence that confirms or
   falsifies the mechanism) instead of speculating. Use the `planner` subagent(s).
2. **Implement**: one `implementer` subagent per disjoint file set; env-gated
   (`GGML_CUDA_FUSE_<name>` / `GGML_GDN_CHUNK` style), lint, build, correctness
   only. No benchmarks, no KLD.
3. **Review**: prepare the iteration with `bench/tools/tuning_iter.py prepare`
   (worktree, `/tmp/opencode/iter<N>/state.json`, scoped reviewer agent), and
   spawn a fresh-context `reviewer-iter<N>` whose only write permission is
   `bench/results/TUNING-VERDICT-iter<N>.md`. The base `reviewer` template is
   read-only. Accept / revise / reject; the reviewer writes its verdict file.
   Only an accepted diff goes to the GPU.
4. **Test**: the `tester` is the **only GPU owner**, run alone. It runs the
   approved matrix through `bench/run.py` and returns raw evidence; it does not
   interpret. The planner interprets each stage and decides continue/stop/re-plan.
5. **Closeout**: spawn `scribe` with the decision and artifact paths to write
   the result doc and update HANDOFF/HISTORY (published docs only if accepted);
   the orchestrator updates checklist tools, runs `tuning_iter.py close`, and
   commits once. Keep prompts short: roles read the plan/state/evidence files
   themselves instead of the orchestrator pasting matrices and evidence.

If the measurement contradicts the hypothesis, go **implement -> plan**: stop,
report the snag, do not improvise a new direction.

## 4. Measurement standard

- `bench/run.py` is the only entry point (`b abs|pair`, `suite`, `p`, `op`, `k`,
  `ppl`, `logits`, `server`, `bundle`). No ad-hoc benchmark commands as evidence.
- The tester subagent is the only GPU owner for the approved matrix; the main
  context does not run the measurements itself.
- `-r 5`, `gpu-first` host profile, `pp2048` headline, `tg128` decode,
  interleaved/reversed pairs for A/B.
- One GPU owner; bounded runs; background anything over a few minutes and
  checkpoint the result (this session lost runs to restarts).
- **One package owner.** The CPU and the CUs share a 65 W budget here, so no
  build, `llama-quantize`, `xz`/`zstd` or other CPU-heavy job may run beside a
  measurement. `run.py` refuses when it sees one (`BENCH_ALLOW_BUSY=1` overrides,
  only deliberately). A build inside the 2026-12-14 E4 window cost ~2–4 % and
  forced those rounds to be discarded.
- Keep perplexity at **`-ub 512`**. The engram/PLE is lazy file-backed mmap
  (`TENSOR_READ_LAZY`, `-ot` ignored), not an anonymous buffer; `-ub 2048` with
  the packed 4-sequence batch blew the anonymous KV/batch working set and caused
  a **global OOM** (sway was the OOM victim). See `bench/docs/HISTORY.md`.
- The guard is `systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0`.

## 5. Pick the KLD shape that exercises the change

| change is in | shape | reference |
|---|---|---|
| prefill / general kernel | `-c 512 --chunks 4` (standard) | same-binary control (~1e-6) |
| chunked GDN prefill (`n_tokens >= 256`) | `--chunks 1 --ub 512` | chunk-vs-sequential ~0.012 mean KLD |
| decode-only (`n_tokens == 1`) | `run.py ppl --ub 1 --ctx 12288` | control PPL |
| Vulkan sparse prefill | force the ratio at 4K on both arms | control |

`-c 512 --chunks 4` packs 4 sequences of 128 tokens; it never exercises a path
gated on 256 tokens. Measure the reference path's own delta before judging.

## 6. Accept / reject

Accept per `bench/docs/TUNING-ROLES.md` §What counts as an accept: the plan's
speed bar (e.g. **>= 2 % e2e** with KLD no worse than the path's control), or
the **stackable micro-win** path below the bar (same-binary exact/control-floor
quality, order-reversed pair both directions positive and paired mean
**>= 0.5 %**, trace/source-proven strictly less work, no guard cell regression
beyond noise, measured incrementally on the current cumulative stack), or the
capacity exception (bit-exact + removed work + freed capacity). Otherwise
reject, delete the experiment, and record the numbers, the prior art, and the
cause in `bench/results/<QUESTION>-<date>.md` + `bench/docs/HISTORY.md`.
Update `BENCHMARKS.md` and the README headline in the same session for anything
that ships.

Never: push or comment upstream without explicit approval; put numbers in
`CHECKLIST.md`; keep a rejected experiment "just in case".
