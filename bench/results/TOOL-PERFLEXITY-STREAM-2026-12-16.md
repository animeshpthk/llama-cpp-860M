# Task 2 quality infrastructure — KLD pair env inheritance + streaming perplexity (2026-12-16)

Status: **done**. Two tool/harness fixes needed before a gate-on KLD table:

1. `bench/run.py`: suite-pair and quality runs now inherit each build's gate
   env on the test side (and the base side env when base logits are generated),
   merging pair-specific `env` overrides on top (`merge_env`). Previously
   `run_pairs` passed only `pair.get("env")`, so a gate-on plan could measure
   gates off on the test side.
2. `tools/perplexity/perplexity.cpp` (branch `tools/kld-stream`,
   `fca76e14b`, on `89504443d`): when `num_batches > 1`, logits are processed
   per batch as each `llama_process` finishes instead of accumulating all
   `n_ctx` rows in a persistent `logits` vector and a full `n_ctx`-sized
   `log_probs` buffer. Removes the `n_ctx * n_vocab * 4` f32 reserve
   (11.4 GiB at 12,288) and the per-chunk uint16/second buffer in both the
   PPL/save-logits path and the KLD path; per-batch worker fanout is capped at
   `n_token` so `--ub 1` does not spawn threads per token. Tool-only, PPL
   output identical, logits file byte-identical.

The measured worktree `llama-fork-dual` is on branch `tools/kld-stream` at
`fca76e14b`; `build/bin/llama-perplexity` is rebuilt at that tip. Other
worktrees (e.g. stock upstream) still need this patch for the raised cap.

## Verification (tester subagent, 2026-12-16, `gpu-first`/`performance`)

All commands through `bench/run.py` under `MemoryMax=27G`; no
`BENCH_ALLOW_BUSY`. Old pre-change binary was a saved copy of `89504443d`
`build/bin` (`/tmp/opencode/iter16-prestream-bin`, old `libllama-perplexity-impl.so`
selected via `LD_LIBRARY_PATH`); new is the rebuilt worktree binary.

### PPL identical (old vs new)

| shape | old | new |
|---|---|---|
| `--ctx 512 --chunks 4 --ub 512` (standard) | `[1]4.1074,[2]4.5722,[3]5.3395,[4]5.9506,` / `PPL = 5.9506 +/- 0.47349` | same |
| `--ctx 512 --chunks 2 --ub 64` (num_batches==1 path) | `[1]4.0042,[2]4.5767,` / `PPL = 4.5767 +/- 0.47678` | same |
| `--ctx 512 --chunks 1 --ub 1` (streaming, 512 batches) | `[1]4.0502,` / `PPL = 4.0502 +/- 0.59205` | same |

Logs: `$BENCH_ROOT/results/runs/task2-ppl-{std,ub64,ub1}-{old,new}/`.

### Save-all-logits byte-identical at ub64

`run.py logits --ctx 512 --chunks 2 --ub 64` old vs new:

- both size `253,294,596` bytes, `cmp` rc 0;
- sha256 `dfe1a16442eda1226b23b2c5ee423b50daf5a953778205abf673e4322735d873`
  for both `/var/home/fine/llama-swap/bench/direct/results/task2-logits-ub64-{old,new}.bin`;
- logs: `$BENCH_ROOT/results/runs/task2-logits-ub64-{old,new}/`.

### KLD streaming read of old-format base at ub64

`run.py k ... --ctx 512 --chunks 2 --ub 64 --base-kld task2-logits-ub64-old.bin`
(new binary against base logits written by old binary):

- `Mean PPL(Q) 4.576750`, `Mean PPL(base) 4.576749`;
- `Mean KLD: -0.000000 ± 0.000001`, `Maximum KLD: 0.000055`,
  `99.9% KLD: 0.000051`, `Median KLD: 0.000000`, `Same top p: 100.000 ± 0.000 %`.
- log: `$BENCH_ROOT/results/runs/task2-kld-oldbase-ub64/kld-test.log`.

(At `-c 512 --chunks 4` the HIP control floor is max 1e-6; the ub64 chunks2
shape's log-prob codec floor is 5.5e-5, still far below any gate effect.)

### Suite pair env-inheritance check

Temporary plan `/tmp/opencode/task2-pair-plan.json` with one build carrying
`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1` and one
same-build q8_0 pair, run `run.py suite task2-envfix --plan ... --only logits,pairs`:

- summary note now records both sides:
  `base=GGML_CUDA_MMVQ_FQ=2,GGML_CUDA_FA_SPARSE_QUANT_KV=1,LLAMA_IDX_K_RAW=1 test=GGML_CUDA_MMVQ_FQ=2,GGML_CUDA_FA_SPARSE_QUANT_KV=1,LLAMA_IDX_K_RAW=1`;
- default `llama-bench`/perplexity test side inherits build env; unit checks of
  `merge_env` verify override precedence (`GGML_CUDA_MMVQ_FQ=0` overrides only
  that key, other keys stay inherited);
- KLD result: `Mean KLD: 0.000001 ± 0.000001`, `Maximum KLD: 0.000042`,
  `Same top p: 100.000 ± 0.000 %`; logs
  `$BENCH_ROOT/results/runs/task2-envfix-*/`.

## Harness changes

- `bench/run.py`: `merge_env`, pair env inheritance in `run_pairs` and
  `cmd_suite` quality path, `--ub` for `logits`/`k`.
- `bench/tools/check_docs.py` (task 7): README vs BENCHMARKS headline tables,
  quality/A1b rows, base commit and payload list vs series/manifest/STACK; also
  docs drift cleanups committed separately (`d03728881`).

## Chunk-size and old/new sweep (2026-12-16 10:55–11:04, tester, gpu-first)

Fixed `-c 512 --kv q8_0 --dev ROCm0`; old = pre-streaming
`libllama-perplexity-impl.so` via `LD_LIBRARY_PATH=/tmp/opencode/iter16-prestream-bin:...`
as in task2 runs; new = `tools/kld-stream` `fca76e14b` build.

### PPL fixed ub64, chunks 1/2/4 (old vs new)

| chunks | old | new | progression |
|---:|---:|---:|---|
| 1 | 4.0042 ± 0.58653 | 4.0042 ± 0.58653 | `[1]4.0042` |
| 2 | 4.5767 ± 0.47678 | 4.5767 ± 0.47678 | `[1]4.0042,[2]4.5767` |
| 4 | 6.0579 ± 0.48540 | 6.0579 ± 0.48540 | `[1]4.0042,[2]4.5767,[3]5.4255,[4]6.0579` |

Old/new full-log diff only in non-numeric timing lines. Tags
`memC-ppl-ub64-c{1,2,4}-{old,new}`.

### PPL fixed ub512 (non-streaming path), chunks 1/2/4 (new)

| chunks | PPL | progression |
|---:|---:|---|
| 1 | 4.0692 ± 0.60191 | `[1]4.0692` |
| 2 | 4.6176 ± 0.48336 | `[1]4.0697,[2]4.6176` |
| 4 | 5.9506 ± 0.47349 | `[1]4.1074,[2]4.5722,[3]5.3395,[4]5.9506` |

Tags `memC-ppl-ub512-c{1,2,4}`. Absolute PPL changes with chunk count and
ubatch size (different corpus windows / batch paths), so shapes must be
compared like-for-like; streaming itself does not shift values relative to
the pre-change binary at any fixed shape.

### Same-binary KLD fixed ub64, chunks 1/2/4 (new)

| chunks | mean KLD | max | top-p | base logits bytes |
|---:|---:|---:|---:|---:|
| 1 | -0.000001 ± 0.000001 | 0.000055 | 100.000 % | 126,647,308 |
| 2 | -0.000000 ± 0.000001 | 0.000055 | 100.000 % | 253,294,596 |
| 4 | -0.000000 ± 0.000000 | 0.000055 | 100.000 % | 506,589,172 |

Tags `memC-kld-ub64-c{1,2,4}`. Control floor holds at every chunk count.

## Upstream PR setup (2026-12-16, owner-requested)

- Base frozen: current `ggml-org/llama.cpp` `master`
  `3f4c934b9534bc311f8cc3ed8259e6c58455ac91` (`tools/perplexity/perplexity.cpp`
  unchanged since our old base `330962f16d`). Branch `pr/perplexity-stream`
  in `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` (moved from `/tmp/opencode` after cleanup; branch `1dc57773b` intact),
  single commit `1dc57773b` (`perplexity : stream log-softmax per batch`,
  `Assisted-by: DeepSeek V4.1 Flash`, no issue/PR numbers), 1 file +87/-49.
  After the first review, optional nits were fixed in the same commit
  (hoisted KLD `n_rows_buf` size, `n_seq_batch` comments); CPU-only
  `llama-perplexity` build completed rc 0. Real streaming-path evidence is in
  the correction section above (`memD-*`, real `num_batches=2`).
- Llama.cpp `skills/code-review/SKILL.md` run read-only in self-review mode
  twice (fresh context; final on `3f4c934b9..1dc57773b`, General + Tests +
  Security): **no blocking or will-slow findings**; only optional `seq=0`
  cleanup nit left. Will-slow-review items are addressed by the evidence above and
  the draft PR body: full PPL/KLD commands/output, logits round-trip, chunk
  sweep, no automated repo test (no tool-test harness/model fixture; CI only
  smoke-runs PPL at `-c 1024 -b 512`); no duplicate open PR/issue found.
  Non-blocking notes: optional hoist of KLD row-buffer size, duplicated
  worker fanout snippet, `n_seq_batch` vs `n_seq` comment wording, and
  first-pass timing/ETA now includes per-batch log-softmax/KLD work.
- Private draft PR description: `/var/home/fine/llama-swap/pr-drafts/pr-perplexity-body.md`
  (not committed to repo; not posted; no upstream push/PR without owner
  approval).


## Correction and real streaming-path verification (2026-12-16 11:10)

`num_batches` in `llama-perplexity` is computed from `-b` (`params.n_batch`), not
from `-ub` (`params.n_ubatch`). With default `-b 2048` and `-c 512`, all the
`--ub 64` and `--ub 1` runs above had `batch_size=2048`, `num_batches == 1`,
and therefore exercised only the old non-streaming path (`num_batches == 1`
code branch). They verify unchanged behavior of that branch, not the new
streaming branch.

Real streaming requires `n_batch < n_ctx`: either pass an explicit smaller
`-b`, or use a context larger than the default `-b 2048` (for example
`-c 2304 --chunks 1 --ub 512` or `-c 4096 --chunks 1 --ub 512`, both giving
`num_batches == 2`, the former with a partial second batch). Dedicated
old-vs-new PPL, save-all-logits byte comparison, and KLD tests (`memD-*`) were
run on those shapes (tester, 11:11-11:21 IST, `gpu-first`):

| shape (all `--chunks 1 --ub 512`) | old | new | notes |
|---|---:|---:|---|
| `-c 2304` PPL (batch 2048, 2 batches, partial 2nd) | 7.0939 ± 0.53335 | 7.0939 ± 0.53335 | old == new |
| `-c 4096` PPL (batch 2048, 2 full batches) | 8.0882 ± 0.46536 | 8.0882 ± 0.46536 | old == new |

`--save-all-logits` at `-c 2304 --chunks 1 --ub 512`: old and new files both
571,651,084 bytes, `cmp` rc 0, sha256
`3a95dbdac8e8a475f61f5c47e172b57d25d69ed9dc019f50e6cc7b9fae6f6763`.
Same-binary KLD at `-c 2304`: mean **-0.000009 ± 0.000000**, max **0.000039**,
top-p **100.000 %**; reading the old-format save-all-logits file (`--base-kld`
old `.bin`) gave identical stats. `-c 4096` same-binary KLD: mean -0.000012,
max 0.000004, top-p 100.000 %. An optional old logits run at `-c 4096` was
interrupted by a server restart after writing its file (253,448,192 B) and is
excluded. Raw tags `memD-ppl-2304-{old,new}`, `memD-ppl-4096-{old,new}`,
`memD-logits-2304-{old,new}`, `memD-kld-2304-{new,oldbase}`,
`memD-kld-4096-new`.

## Non-fitting-size containment test (2026-12-16 16:10–16:19, tester)

Purpose: verify that the streaming tool completes a size where the stock
current-base tool's `n_ctx * n_vocab * 4` logits reservation fails, while
keeping the failure contained in its own systemd scope. Added harness support:
`BENCH_MEMORY_MAX` (diagnostic cap override; default 27G) and `--batch N`
(`-b N`) on `run.py ppl`/`logits`/`k` (`76627f723`, `134776b68`).

Host: `llama-swap.service` active; sysfs `gpu-first` values persisted
(`performance`, boost 1, `balance_power`, max 3.5 GHz; `tuned` daemon down).
Binaries: stock current master `3f4c934b9` unpatched
`/var/home/fine/llama-swap/pr-worktrees/llama-base-3f4c/build/bin/llama-perplexity`
(sha256 `68eb159e…`); streaming `tools/kld-stream` `fca76e14b`
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin/llama-perplexity`
(sha256 `3c19547b…`; same streaming path as PR commit `1dc57773b`, which
differs only by the later code-review nits). Shape:
`--ctx 16384 --chunks 1 --ub 512 --batch 512 --kv q8_0 --dev ROCm0`.

- **First attempt at `BENCH_MEMORY_MAX=8G` with default `-b 2048`** (16:10:50–16:14:13):
  stock arm was OOM-killed inside `run-p898143-i906747.scope` (rc=-9, 8G
  memory peak, no PPL line) as expected, but the kernel OOM also killed the
  unrelated user `app-trivalent-685573.scope` in the same 16:12:33 window
  (collateral; llama-swap stayed healthy). Streaming arm completed rc=0 with
  PPL `4.1109 ± 0.10419` (wall 71.57 s; process MAXRSS 8,359,396 KiB, near the
  8G cap because llama-context output buffers scale with default `-b 2048`).
  This arm is retained as raw `stream16k-new`; the retry below avoids the
  near-cap global-pressure condition.
- **Retry with `BENCH_MEMORY_MAX=4G --batch 512`** (16:16:56–16:19:29):
  streaming arm **rc=0**, **PPL 4.1109 ± 0.10419** (wall 82.40 s; journal
  4G memory peak; log `stream16k-b512-new/...`; GTT returned to baseline; no
  OOM messages; health OK). Stock arm **rc=-9, OOM-killed in its own transient
  scope only** (`run-p945321-i967505.scope`: "The kernel OOM killer killed some
  processes in this unit", result `oom-kill`, 4G memory peak; no PPL line;
  log ends after `calculating perplexity ... batch_size=512`). Journal window
  checked for unrelated/app scope kills: **none**. `llama-swap` stayed active
  and `/health` 200; no leftover process; GTT returned from 19.69 GB to
  baseline 129,933,312 B after exit; sysfs unchanged.
- Raw tags: `stream16k-new` (8G b2048 streaming), `stream16k-stock` (8G b2048
  stock, with collateral app-trivalent kill), `stream16k-b512-new`,
  `stream16k-b512-stock`. Scratch captures `/tmp/opencode/stream16k-test/`.
  Caveat: arm 2 used the `tools/kld-stream` binary on the fork series base
  (same streaming code path) rather than rebuilding the PR branch on `3f4c934b9`.

## Upstream issue/PR opened (2026-12-16 16:40)

- Issue: https://github.com/ggml-org/llama.cpp/issues/34897
- PR: https://github.com/ggml-org/llama.cpp/pull/34900
- Branch `pr/perplexity-stream` rebased onto current master
  `7b923e60af99239b876f33c192b736623ab573cf` at commit `ef35ec7d8` (only
  `tools/perplexity/perplexity.cpp`, +88/-49), pushed to
  `animeshpthk:pr/perplexity-stream`; CPU build rc 0.
- PR body links the issue and keeps the AI usage disclosure; no extra footer
  per owner. Issue body was edited by the owner to the `Eval bug:` template.
