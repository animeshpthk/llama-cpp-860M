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
| `--ctx 512 --chunks 2 --ub 64` (streaming, 8 batches) | `[1]4.0042,[2]4.5767,` / `PPL = 4.5767 +/- 0.47678` | same |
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
