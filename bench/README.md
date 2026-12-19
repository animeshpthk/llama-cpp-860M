# bench/ — the harness

Everything that measures this fork lives here. **`run.py` is the only entry point
for a benchmark**; the other scripts are the release gates, the analysis tools and
a few legacy arm drivers. Measurement protocol and known traps are in
`bench/docs/METHOD.md`; current state is `bench/HANDOFF.md`.

## Once per machine

1. `uv` on PATH (`run.py` is a PEP 723 script; it installs nothing).
2. The `steambox` container with ROCm, used for **building**, for `rocprofv3`, and
   as the source of the ROCm runtime:

   ```bash
   bench/run.py bundle "$BENCH_ROCM_BUNDLE" \
     "$BENCH_SRC/llama-igpu/build/bin"
   ```

   `bundle` copies the transitive ldd closure (container-side tool:
   `tools/rocm_closure.py`) and then *proves* it: `llama-bench --list-devices`
   must print `ROCm0` with `env -i` and only the bundle on `LD_LIBRARY_PATH`. After
   that, HIP runs need neither distrobox nor `/opt/rocm`.
3. `cp .env.example .env` and edit the paths. `.env` is gitignored; `benv.py`
   reads it, and an exported variable of the same name still wins.

## Everyday commands

```bash
bench/run.py b abs  TAG BIN DEPTH [--ub N --batch N]  # one number; batch >= ub (llama clamps ub to batch)
bench/run.py suite  TAG BIN                # single binary: 0/16K/64K/128K prefill (plan file adds decode + KLD)
bench/run.py b pair TAG A B DEPTH [--ub N --batch N]  # A B B A, order-reversed (resolves ~3 %)
bench/run.py p      TAG BIN DEPTH [--tg N] [--ub N --batch N]  # rocprofv3 trace + bins (<= 16K; --tg traces decode)
                                      # --ctk T/--ctv T override K/V cache types separately (e.g. q8_0/q5_1)
                                      # --no-bins aggregates whole trace into one inventory bin (no marker/indexer)
bench/run.py op     TAG BIN OP [--case k=v,...]   # test-backend-ops perf
bench/run.py k      TAG BASE TEST [--env-base K=V --env-test K=V] [--batch N] [--ub N]  # KLD gate
bench/run.py ppl    TAG PERPLEXITY [--ctx N --batch N --ub 1]       # decode-shaped PPL
bench/run.py server TAG BIN [--np N --kvu --cache-reuse N --prefix distinct|shared --cache-prompt --ignore-eos]
                                    # multi-stream server: N concurrent requests per rep
                                    # optional --mmproj P, --draft-model P, --spec-type T, --spec-draft-n-max N
                                    # --prompts-file F --chat --chat-template-file P (real prompts via chat template)
                                    # --gtt-trace / --hold-s N: sysfs GTT lifecycle sampling
                                    # --lv N: llama-server verbosity (4 logs buffer breakdown)
```

`server` runs a private `llama-server` on a free loopback port (`-np N`,
optional `--kv-unified`, `--cache-reuse N`), sends `--np` concurrent
`/completion` requests per rep (prompt ~`--pp` tokens, `n_predict --tg`,
`temperature 0`, `cache_prompt` from `--cache-prompt`, default off,
`ignore_eos` from `--ignore-eos` to force `--tg` tokens per stream), and writes
`server-<shape>-<stamp>.jsonl` (full per-request timings and client wall; also
`draft_n`/`draft_n_accepted` when speculative decoding reports them) plus a
`summary.tsv` row: `value` = mean aggregate decode t/s (`sum(predicted_n)/round
wall`), `sd` = spread of that value across reps, and the note carries aggregate
prompt t/s (`sum(prompt_n)/wall`), flags and the server log. Per-stream latency
is the client request wall (mean/max per rep, in the log/jsonl).

By default prompts are deterministic rotated `SERVER_WORDS` prose on raw
`/completion`. For draft-acceptance work pass `--prompts-file bench/server_prompts.json`
(JSON array of prompt strings, cycled across streams) and `--chat` to send each
as a user message to `/v1/chat/completions` with `--jinja` (add
`--chat-template-file P` when a model needs an external template, e.g. Gemma).
Those flags alter timing/acceptance conditions, so compare only runs with the
same prompt mode.

`suite` is the "full bench": either one binary, or a plan file that owns the
whole matrix.

```bash
bench/run.py suite TAG BIN                      # one binary, 0/16K/64K/128K
bench/run.py suite TAG --plan bench/suite.json  # the full suite
```

`bench/suite.json` is the definition, so the matrix cannot drift per session:
**upstream master and ours, both dual-backend**, `pp2048` at 0, 16K, 64K and
128K, `tg128` decode at 0, 16K, 64K and 128K (0 was added to align decode ticks
with prefill; the published `cfg1215r5` matrix was measured with 8K instead),
plus the KLD deviation check and the shipped decode gates on `ours-hip`
(`GGML_CUDA_MMVQ_FQ=2` + `LLAMA_IDX_K_RAW=1`; the published `cfg1215r5`
`igpu-20261217` matrix also enabled the since-dropped sparse-quant gate).
`bench/suite.cfg1215r5.json` is the archived two-gate plan for the published
matrix. `--only` runs one leg (`prefill`, `tg`, `logits`, `pairs`), so a repeat
does not redo the whole matrix. There is deliberately no stale Homebrew/1.1.1
row: upstream master is the only reference point.

Budget ~30 s per 0K row, ~2 min per 16K, 5-6 min per 64K and 10-15 min per 128K
(the fill dominates). Quality pairs run `llama-perplexity --kl-divergence` at
`-c 512 --chunks 4` (the memory cap), one base logits file per base build,
reused by every test build.

Examples:

```bash
# 16K prefill, HIP, through the bundle
bench/run.py b abs gdn-w4 "$BENCH_SRC/llama-gdn/build/bin/llama-bench" 16384

# host-only build (no ROCm, no container)
bench/run.py b abs ours-host "$BENCH_SRC/llama-fork-dual/build/bin/llama-bench" 16384 --dev Vulkan0 --host

# one kernel before an e2e run
bench/run.py op gdn-w4 "$BENCH_SRC/llama-gdn/build/bin/test-backend-ops" GATED_DELTA_NET \
  --case "head_count=32,head_size=128,n_seq_tokens=512"

# quality gate: same binary, chunking off vs on
bench/run.py k gdn-chunk "$BENCH_SRC/llama-gdn/build/bin/llama-perplexity" \
  "$BENCH_SRC/llama-gdn/build/bin/llama-perplexity" \
  --env-base GGML_GDN_CHUNK=0 --env-test GGML_GDN_CHUNK=1
```

## Runtime selection

| mode | when | how it runs |
|---|---|---|
| `bundle` (default when built) | any ROCm run | host process, `LD_LIBRARY_PATH=$BENCH_ROCM_BUNDLE/lib` |
| `container` (`--container`) | traces, and fallback before a bundle exists | `distrobox enter steambox -- …` with `/opt/rocm` |
| `host` (`--host`) | stock/upstream build | plain host process, no ROCm in the environment |

`--bundle` forces the bundle, `--container` forces distrobox, `--host` disables
ROCm entirely. `p` always uses the container because `rocprofv3` lives there.

## What every run does

- `systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0`, so a bad
  shape dies instead of taking the session with it. `BENCH_MEMORY_MAX` can only
  tighten this cap for diagnostic containment probes; published measurements
  keep the 27G guard.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`.
- `llama-bench`: `-p 2048 -n 0 -d DEPTH -r 3 -fa on -ngl 999 -t 7 -lm mmap
  -lzm on -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --device DEV`
  (`-r` defaults to 3 for `b`, 5 for `suite`).
- Refuses to start while another `llama-bench` / `llama-perplexity` /
  `llama-server` is running (one GPU owner). The check looks at `argv[0]`, not at
  the whole command line, so a shell that merely mentions the name is ignored.
- Samples the SM clock **during** the run; sampling afterwards reads the idle
  clock and is useless.
- `--gtt-trace` samples sysfs `mem_info_gtt_used/total` at 0.1 s into
  `gtt-trace-*.json`, recording baseline/peak/tail-median in the summary note;
  sysfs GTT is the memory ground truth (`hipMemGetInfo` is optimistic). On
  `server`, `--hold-s N` sleeps N s after health (post-load plateau) and again
  before shutdown (post-request idle plateau).

## Outputs

`$BENCH_ROOT/results/runs/<TAG>/` per tag: raw log per arm plus `summary.tsv`, one row per
run (`date tag kind shape device reps value sd bin sha sclk note`). That file is
the index you compare against months later — a number is only quotable if it has
a row. `$BENCH_ROOT/results/logs/` is legacy and should not grow.

## Hard limits

- No `rocprofv3` trace above **16384** depth: a 64K trace hard-crashed this host.
- Stock full-vocab KLD is capped at ~4K context (`n_ctx * n_vocab * 4` f32
  logits) and `run.py ppl --ub 1` has a practical 12K ceiling (11.4 GiB reserve
  at 12,288; 16K OOM). The streaming tool branch `tools/kld-stream` in
  `llama-fork-dual` removes both caps (PPL identical, save-logits byte-identical
  at ub64); see `bench/docs/METHOD.md` and
  `bench/results/TOOL-PERFLEXITY-STREAM-2026-12-16.md`.
- Perplexity stays at `-ub 512`: the engram/PLE is lazy file-backed mmap
  (`TENSOR_READ_LAZY`, `-ot` ignored for it), not an anonymous buffer; the
  2026-12-14 global OOM came from the anonymous KV/batch working set at
  `-ub 2048` with the packed 4-sequence batch. See `bench/docs/HISTORY.md`.
- One GPU owner: no build and no second benchmark while an arm runs; the
  approved matrix is run by the `tester` subagent.

## Other files

| file | what |
|---|---|
| `benv.py` | `.env` loader for machine paths |
| `tools/rocm_closure.py` | container-side runtime copy behind `run.py bundle` |
| `charts/plot_depth.py`, `charts/pyproject.toml`, `charts/README.md` | depth-chart renderer (seaborn/matplotlib); style, offline and `--suffix` notes |
| `parse_vk_perf.py` | legacy result-log parser (current per-op helper: `tools/vk_perf.py`) |
| `tools/gpu_first.py`, `tools/dram_counters.py` | host profile helper, DRAM counter sampler |
| `tools/trace_bins.py` | bins a trace by ubatch; `--decode` sums the trailing per-token bins |
| `mmproj.py` | `llama-mtmd-cli` vision path under the one-owner guard; parses image encode/decode + perf timings; `--warmup-images N` measures the last image after N warmup copies, `--clock-trace` writes timestamped sclk JSON, `--gtt-trace` samples sysfs GTT |
| `tools/vk_perf.py` | per-op timing from a `GGML_VK_PERF_LOGGER=1` log (`--steps N`) |
| `tools/hip_perop.py`, `tools/ixbench/` | per-kernel/per-op microbenchmarks |
| `tools/kld_gate.py` | the release KLD gate (base logits reused, `--floor`) |
| `tools/check_docs.py` | doc-drift check: README headline values vs BENCHMARKS.md, patch list vs series/manifest/STACK |
| `build_igpu.sh` | authoritative dual-backend build (also mirrored in CI) |
| `igpu_update.sh` | rebuild the `igpu` branch (thin gate) |
| `tools/igpu_release.py` | release checklist: dual vs single, ops, PPL, verdict |
| `sync_upstream.sh` | patch-manifest check against upstream |
| `prefill_ab.py`, `decode_bench.py`, `kv_kld.py` | legacy server-driven arms (prefill append, decode, KV-type KL) |
| `ppl_multi.py`, `ppl_pairs.py`, `analyze.py` | paired PPL over short runs, KV PPL table, run summaries |
| `quality_tasks.py` | task-level quality probes (NIAH), not gates |
| `sample_corpus.py` | corpus sampler (recorded seed) |
| `tools/full_suite.py`, `tools/build_peak_ops.sh` | suite helper and peak-op measurement build |
| `host/` | TuneD profile (`gpu-first/tuned.conf`, `gpu-first/cpu-cap.sh`) and the exact power/CPU state the numbers assume |
| `bench/docs/`, `bench/results/` | method + references, one-file-per-question evidence (repo-tracked); legacy logs live under `$BENCH_ROOT/results/logs/` |

## Style

Python over bash; `uvx ruff check bench` and `uvx ruff format bench` must pass
(this matches the root `pyproject.toml` ruff settings; run from repo root). A new measurement needed twice becomes a
subcommand here or a named script with a header docstring — never a throwaway
shell loop, and never something archived "just in case" (git history is the
archive).
