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
bench/run.py b abs  TAG BIN DEPTH [--ub N --batch N --model M --dram read|write [--dram-idle S]] # one number; batch >= ub
bench/run.py suite  TAG BIN                # single binary: 0/16K/64K/128K prefill (plan file adds decode + KLD)
bench/run.py b pair TAG A B DEPTH [--ub N --batch N]  # A B B A, order-reversed (resolves ~3 %)
bench/run.py p      TAG BIN DEPTH [--tg N] [--ub N --batch N]  # rocprofv3 trace + bins (<= 16K; --tg traces decode)
                                      # --ctk T/--ctv T override K/V cache types separately (e.g. q8_0/q5_1)
                                      # --no-bins aggregates whole trace into one inventory bin (no marker/indexer)
bench/run.py host   TAG BIN DEPTH [--tg N] [--ub N --batch N --trace-mode runtime|kernel|sys --sample-interval S
                                      --dram read|write [--dram-idle S --dram-interval S]]
                                      # host-stage timeline: rocprof trace + /proc sampler + wall-vs-kernel report
                                      # optional PMU DRAM timeline aligned to anchor bins (busy vs gap bytes)
bench/run.py op     TAG BIN OP [--case k=v,...]   # test-backend-ops perf
bench/run.py opsweep TAG BIN [--reps N --warm-copies N --flush-mb N --cases a,b]  # cold/warm HIP op sweep
bench/run.py k      TAG BASE TEST [--env-base K=V --env-test K=V] [--batch N] [--ub N]  # KLD gate
bench/run.py ppl    TAG PERPLEXITY [--ctx N --batch N --ub 1]       # decode-shaped PPL
bench/run.py server TAG BIN [--np N --kvu --cache-reuse N --prefix distinct|shared --cache-prompt --ignore-eos
                                      --dram read|write [--dram-idle S --dram-interval S]]
                                    # multi-stream server: N concurrent requests per rep
                                    # optional --mmproj P, --draft-model P, --spec-type T, --spec-draft-n-max N
                                    # --prompts-file F --chat --chat-template-file P (real prompts via chat template)
                                    # --image P [--image-max-tokens N] / --audio P: typed chat content parts
                                    # --gtt-trace / --hold-s N: sysfs GTT lifecycle sampling
                                    # --lv N: llama-server verbosity (4 logs buffer breakdown)
                                    # --spec-profile: parse lv4 spec stats + DFLASH_PROFILE probe lines
                                    # --spec-rounds: LLAMA_TRACE=1 per-round accepted/window JSONL
                                    # --phase-timeline: LLAMA_SERVER_PHASE_TIMELINE=1 PHASE_TRACE source phases
                                    # --slot-dir DIR / --slot-cycle NAME: slot save/erase/restore cycle test
                                    # --depth-prompt N [--prompt-source F]: deterministic prompt sized to N tokens
                                    # --trace [--allow-deep-trace]: rocprofv3 server kernel trace (shallow only)
```

`server` runs a private `llama-server` on a free loopback port (`-np N`,
optional `--kv-unified`, `--cache-reuse N`), sends `--np` concurrent
`/completion` requests per rep (prompt ~`--pp` tokens, `n_predict --tg`,
`temperature 0`, `cache_prompt` from `--cache-prompt`, default off,
`ignore_eos` from `--ignore-eos` to force `--tg` tokens per stream), and writes
`server-<shape>-<stamp>.jsonl` (full per-request timings and client wall; also
`draft_n`/`draft_n_accepted` when speculative decoding reports them) plus a
`summary.tsv` row: `value` = mean wall throughput (`sum(predicted_n)/round
wall`, includes prompt wait), `sd` = spread of that value across reps. The note
also records `decode_tps` (weighted decode-phase `sum(predicted_n)*1000 /
sum(predicted_ms)`), `prefill_tps` (weighted prompt-phase
`sum(prompt_n)*1000 / sum(prompt_ms)`), `draft_acceptance` (when drafting),
legacy wall `prompt_tps` (`sum(prompt_n)/wall`), flags and the server log.
Per-stream latency is the client request wall (mean/max per rep, in the
log/jsonl). JSONL rows also carry `t0_mono`/`t1_mono`, and `sys-server-*.json`
carries `started_mono` so `tools/phase_power.py` can align power/clock/thermal
samples to request/prompt/decode windows (diagnostic only). On deep prompts use
`decode_tps` / JSONL `predicted_per_second`, not summary `value`. With
`--prompts-file`, `--prefix shared` reuses the first prompt on every stream;
`--prefix distinct` cycles the prompt list.

By default prompts are deterministic rotated `SERVER_WORDS` prose on raw
`/completion`. For draft-acceptance work pass `--prompts-file bench/server_prompts.json`
(JSON array of prompt strings, cycled across streams) and `--chat` to send each
as a user message to `/v1/chat/completions` with `--jinja` (add
`--chat-template-file P` when a model needs an external template, e.g. Gemma).
Those flags alter timing/acceptance conditions, so compare only runs with the
same prompt mode. `--chat` still requires `--prompts-file` (or
`--depth-prompt`); synthetic raw `/completion` is the unchanged default for
existing callers.

`server` accepts optional `--dram read|write` (CAP_PERFMON auto re-exec): a
PMU timeline records `dram-server-<shape>-<stamp>-<group>.json` with idle
baselines, every request rep window (`t0`/`t1`, prompt/predicted/draft tokens,
cache_n) and each slot action hook (`save`/`erase`/`restore` window times) so
bytes/token and slot-restore traffic can be integrated afterwards. `--image`
and `--audio` attach an OpenAI `image_url`/`input_audio` content part to
`--chat` requests (requires the matching mmproj/audio-capable model; optional
`--image-max-tokens` forwards the server cap). These flags change request
shape/timing and therefore only compare against same-flag controls.

Server profiling extensions (all optional; existing `summary.tsv` columns are
unchanged, new artifacts are named in the note; each request row in
`server-<shape>-<stamp>.jsonl` also records `content_sha256`/`content_len` and
`message_sha256` for chat or `tokens_sha256` when token ids are returned):

- `--spec-rounds` (implies `--spec-profile`) sets `LLAMA_TRACE=1` and parses
  per-round `slot update_slots ... accepted X/Y draft tokens` lines into
  `spec_rounds` + `spec_rounds_summary` and `spec-rounds-<shape>-<stamp>.jsonl`
  (slot/task/round, accepted/window, note, replay/effective_accepted, estimated
  `gen_pos_est` from prompt tokens + committed accepted+1 rounds, timestamp).
  Older builds without LLAMA_TRACE lines record `spec_rounds=0` and a note;
  prompt category/thinking metadata is not carried by the current prompt files.
- `--phase-timeline` (implies `--spec-profile`) sets
  `LLAMA_SERVER_PHASE_TIMELINE=1` on a probe build (apply
  `tools/server_phase_timeline_probe.patch` to a baseline source worktree and
  build `llama-server`) and parses `PHASE_TRACE` lines into `phase_timeline` +
  `phase_timeline_summary` (paired begin/end durations for tokenization,
  pre-decode, target/spec process, draft, verify, accept, decode batches;
  per-task queue/defer/launch/finalize waits) and writes
  `phase-timeline-<shape>-<stamp>.jsonl`. The baseline binary has no probe, so
  it records `phase_events=0` + a note. `PHASE_TRACE t_us` is absolute
  CLOCK_MONOTONIC microseconds, alignable with JSONL `t0_mono`/`t1_mono`.
- `--spec-profile` parses `-lv 4` `common_speculative_print_stats` lines,
  per-request `draft acceptance` lines and the default-off probe's
  `DFLASH_PROFILE ... key=value ...` lines from the server log into
  `spec-profile-<shape>-<stamp>.json` (plus request timings from the JSONL).
  A baseline log with no probe lines records `dflash_profile.present=false`
  rather than failing (only actual emitted `DFLASH_PROFILE req=...` lines count;
  warning lines such as `invalid LLAMA_DFLASH_PROFILE=...` are ignored);
  unprefixed legacy probe lines are also accepted but marked unavailable for
  stage reconciliation. The final schema uses `srv_*`
  (server-context timings/counts) and `spec_*` (common/speculative profile)
  fields; duplicate keys in a line are recorded as a schema-drift warning.
  Each probe request gets a `stages` block:
  `prompt_target_ms` (`srv_prompt_target_ms`), `prompt_feat_ms`
  (`srv_prompt_feat_ms`), `prompt_phase_ms`, `decode_target_ms`,
  `decode_feat_ms`, `decode_phase_ms`, `draft_ms` (`spec_draft_build_ms +
  spec_draft_submit_ms + spec_draft_sync_ms + spec_draft_walk_ms`),
  `accept_ms`, `begin_ms`, `state_ms` (`spec_get_state_ms +
  spec_set_state_ms`), and
  `residual_ms = srv_total_ms - (prompt_phase_ms + decode_phase_ms + draft_ms +
  accept_ms + state_ms + begin_ms)` with `residual_fraction` and a warning when
  residual is negative or exceeds ±5 % of `srv_total_ms` (also surfaced in
  `residual_warnings`/`notes`). Overlap/sync notes are included in each stage
  and as `spec_inject_overlap_note`: `srv_prompt_feat_ms`/`srv_decode_feat_ms`
  already include `common_speculative_process` (the same region as
  `spec_process_prep_ms + spec_process_submit_ms`), so `spec_process_*` is
  never added again; `spec_draft_submit_ms` is async host submission only;
  `spec_draft_sync_ms` is the `ctx_dft` synchronize/readback bracket (pending
  draft/injection GPU work + lattice copy, not pure readback); `spec_accept_ms`
  is a noop for DFlash2 so host acceptance/sampling stays in the residual.
  Target layer-input extraction bytes are reported as
  `target_extract_proxy_bytes` from `spec_extract_proxy_bytes`, falling back to
  `spec_inject_tokens * spec_extract_feature_bpt`, with the source recorded.
  **Async attribution caveat:** `srv_prompt_feat_ms` / `srv_decode_feat_ms`
  wrap async `common_speculative_process()` calls; prompt batches without
  output are not synchronized in `decode()`, so a later draft-context call can
  absorb pending target work/wait. Iter30's shallow trace found raw prompt
  `feat` 2479 ms vs actual DFlash injection kernels ~29 ms and target prefill
  kernels ~2.55 s. Reconcile raw `prompt_target_ms`/`prompt_feat_ms` (and
  decode) with `--trace`/source timers before treating them as injection cost.
- `--slot-dir DIR` creates DIR and forwards `--slot-save-path DIR`; with
  `--slot-cycle NAME` and no `--slot-dir`, the slot directory defaults to
  `<run dir>/slots` (never a shared llama-swap cache unless you pass that path
  explicitly). Both modes use `POST /slots/0?action=save|restore|erase`
  (`{"filename": ...}` body; erase ignores its body), record exact slot
  requests/responses, latency ms, file bytes/sha and GTT snapshots under
  `--gtt-trace` in `slot-<NAME>.json`, reject missing/truncated/wrong-header
  slot files while keeping `/health` ok, and exit nonzero on validation
  failure.
  - Shallow (no `--depth-prompt`): pre-erase slot 0, send a seed prompt and a
    live continuation control, then run two save/erase/restore cycles and
    replay the continuation after each restore (`id_slot=0`,
    `cache_prompt=true`), requiring digest/counter equality and total prompt
    tokens equal.
  - Deep (`--depth-prompt` + `--slot-cycle`, `--np 1`, and no
    `--cache-prompt`): no pre-erase, seed or live continuation and **no second
    prompt fill**; after the measured reps save the already-populated slot 0
    state, erase, restore, and replay the SAME measured request once with
    `cache_prompt=true` and `id_slot=0`. Hard checks compare the replay
    digest/predicted/draft counters to the last measured JSONL row, require
    equal `prompt_n + cache_n`, `cache_n > 0`, and require replay
    `prompt_ms < 50 %` of the slowest/full-fill max measured `prompt_ms` so a
    full refill is rejected; `replay_prompt_ms`/ratio and
    `cache_n_fraction`/`cache_n_ge_total_minus_one` are recorded (the latter
    as diagnostics/findings for SWA checkpoint reuse). Bad-file rejection runs
    after the restore/replay cycle. `--cache-prompt` with
    `--depth-prompt --slot-cycle` is rejected because it would turn the
    measured control into a cache-hit request.
- `--depth-prompt N [--prompt-source FILE]` sizes a deterministic prompt to
  about N tokens after health using the server's
  `/v1/chat/completions/input_tokens` (with `--chat`, includes the chat
  template) or `/tokenize` (raw completion), requiring the actual input tokens
  (`prompt_n + cache_n`, i.e. `prompt_n` with cache off) inside a declared
  ±max(16, 0.2 % of N) token band and `prompt_n + cache_n + --tg + 64 <= --ctx`;
  it refuses an invalid target before launching, records the actual `prompt_n`
  (and total) in the JSONL and `summary.tsv` note, and writes
  `depth-prompt-<shape>-<stamp>.json` (source/target/counted/actual/band).
  Default source is `bench/results/corpus-large.txt` (a JSON array source is
  joined with blank lines). With `--slot-cycle` deep mode replays the measured
  request as above; shallow chat continuation uses prompt 1 from
  `--prompts-file` or `Continue.` for depth prompts.
- `--trace` wraps the private server in `rocprofv3 --kernel-trace -f csv -o
  server-trace-<shape>` inside the container runtime. Because the container
  network namespace is isolated, trace mode makes `llama-server` listen on a
  unique shared-filesystem Unix socket under `$BENCH_ROOT/results/runs/`
  named `.i30-<pid>-<stamp>.sock` (path kept <100 bytes; passed as
  `--host <socket>`, `--port` is ignored for `.sock` by the server) and starts
  a stdlib host TCP relay on `127.0.0.1:<free port>` that proxies bytes
  bidirectionally to the Unix socket, so `wait_health`, `http_json`, requests,
  `--gtt-trace`, `--spec-profile` and `--slot-cycle` use the same `base_url`.
  The inner server is stopped by its unique `--host <socket>` (never by port)
  with SIGTERM so `rocprofv3` flushes and exits; the relay is closed and the
  socket unlinked before/after launch.
  It then calls `tools/server_profile.py trace` to write
  `server-trace-<shape>*.csv` and `server-trace-<shape>.txt` (kernel inventory,
  by-class totals, and `softcap_f32`-delimited marker windows with ordered
  kernel tables). The report calls out `set_rows` kernels as the target
  feature-buffer extraction path, but target-vs-draft/injection attribution
  remains **manual** reconciliation with the `srv_*`/`spec_*` source timers
  (documented plan deviation) rather than invented from overlapping kernel
  names. The report includes startup/warmup kernels before the request at
  trace start and traced timings are perturbed: exclude startup windows when
  attributing request stages, and never use traced throughput as e2e evidence.
  It refuses estimated prompt+tg > 16384 tokens (plus template margin)
  unless `--allow-deep-trace`, and enforces the traced-arm deadline guard
  `--reps 1` and `--tg <= 32` unless `--allow-deep-trace`; traced throughput is
  never e2e evidence. `--trace-marker NAME` / `--trace-marker-count N` tune the
  window marker.

`host` is the host-stage profile for work a kernel-only trace cannot see.
It wraps `llama-bench` in `rocprofv3 --runtime-trace` (default; `--trace-mode
kernel` is the lightest wall-vs-kernel floor without HIP API, `--sys-trace`
adds HSA API) and runs an in-band `/proc` sampler on the target process
(shared container PID namespace) recording per-thread CPU, faults, I/O, RSS
per `.gguf` mapping and sclk at `--sample-interval`, plus sysfs clocks
(`mclk`/`fclk`/`socclk`/`dcefclk`), amdgpu temp/PPT, k10temp and CPU scaling
frequency at ~0.5 s. It writes
`host-<shape>.log`, the rocprof CSV set, `host-sampler-<shape>.json`,
`host-bins-<shape>.tsv` (per anchor bin), `host-report-<shape>.json`,
`host-<shape>.txt` and a `summary.tsv` row (`kind=host`). `tools/host_profile.py`
cuts bins at each `qsa` indexer start (or `--marker`) and reports per
ubatch/token: period wall, kernel + copy union busy, host gap = wall − GPU
busy split into idle time inside HIP API vs host outside HIP API; the sampler
window adds CPU by thread, faults, block reads, GGUF mapping RSS (page-cache
residency) and in-band sclk. `--dram read|write` adds an `amd_df` PMU timeline
(`dram-timeline-<shape>.json`, interval `--dram-interval`, default 10 ms)
sampled while the target runs, with 2 s idle baselines; `host_profile.py`
integrates it per bin and splits net DRAM bytes between GPU-busy and host-gap
intervals (`dram_net_gbps`, `dram_busy_gbps`, `dram_gap_gbps`,
`dram_gap_byte_fraction`), printed in `host-<shape>.txt` and `host-report`.
Use `--dram-interval 0.0005` when resolving sub-10 ms host gaps. **Diagnostic
only:** tracing/sampling perturb timings and traced throughput is never e2e
evidence; the PMU is platform-wide (CPU+GPU+background). Use `-r >= 2` so
measured bins and their following anchor periods are complete; the final
anchor bin has no next boundary and is excluded from wall/gap means. `run.py op`
also records in-band sclk and the sysfs/thermal sensor series sampled only
while the op binary is alive (`sclk` column plus `sys-op-*.json`; still includes
process init/ramp, so use it to reject cold-clock runs, not as the steady work
clock).

`suite` is the "full bench": either one binary, or a plan file that owns the
whole matrix.

```bash
bench/run.py suite TAG BIN                      # one binary, 0/16K/64K/128K
bench/run.py suite TAG --plan bench/suite.json  # the full suite
```

`b` and `suite` take `--model PATH` for the other catalogue models, and
optional `--dram read|write` to sample `amd_df` DRAM data-beat bytes around
the measured process (CAP_PERFMON is required; `run.py` re-execs itself under
the interpreter in `BENCH_PERF_PYTHON`, `.env`). Because the DF PMU exposes
four counters, read and write are separate runs, never multiplexed. With
`--dram` the target runs with `llama-bench --progress`; a watcher cuts phases
at those markers (launch, load+init, warmup, depth fill, timed prompt/
generation reps) and records an idle DRAM baseline for `--dram-idle` seconds
before and after the run (default 2 s; 0 disables). `$BENCH_ROOT/results/runs/
<TAG>/dram-<label>-<shape>-<run>-<group>.json` holds per-phase raw/net bytes
and GB/s, both `timed` and `timed_marker_bounded` (final phase excluded to
drop process teardown), per-token bytes and the idle samples; the summary note
carries the compact `dram=...` result. Diagnostic only, not a speed gate; see
`bench/docs/METHOD.md` §DRAM PMU byte profiling.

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

Every timed command (`b`, `trace`, `op`, `host`, `server`) also writes an in-run
diagnostic sensor guard to the run directory: `sys-<label>-<shape>-<run>.json`
for `b`, `sys-<trace|server|op>-*.json` for the other commands (the `host`
sampler JSON carries the equivalent `sensors` series). The 0.5 s sampler
records the selected GPU DPM clocks (`sclk`, `mclk`, `fclk`, `socclk`,
`dcefclk`), amdgpu edge temperature and PPT power, k10temp CPU temperature,
and per-policy CPU scaling frequency mean/max; each file has `summary` plus the
raw time series. A compact `sys=...` line is also appended to the `summary.tsv`
`note`. These values are **diagnostic only** (for drift/thermal analysis and
guard design), never an acceptance gate or clock normalization; core `sclk`
remains the `sclk` column. Paths resolve from `/sys/class/drm/card*/device`
and the amdgpu/k10temp hwmon entries; unavailable domains are omitted.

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
| `tools/gpu_first.py`, `tools/dram_counters.py` | host profile helper, DRAM counter reader (`PmuGroup`/`sample_idle`; `run.py --dram` + `host`/`server` timeline backend) |
| `tools/vk_perf_query.cpp`, `tools/vk_stream.comp` | rootless `VK_KHR_performance_query` counter reader; compiled SPIR-V compute stream validates GPU-only VRAM/cache/cycle counters (build in `/tmp`; see source header) |
| `tools/trace_bins.py` | bins a trace by ubatch; `--decode` sums trailing per-token bins; `--report` joins VGPR/SGPR/LDS/Scratch/grid/growth and optional `--targets` roofline (`--warmup-bins`, `--nkv-offset`) |
| `tools/batch_sweep.py` | sequential `run.py server` sweep over `--np`, shared/distinct prefixes and draft widths; combined sweep JSON/TSV |
| `tools/phase_power.py` | aligns `started_mono` sysfs samples with `t0_mono`/`t1_mono` JSONL for request/prompt/decode/idle power, clocks, temperature and CPU frequency |
| `tools/host_profile.py` | parses `run.py host` runtime trace + /proc sampler into wall-vs-kernel bins and host-window stats; per-bin clock/PPT/temp/CPU frequency means when sampler sensors exist |
| `tools/server_profile.py` | parses llama-server speculative/DFlash logs into `spec-profile-*.json` (`srv_*`/`spec_*` stages + residual, optional `--rounds-jsonl`), summarizes rocprofv3 server traces (inventory + `set_rows`/marker windows; attribution manual with source timers) |
| `tools/llama_swap_switch.py` | times tiny requests through the live llama-swap router across a model sequence (cold load + switch walls; not a throughput benchmark) |
| `mmproj.py` | `llama-mtmd-cli` vision path under the one-owner guard; parses image encode/decode + perf timings; `--warmup-images N` measures the last image after N warmup copies, `--clock-trace` writes timestamped sclk JSON, `--gtt-trace` samples sysfs GTT |
| `tools/vk_perf.py` | per-op timing from a `GGML_VK_PERF_LOGGER=1` log (`--steps N`) |
| `tools/hip_perop.py`, `tools/ixbench/` | per-kernel/per-op microbenchmarks |
| `tools/op_sweep_hip.cpp`, `tools/build_op_sweep.sh` | cold/warm HIP op microbench with 256 MB L2-thrash flush + HIP event timing, batching 32 warm copies to amortize host dispatch (`run.py opsweep`; diagnostic only) |
| `tools/server_phase_timeline_probe.patch` | default-off `LLAMA_SERVER_PHASE_TIMELINE=1` probe patch adding `PHASE_TRACE` events (`--phase-timeline`); apply to a baseline source worktree and build `llama-server` |
| `tools/kld_gate.py` | the release KLD gate (base logits reused, `--floor`, `--buckets` distribution report) |
| `tools/kld_buckets.py` | confidence-bucketed per-token KLD + confident top-1 from `.kld` base/test/floor logits |
| `tools/report_runs.py` | canonical paired-run report: decode/wall/prefill metrics, digest/GTT/sclk/realloc guards, JSON out |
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
