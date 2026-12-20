# TUNING-EVIDENCE — iter33 (Stage-0 interim)

Status: **first Stage-0 run stopped at step 1 on the decode batch guard
(`plan_empty=1`, prefetch kernel absent in `on` trace); amended diff was
re-accepted and re-ran as `iter33-s0b-*` — see "Stage-0 re-run on amended
binary (2026-12-20)" below.** The earlier Stage-0 (`iter33-s0-trace-*`) and
diagnostics (`iter33-diag-pf-tg8`) binaries are NOT the candidate under test.
Raw evidence only; no verdict/interpretation.

## Environment / preconditions

Pre-run check (before any measurement):
```
$ pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"
(empty, rc=1)
$ tuned-adm active
Current active profile: gpu-first
$ cat /sys/firmware/acpi/platform_profile
performance
$ pgrep -af "[n]inja|[c]c1plus|[h]ipcc|[l]lama-quantize|[x]z |[z]std"
(empty, rc=1)
```
`BENCH_ALLOW_BUSY` was never set. No build or CPU-heavy job was run.

Post-run check (after both trace runs):
```
$ pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"
(empty, rc=1)
$ tuned-adm active
Current active profile: gpu-first
$ cat /sys/firmware/acpi/platform_profile
performance
$ pgrep -af "[n]inja|[c]c1plus|[h]ipcc|[l]lama-quantize|[x]z |[z]std"
(empty, rc=1)
```

Model: `BENCH_MODEL` = `/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
(used by `run.py`). `BENCH_ROOT` = `/var/home/fine/llama-swap/bench/direct`.
`run.py` wrapper passes `--env` via `env <extra_env> <argv>` inside the
`MemoryMax=27G` guard; fixed flags `-fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`.

## Binaries (sha256)

BIN = `/var/home/fine/llama-swap/bench/direct/src/llama-iter33/build/bin`

```
79eba1c72efb5da013d8ed964147af6312b446137336bc483ab8bac1d6a1c104  llama-bench
f8f1eb8822a46902a2ce0734b29e4b5b05f3d5b333fbd45d738fa392becef524  test-backend-ops
18f369421ac602f49d34d1df4bd9a446b117cac86d107e47e15118c403c12110  llama-server
eade2c6783d777fde7f78a57ce4e45b95dd5bc9e1041b0801e943f0fed1757df  libggml-hip.so.1.3.0
98c234c6a063b7d53f382294a655b8c914e4b0a33f63271d2fcd1036507aa80d  libggml-vulkan.so.1.3.0
71211c35222a2a835119815848414060b3cca829ee9e3fc285ff2427ff6d5b44  libllama.so.1.2.0
```

Reported `run.py` header sha: `d830ee1d37c6+dirty` (`build 13526`).
`strings libggml-hip.so.1.3.0` contains
`ggml_backend_cuda_set_weight_prefetch`,
`_ZL25ggml_cuda_prefetch_kernel23ggml_cuda_prefetch_argsPf` and
`_ZL37ggml_backend_cuda_set_weight_prefetchP12ggml_backendb`.

## Stage-0 step 1 — d0 decode trace path check

### Run 1a — off

Command:
```
bench/run.py p iter33-s0-trace-tg-d0-off "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
```
- rc = 0
- sclk 1968/2974 MHz (header); traced tg128 diagnostic = 21.67 ± 0.00 t/s
- trace report: `/var/home/fine/llama-swap/bench/direct/results/runs/iter33-s0-trace-tg-d0-off/trace-tg128@d0.txt`
- raw trace csv (90,871,604 B): `.../iter33-s0-trace-tg-d0-off/trace-tg128@d0_kernel_trace.csv`
- log: `.../iter33-s0-trace-tg-d0-off/trace-tg128@d0.log`
- summary row: `2026-12-20T14:34:34+0530  iter33-s0-trace-tg-d0-off  trace  tg128@d0  ROCm0  1  trace-tg128@d0_kernel_trace.csv  (sd empty)  llama-bench  d830ee1d37c6+dirty  sclk 1968/2974MHz  model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0`
- `ggml_cuda_prefetch_kernel`: **absent** (`grep -ci prefetch` on raw csv = 0)
- total kernel calls in trace table: **229613**; no trap/error lines in log.

### Run 1b — on (GGML_CUDA_DECODE_WEIGHT_PREFETCH=1)

Command:
```
bench/run.py p iter33-s0-trace-tg-d0-on "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
```
- rc = 0
- sclk 1590/2984 MHz (header); traced tg128 diagnostic = 21.62 ± 0.00 t/s
- trace report: `/var/home/fine/llama-swap/bench/direct/results/runs/iter33-s0-trace-tg-d0-on/trace-tg128@d0.txt`
- raw trace csv (90,863,993 B): `.../iter33-s0-trace-tg-d0-on/trace-tg128@d0_kernel_trace.csv`
- log: `.../iter33-s0-trace-tg-d0-on/trace-tg128@d0.log`
- summary row: `2026-12-20T14:35:07+0530  iter33-s0-trace-tg-d0-on  trace  tg128@d0  ROCm0  1  trace-tg128@d0_kernel_trace.csv  (sd empty)  llama-bench  d830ee1d37c6+dirty  sclk 1590/2984MHz  model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf kv=q8_0/q8_0`
- `ggml_cuda_prefetch_kernel`: **absent** (`grep -ci prefetch` on raw csv = 0)
- total kernel calls in trace table: **229613** (same as off); no trap/error lines in log.
- On decode bins: 128 bins, median 38.1 ms/bin; bin kernel counts same as off
  (1794 kernels/steady bin; last bin 1613). Same top kernels and near-identical
  totals as off (off TOTAL 4953.1 ms vs on TOTAL 4996.0 ms; traced diagnostic
  only; off run header printed 1968 MHz vs on 1590 MHz at start).
- Log tail both: `build: d830ee1d3 (13526)`; rocprofv3 finalization normal;
  no OOM/trap/capture error printed.

### Raw anomaly noted (not interpreted)

- `on` trace contains no `ggml_cuda_prefetch_kernel` dispatch in the raw
  kernel_trace csv despite:
  - `--env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1` passed by `run.py` via `env`
    in `wrap_argv`,
  - prefetch kernel/setter symbols present in `libggml-hip.so.1.3.0`.
- Both runs exited rc=0 with identical total kernel call count 229613.

## Stage-0 step 2 — NOT RUN

Order-reversed untraced `tg128@d0` block (`iter33-s0-tg128-off-r1`,
`iter33-s0-tg128-on-r1`, `iter33-s0-tg128-on-r2`, `iter33-s0-tg128-off-r2`)
was **not executed**: Stage-0 step 1 hit the pre-registered stop condition
(prefetch kernel absent in the `on` trace). No GTT-trace/sclk rows from step 2
exist. Tier-0 and Tier-1 were not started.

## Stage-0 diagnostics

Preconditions (pre/post): same checks repeated, `gpu-first`, `performance`,
llama/rocprofv3 pgrep empty (rc=1), busy pgrep empty (rc=1), `BENCH_ALLOW_BUSY`
not set. Debug-instrumented candidate binaries used (libggml-hip.so.1.3.0 sha
changed from the earlier build):

```
79eba1c72efb5da013d8ed964147af6312b446137336bc483ab8bac1d6a1c104  llama-bench
427631eee8ab5a27ea0cbb91b1a4ef942c30f57883b397824a2bd82078491806  libggml-hip.so.1.3.0
71211c35222a2a835119815848414060b3cca829ee9e3fc285ff2427ff6d5b44  libllama.so.1.2.0
18f369421ac602f49d34d1df4bd9a446b117cac86d107e47e15118c403c12110  llama-server
```

Command:
```
bench/run.py b abs iter33-diag-pf-tg8 "$BIN/llama-bench" 0 --pp 0 --tg 8 --reps 1 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1 --env GGML_CUDA_PREFETCH_DEBUG=1
```
- rc = 0
- sclk 1822/2921 MHz; value 20.40 ± 0.00 t/s (tg8)
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter33-diag-pf-tg8/abs-pp0-tg8@d0-1.log`
- summary: `/var/home/fine/llama-swap/bench/direct/results/runs/iter33-diag-pf-tg8/summary.tsv`
  (`2026-12-20T14:40:51+0530  iter33-diag-pf-tg8  abs  pp0-tg8@d0  ROCm0  1  20.40  0.00  llama-bench  d830ee1d37c6+dirty  sclk 1822/2921MHz`)
- prefetch debug lines: **present**. No error/trap.
- Debug lines verbatim:

```
[iter33-pf] set_weight_prefetch called=1 backend=ROCm0 device=0 enable=1 before{ev0=(nil) ev1=(nil) stream=(nil) sink=(nil)} after{ev0=0x5949396e2300 ev1=0x594939661300 stream=0x59fb55083a00 sink=0x6e3a35200000} sink_created=1 weight_prefetch=1
[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16 nodes=5512
[iter33-pf] graph_eval use_cuda_graph=0 update=0 weight_prefetch=1 concurrent_events=0 internal_async_open=0 device=0 cc=0x1001152 rdna35=1 pf_on=1 plan_start=0 plan_segments=0 plan_empty=1
[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16 nodes=5512
[iter33-pf] graph_eval use_cuda_graph=1 update=1 weight_prefetch=1 concurrent_events=0 internal_async_open=0 device=0 cc=0x1001152 rdna35=1 pf_on=1 plan_start=0 plan_segments=0 plan_empty=1
[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16 nodes=5512
[iter33-pf] graph_eval use_cuda_graph=0 update=0 weight_prefetch=1 concurrent_events=0 internal_async_open=0 device=0 cc=0x1001152 rdna35=1 pf_on=1 plan_start=0 plan_segments=0 plan_empty=1
[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16 nodes=5512
[iter33-pf] graph_eval use_cuda_graph=1 update=1 weight_prefetch=1 concurrent_events=0 internal_async_open=0 device=0 cc=0x1001152 rdna35=1 pf_on=1 plan_start=0 plan_segments=0 plan_empty=1
```

## Stage-0 re-run on amended binary (2026-12-20)

Amended, debug-free candidate binary
(`/var/home/fine/llama-swap/bench/direct/src/llama-iter33/build/bin`):

```
79eba1c72efb5da013d8ed964147af6312b446137336bc483ab8bac1d6a1c104  llama-bench
860d2463b0c0130889301612486bd3b39eaa90427e75b972c0e612f86f298d39  libggml-hip.so.1.3.0
18f369421ac602f49d34d1df4bd9a446b117cac86d107e47e15118c403c12110  llama-server
```

`strings libggml-hip.so.1.3.0 | grep -c -E 'iter33-pf|GGML_CUDA_PREFETCH_DEBUG'`
= 0; `ggml_cuda_prefetch_kernel` symbol present (9 string matches). Header sha
`d830ee1d37c6+dirty`.

Pre/post preconditions: `pgrep` llama-bench/perplexity/server/mtmd-cli/rocprofv3
empty (rc=1), `tuned-adm active` = `gpu-first`,
`/sys/firmware/acpi/platform_profile` = `performance`, busy pgrep
(ninja/cc1plus/hipcc/llama-quantize/xz/zstd) empty (rc=1),
`power_dpm_force_performance_level` = `auto` (persistent clocks not touched),
`BENCH_ALLOW_BUSY` never set.

### Step 1 — d0 decode traces

All commands use fixed env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` and arm env
`GGML_CUDA_DECODE_WEIGHT_PREFETCH=0|1`; both rc=0, no error/trap lines in logs.

- `bench/run.py p iter33-s0b-trace-tg-d0-off "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0`
  - rc=0, sclk 2063/2977 MHz, traced tg128 diagnostic 21.77 ± 0.00 t/s,
    total calls 229613, 128 decode bins median 38.1 ms/bin
  - prefetch kernel in CSV: 0 lines (absent)
  - log: `$BENCH_ROOT/results/runs/iter33-s0b-trace-tg-d0-off/trace-tg128@d0.log`
  - report: `.../iter33-s0b-trace-tg-d0-off/trace-tg128@d0.txt`
  - csv: `.../iter33-s0b-trace-tg-d0-off/trace-tg128@d0_kernel_trace.csv`
- `bench/run.py p iter33-s0b-trace-tg-d0-on "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1`
  - rc=0, sclk 1680/2980 MHz, traced tg128 diagnostic 19.97 ± 0.00 t/s,
    total calls 244963, 128 decode bins median 49.8 ms/bin
  - `ggml_cuda_prefetch_kernel` in raw CSV: 15480 lines; report row
    `ggml_cuda_prefetch_kernel(ggml_cuda_prefetch_arg    15350      76.8    1179.2   18.1`
    (15350 calls in decode window, mean 76.8 µs/call, 1179.2 ms total, 18.1 %)
  - log: `$BENCH_ROOT/results/runs/iter33-s0b-trace-tg-d0-on/trace-tg128@d0.log`
  - report: `.../iter33-s0b-trace-tg-d0-on/trace-tg128@d0.txt`
  - csv: `.../iter33-s0b-trace-tg-d0-on/trace-tg128@d0_kernel_trace.csv`

Step 1 condition met (on rc=0, prefetch kernel count >0); proceeded to step 2.

### Step 2 — untraced tg128@d0 r3 order-reversed block, --gtt-trace

Each: `bench/run.py b abs <tag> "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=<0|1>`.
All rc=0, no OOM/trap/error lines in logs.

| run | arm | value (t/s) | sd | sclk (MHz) | gtt_base | gtt_peak | gtt_tail | log/summary dir |
|---|---|---|---|---|---|---|---|---|
| iter33-s0b-tg128-off-r1 | off | 23.51 | 0.71 | 2248/3000 | 77.5 MiB | 19116.9 MiB | 19116.9 MiB | `$BENCH_ROOT/results/runs/iter33-s0b-tg128-off-r1/` (`abs-pp0-tg128@d0-1.log`, `gtt-trace-abs-pp0-tg128@d0-1.json`, `summary.tsv`) |
| iter33-s0b-tg128-on-r1 | on | 21.34 | 0.71 | 2249/2999 | 18733.5 MiB | 19117.3 MiB | 19117.3 MiB | `.../iter33-s0b-tg128-on-r1/` (`abs-pp0-tg128@d0-1.log`, `gtt-trace-abs-pp0-tg128@d0-1.json`, `summary.tsv`) |
| iter33-s0b-tg128-on-r2 | on | 21.39 | 0.77 | 2113/3000 | 77.5 MiB | 19117.3 MiB | 19117.3 MiB | `.../iter33-s0b-tg128-on-r2/` (same filenames) |
| iter33-s0b-tg128-off-r2 | off | 23.50 | 0.69 | 2207/3000 | 18733.5 MiB | 19211.5 MiB | 19211.5 MiB | `.../iter33-s0b-tg128-off-r2/` (same filenames) |

Raw summary rows:
```
2026-12-20T14:52:08+0530	iter33-s0b-tg128-off-r1	abs	pp0-tg128@d0	ROCm0	3	23.51	0.71	llama-bench	d830ee1d37c6+dirty	sclk 2248/3000MHz	 gtt_base=77.5MiB gtt_peak=19116.9MiB gtt_tail=19116.9MiB
2026-12-20T14:52:55+0530	iter33-s0b-tg128-on-r1	abs	pp0-tg128@d0	ROCm0	3	21.34	0.71	llama-bench	d830ee1d37c6+dirty	sclk 2249/2999MHz	 gtt_base=18733.5MiB gtt_peak=19117.3MiB gtt_tail=19117.3MiB
2026-12-20T14:53:37+0530	iter33-s0b-tg128-on-r2	abs	pp0-tg128@d0	ROCm0	3	21.39	0.77	llama-bench	d830ee1d37c6+dirty	sclk 2113/3000MHz	 gtt_base=77.5MiB gtt_peak=19117.3MiB gtt_tail=19117.3MiB
2026-12-20T14:54:16+0530	iter33-s0b-tg128-off-r2	abs	pp0-tg128@d0	ROCm0	3	23.50	0.69	llama-bench	d830ee1d37c6+dirty	sclk 2207/3000MHz	 gtt_base=18733.5MiB gtt_peak=19211.5MiB gtt_tail=19211.5MiB
```
Raw GTT note: gtt_base alternates 77.5 / 18733.5 MiB across consecutive runs
(off-r1 77.5, on-r1 18733.5, on-r2 77.5, off-r2 18733.5); peak/tail:
off-r1 19116.9, on-r1 19117.3, on-r2 19117.3, off-r2 19211.5 MiB. No OOM.
