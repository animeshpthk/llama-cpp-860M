# Host-stage profiling method + first Qwen4 PLE host path capture (2026-12-20)

Status: **method implemented and validated; first Qwen4 PLE host path measured
at d0 prefill + d0 decode. Depth 16K/64K/384K and server async runs were not
measured in this pass.** No source/model patch; baseline unchanged.

## Question

Kernel-only traces cannot see host CPU work between GPU dispatches: the Qwen4
PLE n-gram hash/prefetch/CPU `get_rows` path on the lazy 20.27 GiB engram
table, input copies, graph splits and HIP API waits. Build a host-stage /
wall-vs-kernel profiling method, then apply it to the current Qwen4 baseline.

## Method

Added to the harness:

- `bench/run.py host TAG BIN DEPTH ...` wraps `llama-bench` in `rocprofv3
  --runtime-trace` (default; HIP API + memory copies + kernels) or
  `--kernel-trace` (lightest floor) / `--sys-trace`, and runs a read-only
  `HostSampler` thread sampling only the target process from `/proc` while it
  is alive: per-thread CPU, minor/major faults, I/O, RAM, RSS/PSS per `.gguf`
  mapping from `smaps`, and in-band sclk.
- `bench/tools/host_profile.py` cuts anchor bins (each `qsa=10` indexer group =
  one 512-token prefill ubatch or one decode token), and computes per bin:
  period wall (anchor `i` → anchor `i+1`), kernel + memory-copy union,
  `host_gap = wall - gpu_busy`, split into GPU-idle time inside any HIP API
  interval (`idle_api`) vs host time outside HIP API (`idle_host`). It also
  integrates the sampler over the complete measured bins.
- `run.py op` now records in-band sclk sampled only while `test-backend-ops` is
  alive (previously the `sclk` column was empty for `op`).
- Docs: `bench/README.md` and `bench/docs/METHOD.md` §Host-stage profiling.
- Outputs per `host` run under `$BENCH_ROOT/results/runs/<TAG>/`: trace CSVs,
  `host-<shape>.log`, `host-<shape>.txt`, `host-sampler-<shape>.json`,
  `host-bins-<shape>.tsv`, `host-report-<shape>.json`, `summary.tsv`
  (`kind=host`).

**Caveats.** Tracing perturbs host timing. `--runtime-trace` instruments every
HIP API call and inflates host CPU; `--kernel-trace` still adds per-dispatch
profiling. Always compare both modes and an untraced same-binary e2e arm before
attributing the gap to a specific host stage. `idle_host` is aggregate host CPU
outside HIP API, not a named function. GGUF mapping RSS is mapped PTE residency,
not the whole page cache (`MADV_WILLNEED` readahead shows in `read_bytes`).

## Environment / commands

- Baseline source `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`
  (upstream `075e6c75d9` + 6 patches), build13526, binary
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench`; logs
  report `build: d830ee1d3 (13526)`. `summary.tsv` bin sha `8f2b1aed1916+dirty`
  is the harness repo HEAD (the binary lives under `build-igpu/` in the harness
  checkout) at measurement.
- Qwen4-35B-A3B UD-IQ4_XS, `-fa on -ngl 999 -lm mmap -lzm on -ot
  per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`, `qsa=10`, GPU `ROCm0`; `gpu-first`
  TuneD profile (`platform_profile=performance`), `MemoryMax=27G`.
- All GPU runs by the `tester` subagent only, through `bench/run.py`; no
  build/other GPU work concurrent.

Captures in order:

```
bench/run.py host hostprof-ple-pp2048-d0 BIN 0 --pp 2048 --reps 2 --dev ROCm0 --sample-interval 0.05
bench/run.py host hostprof-ple-tg8-d0 BIN 0 --tg 8 --reps 2 --dev ROCm0 --sample-interval 0.05
bench/run.py host hostprof-ple-pp2048-kern-d0 BIN 0 --pp 2048 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel
bench/run.py host hostprof-ple-tg64-rt-d0 BIN 0 --tg 64 --reps 2 --dev ROCm0 --sample-interval 0.05
bench/run.py host hostprof-ple-tg64-kern-d0 BIN 0 --tg 64 --reps 2 --dev ROCm0 --sample-interval 0.05 --trace-mode kernel
bench/run.py b abs hostprof-ple-tg128-ctl BIN 0 --pp 0 --tg 128 --reps 3 --dev ROCm0
bench/run.py op hostprof-op-gdn-sclk BIN/test-backend-ops GATED_DELTA_NET \
  --case "head_count=32,head_size=128,n_seq_tokens=512" --dev ROCm0
```

`hostprof-ple-tg8-d0` is retained as the short-run ramp lesson: its 0.84 s
window had mean sclk 2215 MHz and 56.0 ms/token; do not use it for steady
decode. `hostprof-ple-tg64-*` replaces it for steady decode.

## Prefill `pp2048@d0` — runtime vs kernel trace

Complete measured bins (last 8 selected = warmup excluded; final bin has no
next anchor so 7 complete wall periods; includes the rep1→rep2 prompt boundary):

| capture | traced t/s | wall ms mean (median, range) | kernel sum | gpu busy | host gap mean (median) | idle_api / idle_host |
|---|---:|---:|---:|---:|---:|---:|
| `hostprof-ple-pp2048-d0` (runtime) | 396.36 ± 1.22 | 1275.6 (1250.7, 1247.7–1402.6) | 1244.0 | 1244.3 | 31.3 (12.3) | 11.8 / 19.5 |
| `hostprof-ple-pp2048-kern-d0` (kernel) | 395.18 ± 0.16 | 1281.5 (1256.8, 1253.5–1409.5) | 1251.4 | 1251.4 | 30.0 (11.5) | 0 / 30.0 |

Per-bin gap pattern is the same in both modes: normal 512-token ubatches are
**~11.5–12.3 ms** (median 12.3 runtime / 11.5 kernel), while every 4th ubatch
(prompt boundary, after the per-rep `llama_synchronize` exposes the next
prompt's first-ubatch preparation) is **~134–136 ms**: 134.0 ms (runtime; 123.9
ms outside HIP API) and 136.3 ms (kernel-only). It is not an API-tracing
artifact.

Sampler window (8.93–8.97 s, 7 complete bins, sclk median 2970 MHz):

| capture | CPU (util) | minflt (per 512 ubatch) | read_bytes | GGUF Rss end (start) | shard2 delta |
|---|---:|---:|---:|---:|---:|
| runtime | 9.87 s (1.11 CPU, trace-inflated) | 61,882 (~8.8k) | 205.4 MiB (~29.3 MiB/ubatch) | shard1 231 (109), shard2 393 (131) MiB | +261 MiB |
| kernel | 14.83 s (1.65 CPU, trace-inflated) | 58,154 (~8.3k) | 202.5 MiB (~28.9 MiB/ubatch) | shard1 232 (130), shard2 393 (164) MiB | +229 MiB |

Raw 50 ms samples around the prompt-boundary gap show bursts of ~8.4k minor
faults and ~60 MiB of reads over ~0.25 s immediately before the next prompt's
first GPU kernels, consistent with the PLE host gather/prefetch preparation
(8,192 PLE rows per 512-token ubatch, ≈1 minor fault/row). `rchar=0`, so the
reads are mmap page-fault/readahead traffic, not read syscalls.

## Decode `tg64@d0` — steady 128-token window

127 complete token periods (final bin has no next anchor):

| capture | traced t/s | wall ms mean (median, p10–p90) | kernel sum | host gap mean (median) | idle_api / idle_host |
|---|---:|---:|---:|---:|---:|
| `hostprof-ple-tg64-rt-d0` (runtime) | 20.25 ± 0.83 | 49.29 (48.33, 47.03–52.42) | 41.42 | 7.85 (7.02) | 5.42 / 2.44 |
| `hostprof-ple-tg64-kern-d0` (kernel) | 19.75 ± 0.68 | 50.56 (49.58, 48.43–53.84) | 42.93 | 7.64 (6.86) | 0 / 7.64 |
| `hostprof-ple-tg128-ctl` (untraced `b abs`, r3) | 21.14 ± 0.59 | 47.30 implied | — | — | — |

Host gap is **~7.6–7.9 ms/token (15–16 % of traced wall)** in both trace modes,
so it is not solely runtime HIP-API tracing. The traced arms are 2.1–3.3
ms/token slower than the same-session untraced control (which itself is
r3/clock-ramp limited; not a published number). Decode `idle_host` outside HIP
API is only 2.44 ms in runtime mode while kernel-only puts all 7.64 ms in
`idle_host`, confirming the split depends on trace instrumentation; do not
attribute the 7.6 ms to PLE alone without a phase timer/ablation.

Sampler window (6.26–6.42 s, sclk median 2862–2887 MHz, p10 window includes
clock ramp; 127 tokens):

| capture | CPU (util) | minflt/token | majflt/token | read_bytes (per token) | GGUF Rss end (start) |
|---|---:|---:|---:|---:|---:|
| runtime | 6.48 s (1.03 CPU) | 70.7 | 0.33 | 294.8 MiB (**2.32 MiB/tok**) | shard1 7.7 (0.1), shard2 8.0 (0.1) MiB |
| kernel | 8.40 s (1.31 CPU) | 77.3 | 0.34 | 294.6 MiB (**2.32 MiB/tok**) | shard1 7.5 (0.1), shard2 7.8 (0.1) MiB |

The read volume is identical across both trace modes (~2.32 MiB/token for 16
PLE rows ≈ 145 KiB read per row) while mapped GGUF RSS grows only ~120 KiB/token
(~15 MiB over 127 tokens), i.e. **~19× readahead-to-mapped amplification** on
the lazy PLE mapping. That matches per-row `MADV_WILLNEED` on Linux triggering
readahead beyond the 136 B row. This is the strongest actionable decode host
finding of the pass; total fault counts include other host allocations (70–77
minor faults/token > 16 PLE rows), so only the read volume and mapping identity
are directly PLE-consistent.

## Short-op sclk validation

`bench/run.py op hostprof-op-gdn-sclk ... GATED_DELTA_NET --case
"head_count=32,head_size=128,n_seq_tokens=512"` returned `1089.30 us/run` and
now writes `sclk 1637/2665MHz` (target-process in-band samples; 1816 runs in
the perf loop). Sclk was previously blank for `op`; this validates the
short-op clock field and confirms the mean includes process init/ramp, so it is
a reject-cold-run guard, not a steady-work clock.

## Verdict

- **Method accepted:** `run.py host` + `host_profile.py` produce usable
  wall-vs-kernel bins and host-window evidence; kernel-only vs runtime cross-check
  separates real host gaps (prefill prompt-boundary spike, decode ~7.6 ms gap)
  from API-trace inflation; op sclk is populated.
- **Qwen4 PLE host path is material and page-fault/readahead-dominated on this
  30 GiB host.** Prefill exposes ~134 ms per prompt boundary (~2.6 % of a
  d0 `pp2048` run) and reads ~29 MiB per ubatch with ~8.3k minor faults; decode
  reads ~2.32 MiB/token while mapping only ~120 KiB/token, consistent with
  per-row `MADV_WILLNEED` readahead. Prefill/serve at 16K–384K, warm page-cache
  states, and direct PLE phase timing are still unmeasured.
- **Next target (`qwen4-ple-host-profile`, high):** test a default-off/adaptive
  madvise/prefetch path (strix `LLAMA_PLE_ADVISE=2`/mincore warm skip or no
  per-row `madvise` when the table is warm) and/or hot-row cache / async ring
  (upstream PR #33976) on this baseline; measure paired prefill + decode at
  d0/d16K/d64K with same-binary untraced controls and the KLD/PPL gates. Do not
  quote a speed projection from this diagnostic alone.

## Follow-up (iter32, 2026-12-20): the madvise attribution was falsified

The planned `LLAMA_PLE_ADVISE` Stage-0 ablation was built, reviewed and run
(`PLE-ADVISE-iter32-2026-12-20.md`, `TUNING-PLAN-iter32.md`,
`TUNING-EVIDENCE-iter32.md`). Skipping per-row `MADV_WILLNEED` (`=0`) or using
the adaptive skip (`=2`) did **not** reduce sampled `read_bytes` (~2.30–2.37
MiB/token all arms), did not reduce the decode host gap (`=2` 8.54 ms vs `=1`
7.55 ms kernel), increased major faults (42→2,137 decode; 17→5,946 prefill),
and regressed untraced `tg128@d0` by 3.4 %. **The 19× readahead-to-mapped
identity above is not explained by the per-row madvise policy; do not attribute
the PLE host gap to `MADV_WILLNEED` without new phase-timed evidence.**
Rejected at Stage-0, no production patch, no Tier-1 depths run.
