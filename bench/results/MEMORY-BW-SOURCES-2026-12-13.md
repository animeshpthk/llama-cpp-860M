# Memory-bandwidth sources on gfx1152: what is readable and what is not

Question: can DRAM bandwidth be measured with the `amd_df` / `amd_umc_*` PMUs
instead of the ggml-op proxy? Short answer: the PMUs are present and correct, but
they need `CAP_PERFMON`, which this session does not have. The proxy stands.

## What exists

```
/sys/bus/event_source/devices/amd_df        type 11   format: event 0-7,32-37  umask 8-15,24-27
/sys/bus/event_source/devices/amd_umc_0..3  type 13-16 format: event 0-7  rdwrmask 8-9
/sys/bus/event_source/devices/amd_l3        type 12
```

The four UMCs are the memory channels, so `amd_umc_*` is the direct source for
DRAM bytes (command counts, not sectors, so it needs the channel width to convert
if a byte counter is not among the events). No named events are exported: raw
event codes from the AMD PPR are required.

## Why they cannot be used here

Measured 2026-12-13 with a direct `perf_event_open` syscall (no `perf` binary
needed; `uname -r` 7.3.6, `kernel.perf_event_paranoid=3`, uid 1000, no sudo):

| PMU | attrs | result |
|---|---|---|
| `software` cpu-clock, self | `exclude_kernel=1` | opens, counts |
| `cpu` cycles, self | `exclude_kernel=1` | opens, counts |
| `amd_df`, `amd_umc_0..1`, `amd_l3` | `pid=-1, cpu=0` | **EACCES** |
| same | `exclude_kernel=1` | EINVAL (uncore PMUs do not support it) |

Uncore PMUs call `perfmon_capable()` in their init, so `EACCES` is expected
without `CAP_PERFMON`; lowering `perf_event_paranoid` alone does not help. There
is also no `perf` binary on the host or in the container, and `rocprofv3 --pmc`
returned no counter file on a test run, so the GPU PMC path is blocked the same
way (it uses the same kernel facility).

## The proxy we use, and its ceiling

`bench/tools/peak_ops` case `dram_add`: f32 `add` over 64M elements (256 MiB per
array, 768 MB of traffic per rep), 3 warmups + 10 reps, median.
**102.3 GB/s** = 80 % of 128 GB/s. That 128 is LPDDR5X-8000 on a 128-bit bus
(`mclk` reported 1000 MHz; 8 Gt/s x 16 B), matching both TechPowerUp and
`amdgpu_top`. The op is a 2-read + 1-write mix, so it measures mixed traffic, not
the per-direction peak.

## To unblock (one root action, then no root)

Either grant the capability to the interpreter that runs the harness:

```
sudo setcap cap_perfmon+ep /usr/bin/python3
```

or run the counter script once under root. Then a raw-syscall reader can collect
`amd_umc_*` command counts around a workload with no `perf` binary. Validate it
by reproducing the 102.3 GB/s proxy on the same `dram_add` kernel before trusting
it on a model run.

Not measurable today, and not needed for any current claim: every roofline
number in `docs/ROOFLINE.md` is a measured op, and the DRAM figure is stated as
80 % of a stated peak, not as a counter result.
