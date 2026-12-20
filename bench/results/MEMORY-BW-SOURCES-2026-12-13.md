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

## Real shape: 16K prefill is not bandwidth-bound (2026-12-13)

`llama-bench -p 16384 -n 0 -d 0 -r 3` on `igpu-20261213` HIP, inside
`dram_counters.py`:

| group | bytes | GB/s over 245 s | share of the 89 GB/s ceiling |
|---|---:|---:|---:|
| read | 6.99 TB | 28.49 | |
| write | 2.45 TB | 9.93 | |
| total | 9.44 TB | **38.4** | **43 %** |

Prefill at 292.8 t/s uses less than half of the achievable DRAM bandwidth, so
the 8-CU/instruction budget is the limiter, not memory. This settles the
roofline argument for the fusion work: cutting instructions and launches is the
right lever; there is no bandwidth wall to hit first.

## Event encodings (Zen 5 tables, kernel source)

Named events are not exported, but the kernel's perf JSON has the codes:

| counter | encoding | meaning |
|---|---|---|
| DF DRAM read channel N | `EventCode 0x1f + 0x40*N`, `UMask 0xffe` | read data beats, 64 B each |
| DF DRAM write channel N | `EventCode 0x1f + 0x40*N`, `UMask 0xfff` | write data beats, 64 B each |
| UMC CAS commands | `EventCode 0x0a`, `rdwrmask 0x1` (rd) / `0x2` (wr) | 32 B per CAS on DDR5 |

`amd_df` format: event bits 0-7 and 32-37, umask bits 8-15 and 24-27, which is
why channel 4+ needs the upper event bits. Four channels here, so the four read
events fit one pass and the four write events need a second; both are 64 B per
count, which is the byte count directly.

Reader: `bench/tools/dram_counters.py --probe`, `--group read|write -- <cmd>`.

## Calibration: counters vs the op proxy (2026-12-13)

`PEAK_CASE=dram_add peak_ops_hip 2000 1` (256 MiB arrays, 768 MB traffic/rep,
2000 reps) with `dram_counters.py` around it. Four channels summed, 64 B/beat,
idle background 3.3 GB/s subtracted by comparing against the expected traffic:

| group | beats (4 ch) | bytes | GB/s over 19.5 s | expected bytes |
|---|---:|---:|---:|---:|
| read | 1.81e10 | 1.1598 TB | 59.5 | 1.0737 TB + 0.064 TB background |
| write | 8.95e9 | 0.5729 TB | 29.3 | 0.5369 TB + background |

Total **88.8 GB/s** against the proxy's **89.6 GB/s** (0.9 % apart), and the byte
counts land within 2-7 % of the known traffic. Conclusions:

- the encodings and the 64 B/beat conversion are correct on this part;
- `dram_add`'s 84-94 GB/s (clock-dependent) is a real mixed-stream number, not
  an artifact of the add kernel;
- the proxy is now calibrated, so the cheap `peak_ops` number can be trusted
  when the counters are unavailable.

Method notes: a short run cannot be used (idle background is ~3.3 GB/s, so a
1 GiB copy is mostly background); run >= 1 TB of traffic. `peak_ops` without
`PEAK_CASE` runs every case and takes ~85 s, which also swamps the measurement.

## To unblock (one root action, then no root)

This box has `run0` instead of `sudo` and a **read-only `/usr`** (immutable OS),
so `setcap` on `/usr/bin/python3.15` fails with EROFS. Two routes that work:

```
# a) relax the sysctl for this session (does not survive reboot)
run0 sysctl -w kernel.perf_event_paranoid=-1

# b) capability on a copy of the interpreter (survives reboot, /usr untouched)
cp /usr/bin/python3.15 ~/bin/python3.15-perf
run0 setcap cap_perfmon+ep /home/fine/bin/python3.15-perf
~/bin/python3.15-perf bench/tools/dram_counters.py --probe
```

Check with `--probe` either way: it must print `ok` and a count, not
`Permission denied`. Running the whole script under `run0` also works for
calibration, but not for model runs (the memory guard uses `systemd-run --user`,
which needs the user session). Then a raw-syscall reader can collect
`amd_umc_*` command counts around a workload with no `perf` binary. Validate it
by reproducing the 102.3 GB/s proxy on the same `dram_add` kernel before trusting
it on a model run.

Not measurable today, and not needed for any current claim: every roofline
number in `docs/ROOFLINE.md` is a measured op, and the DRAM figure is stated as
80 % of a stated peak, not as a counter result.

## Addendum 2026-12-20 — same-session PMU ceiling calibration

Re-ran the `dram_add` stream on the current `d830ee1d3` baseline with the
`amd_df` read/write counters and idle subtraction (1-rep control + 2000-rep
target, 2 s idle before/after): read **62.60 GB/s** + write **31.13 GB/s** =
**93.71 GB/s net mixed** (96.72 raw including 3.01 GB/s idle) over 17.075 s;
measured net bytes match nominal 1999×768 MiB within 0.5–0.9 %. Same-run
`peak_ops` op proxy is 94.38–94.61 GB/s (0.7–1.0 % above the PMU net ceiling).
The earlier 102.3 GB/s proxy was a dated measurement at different conditions;
use the same-session 93.7 GB/s PMU mixed ceiling for the 2026-12-20 profile.

Then measured pure directions because actual model traffic is not 2:1 (prefill
is 2.3–11:1 read:write raw; decode is ≥15:1): `dram_read` (`ggml_sum_rows` over
256 MiB) **101.37 GB/s net** (raw 103.49; proxy 103.64–103.84; nominal
−0.56 %), `dram_write` (`ggml_fill_inplace`, 256 MiB) **93.02 GB/s net** (raw
93.79; proxy 92.28–92.34; nominal −0.12 %). Pure read is ~8 % faster than
mixed/pure write; use 101.4 GB/s pure-read for decode roof claims (Muse decode
81.0 GB/s net = ~80 %, Qwen 60–61 %, Gemma 66–67 %). Details and commands:
`PMU-DRAM-PROFILE-2026-12-20.md` §Same-session practical DRAM ceilings:
mixed and pure directions. Caveats: `peak_ops` clock fields read `?` (card0
sysfs path), only `gpu-first` profile state was confirmed; streams are ggml
kernels, not hand-tuned microbenchmarks.
