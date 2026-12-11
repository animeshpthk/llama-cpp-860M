# Profiling gfx1152 without and with privileges

## What we can get without root

- `GGML_VK_PERF_LOGGER=1` + `parse_vk_perf.py`: per-op time; the last block is
  the measured step, not the context fill.
- `amdgpu_top -J -n 0 -s 250`: GRBM/GRBM2, `average_dram_reads/writes` (MB/s,
  time-filtered), clocks, power, per-process fdinfo. Whole-run, not per dispatch.
  Note `average_dram_reads` is a filtered rate, not a byte counter; do not
  integrate it as if it were cumulative.
- `VK_KHR_performance_query` — exposed by RADV; enumerate the counters it
  actually offers, then enable them around one dispatch. This is the first
  rootless counter path.
- `VK_KHR_pipeline_executable_properties` — exposed; VGPR/SGPR/LDS/spills/
  occupancy and internal representations per pipeline.
- `RADV_DEBUG=info`, `RADV_DEBUG=spirv`; `spirv-dis`, `spirv-val`.
- ACO debug options (`ACO_DEBUG=...`) from the Mesa build; verify what the
  installed libaco accepts.
- Calibrated timestamps (`VK_KHR_calibrated_timestamps`) for per-dispatch time.

## Current host state (2026-12-11)

- debugfs is **not mounted**: only `tracefs` is on `/sys/kernel/tracing`.
- `umr` is **not installed**, but Fedora 45 packages it (`umr 1.0.11-4.fc45`).
- `/dev/kfd` and `/dev/dri/renderD128` are world-writable; `/dev/dri/card0` is
  `root:video` with an ACL. The user is not in `video`/`render`; use the render
  node or add the group if a tool insists on card0.
- `rgp` is not installed.

## Enabling umr

```bash
# 1. mount debugfs (agent must not run this; user runs it)
sudo mount -t debugfs none /sys/kernel/debug

# 2. install the distro package
sudo dnf install -y umr

# 3. confirm the ASIC is known
umr -l
# expect gfx1152; if it is missing, a newer git build is required
```

`umr` performance counters normally need root (`sudo umr ...`) even with debugfs
mounted. Rootless distrobox maps container root to the user and generally lacks
the capability; a privileged container with `/dev/dri` and
`/sys/kernel/debug` bind-mounted can work, but host `sudo` is simpler. Homebrew
does not package umr.

If `umr -l` does not list gfx1152, stop; do not guess counters. Use
`VK_KHR_performance_query` and pipeline properties instead, or build a newer umr
from source.

## RGP

RGP is a GUI tied to AMD's proprietary Linux graphics stack; RADV counter
support is uncertain. Treat it as optional and later. Do not block the loop on
it.

## What to capture for one op

Per dispatch, where available:

- GPU timestamp start/end, dispatch overhead, median/p95 over reps;
- active waves, waves/SIMD, achieved vs theoretical occupancy;
- stalls: memory, LDS, ALU, waitcnt, export, branch;
- L1/L2 hit/miss, sectors, DRAM read/write, TLB;
- instruction mix, LDS bank conflicts, divergence;
- clocks, power, temperature, throttle;
- per-workgroup min/max, not just the average.

Record the pipeline spec constants and shader hash with the counters; a counter
capture without the exact pipeline variant is not actionable.
