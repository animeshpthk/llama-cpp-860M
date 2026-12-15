# Profiling gfx1152 without and with privileges

## What we can get without root

- `GGML_VK_PERF_LOGGER=1` + `bench/tools/vk_perf.py LOG --steps N`: per-op time
  from the logged steps; the last block is the health check, not prefill
  (`bench/parse_vk_perf.py` is the legacy result-log parser, whose prefill mode
  aggregates the measured blocks instead of taking the tail).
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

debugfs is not feasible on this host, so `umr` and `RGP` are out. The rootless
path is `VK_KHR_performance_query` plus `VK_KHR_pipeline_executable_properties`
and calibrated timestamps. Deep SQ/TCP/TCC counters would need a different host
or kernel; not pursued.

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
