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

## Current coverage and remaining gaps (2026-12-20)

Covered now: `bench/run.py p` kernel traces (64K+ with `--allow-deep-trace`
only; 16K cap default), `bench/run.py host` (runtime/kernel/sys trace + /proc
sampler CPU/faults/I/O/GGUF RSS/sclk + optional `--dram` PMU timeline aligned
to anchor bins with busy/gap split; `bench/tools/host_profile.py` wall-vs-kernel
+ `dram_*` columns), `run.py b/suite --dram read|write` (`amd_df` PMU DRAM bytes
with llama-bench progress phase markers and idle baseline), `run.py server
--dram read|write` (per-rep and slot-action PMU windows; `--image`/`--audio`
multimodal requests), in-band `op` sclk, `run.py server
--spec-profile/--trace`, llama-bench and server end-to-end, static ISA/objdump
metadata (`RDNA35-ISA-ROOFLINE`, `MODEL-ISA-AUDIT`, `MUSE-ISA`), `amdgpu_top`,
and rootless `VK_KHR_performance_query` via `tools/vk_perf_query.cpp` (standalone
compute stream; 16 RADV counters validated) plus independent
`VK_KHR_pipeline_executable_properties` (not yet wired into the harness).

Remaining gaps:

- **Host/async depth and phase attribution:** `run.py host --dram` gives
  0.5 ms time-resolved busy-vs-gap bytes for Qwen4/Gemma d0 decode (gap bytes
  still include CPU/PLE/page-cache/background and boundary blur). Depth host
  traces (d16K+; d64K needs `--allow-deep-trace`) and named CPU phase timers
  are still absent; server async brackets now have a default-off
  `PHASE_TRACE` source probe (`tools/server_phase_timeline_probe.patch`,
  `run.py server --phase-timeline`) plus `phase_power.py` and per-bin host
  sensor means, but continuous llama-server/llama-swap request paths, real
  concurrent slots and multi-image/video serving remain unprofiled.
- **GPU-only/per-kernel counters:** `amd_df`/`amd_umc` and the rootless
  `vk_perf_query` path are available, but HIP per-kernel instruction/stall and
  DRAM counters still need debugfs/UMR/RGP (debugfs absent; integrated APU no
  passthrough VM). VK counters are validated only on a standalone compute
  stream, not hooked into llama.cpp Vulkan backend dispatches; VK VRAM write
  counter needs calibration (1.5× expected on the copy stream) and multi-counter
  queries hit a slow multi-pass path (select one counter per query). Platform-
  wide PMU idle background and `net` uncertainty remain.
- **Short-op clocks:** `run.py op` sclk now records target-process samples, but
  the mean includes process init/ramp; tiny ops still need longer repeated
  loops or a warmed-clock check, not a single short run.
- **Long-context and serving coverage:** 64K decode PMU profiles cover
  Qwen4/Gemma4-26B/Muse and 128K Gemma is measured (J4: 16.17 t/s, 4.024 GB/tok
  net, KV+other 45.6 % of read bytes); 384K, long prefill timed phases and
  uncached concurrent prefill are unmeasured. Spec-decode DRAM accounting (Muse
  DFlash15, Gemma MTP np1/np4), checkpoint restore and one image/audio request
  per model are measured (`PROFILING-GAPS-2026-12-20.md`); repeated cached
  media, multi-image/video, real-chat np4-vs-np1 across models and Gemma SWA
  decode q8_0 share / D256 WMMA spill targeted profiles remain.
- **Power/thermal attribution:** timed runs sample in-run sysfs clocks
  (`sclk`/`mclk`/`fclk`/`socclk`/`dcefclk`), amdgpu edge temperature/PPT,
  k10temp CPU temperature and CPU scaling frequency at ~0.5 s into `sys-*.json`
  (and `host` sampler `sensors`); `host_profile.py` now aggregates per-bin
  sensor means and `phase_power.py` aligns request/prompt/decode/idle windows
  using `started_mono`/`t0_mono`/`t1_mono` (diagnostic only, approximate phase
  boundaries). Clock-normalized or precise per-kernel throttling attribution is
  still absent; shared 65 W CPU/GPU effects remain visible mainly as drift and
  must be diagnosed from the recorded series (or `amdgpu_top` separately).

Useful docs/references: `HARDWARE-gfx1152.md`, `ROOFLINE.md`, `METHOD.md`,
`RDNA35-ISA-ROOFLINE-2026-12-18.md`, `MODEL-ISA-AUDIT-2026-12-19.md`,
`MUSE-ISA-2026-12-19.md`, `HOST-STAGE-PROFILE-2026-12-20.md`,
`PMU-DRAM-PROFILE-2026-12-20.md`, `PROFILING-GAPS-2026-12-20.md`,
`DECODE-BUDGET-2026-12-14.md`, `GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
`MUSE-PROFILE-2026-12-19.md`, `PP2048-0-16K-PROFILE-2026-12-15.md`,
`FUSION-INVENTORY-2026-12-13.md`, `OPTIMIZATION-STRATEGY-SYNTHESIS-2026-12-17.md`,
and the AMD ROCm GPU specs / RDNA3.5 ISA section references in `HARDWARE-gfx1152.md`.
