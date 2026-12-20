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
sampler CPU/faults/I/O/GGUF RSS/sclk, `bench/tools/host_profile.py` wall-vs-kernel
bins), `bench/run.py b/suite --dram read|write` (`amd_df` PMU DRAM bytes with
llama-bench progress phase markers and idle baseline), in-band `op` sclk,
`run.py server --spec-profile/--trace`, llama-bench and server end-to-end,
static ISA/objdump metadata (`RDNA35-ISA-ROOFLINE`, `MODEL-ISA-AUDIT`,
`MUSE-ISA`), `amdgpu_top`, and independent
`VK_KHR_pipeline_executable_properties` (not yet wired into the harness).

Remaining gaps:

- **Host/async timeline depth and attribution:** `run.py host` captures only
  d0 Qwen4 PLE so far (d16K trace allowed; d64K needs `--allow-deep-trace`).
  The 7.6 ms decode host gap is aggregate `idle_host`; there is no named phase
  timer for PLE/graph splits/input copies. Server async phase brackets are
  perturbed/absorbed by pending prefill and need source-timestamp or default-off
  phase timers. Continuous llama-server/llama-swap request paths, tokenization,
  scheduler, slot restore/checkpoint and image/audio host costs are unprofiled.
- **DRAM PMU wired into `run.py` and profiled; no GPU shader/stall counters:**
  `amd_df` / `amd_umc_0..3` PMUs are exposed and work through a CAP_PERFMON
  Python copy (`BENCH_PERF_PYTHON`, `~/bin/python3.15-perf`;
  `dram_counters.py --probe` opens channel 0). `run.py b/suite --dram
  read|write` samples data-beat bytes with `llama-bench --progress` phase
  markers and idle baseline (artifact `dram-*.json`, README/METHOD). First
  workload profile done (`PMU-DRAM-PROFILE-2026-12-20.md`; Qwen4/Gemma4-26B/
  Muse d0/d16K qwen prefill+decode, 24 runs). It counts platform-wide DRAM
  (GPU+CPU+background) and cannot give per-kernel or GPU-only attribution;
  idle baseline varies by phase/session, so read raw and net. Debugfs
  `/sys/kernel/debug/dri` is absent even for admin, so UMR/RGP and deep
  SQ/TCC/shader counters are unavailable; a debugfs GPU VM is not viable on
  this integrated APU. `amdgpu_top` remains whole-run time-filtered rates.
  Vulkan rootless `VK_KHR_performance_query` is available in principle but not
  implemented in `bench/tools`.
- **Short-op clocks:** `run.py op` sclk now records target-process samples, but
  the mean includes process init/ramp; tiny ops still need longer repeated
  loops or a warmed-clock check, not a single short run.
- **Serving/workload coverage:** Gemma 4×128K decode is warm-cache; uncached
  concurrent prefill, multi-stream async isolation, checkpoint restore and
  multimodal (Muse/Gemma/E4B) serving are not profiled. Qwen host traces at
  depth and Gemma-26B per-kernel runtime traces are incomplete (its DRAM byte
  profile is in `PMU-DRAM-PROFILE-2026-12-20.md`); Gemma SWA decode q8_0
  share and D=256 WMMA spill path (static audit only) need targeted profiles.
- **Power/thermal attribution:** sclk is sampled; package power/temperature
  per phase are not in `run.py`, so shared 65 W CPU/GPU throttling can be seen
  only as run-to-run noise unless `amdgpu_top` is run separately.

Useful docs/references: `HARDWARE-gfx1152.md`, `ROOFLINE.md`, `METHOD.md`,
`RDNA35-ISA-ROOFLINE-2026-12-18.md`, `MODEL-ISA-AUDIT-2026-12-19.md`,
`MUSE-ISA-2026-12-19.md`, `HOST-STAGE-PROFILE-2026-12-20.md`,
`PMU-DRAM-PROFILE-2026-12-20.md`,
`DECODE-BUDGET-2026-12-14.md`, `GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
`MUSE-PROFILE-2026-12-19.md`, `PP2048-0-16K-PROFILE-2026-12-15.md`,
`FUSION-INVENTORY-2026-12-13.md`, `OPTIMIZATION-STRATEGY-SYNTHESIS-2026-12-17.md`,
and the AMD ROCm GPU specs / RDNA3.5 ISA section references in `HARDWARE-gfx1152.md`.
