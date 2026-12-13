# HIP / gfx1152 resources

Purpose: reference for HIP backend work on gfx1152 (build env, data, external docs). Current
state and constraints are in `HANDOFF.md`; method in `docs/METHOD.md`; role
contract in `docs/TUNING-ROLES.md`.

## Read these local evidence files first

- `results/logs/hip-perop/summary-hip-qwen-pp16k.txt`
- `results/logs/hip-perop/summary-vk-qwen-pp16k.txt`
- `results/logs/hip-perop/summary-hip-qwen-tg512.txt`
- `results/logs/hip-perop/summary-vk-qwen-tg512.txt`
- `results/logs/hip-perop/summary-hip-gemma-pp16k.txt`
- `results/logs/hip-perop/summary-vk-gemma-pp16k.txt`
- `results/logs/peak-ops-q4-hip-*.jsonl`, `peak-ops-q4-vk-*.jsonl`
- `results/logs/peak-ops-*-*.jsonl` (f32/f16/q8/q5_K/q6_K/DRAM)
- `results/logs/hip-perop/qwen-vk-pp16k-prof.log`, `qwen-vk-tg512-prof.log`
- iter4's ROOT-CAUSE study (deleted 2026-12-13; `git log --diff-filter=D --name-only -- '*ROOT-CAUSE*'`)

Raw 16K HIP traces are large and remain in the `steambox` container under
`/tmp/qwen_hip_*_kernel_trace.csv`; the summaries are on the host.

## gfx1152 hardware and measured peaks

| item | value |
|---|---|
| GPU | Radeon 860M, gfx1152, GC 11.5.0, RDNA3.5 APU |
| CUs / SP | 8 CU / 512 SP (64 SP/CU) |
| HIP `multiProcessorCount` | **4** for this APU; ggml copies it into `nsm`, so `nsm`-scaled guards are 2x smaller than the CU count suggests |
| Clocks (stock) | sclk up to 3000 MHz (~2.7–2.9 GHz under load), mclk 1000 MHz |
| LDS | 128 KiB per WGP; 64 KiB per Vulkan workgroup |
| L1/L2 | 32 KiB L0 vector per CU; 256 KiB GL1 per shader array; 1 MiB L2 |
| Infinity Cache | none |
| Memory | 128-bit LPDDR5, 128 GB/s peak, UMA/GTT |
| Features | wave32/64, coopmat1 only, int8 dot, no bf16, no fp4 |
| Cache line / sector | 128 B / 32 B |

Vendor/third-party peaks: FP32 6.14 TF, FP16 12.29 TF, INT8 12.29 TOPS,
INT4 24.58 TOPS, DRAM 128 GB/s (TechPowerUp + AMD/ROCm 8 CU table).

Measured ggml practical peaks (8 s burn, ~2.8–3.0 GHz, balanced):

| op | HIP | Vulkan |
|---|---:|---:|
| f32 4096³ | 0.484 | 3.232 |
| f16 4096³ | 4.703 | 4.261 |
| q8_0 4096³ | 5.471 | 5.386 |
| q5_K 4096³ | 4.714 | 3.778 |
| q6_K 4096³ | 4.455 | 4.133 |
| q8_0 FFN 12288×512×2048 | 5.324 | 4.845 |
| q5_K FFN | 4.756 | 3.668 |
| q4_0 4096³ | 5.860 | 5.683 |
| q4_0 FFN | 6.098 | 5.302 |
| DRAM add | 93.9 GB/s | 102.3 GB/s |

Interpretation: HIP wins most quantized MMQ, especially q5_K; q4_0 raw is also
higher, so Gemma's q4_0 loss is the MoE/`MUL_MAT_ID` dispatch; f32 is a broken
path, not a hardware ceiling.

## Qwen4 / Gemma4 per-op 16K evidence

Qwen4 pp16384 @ d0: Vulkan 287.98 ± 0.82, HIP 287.46 ± 0.40 t/s (parity).
Qwen4 tg512 @ d0: Vulkan 21.33, HIP 24.13 (HIP +13%).
Qwen4 tg512 @ d16384: Vulkan 20.06, HIP 18.69 (Vulkan +7%; HIP depth penalty
−22.5% vs Vulkan −6.0%).

Qwen pp16K, HIP vs Vulkan:
- IQ4_XS MMQ 33 vs 40 s; q5_K 22 vs 26; q4_K 20 vs 23; q8_0 ~26 vs ~27.
- FA 25.9 vs 27.2 s (level).
- **GDN 19.8 vs 11.8 s**; **dsv4/HC 14.6 vs 7.7 s**; **concat 5.4 vs 3.2 s**.
- TCP/other: quantize, norms, topk, SSM conv.

Gemma4 pp16384 @ d0: Vulkan 347.82 ± 0.68, HIP 230.30 ± 0.31 t/s.
- HIP `mul_mat_q<q4_0,32>` 135.4 s vs Vulkan `MUL_MAT_ID q4_0` 66.2 s.
- HIP FA 80.5 s vs Vulkan ~53 s.
- Raw q4_0 toy is faster on HIP, so fix the MoE/ID dispatch, not the q4_0
  arithmetic.

## HIP build / run environment

- Container: `distrobox enter steambox` (Arch), ROCm 10.2 stack (`hipconfig --version` reports HIP 7.17.0),
  clang/amdclang 24, hipBLAS/hipBLASLt, rocprofv3 installed.
- Source: `src/llama-hip` on branch `hip/spike` (base `igpu` tag `igpu-20261212`,
  branch commit `bf20001a4`).
- Build:
  ```bash
  cmake -S . -B build-hip -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
    -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=ON
  cmake --build build-hip --target llama-bench llama-perplexity test-backend-ops -j
  ```
- Runtime: **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`** for Qwen4 on this APU,
  `LD_LIBRARY_PATH=/opt/rocm/lib`, profile `balanced`/`dpm=auto`.
- HIP runs can hit the ROCm GTT spin bug: every run must be bounded by
  `timeout --signal=INT --kill-after=...`.
- **HIP memory: use plain GTT allocations, not unified memory.** Measured on
  2026-12-11, Qwen4 IQ4_XS, `-p 512 -n 0`, serialized arms:

  | arm | rc | pp512 t/s | max RSS | RssAnon | RssFile | max GTT |
  |---|---:|---:|---:|---:|---:|---:|
  | HIP `UM=0` 16K | 0 | 267.0 | 16.6 GiB | 0.4 | 15.6 | 20.8 GB |
  | Vulkan 16K | 0 | 262.0 | 19.8 GiB | 0.4 | 18.8 | 20.6 GB |
  | HIP `UM=0` 64K | 0 | 153.9 | 19.1 GiB | 1.1 | 18.9 | 21.5 GB |
  | HIP `UM=1` 64K | 0 | 145.3 | 28.2 GiB | 21.7 | 18.7 | 0.32 GB |

  With `UM=0`, `cudaMalloc` creates real GTT buffer objects: `amdgpu_top`
  shows the allocation, weights stay file-backed through mmap, RSS matches
  Vulkan, and 64K is faster (+5.9% over `UM=1`). GTT total is 24.0 GB, so 128K
  has headroom. With `UM=1`, `hipMallocManaged` overcommits: GTT stays near
  zero, the working set becomes anonymous RSS, and the process is SIGKILLed at
  page touch when host RAM runs out. Do not diagnose HIP memory from GTT when
  unified memory is on; watch process RSS instead.
- A previous "`cudaMalloc failed: out of memory` for 18655 MiB" observation was
  an overlapping second model run, not a GTT limit; never run arms
  concurrently. Size `-c` from sysfs and cap runs with `MemoryMax` where a user
  systemd bus exists.
- The 16K PPL tool needs ~7.6 GiB of f32 logits for the second half of the
  window; with `UM=0` the resident set is ~16.6 GiB, so 16K PPL fits. Under
  `UM=1` it does not.
- The HIP backend shares `ggml/src/ggml-cuda` with CUDA. Keep changes generic
  and architecture-gated; no NVIDIA regression.

## HIP evidence runbook

Every arm goes through `bench/run.py`; the memory guard, the in-run clock and
the trace cap are built in. Attribution is `run.py p` (rocprofv3 kernel trace,
bucketed by ubatch with `tools/trace_bins.py`) and `tools/hip_perop.py` for a raw
per-kernel table.

```bash
bench/run.py b pair <iter> src/llama-hip/build/bin/llama-bench \
  src/llama-hip-tune/build/bin/llama-bench 16384
bench/run.py op <iter> src/llama-hip-tune/build/bin/test-backend-ops \
  DSV4_HC_POST --case "ne=[...]"
bench/run.py p  <iter> src/llama-hip-tune/build/bin/llama-bench 16384
```

The profile run mixes ubatch shapes (512-token and larger depth-fill calls), so
the e2e gate is the interleaved `llama-bench` A/B; use the profiler only for
attribution, and compare the same profile invocation on both arms.

## Candidate kernel targets (choose one)

1. **GDN** — `gated_delta_net_cuda` in `ggml/src/ggml-cuda` (find the exact
   file); Qwen HIP 19.8 vs Vulkan 11.8 s at 16K. Largest Qwen HIP deficit.
2. **dsv4/HC post** — HIP 14.6 vs Vulkan 7.7 s; likely fusion/launch/scheduling.
3. **concat** — HIP 5.4 vs Vulkan 3.2 s; small but simple and generic.
4. **q4_0 `MUL_MAT_ID`** — HIP 135 vs Vulkan 66 s for Gemma MoE; raw q4_0 is
   faster on HIP. Tile/dispatch/ID path, not arithmetic.
5. **FA at 16K (Gemma)** — HIP 80.5 vs Vulkan ~53 s; q4_0 KV / tile paths.
6. **f32 matmul** — 0.484 vs 3.232 TF; route to hipBLAS or fix the kernel.
7. **16K decode** — HIP loses 7% at d16384; q5_K matvec/attention depth.

Rank by deficit × share; prefer one generic, upstreamable change with a clear
mechanism. Do not hardcode Qwen/Gemma shapes, expert counts, or layer indices.

## External references (verified 2026-12-11)

- ROCm GPU specifications (Ryzen AI 7 350 / Radeon 860M / gfx1152):
  https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
- RDNA3.5 ISA reference guide (PDF):
  https://gpuopen.com/download/rdna35_instruction_set_architecture.pdf
- GPUOpen RDNA3.5 ISA announcement:
  https://gpuopen.com/news/amd-rdna-3-5-isa/
- GPUOpen RDNA performance guide:
  https://gpuopen.com/learn/rdna-performance-guide
- HIP 7.17 documentation:
  https://rocm.docs.amd.com/projects/HIP/en/latest/
- HIP programming model:
  https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html
- HIP memory management:
  https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/memory_management.html
- HIP cooperative groups:
  https://rocm.docs.amd.com/projects/HIP/en/latest/tutorial/cooperative_groups_tutorial.html
- LLVM AMDGPU usage/targets (gfx1152):
  https://llvm.org/docs/AMDGPUUsage.html
- rocprofiler-sdk / rocprofv3:
  https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/
- AMD GPU ISA manuals as Markdown (RDNA3.5):
  https://github.com/kuhar/amdgpu-isa-manuals/tree/main/rdna3.5

## Explicitly out of scope

- HRX: experimental, GPU-only in llama.cpp, no NPU device, Gemma ~7× slower,
  Qwen IQ4_XS fails to load.
- Vulkan iter5 / iter5.5: queued separately; do not mix into iter6.
- iter4 direct gather: archived; instruction-bound; do not revive.
- 64K/128K: only after a clear 16K win and explicit approval.
