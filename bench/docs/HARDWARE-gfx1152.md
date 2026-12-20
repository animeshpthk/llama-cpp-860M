# gfx1152 hardware dossier — Radeon 860M (Krackan Point)

Status: **reference**, last verified 2026-12-13. Official values and measured values are kept
separate. A measured value without a date, clock and driver is not a roofline.

## Identity

| item | value | source |
|---|---|---|
| GPU | Radeon 860M, gfx1152, GC 11.5.0, RDNA3.5, APU | `amdgpu_top -d -J`; ROCm GPU specs |
| CUs / WGP / shader engines | 8 CU / 4 WGP / 1 SE / 2 shader arrays | `amdgpu_top` |
| Stream processors | 512 (64 per CU, 2 SIMD32) | 8 CU x 64 |
| HIP `multiProcessorCount` | **4** (ggml's `nsm` gets 4) | `hipDeviceProp_t` probe, 2026-12-11 |
| Wavefront | wave32 native; RADV reports subgroup 64, subgroup-size control available | `vulkaninfo` |
| Max clocks | sclk 600–3000 MHz, mclk 400–1000 MHz | `pp_dpm_sclk`, `pp_dpm_mclk` |
| Stock under load | sclk ~2670 MHz, mclk ~998 MHz, uclk ~998 MHz, fclk ~1300–1400 | measured, iter4/iter5 runs |
| Power (benchmark standard) | `gpu-first` TuneD profile: `platform_profile=performance`, 65 W package ceiling, CPU boost capped at 3.5 GHz, `power_dpm_force_performance_level=auto` | `bench/host/README.md` |

## Compute peaks

Derived from 512 SP at 3.0 GHz. The previous `METHOD.md` values
(6.144 FP32 / 12.3 FP16 / 24.6 int8) were the 16-CU 890M-class numbers, exactly
2x too high.

| precision | derived peak | official/AMD | measured toy op | status |
|---|---:|---:|---:|---|
| FP32 | 6.14 TFLOPS | TechPowerUp (third-party; 8 CU, dual-issue at 3.0 GHz) | 3.23–3.61 TF (4096³/2048³) | 52–59% at ~2.9 GHz |
| FP16 | 12.29 TFLOPS | TechPowerUp | 4.26–4.34 TF (4096³) | 35% |
| int8 dot | 12.29 TOPS | TechPowerUp | 4.89–5.47 TF (q8_0 MMQ, 2048³/4096³) | 40–44%; q8_0×f32 is not a pure int8 dot |
| int4 | 24.58 TOPS | TechPowerUp | not measured | — |
| DRAM | 128 GB/s (128-bit LPDDR5, 8 Gb/s effective) | `amdgpu_top` | 102.3 GB/s (f32 add, 2026-12-11); 2026-12-20 PMU: 101.4 read / 93.0 write / 93.7 mixed net | 73–79% | same-session PMU ceilings in `PMU-DRAM-PROFILE-2026-12-20.md` |

The 3.072 FP32 / 6.144 FP16 set was derived from 2 FLOP/SP and is **wrong**:
the measured f32 GEMM is 3.23 TF at 2.9 GHz, already above 3.072. The earlier
24.6 int8 figure was also 2x: TechPowerUp lists 12.29 TOPS. Measured values are
single-case, 8 s burn, melded balanced/performance (within 2%).

`amdgpu_top` reports "Peak FP32 6144 GFLOPS"; that is a generic table value, not
this SKU. The 8-CU dual-issue arithmetic and the measured 3.23 TF f32 GEMM
(above the 3.072 TF 2-FLOP/SP estimate) corroborate the 6.14 TF FP32 bound.

## Caches and memory

| item | value | source |
|---|---|---|
| L0 vector (L1) per CU | 32 KiB | ROCm GPU specs; `amdgpu_top` |
| L2 | 1 MiB | ROCm GPU specs; `amdgpu_top` |
| L3 / Infinity Cache | none | ROCm GPU specs |
| GL1 per shader array | 256 KiB | ROCm GPU specs; `amdgpu_top` |
| Cache line / sector | 128 B line, 32 B sector | RDNA3 ISA; verify |
| LDS | 128 KiB per WGP (ROCm table); 64 KiB per workgroup (Vulkan limit 65536) | ROCm GPU specs; `vulkaninfo` |
| VGPR file | 512 KiB per WGP (ROCm table); 128 KiB per SIMD = 256 KiB/CU | ROCm GPU specs |
| Memory | 512 MiB dedicated VRAM + 22.35 GiB GTT, UMA; 128-bit LPDDR5 | `amdgpu_top`, sysfs |
| VRAM/GTT bandwidth | 128 GB/s peak | `amdgpu_top` |

UMA matters: CPU traffic (notably `per_layer_token_embd=CPU`) and GPU traffic
share the same LPDDR5. Measure DRAM with `amdgpu_top` during the run, not from a
static peak.

## Instruction and feature limits

- coopmat1 only; no coopmat2, no fp4.
- **bf16 is supported** — this line previously said "no bf16", which was wrong.
  `v_dot2_f32_bf16` assembles for gfx1152 (`llvm-mc -arch=amdgcn -mcpu=gfx1152`,
  encoding `[0x00,0x40,0x1a,0xcc,…]`), and ggml-cuda's own gates treat
  `cc >= RDNA3` as bf16-capable (`common.cuh:361-370`,
  `fast_bf16_hardware_available` / `bf16_mma_hardware_available`). What is
  missing is the **matvec** path: `mmvf.cu:267` carries `TODO: add support for
  ggml_cuda_mad for hip_bfloat162`, so bf16 matvec converts to f32 (there is a
  `ggml_cuda_mad(half2…)` overload for fp16, none for bf16). At `n = 1` that is
  bandwidth-bound and costs ≈nothing; it would only bind at large batch. On
  Vulkan, bf16 flash-attention is gated on coopmat bf16
  (`ggml-vulkan.cpp:1481-1484`) and is unverified on this device.
- FP16 WMMA 16x16x16; int8 dot (`v_dot4_i32_i8`) available.
- Global vector loads: 16 B/lane desirable; unaligned or 2 B-aligned q8_0 `qs`
  gets split. q8_0 is 34 B: 2 B f16 scale + 32 int8, 8.5 bpw.
- The 32 B sector is the unit that matters for gathers; 16-element strips cross
  it and fetch 2 sectors.
- RADV/ACO scheduling is opaque; `RADV_DEBUG=info/spirv` and
  `VK_KHR_pipeline_executable_properties` are the static visibility we have.

## Power, clocks and the shared budget (historical balanced baseline, measured 2026-12-13)

Published numbers use the `gpu-first` TuneD profile (`bench/host/README.md`):
`platform_profile=performance`, 65 W package ceiling, CPU boost capped at
3.5 GHz. The observations in this section were taken under the earlier stock
`balanced` profile (~30 W) and are kept as the historical baseline; they are not
the current benchmark standard.

- sclk has three levels: 600 / 866 / 3000 MHz. Idle is 866 MHz at 9 W.
- Under stock `balanced` the package was capped at **~30 W**:
  `power1_average` never exceeded 30.5 W under any load, and `temp1_input` was
  66 C at the cap, so this was a power policy, not thermal throttling.
  `platform_profile=balanced`, `power_dpm_force_performance_level=auto`, CPU EPP
  `balance_performance`. `gpu-first` raises the ceiling to 65 W and pins the CPU
  cap so the GPU keeps headroom.
- GPU-only burn: 2.6-2.83 GHz at 29-30 W.
- CPU-only (8 spinners): 30 W, and the **GPU is pinned to 600 MHz** for the whole
  run. The budget is shared; there is no per-device preference knob, the SMU
  splits one package budget.
- Prefill `pp16384` (HIP): 29.4 W mean, sclk mean 2.43 GHz, max 2.67 GHz. A mixed
  compute+DRAM load reaches a lower clock than a pure burn at the same power,
  which is expected: DRAM traffic also costs package power.
- `-t 1..7` changes nothing (330.0 / 328.1 / 328.6 / 330.2 t/s at `pp4096`), so
  the CPU-side `per_layer_token_embd=CPU` work does not limit prefill.
- Consequence for the harness: `sclk` sampled over a whole run understates the
  clock in the measured window, because 40-60 s of model load at low clocks come
  first. Compare `sclk max` across sessions, not the mean.

## Provenance and open questions

- Official: ROCm GPU specifications table (Ryzen AI 7 350 / Radeon 860M,
  gfx1152), version-specific URL; AMD product page for the SKU. Record URL and
  access date here when confirmed.
- Measured: `bench/tools/peak_ops.cpp`, with date, Mesa/LLVM/kernel, clocks,
  power profile and shader hash. Do not mix sessions.
- Open: FP16 GEMM peak; LDS per CU vs per WGP; exact WMMA/dot throughput and
  latency; measured DRAM stream; per-pipeline VGPR/SGPR/LDS/occupancy.


## Official sources (accessed 2026-12-11)

- AMD Ryzen AI 7 350 product page:
  https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-7-350.html
  — 8 graphics cores, 3000 MHz.
- AMD ROCm GPU specifications 7.14.1:
  https://rocm.docs.amd.com/en/docs-7.14.1/reference/gpu-specs.html
  — row "Ryzen AI 7 350 / Radeon 860M / gfx1152": 8 CU, wavefront 32 or 64,
  LDS 128 KiB, Infinity Cache 0, L2 1 MiB, GL1 256 KiB, L0 vector 32 KiB,
  VGPR 512 KiB, GFXIP 11.5.
- AMD Ryzen AI 300 series PDF:
  https://amd.com/content/dam/amd/en/documents/products/processors/consumer/hts-ryzen-ai-300-series-processors.pdf
  — the "50 TOPS" figure is the platform/NPU number, not the iGPU int8 number.
- Measured lines:
  `$BENCH_ROOT/results/logs/llama-bench-ev-iter4-perf-base-16384.log`:
  `MUL_MAT f32 m=256 n=512 k=2048 ... 2234.05 GFLOPS/s`,
  `MUL_MAT q5_K m=12288 n=512 k=2048 ... 3540.56 GFLOPS/s`,
  dense `FLASH_ATTN_EXT ... 4907.87 GFLOPS/s`.
- Peaks: TechPowerUp `https://www.techpowerup.com/gpu-specs/radeon-860m.c4289`
  (INT4 24.58 TOPS, INT8 12.29 TOPS, FP16/BF16 12.29 TFLOPS); AMD/ROCm for the
  8 CU / 512 SP / 3.0 GHz / 128-bit table. The toy ops measure the achieved
  fraction, not the vendor peak.
- Historical balanced vs performance single-case burn: within 2% (f32
  3.23/3.18, f16 4.26/4.34, q8 5.39/5.47). Under a pinned CPU the 30 W
  `balanced` cap loses 8–10% prefill; the published benchmark standard is
  `gpu-first` (`performance` + CPU cap), see `bench/host/README.md`.
- q5_K FFN throttles inside the case (1.79 GHz, 3.67 TF) — per-op power, not a
  warmup failure; record per-case clocks.
