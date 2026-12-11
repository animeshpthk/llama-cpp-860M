# gfx1152 hardware dossier — Radeon 860M (Krackan Point)

Status: **draft**, 2026-12-11. Official values and measured values are kept
separate. A measured value without a date, clock and driver is not a roofline.

## Identity

| item | value | source |
|---|---|---|
| GPU | Radeon 860M, gfx1152, GC 11.5.0, RDNA3.5, APU | `amdgpu_top -d -J`; ROCm GPU specs |
| CUs / WGP / shader engines | 8 CU / 4 WGP / 1 SE / 2 shader arrays | `amdgpu_top` |
| Stream processors | 512 (64 per CU, 2 SIMD32) | 8 CU x 64 |
| Wavefront | wave32 native; RADV reports subgroup 64, subgroup-size control available | `vulkaninfo` |
| Max clocks | sclk 600–3000 MHz, mclk 400–1000 MHz | `pp_dpm_sclk`, `pp_dpm_mclk` |
| Stock under load | sclk ~2670 MHz, mclk ~998 MHz, uclk ~998 MHz, fclk ~1300–1400 | measured, iter4/iter5 runs |
| Power | `platform_profile=balanced`, `power_dpm_force_performance_level=auto` | host |

## Compute peaks

Derived from 512 SP at 3.0 GHz. The previous `METHOD.md` values
(6.144 FP32 / 12.3 FP16 / 24.6 int8) were the 16-CU 890M-class numbers, exactly
2x too high.

| precision | derived peak | official/AMD | measured toy op | status |
|---|---:|---:|---:|---|
| FP32 | 3.072 TFLOPS | verify | 2.31 TF (f32 GEMM, 75%) | measured, one shape |
| FP16 | 6.144 TFLOPS | verify | 3.44 TF (dense FA, 56%; not a pure GEMM) | pending GEMM |
| int8 dot | 12.3 TOPS | verify | 3.65 TF (q8_0+q5_K+q6_K MMQ, 30%) | **open: 12.3 vs 6.144** |
| DRAM | 128 GB/s (128-bit LPDDR5, 8 Gb/s effective) | `amdgpu_top` | pending stream test | pending |

`amdgpu_top` reports "Peak FP32 6144 GFLOPS"; that is a generic table value, not
this SKU. The 8-CU arithmetic and the measured f32 GEMM corroborate 3.072.

## Caches and memory

| item | value | source |
|---|---|---|
| L1 per CU | 32 KiB | `amdgpu_top` |
| L2 | 1 MiB | `amdgpu_top` |
| L3 / Infinity Cache | none | `amdgpu_top` |
| GL1 per shader array | 256 KiB | `amdgpu_top` |
| Cache line / sector | 128 B line, 32 B sector | RDNA3 ISA; verify |
| LDS | 64 KiB per workgroup (Vulkan limit 65536); 128 KiB per WGP per AMD docs | `vulkaninfo`; verify |
| Registers | 128 KiB register file per SIMD (RDNA3); VGPR/SGPR limits per pipeline | AMD docs; dump per pipeline |
| Memory | 512 MiB dedicated VRAM + 22.35 GiB GTT, UMA; 128-bit LPDDR5 | `amdgpu_top`, sysfs |
| VRAM/GTT bandwidth | 128 GB/s peak | `amdgpu_top` |

UMA matters: CPU traffic (notably `per_layer_token_embd=CPU`) and GPU traffic
share the same LPDDR5. Measure DRAM with `amdgpu_top` during the run, not from a
static peak.

## Instruction and feature limits

- coopmat1 only; no coopmat2, no bf16, no fp4.
- FP16 WMMA 16x16x16; int8 dot (`v_dot4_i32_i8`) available.
- Global vector loads: 16 B/lane desirable; unaligned or 2 B-aligned q8_0 `qs`
  gets split. q8_0 is 34 B: 2 B f16 scale + 32 int8, 8.5 bpw.
- The 32 B sector is the unit that matters for gathers; 16-element strips cross
  it and fetch 2 sectors.
- RADV/ACO scheduling is opaque; `RADV_DEBUG=info/spirv` and
  `VK_KHR_pipeline_executable_properties` are the static visibility we have.

## Provenance and open questions

- Official: ROCm GPU specifications table (Ryzen AI 7 350 / Radeon 860M,
  gfx1152), version-specific URL; AMD product page for the SKU. Record URL and
  access date here when confirmed.
- Measured: `bench/tools/peak_ops.cpp`, with date, Mesa/LLVM/kernel, clocks,
  power profile and shader hash. Do not mix sessions.
- Open: int8 12.3 vs 6.144 TOPS; FP16 GEMM peak; LDS per CU vs per WGP; exact
  WMMA/dot throughput and latency; measured DRAM stream; per-pipeline
  VGPR/SGPR/LDS/occupancy.
