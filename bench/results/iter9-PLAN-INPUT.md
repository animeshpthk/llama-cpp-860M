# iter9 planner input — HIP FA at 64K

Self-contained evidence pack for planner subagents. 2026-12-12.
Read with `bench/docs/TUNING-ROLES.md` (loop) and `bench/docs/RELEASE-igpu.md`
(patch policy).

## Question

HIP's 64K prefill is 19 % behind stock Vulkan on the same hardware, and the
entire gap is the FA kernel. Design the next iteration: the smallest patch that
cuts FA time at long context and survives a weekly rebase onto `upstream/master`.

## Measured facts (all on gfx1152, Qwen4 IQ4_XS, q8_0 KV, `UM=0`)

Op-level, 64K (`results/FA-BACKEND-GAP-2026-12-12.md`):

| | total | FA | non-FA |
|---|---:|---:|---:|
| HIP | 3.492 s | 1.773 s (10 × 177.3 ms, **3.1 TF**) | 1.719 s |
| Vulkan | 2.926 s | 1.219 s (10 × 117.1 ms, **4.73 TF**) | 1.707 s |

Same shape, 16K (`n_q=512`, `n_kv=16896`):

| | FA / call | TF |
|---|---:|---:|
| HIP MMA `flash_attn_ext_f16<256,256,8,8,...>` | 42.6–43.0 ms | 3.2–3.33 |
| Vulkan coopmat1 | 38.9 ms | 3.65 |

Vulkan FA is byte-insensitive: q8_0 (272 B/row in place) 4.73 TF vs f16
(512 B/row) 4.61 TF — doubling the row size costs 2.5 %. HIP FA is also
insensitive through its f16 scratch (q8_0 vs f16 KV: 0 % at 64K). **Bytes are
ruled out.**

Kernel state (16K trace): `VGPR=256` (max), `SGPR=128` (max), `scratch=812 B`
(spills), 256 threads, grid 4096.

LDS bound (`results/TUNING-EVIDENCE-iter8.md`): one KV row = 1 KiB
(`(256+256)×2 B`); `nbatch_fa=64` = 64 KiB = the whole per-CU LDS. 96/128 rows
and `combine=128` are rejected by the driver (`ROCm error: invalid argument`).
So the tile cannot be double-buffered, and RDNA has no `cp.async`; every AMD
config row has `nstages=1`, i.e. load and compute are serialized.

Config sweep (8 candidates): the current row is the best; every alternative is
3.7–50 % slower. `Q_in_reg=false` costs 50 %. Occupancy 1 vs 2 is inert.

Tile kernel: 1.39 TF, 2.4× slower per call, 40 % slower e2e → rejected.

Sparse tile: `#ifndef GCN → NO_DEVICE_CODE`; on RDNA the `use_sparse`
instantiation is an empty kernel and faults. Port, not gate.

## Hardware

gfx1152: 8 CUs, 2 SIMD/CU, 64 KiB LDS per CU (128 KiB/WGP), 1 MiB L2,
no Infinity Cache, wave32, no `cp.async`. Measured peaks: f16 4.3 TF, q8_0 MMQ
5.4 TF, DRAM add 102 GB/s, practical f32 3.2–3.6 TF.

## Constraints

1. **Rebase-first**: new files over edited files; at most one small env-gated
   hook in a churned file; default off; no generated-surface edits
   (`ggml_cuda_fattn_instances`, `template-instances/`).
2. One GPU owner; rocprof traces only at ≤16K (a 64K trace hard-crashed this
   host); no 16K PPL.
3. Quality gates: same-binary KLD control, `test-backend-ops -o FLASH_ATTN_EXT`.

## Planner mandates (fan out)

1. **Roofline/Amdahl** — is 3.1 TF explained by the LDS-bound serialization, or
   by something the profile has not measured? What is the arithmetic ceiling
   under `nstages=1`?
2. **Structure/rebase** — what is the smallest patch that removes the
   serialization (e.g. a new `fattn-mma-f16-pipe.{cuh,cu}` with a 32-row
   double-buffered tile and one hook), and what does it cost in lines and
   conflict surface?
3. **Risk/measurement** — what would make a result unprovable on this host, and
   what is the cheapest decisive test before writing the kernel?

## Deliverable (each planner)

`results/iter9-plan-<lens>.md` with: target, change (files + mechanism),
expected gain with confidence, test matrix, accept criteria, risks,
next-if-fail, and "what would prove this wrong".

## PMC profile (16K, FA kernel only, 340 dispatches)

`rocprofv3 --pmc SQ_WAVE_CYCLES SQ_WAIT_ANY SQ_INSTS_VALU`, floating point:
`EA_BUSY` is not exposed on gfx1152, so no DRAM-busy counter exists.

| metric | total | per dispatch | deepest dispatch |
|---|---:|---:|---:|
| `SQ_WAVE_CYCLES` | 1.268e12 | 3.73e9 | 7.99e9 |
| `SQ_WAIT_ANY` | 9.673e11 | 2.85e9 | 6.23e9 |
| `SQ_INSTS_VALU` | 5.07e10 | 1.49e8 | 2.97e8 |
| **wait fraction** | **0.763** | — | **0.780** |
| VALU issue / cycle | 0.040 | — | 0.037 |

Reading: the wave is waiting on an instruction for **76-78 % of its cycles**.
Issue rate is not the constraint (and in an MMA kernel the FLOPs are in
WMMA/MFMA, not VALU, so the low VALU number is expected, not a defect). With
`nstages=1`, one LDS buffer and no `cp.async`, the waiting is consistent with
K/V load latency that nothing overlaps.

Caveat: `SQ_WAIT_ANY` is generic. The sharper counter is `SQ_WAIT_INST_ANY`
(instruction completion, available on this part) and there is no DRAM/TCC
counter, so "load latency" is an inference from this + the structural facts,
not a direct measurement. A second PMC pass with `SQ_WAIT_INST_ANY` would
tighten it.

Conclusion for the planners: the evidence supports the **latency-bound**
hypothesis (pipeline/prefetch), not the issue-bound one. The config sweep's
result is consistent — every candidate that lowers parallelism without adding
overlap is slower.
