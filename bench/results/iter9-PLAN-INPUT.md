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

## gfx1152 capability sheet (verified in this tree)

Compile-time (`ggml/src/ggml-cuda/common.cuh`, `defined(RDNA3)` for gfx1152):

| feature | state | note |
|---|---|---|
| `AMD_WMMA_AVAILABLE` | **yes** (256B path) | only `wmma_*_16x16x16_*_w32` |
| `AMD_MFMA_AVAILABLE` | **no** | CDNA only |
| `CP_ASYNC_AVAILABLE` | **no** | `!GGML_USE_HIP` only; `nstages` is inert on AMD, every FA row is `nstages=1` |
| `V_DOT2_F32_F16_AVAILABLE` | **yes** | RDNA2/3/4 |
| `FAST_FP16_AVAILABLE` | **yes** | |
| `TURING/VOLTA/AMPERE_MMA` | no | |
| direct-to-LDS (`global_load_lds`) | **unused in ggml-cuda**, not verified on gfx11 | no grep hits |

WMMA shapes actually emitted (`mma.cuh`): `f32_16x16x16_f16_w32`,
`f32_16x16x16_bf16_w32`, `i32_16x16x16_iu8_w32`, `f16_16x16x16_f16_w32`.
There is **no 32x32x8** on RDNA (that is MFMA/NVIDIA); QK and PV decompose into
16x16x16 ops, the same instruction class Vulkan's coopmat1 uses here.

Limits: **64 KiB LDS per CU** (128 KiB/WGP), 256 VGPR/thread and 128 SGPR used
(812 B spill), wave32.

## FA efficiency vs depth (from the same 16K trace)

| n_kv | ms/call | TF |
|---:|---:|---:|
| 512 | 2.29 | 1.87 |
| 2048 | 4.47 | 3.84 |
| 5632 | 11.9 | 3.98 |
| 9216 | 19.0 | **4.07** |
| 12288 | 29.2 | 3.53 |
| 15872 | 38.4 | 3.47 |
| 64K | 177.3 | **3.10** |

HIP **peaks around 9K and degrades with working-set size**; Vulkan stays at
4.6-4.7 TF at 64K. That is a locality/cache effect on top of the
serialization — a planner must account for both, not just prefetch.

## Reference implementations (measured on this host)

| kernel | best measured | note |
|---|---:|---|
| rocBLAS f32 GEMM | 0.563 TF (`MT32x32x8`) | 6x slower than RADV |
| hipBLASLt f32 | 0.322 TF | worse |
| RADV f32 (Vulkan) | 3.377 TF | |
| ggml f32 | 3.2-3.6 TF | already at RADV level |
| rocBLAS f16 | 5.0 TF | ~15 % above ggml's 4.3 f16 peak |
| ggml q8_0 MMQ | 5.4 TF | no rocBLAS equivalent |
| Vulkan coopmat1 FA (64K) | **4.73 TF** | the only meaningful FA reference |

"Get closer to rocBLAS/hipBLASLt" applies only to f16 GEMM tiling (~15 %
headroom). For f32 the ROCm libraries are broken on this APU (verified, issue
#17726), and for FA the right reference is the Vulkan shader on the same device,
not any library.

## Analytics limits on this part (measured)

`rocprofv3 -L` lists many `SQ_*` counters, but for agent gfx1152:

- **collected successfully:** `SQ_WAVE_CYCLES`, `SQ_WAIT_ANY`, `SQ_INSTS_VALU`
- **rejected** (`Unable to find all counters for agent 1 (gfx1152)`):
  `EA_BUSY`, `SQ_INSTS`, `SQ_INSTS_FLAT_LOAD`, `SQ_INST_CYCLES_LDS`
- **no L2/DRAM counters exist** (no `TCC_*`/`TCP_*` in the available set)

Consequence: memory-stall attribution cannot be measured directly on this host.
The substitutes are the wait fraction (0.76-0.78) plus the **TF-vs-depth curve**
(peak 4.07 TF near 9K, 3.47 at 16K, 3.10 at 64K), which locates the working-set
knee without counters.

If more precision is wanted before kernel work, the cheapest addition is a
**working-set sweep at one shape** (fixed `n_q=512`, `n_kv` = 2K/4K/8K/16K/32K/64K,
`rocprofv3 --kernel-trace` at <=16K, untraced e2e above) to pin the knee and
separate "latency per iteration" from "capacity miss growth".

## iter9 step 0 — working-set sweep (run before any kernel work)

Script: `bench/run_ws_sweep.sh` (durable, in the docs repo). Output:
`results/iter9-tf-vs-depth.txt`.

| depth | mode | what it gives |
|---|---|---|
| 2K, 4K, 8K, 16K | `rocprofv3 --kernel-trace` | per-call FA ms + TF at `n_kv = depth + 512` |
| 32K, 64K | untraced e2e | FA implied as `512/t - 1.719 s` (HIP non-FA from the 64K profile) |

Cost ~20 min. Hard limits unchanged: **no trace above 16K** (a 64K trace
hard-crashed this host).

**Decision rule**

- TF **flat** 2K→16K and only falling at 32K/64K → capacity-driven. A pipeline
  does not fix the tail; the plan must add locality (e.g. KV split/streaming so
  concurrent workgroups share a working set, or a tile order that keeps them in
  phase).
- TF **falling monotonically from 2K** → per-iteration latency is the cost;
  prefetch/double-buffering is the right patch.
- TF at 2K well below 3.8 → the kernel is issue/dependency-bound even when
  resident; a pipeline would be wasted and the target should change.

Both mechanisms are compatible with the same patch only if the knee is shallow.
This sweep is what tells the planner which one to write.

## Gate audit — what gfx1152 actually has (compile/assembler probed)

Done before iter9 so the patch is not blocked by a hidden `#ifdef` later.

| gate | state | evidence |
|---|---|---|
| `RDNA3`, `RDNA3_5` defined | **yes** | `vendors/hip.h:225-236`; `RDNA3_0` not defined |
| `AMD_WMMA_AVAILABLE` (256B) | **yes** | same file |
| wmma `f32_16x16x16_f16_w32`, `bf16`, `i32_iu8` | **yes** | clang `__has_builtin` probe |
| wmma `32x32x8` | **no** | probe |
| `mfma_*` | **no** | probe; `AMD_MFMA_AVAILABLE` is CDNA-only |
| `CP_ASYNC_AVAILABLE` | **no** | NVIDIA-only define; `cp-async.cuh` bodies are `NO_DEVICE_CODE` |
| global→LDS direct (`buffer_load_* ... lds`) | **no** | `llvm-mc -mcpu=gfx1152` rejects the `lds` operand |
| `ds_bpermute` | yes | probe |

**Design consequence:** a prefetch cannot bypass the VGPRs. The current kernel
already uses 256 VGPR/thread with 812 B of spill, so there is no budget for a
second 32 KiB tile in registers either. The pipelined variant must **shrink the
tile first** (32 rows) to free LDS *and* registers, then software-pipeline the
copy. This is the structural reason the config sweep could not win: every
knob that reduced work also removed parallelism, and nothing could overlap.

## Still unverified (cheap, none blocking)

1. **LDS bandwidth** (B/cycle/CU) — bounds how fast a 32-row tile can be staged.
2. **Pure WMMA 16x16x16 throughput** — the compute ceiling the pipeline aims at
   (Vulkan reaches 4.73 TF, so it is at least that).
3. **`__syncthreads()` cost per iteration** — the pipeline adds one barrier per
   stage; if it is large, the overlap gain shrinks.
4. Whether the compiler already hoists some loads (the 78 % wait says mostly no).

## Docs that would help (and why they are not needed to start)

- **AMD RDNA3.5 ISA reference**: LDS/L2 bandwidth tables and WMMA issue rates —
  turns items 1–2 above from microbenchmarks into arithmetic.
- **LLVM AMDGPUUsage**: the per-target builtin list — already superseded for our
  questions by the clang/llvm-mc probes above.
- **RDNA3 whitepaper**: cache hierarchy / LDS sizing — confirms the 64 KiB wall.

None of them changes a decision already made; they would only refine the
pipeline's expected gain.

## Step 0 result (2026-12-12, run) — decision is in

Full write-up: `results/iter9-WS-SWEEP-2026-12-12.md`. The rocprofv3 half of
`bench/run_ws_sweep.sh` is invalid (shape-less `deepest`, 10x e2e TF bug);
the replacement is an untraced differential grid (`run_ws_sweep_e2e.sh`):
`T(D) - T(0)` cancels every depth-independent op, so the marginal cost of one
KV row is `(T(D)-T(0))/(10*D)`.

| band | µs/row/layer | TF marginal |
|---|---:|---:|
| 2K→4K | 2.82 | 2.97 |
| 4K→8K | 2.58 | 3.25 |
| 8K→16K | 3.34 | 2.51 |
| 16K→32K | 2.42 | 3.47 |
| 32K→64K | 2.80 | 3.00 |

**Marginal efficiency is flat from 4K to 64K** (2.79 ± 0.46 µs/row, no trend).
There is no capacity cliff at depth: the 64K target sits on the same plateau as
8-16K. The loss is established by 4K and then held. Therefore:

**Decision: per-iteration latency → pipeline/prefetch patch. Not locality.**
(Trace cross-check: 64K FA = 1.768 s → 2.70 µs/row = 3.11 TF; the e2e ΔT
overstates it by 11 % due to depth-dependent non-FA. Vulkan is 1.86 µs/row =
4.51 TF, so the ceiling is the whole 19 % gap.)

Planners: use the differential table above, not the traced TF table in
"FA efficiency vs depth" — that table overstates degradation (16K "deepest"
79.9 ms vs the real 43 ms).
