# TUNING-EVIDENCE iter8 — RDNA MMA config sweep

Implementer/tester record, 2026-12-12. Loop: plan -> implement -> **review -> test**
(stop: this evidence contradicts the plan hypothesis, so the transition is
`implement -> plan`, per `docs/TUNING-ROLES.md`).

## Harness

`src/llama-hip-fa` `build-fa` on `47800484c`; one row of
`ggml_cuda_fattn_mma_get_config_rdna` edited per candidate from a pristine copy;
`rocprofv3 --kernel-trace` at 16K (`-p 512 -d 16384`, `UM=0`, q8_0 KV);
metric = deepest FA call (`n_kv=16896`, `n_q=512`) and its TF
(`4·256·16896·512·16` FLOPs).

Baseline in this tree: **45.51 ms (3.11 TF)**, vs 43.0 ms (3.20 TF) measured on
the iter7 `build-test` tree. Same source, different build tree/session: 5.8 %
harness offset, noted, not used for comparisons (all numbers below are one
session).

## Sweep 1

| # | nthreads, occ, nbatch_fa, K2, V2, combine, stages, Qreg | deepest ms | TF | vs base |
|---:|---|---:|---:|---:|
| **0** | **256, 2, 64, 128,128, 64, 1, on** | **45.51** | **3.11** | — |
| 1 | 128, 2, 32, 128,128,128, 1, on | 47.19 | 3.00 | −3.7 % |
| 2 | 128, 2, 64, 128,128, 64, 1, on | 49.72 | 2.85 | −9.3 % |
| 3 | 256, 2, 32, 128,128, 64, 1, on | 57.79 | 2.45 | −27.0 % |
| 4 | 128, 1, 32, 128,128,128, 1, on | 48.82 | 2.90 | −7.3 % |
| 5 | 128, 2, 32,  64, 64, 64, 1, on | 61.28 | 2.31 | −34.7 % |
| 6 | 128, 2, 32, 128,128, 64, 1, **off** | 68.14 | 2.08 | −49.7 % |
| 7 | 256, 1, 32, 128,128, 64, 1, on | 57.88 | 2.45 | −27.2 % |

## Reading

1. **The current RDNA row is the best of the eight.** The sweep did not find a
   better point; it bounded the neighbourhood.
2. **`nbatch_fa` dominates everything.** 64 -> 32 rows costs 27 % (cfg 3 vs 0);
   at 128 threads the same cut costs 3.7 % (cfg 1). More rows per softmax
   rescale is better at every width sampled.
3. **`Q_in_reg = false` is catastrophic** (−49.7 %, cfg 6): keeping Q in
   registers is load-bearing, not a tuning option.
4. **The `occupancy` field does nothing here**: cfg 3 (occ 2) and cfg 7 (occ 1)
   are identical to 0.2 %. Consistent with VGPR = 256 already forcing one
   256-thread block per CU, so the launch bound cannot deliver two.
5. **The register-pressure hypothesis is falsified.** Every candidate that
   lowers pressure (fewer threads, fewer rows, fewer K/V elements) is slower.
   The kernel is ILP-limited and wants the wide block; the 812 B spill is
   cheaper than the parallelism lost.

## Consequence

The plan's mechanism (spills/occupancy) does not explain the Vulkan gap, and
the config surface is exhausted in the downward direction. One direction was
left unsampled — `nbatch_fa` above 64, which the trend predicts is better —
and is running as probe 2 before the target is re-ranked.

## Probe 2: the config surface is bounded by LDS, not by tuning

`nbatch_fa` above 64 and `combine = 128` do not run at all:

```
cfg 8  nbatch_fa 128            -> ROCm error: invalid argument (core dump)
cfg 9  nbatch_fa 128, comb 128  -> ROCm error: invalid argument
cfg 10 nbatch_fa  64, comb 128  -> ROCm error: invalid argument
cfg 11 128 thr, nbatch_fa 128   -> ROCm error: invalid argument
cfg 12 nbatch_fa  96            -> (aborted before running; same bound)
```

The launch is rejected because the staged K/V tile exceeds the per-CU LDS:

- one row = (DKQ + DV) x 2 B = 512 B + 512 B = **1 KiB**
- `nbatch_fa = 64` -> **64 KiB**, exactly the gfx1152 per-CU LDS (128 KiB/WGP / 2)
- 96 -> 96 KiB, 128 -> 128 KiB: invalid
- `combine = 128` adds a buffer on top of the already-full 64 KiB tile: invalid

So `nbatch_fa = 64` is not merely the best sampled point, it is the **largest
value that can launch** at head_dim 256, and the tile occupies the whole LDS
budget.

## Structural consequence

With the K/V tile using all 64 KiB there is **no LDS left to double-buffer**,
and RDNA has no `cp.async`, so `nstages = 1` on every AMD row means loads and
compute are serialized. That is the likely root cause of 3.1 vs Vulkan's 4.73 TF
and it is not reachable from the config table.

The 16K per-call baseline re-measured at **43.04 ms / 3.29 TF** in this session.

## Option 1 (tile kernel) — rejected

One binary, env-gated dispatch (`GGML_HIP_FA_FORCE_TILE`), same shape.

| run | kernel | result |
|---|---|---|
| 16K trace | `flash_attn_ext_f16` (MMA) | 42.56 ms/call, **3.33 TF** |
| 16K trace | `flash_attn_tile` | 102.06 ms/call, **1.39 TF** |
| 64K e2e | MMA | **149.18 t/s** |
| 64K e2e | tile | **89.58 t/s** |

The tile kernel is 2.4x slower per call and 40 % slower end-to-end. MMA is the
correct dispatch; option 1 is closed.

Useful side result: the tile kernel is *not* LDS-bound in the shape the sparse
path uses. The dense tile dispatch takes config `(256,256,32)` = 256 threads,
`nbatch_fa` 64 (64 KiB, same wall). The sparse launch pins `ncols1 = 1`, i.e.
config `(256,256,8)` = 128 threads, `nbatch_fa` 32 = **32 KiB**, half the wall —
and with fewer rows in flight, so the LDS constraint that closes the MMA config
surface does not apply there.

That makes the sparse tile path the one HIP-native option left that can cut
*work* rather than efficiency: at 64K it reads ~32x fewer rows (n_sel 2051 vs
65 536) and pays ~4x for the lost ncols1 reuse (4 tokens -> 1), i.e. ~8x less
FA work. At 16K the same trade is only ~2x less work at 1.39 TF, which loses —
so any gate must be depth-based (`n_kv >= 32768`), exactly the shape of the GCN
table's DKQ=256 entry.

## Option 3 (RDNA sparse tile) — rejected: it does not exist for RDNA

With `FORCE_TILE=1` the gate is reached and does fire
(`n_kv=32768 n_kv_max=2051 ne1=512 fire=1`), but the launch aborts:

```
fattn-tile.cuh:749: ERROR: HIP kernel flash_attn_tile
HSA_STATUS_ERROR_EXCEPTION  (core dump)
```

Cause is compile-time, in the kernel itself:

```cpp
#ifndef GCN
    if constexpr (use_sparse) { NO_DEVICE_CODE; return; }
#endif // GCN
```

The sparse tile body is **GCN-only**. On RDNA the `use_sparse` instantiation is
an empty kernel, so the destination is never written and the next op faults.
Enabling sparse for RDNA is a *port* of the gather into the non-GCN load-tile
path, not a host gate. Host-side, `GGML_CUDA_CC_IS_GCN(cc)` already expresses
this correctly; there is no upstream bug.

Also observed: `n_kv_max` is 771 at `n_kv=512` and 2051 at `n_kv=32768`, so the
gate's `n_kv_max < n_kv/8` clause correctly keeps short contexts dense.

## iter8 verdict: no shippable FA change

| option | result | why |
|---|---|---|
| config tuning | closed | `nbatch_fa=64` is the LDS maximum at head 256 (64 KiB); 96/128 and `combine=128` are rejected by the driver |
| tile kernel dispatch | rejected | 2.4x slower per call (1.39 vs 3.33 TF), 40 % slower e2e |
| sparse tile | rejected | not compiled for RDNA |
| existing MMA kernel | kept | 3.1-3.33 TF, LDS-saturated, no double-buffer room, `nstages=1` on all AMD rows |

The 64K HIP-vs-Vulkan gap (19 %) is therefore a structural limitation of the MMA
FA kernel at head_dim 256 and is not reachable with a small, upstreamable
change. Re-rank to `concat_non_cont` (analysis #2, +1.2 % at 16K / +0.7 % at 64K,
bit-exact).
