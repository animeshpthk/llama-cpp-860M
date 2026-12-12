# TUNING-PLAN iter8 — HIP FA MMA config for RDNA3.5

Planner: 2026-12-12. Loop: plan -> implement -> review -> test.
Worktree `src/llama-hip-fa`, branch `hip/iter8` (base `47800484c`, iter6+iter7).

## Target

| | |
|---|---|
| op | `FLASH_ATTN_EXT`, MMA kernel `flash_attn_ext_f16<256,256,8,8,...>` |
| shape | DKQ = DV = 256, ncols1 = 8, ncols2 = 8 (ncols = 64), n_q = 512, n_kv = 16 896 (16K) / 66 048 (64K), 16 q heads / 2 kv heads |
| current | 16K **43.0 ms/call, 3.20 TF**; 64K **177.3 ms/call, 3.10 TF** |
| reference | Vulkan coopmat1, same shape: 16K 38.9 ms / 3.65 TF; 64K **117.1 ms / 4.73 TF** |
| share | FA = 51 % of the 64K pass (1.773 s of 3.492 s) |
| ceiling | closing 64K FA to Vulkan's rate = **+17.5 % e2e**; at 16K ≈ +6.5 % |

Ranked #1 in `BOTTLENECK-ANALYSIS` and now the *only* live candidate: the whole
19.3 % gap at 64K is FA, non-FA is identical (1.719 vs 1.707 s), and bytes are
ruled out on both backends (`FA-BACKEND-GAP-2026-12-12.md` §2–§4).

## Evidence pointing at the mechanism

From the 16K kernel trace (`results/logs/fa-hip-16k_kernel_trace.csv`):

```
VGPR = 256   (architectural maximum)
SGPR = 128   (architectural maximum)
scratch = 812 B   (register spills)
LDS = 0 B, workgroup 32x8 = 256 threads, grid 4096
```

A kernel at the VGPR ceiling with spills cannot hold two 256-thread blocks per
CU, so the `occupancy = 2` in the config is not being delivered, and the spill
traffic sits inside the KQ/PV loop. The RDNA row for `(256,256,64)` is
inherited from discrete-RDNA3 tuning (256 threads, `nbatch_fa` 64, combine 64,
`nstages` 1); this APU has 8 CUs, 1 MiB L2 and no async-copy engine.

## Hypothesis

The gap is register pressure / occupancy, not arithmetic. A narrower block
(128 threads) with `nbatch_fa` 32, or the current block with smaller K/V
batches, will cut VGPRs below the ceiling, remove the spill, and raise achieved
TF toward Vulkan's 4.7.

## Change

Sweep the single `(256,256,64)` row of `ggml_cuda_fattn_mma_get_config_rdna`
in `ggml/src/ggml-cuda/fattn-mma-f16.cuh`. Editing the table keeps host and
device `constexpr` in sync by construction.

Candidates (nthreads, occupancy, nbatch_fa, K2, V2, combine, nstages, Q_in_reg):

| # | config | rationale |
|---:|---|---|
| 0 | 256, 2, 64,128,128, 64, 1, true | current (baseline) |
| 1 | 128, 2, 32,128,128,128, 1, true | Ampere's point |
| 2 | 128, 2, 64,128,128, 64, 1, true | narrower block only |
| 3 | 256, 2, 32,128,128, 64, 1, true | fewer rows in flight |
| 4 | 128, 1, 32,128,128,128, 1, true | occupancy target 1 |
| 5 | 128, 2, 32, 64, 64, 64, 1, true | halve K/V batch regs |
| 6 | 128, 2, 32,128,128, 64, 1, false | Q out of registers |
| 7 | 256, 1, 32,128,128, 64, 1, true | max threads, fewest rows |

If the winner is specific to RDNA3.5, bake it into a new
`ggml_cuda_fattn_mma_get_config_rdna3_5` and gate the dispatch on
`GGML_CUDA_CC_IS_RDNA3_5` — `gfx1150-1153` are all iGPUs, so no discrete card
can regress. If it holds for RDNA3 too, edit the shared RDNA row.

## Test matrix

Primary (sweep, 16K only, no long-context run):

- FA per-call ms and TF from a 16K `rocprofv3 --kernel-trace`, same command as
  `FA-SAMESHAPE-16K.txt` (512 queries, n_kv 16 896).

Validation of the winner:

- 16K `pp512` e2e (≥ baseline −1 %), decode `tg` sanity.
- 64K `pp512` e2e (approved): target ≥ +10 %.
- `test-backend-ops -o FLASH_ATTN_EXT`: 6155/6155.
- KLD at 8K vs the same-binary control (`kld_upstream.sh`); the config changes
  the online-softmax rescale cadence, so it is **not** expected bit-exact, but
  must sit at the re-batching floor.

## Accept criteria

1. 16K FA per-call ≤ **38.9 ms** (Vulkan parity) — minimum bar; stretch 29 ms.
2. 64K `pp512` ≥ **+10 %** e2e.
3. No 16K e2e regression beyond 1 %; tests pass; KLD at floor.
4. Generic key: the row applies to any 256-dim / GQA-8 model, not Qwen4 only.

## Risks

- **Non-monotonic:** spills can make configs behave non-linearly; a config that
  looks better at 16K may lose at 64K. The 64K validation is mandatory.
- **Overfit:** one APU, one shape. Mitigated by gating to RDNA3.5 and by
  reporting the whole curve, not just the winner.
- **Rebuild cost:** each candidate is a header change + rebuild + trace (~6 min);
  the sweep is ~45 min.
- **No discrete-RDNA data:** cannot prove neutrality for RX 7000/9000 → do not
  edit the shared RDNA row without that evidence.

## Next if this fails

1. Sparse with `ncols1=1` (cuts work ~8× at 64K after the reuse penalty; HIP's
   sparse launch already pins `ncols1=1`). Note the #33836 lesson: for QSA the
   per-tile union of token lists covers the cache, so only the one-token-per-
   workgroup layout creates a skip.
2. `concat_non_cont` (+1.2 %, bit-exact) as the safe fallback.
