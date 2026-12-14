# TUNING-EVIDENCE iter15 — prefill: IQ4_XS J=32 row (step 1 op-level)

2026-12-15. Plan: `TUNING-PLAN-iter15.md`. Worktree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, `fork-dual` at
`bb24a6211` + uncommitted step-1 gates (two files: `mmq.cu`, `mmq-config-rdna3-5.cuh`),
reviewer verdict accept. Raw logs under
`/var/home/fine/llama-swap/bench/direct/results/runs/iter15-*`.

Builds:
- `build/` (control + candidate B env gate `GGML_CUDA_MMQ_RDNA35_CAP_J16`):
  `libggml-hip.so.1.2.0` sha256
  `d824c3bf0ba250fc7f0cf5296e88267da4bf8dda85bd3735a4cf6f1f5f5f18d2`
- `build-wide/` (same + `GGML_CUDA_MMQ_RDNA35_IQ4XS_J32_WIDE` on all TUs):
  `libggml-hip.so.1.2.0` sha256
  `403b6aafe696363e2c4ef6d5f2c71beb6470ecaa4770fc14fba7e9e7a6d4d491`

`tuned-adm active`: `gpu-first`; `BENCH_ALLOW_BUSY` unset; no overlapping jobs.

## Correctness (`run.py op --test`)

| tag | binary / env | result |
|---|---|---|
| `iter15-op-test-ctl` | `$TEST`, gate 0 | `1561/1561 passed` |
| `iter15-op-test-cap` | `$TEST`, gate 1 | `1561/1561 passed` |
| `iter15-op-test-wide` | `$TEST_WIDE`, no env | `1561/1561 passed` |
| `iter15-op-test-fusion` | `$TEST_WIDE`, `MUL_MAT_ID_FUSION` | `14/14 passed` |
| `iter15-op-test-mat-wide` | `$TEST_WIDE`, `MUL_MAT --case type_a=iq4_xs` | `72/72 passed` |

## Perf (`run.py op`, `MUL_MAT_ID`, us/run; 3 rounds rotated)

ncols 16 (qwen4-like, `m=1792, n=128`):

| arm | r1 | r2 | r3 | median | min/max |
|---|---:|---:|---:|---:|---:|
| ctl (gate 0) | 1670.18 | 1619.57 | 1733.45 | 1670.18 | 1619.57 / 1733.45 |
| cap (gate 1) | 1650.81 | 1737.18 | 1626.41 | 1650.81 | 1626.41 / 1737.18 |
| wide | 1613.75 | 1630.70 | 1638.32 | 1630.70 | 1613.75 / 1638.32 |

Median ratios arm/ctl: cap 0.9884 (1.0117×), wide 0.9764 (1.0242×); per-round
cap ratios 0.9884 / 1.0726 / 0.9383 (op noise ~3–4 %).

ncols 32 (qwen4-like, `m=1792, n=256`):

| arm | r1 | r2 | r3 | median | min/max |
|---|---:|---:|---:|---:|---:|
| ctl (gate 0) | 6771.08 | 7268.96 | 7147.74 | 7147.74 | 6771.08 / 7268.96 |
| cap (gate 1) | 2858.43 | 2757.21 | 2762.05 | 2762.05 | 2757.21 / 2858.43 |
| wide | 6637.74 | 6741.04 | 7180.04 | 6741.04 | 6637.74 / 7180.04 |

Median ratios arm/ctl: **cap 0.3864 = 2.5878× speedup**; wide 0.9431 = 1.0603×.
Per-round cap/ctl: 0.4222 / 0.3793 / 0.3864.

ncols 32 cross-shape (qwen3-like, `n_mats=128, n_used=8, m=768, n=512`):

| arm | r1 | r2 | r3 | median | min/max |
|---|---:|---:|---:|---:|---:|
| ctl (gate 0) | 11770.07 | 11775.01 | 11636.98 | 11770.07 | 11636.98 / 11775.01 |
| cap (gate 1) | 4916.60 | 5212.32 | 4936.03 | 4936.03 | 4916.60 / 5212.32 |

Median ratio cap/ctl: **0.4194 = 2.3845× speedup** (per-round 2.39 / 2.26 / 2.36).

ncols 64 guard (qwen4-like, `n=512`):

| arm | r1 | r2 | r3 | median | min/max |
|---|---:|---:|---:|---:|---:|
| ctl (gate 0) | 4664.44 | 4571.67 | 4662.94 | 4662.94 | 4571.67 / 4664.44 |
| cap (gate 1) | 5040.24 | 4564.34 | 4641.61 | 4641.61 | 4564.34 / 5040.24 |

Median ratio cap/ctl 0.9954 (1.0046×); r1 cap is an outlier, r2/r3 0.9984 / 0.9954.

## Traces (`run.py p`, `pp2048@d16384`, `-ub 1024`, ROCm0)

| trace | kernel | calls | VGPR | Scratch | WG X/Y/Z | Grid X/Y/Z | total ms | ms/call |
|---|---|---:|---:|---:|---|---|---:|---:|
| `iter15-tr-512-g0` | `mul_mat_q<23, 16, false>` | 3120 | 176 | 0 | 32/4/1 | 256/2048/1 | 9924.685 | 3.1810 |
| `iter15-tr-1024-g0` | `mul_mat_q<23, 32, false>` | 1560 | 248 | 0 | 32/4/1 | 256/2048/1 | 19903.504 | 12.7587 |
| `iter15-tr-1024-g1` | `mul_mat_q<23, 16, false>` | 1560 | 176 | 0 | 32/4/1 | 256/3072/1 | 8940.788 | 5.7313 |
| `iter15-tr-1024-wide` | `mul_mat_q<23, 32, false>` | 1560 | 248 | 0 | 32/8/1 | 128/4096/1 | 18514.790 | 11.8685 |

- Gate 1: J=32 kernel absent; J=16 kernel present (176 VGPR, Scratch 0). One
  launch per layer per ubatch in both (calls 1560); the extra column tile shows
  as Grid Y 2048 → 3072. Total J-kernel time 19.90 s → 8.94 s over the traced
  prefill (~0.56 ms/token saved at the token count; ~1.7 ms per call).
- Wide: the 256-thread J=32 kernel really launched (WG 32×8, 248 VGPR, Scratch
  0, grid 128/4096), 11.87 vs 12.76 ms/call (-7 %), hence the 1.06× op result.
- `-ub 512` gate 0: 3120 calls of J=16 176-VGPR kernel at 3.18 ms/call (vs 1560
  calls of J=16 at 1024 gate 1, 5.73 ms/call — per-call roughly doubles with
  tokens as expected).
- Confounder guard: full per-kernel count diff `1024-g0` vs `1024-g1` differs
  only in `mul_mat_q<23,16>` (0 → 1560) and `mul_mat_q<23,32>` (1560 → 0);
  total 60806 calls and 86 unique names both; FA/mask call counts identical.

## Step-1 verdict

**Candidate B (cap gate) passes**: ≥1.8× at ncols 32 on both shapes (2.59× /
2.38×), ncols 16 median within ±2 % of control (0.988; op noise 3–4 %),
ncols 64 null (1.005), correctness 1561/1561 both gate states, traces confirm
the kernel swap. **Candidate A (wide row) is dropped**: 1.06× at ncols 32,
below the 1.5× drop line; its kernel did launch, so the result is valid.
Step 2 (e2e) proceeds with candidate B on `build/`.
