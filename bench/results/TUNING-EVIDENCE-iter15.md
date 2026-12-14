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


# Step 2 — e2e (candidate B only, `build/`, gate 0/1)

2026-12-15 00:35–01:58. `tuned-adm active = gpu-first`, no busy jobs, `-r 5`,
`pp2048`, q8_0 KV, ROCm0; same binary (`libggml-hip.so.1.2.0` sha
`d824c3bf…f5f18d2`). All 24 matrix runs + decode + PPL returned RC=0; no OOM.
Camera's logs under `results/runs/iter15-{16k,64k}-*`.

## 16K (`pp2048 @ d16384`, t/s ± sd)

| arm | forward | reverse |
|---|---:|---:|
| u512 gate 0 | 298.16 ± 0.59 | 301.68 ± 0.43 |
| u512 gate 1 | 298.21 ± 0.71 | 299.06 ± 0.75 |
| u1024 gate 0 | 251.94 ± 0.85 | 227.70 ± 0.98 |
| u1024 gate 1 | **314.41 ± 0.63** | **275.87 ± 2.16** |
| u2048 gate 0 | 240.52 ± 0.65 | 240.64 ± 0.65 |
| u2048 gate 1 | 240.50 ± 0.94 | 244.90 ± 0.37 |

Ratios arm/u512g0 same order: u1024g1 **+5.45 % (f) / −8.56 % (r)**;
u1024g0 −15.50 % / −24.52 %; u2048g1 −19.34 % / −18.82 %;
u512g1 +0.02 % / −0.87 %. Same-order cap effect u1024g1/u1024g0:
1.248× (f), 1.212× (r).

## 64K (`pp2048 @ d65536`, t/s ± sd)

| arm | forward | reverse |
|---|---:|---:|
| u512 gate 0 | 265.32 ± 0.73 | 265.59 ± 1.75 |
| u512 gate 1 | 265.21 ± 0.95 | 267.19 ± 1.18 |
| u1024 gate 0 | 222.18 ± 0.68 | 236.03 ± 0.99 |
| u1024 gate 1 | **279.34 ± 0.68** | **269.05 ± 1.06** |
| u2048 gate 0 | 222.32 ± 0.69 | 234.67 ± 2.05 |
| u2048 gate 1 | 223.12 ± 1.23 | 220.55 ± 1.33 |

Ratios arm/u512g0 same order: u1024g1 **+5.28 % (f) / +1.30 % (r)**;
u1024g0 −16.26 % / −11.13 %; u2048g1 −15.91 % / −16.96 %;
u512g1 −0.04 % / +0.60 %. Same-order cap effect u1024g1/u1024g0:
1.257× (f), 1.140× (r).

## Decode guard and PPL

- `tg128@d16384`, `-r 5`: gate 0 `19.91 ± 0.02` t/s, gate 1 `19.94 ± 0.09`
  t/s → +0.15 %, unchanged.
- Exercising PPL (`--ctx 2048 --chunks 1 --ub 1024`, q8_0): gate 0
  `7.0818 +/- 0.58140` (`[1]7.0818`), gate 1 identical `7.0818` (`[1]7.0818`)
  → bit-identical, as expected for a selection-only change.

## Step-2 verdict: NOT ACCEPTED — candidate B not carried

- 16K requires u1024 or u2048 ≥2 % faster than u512 (≥302.4 t/s) in **both**
  order-reversed rounds. u1024 gate 1 meets that in forward (+5.45 %, 314.41)
  but fails in reverse (−8.56 %, 275.87); u2048 is ~−19 % in both.
- 64K is positive in the same direction (+5.28 % / +1.30 %) but the reverse
  round is below 2 %, and the gate-0 u1024 arm does not reproduce a stable
  ~256.8 baseline (251.94 f; 227.70 r) — the ub1024 arms swing ~10 % with order,
  while u512 and u2048 are stable across orders.
- Gate-null at ub512 passes (+0.02 / −0.87 at 16K; −0.04 / +0.60 at 64K),
  decode guard passes, PPL is bit-identical.
- The cap really removes the J=32 cost (same-order u1024 g1/g0 = 1.21–1.26×,
  matching the trace's 19.90 s → 8.94 s J-kernel reduction), but no larger
  ubatch reliably beats the shipped `-ub 512` by 2 % in both orders. Per plan
  ("if only parity is reached, the row is not carried"), **reject the patch**;
  default remains `-ub 512`. Working tree reverted to `bb24a6211` (diff saved at
  `/tmp/opencode/iter15-step1-gates.patch`). Candidate A was dropped in step 1.
  Fallback: step 3 expert-tile access pattern at `-ub 512`.
