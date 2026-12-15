# TUNING-PLAN iter17 — runtime library knobs (HIP prefill)

Status: plan + outcome (2026-12-15). **OUTCOME: closed null/inert — all runtime knobs within noise or slower; evidence `TUNING-EVIDENCE-iter17.md`.** Task: CHECKLIST task 0 ("Check library tuning").
Measured tree: `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`
(`iter16-a1b` at `89504443d`, clean; binary `build/bin/llama-bench`). No code
change, no build: runtime environment variables only.

## Target

HIP prefill `pp2048` on Qwen4-35B-A3B UD-IQ4_XS with q8_0 KV, `-ub 512`,
shipped decode gates fixed on all arms (`GGML_CUDA_MMVQ_FQ=2`,
`GGML_CUDA_FA_SPARSE_QUANT_KV=1`, `LLAMA_IDX_K_RAW=1`).

The 16K prefill trace (`iter15-tr-512-g0`, `-ub 512`, Qwen4) shows
rocBLAS/Tensile GEMM kernels `Cijk_*` at **5.17 %** of GPU-busy kernel time
(3.00 s of 61.38 s trace units: `SB_MT32x32x8` 2.53 %, `HB_MT128x128x32`
2.12 %, `BBS_BH_MT128x128x32` 0.50 %). The rest of the matmul time is MMQ
(`mul_mat_q`), which the RDNA3.5 path selects directly.

Knobs in the CHECKLIST item:

| knob | type | checked |
|---|---|---|
| `ROCBLAS_USE_HIPBLASLT=1` | runtime env | rocBLAS 5.8/hipBLASLt in container; **not** present as a string in the bundle's `librocblas.so.5`/`libhipblas.so.3` or container copies (see prior art); test empirically, expect inert or error/fallback |
| `GPU_MAX_HW_QUEUES` | runtime env | parsed by HIP runtime; default **4**, documented recommended max 4. Test `1,2,8` (and default 4 baseline), because llama-bench can allocate internal streams |
| `GGML_CUDA_FORCE_CUBLAS=1` | **compile-time CMake option** | `ggml-cuda/ggml-cuda.cu` only checks `#ifdef GGML_CUDA_FORCE_CUBLAS`; `CMakeLists.txt` adds the compile definition. There is no `getenv` for it. Setting the env var is expected to be a no-op; include one empirical arm to document inertness, do **not** build a separate binary for a likely slower knob in this task |

## Prior art

- Upstream **#18537** `mmq.cu: tune mmq/rocblas switching for RDNA` (merged):
  RDNA uses MMQ for most quantized matmuls; RDNA4 comment says MMQ is
  consistently faster than dequantization + hipBLAS. Our `mmq.cu` follows the
  same RDNA3.5 path, so forcing BLAS (`--FORCE_CUBLAS`) is expected to lose.
- Upstream **#16457** `Add hipblasLt implementation for batched gemm ... CDNA3
  only` (open): hipBLASLt is targeted at CDNA3; no RDNA3.5 gain claimed.
- Source comment `mmq.cu:473`: `hipblaslt (via ROCBLAS_USE_HIPBLASLT)` is
  mentioned only for CDNA3 ROCm 7.0 behavior; ROCm 10.2 here reports
  `rocBLAS 5.8.0` and neither `ROCBLAS_USE_HIPBLASLT` nor `libhipblaslt` is
  linked by the bundle.
- Local `bench/docs/HISTORY.md` closed register: "ROCm rebuild: 95 % of
  prefill/closing time is our kernels compiled by clang; no lever there;
  hipBLASLt is the env A/B in CHECKLIST §3." This plan closes that A/B.
- `GPU_MAX_HW_QUEUES` is documented in ROCm HIP env variables: default 4,
  "recommended maximum value is 4"; more than 4 reuses queues round-robin.
  Single-stream llama-bench is not expected to benefit, but test 1/2/8.

## Test matrix

Binary: `$BENCH_SRC/llama-fork-dual/build/bin/llama-bench` (ROCm0, q8_0 KV,
`--pp 2048 --tg 0 --reps 5`, no `-ub` override = default 512). Every command
via `bench/run.py b abs ... --dev ROCm0 --kv q8_0 --pp 2048 --tg 0 --reps 5`
with the three shipped gates in `--env` plus the arm env, and `--note` naming
the arm.

**Phase A — screen at `d=0`** (~30 s/run; same-batch order-reversed two rounds,
`r1` forward, `r2` reverse):

| arm | extra env |
|---|---|
| base | none (3 gates only) |
| hipblaslt | `ROCBLAS_USE_HIPBLASLT=1` |
| q1 | `GPU_MAX_HW_QUEUES=1` |
| q2 | `GPU_MAX_HW_QUEUES=2` |
| q8 | `GPU_MAX_HW_QUEUES=8` |
| force_cublas_env | `GGML_CUDA_FORCE_CUBLAS=1` (expected inert; compile-time option) |

Tags: `i17-d0-r{1,2}-{base,hipblaslt,q1,q2,q8,force}`. Check the logs for
rocBLAS/hipBLASLt errors or warnings; no other process / build while testing.

**Phase B — confirm at `d=16384`** only for an arm that is ≥1.0 % faster than
base at `d=0` in either round with the same sign in the other round (or if an
elapsed arm looks directionally noisy but >1 %): 3 interleaved order-reversed
rounds with `--pp 2048 --tg 0 --reps 5`: base/arm, arm/base, base/arm; tags
`i17-d16-r{1..6}-{base,<arm>}`. If an arm reaches ≥2 % at 16K, add:
- prefill guard `pp2048@64K` same ordered pair (base then arm);
- decode guard `tg128@16K` (`--pp 0 --tg 128 --reps 5`) base then arm;
- same-binary `run.py ppl` at `--ctx 12288 --ub 1 --chunks 1` if promoted to a
  shipped env gate (bit-exact expected since only library scheduling changes).

If no arm is ≥1 % at `d=0`, stop after Phase A: report all null/inert, no
16K run is needed. If an arm is directionally positive at d0 but <1 %, no
confirm unless it is ≥0.5 % and consistent in both rounds — then one 16K
order-reversed round.

## Accept criteria

- This is a runtime knob, not a patch; **adopt** only if an arm is ≥ **+2.0 %
  e2e** on the headline prefill `pp2048@16K` (mean of 3 order-reversed rounds,
  both order directions positive) with prefill 64K and decode 16K guards not
  regressing >1 %. Adding the env to `bench/suite.json`/wrapper then requires
  a bit-exact PPL check and a doc update.
- **Reject/no-op** if all arms are within ±1 % (or slower) at d0 / 16K or the
  env var is inert/unsupported. `GGML_CUDA_FORCE_CUBLAS` is rejected as an
  env knob (compile-time only) unless a separate build is explicitly requested
  later; record the evidence in `TUNING-EVIDENCE-iter17.md`, remove/close the
  CHECKLIST task, and note "no library-knob lever" in HISTORY/STACK.
- Falsifier: an arm reproducing a clear ≥2 % prefill gain with the same kernel
  graph (kernel names unchanged, no accuracy change) falsifies "no lever" and
  gets promoted; an arm with identical rates and no log/env effect confirms
  inertness.

## Risks

- Thermal drift ±2–3 %: use order-reversed same-batch rounds, same binary,
  gates fixed, gpu-first profile (`bench/run.py` enforces guard); no builds or
  CPU-heavy work beside measurements.
- `ROCBLAS_USE_HIPBLASLT` may be ignored silently by rocBLAS 5.8; an identical
  result with no log/kernels effect is reported as inert/unsupported, not as
  proof about older ROCm.
- `GPU_MAX_HW_QUEUES` values above 4 are documented not to add independent
  queues; test 8 only to confirm no effect.

## Phase A outcome and adjusted Phase A2 (2026-12-15)

Phase A (`i17-d0-r1-*`, `i17-d0-r2-*`) completed exit 0 on all 12 runs; binary
sha `89504443dc97`, `libggml-hip.so` `59e4c0c0...`; logs had no ROCBLAS /
hipBLASLt / error / warn lines. Results (t/s, `pp2048@d0`, reps 5):

- base r1 **390.48 ± 1.20**, base r2 **378.82 ± 0.75** (r2 control is 3.0 %
  below r1, while every env arm in both rounds is 388–393 except the inert
  env `force_cublas` r2 **404.04 ± 0.98** — a ±3 % transient outlier pattern,
  not a knob effect; n=1 per cell cannot resolve <1 %).
- `ROCBLAS_USE_HIPBLASLT=1`: 393.49 / 389.34 (mean 391.42 vs base mean 384.65
  — ambiguity entirely from base r2 outlier; no log/env effect and no such env
  literal in `librocblas.so.5` / `libhipblas.so.3`).
- `GPU_MAX_HW_QUEUES=1`: 392.71 / 388.09; `=2`: 392.35 / 391.55; `=8`:
  391.27 / 392.41 (all cluster around 390–393, indistinguishable from base r1
  and each other).
- `GGML_CUDA_FORCE_CUBLAS=1`: 391.32 / 404.04 — compile-time only; env arm has
  no source path, outlier confirms noise.

Because the non-interleaved round2 base outlier manufactures a fake ≥1 %
signal for every arm, do not run the expensive 16K Phase B yet. Tighten the
depth-0 screen with same-batch A/B/B/A pairs (A = base, B = arm), 3 arms
`hipblaslt`, `q1`, `q8` only (q2 sits between q1/q8; force is compile-time
inert). 12 runs at d0, reps 5, same gates; delta per pair = B/A − 1 in both
directions. Promote to 16K only if an arm shows a consistent ≥+1.0 % in both
A/B/B/A directions (then 3 interleaved 16K rounds). If both directions are
within ±1 % (or mixed sign), report null/inert and stop. Phase A2 tags:
`i17-d0-hip-{a1,b1,b2,a2}`, `i17-d0-q1-{a1,b1,b2,a2}`,
`i17-d0-q8-{a1,b1,b2,a2}` where `a*` = base and `b*` = arm.
