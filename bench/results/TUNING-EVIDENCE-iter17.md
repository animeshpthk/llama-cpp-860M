# TUNING-EVIDENCE iter17 — runtime library knobs (HIP prefill)

Status: **closed — all runtime knobs null/inert; no code/env change adopted**
(2026-12-15). Plan: `TUNING-PLAN-iter17.md` (CHECKLIST task 0, formerly §3).
Build measured: `llama-fork-dual` at `89504443d` (clean), `llama-bench` sha256
`6b6a075b...f261ca`, `libggml-hip.so` sha256 `59e4c0c0...25dc85`, Qwen4-35B-A3B
UD-IQ4_XS, q8_0 KV, `-fa on`, `-ub 512`, ROCm0, shipped gates fixed on every
arm (`GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
`LLAMA_IDX_K_RAW=1`). Raw runs: `$BENCH_ROOT/results/runs/i17-*`
(`/var/home/fine/llama-swap/bench/direct/results/runs`).

## Source / library facts

- `GGML_CUDA_FORCE_CUBLAS` is a **compile-time CMake option**, not a runtime env
  var: `ggml/src/ggml-cuda/CMakeLists.txt:142-144` adds
  `-DGGML_CUDA_FORCE_CUBLAS`, and `ggml-cuda.cu`/`mmq.cu`/`mmq-few.cu` only test
  `#ifdef GGML_CUDA_FORCE_CUBLAS`; no `getenv` for it exists. The env arm below
  is therefore structurally inert.
- `ROCBLAS_USE_HIPBLASLT` is not present in this stack's libraries: `strings -a`
  on the bundle and container `librocblas.so.5` / `libhipblas.so.3` found no
  env literal; container `rocblas-bench --version` reports rocBLAS 5.8.0; the
  bundle has `librocblas.so.5`/`libhipblas.so.3` but no `libhipblaslt` (only
  the container carries `libhipblaslt.so.1.5`). `mmq.cu:473` mentions the env
  only for CDNA3 ROCm 7.0, not the RDNA3.5 path.
- `GPU_MAX_HW_QUEUES` is parsed by HIP runtime (`libamdhip64.so.7`); ROCm docs
  list default **4** and recommended maximum **4**. Tested 1, 2, 8.

## Phase A — depth-0 screen, non-interleaved rounds

Command form (all exit 0): `bench/run.py b abs <tag>
$BENCH_SRC/llama-fork-dual/build/bin/llama-bench 0 --pp 2048 --tg 0 --dev ROCm0
--kv q8_0 --reps 5 --env GGML_CUDA_MMVQ_FQ=2 --env
GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW=1 [arm env] --note ...`.
Prefill `pp2048@d0`, t/s mean ± sd (5 reps):

| arm | extra env | r1 | r2 |
|---|---|---:|---:|
| base | none | 390.48 ± 1.20 | 378.82 ± 0.75 |
| hipblaslt | `ROCBLAS_USE_HIPBLASLT=1` | 393.49 ± 1.05 | 389.34 ± 2.47 |
| q1 | `GPU_MAX_HW_QUEUES=1` | 392.71 ± 2.65 | 388.09 ± 1.75 |
| q2 | `GPU_MAX_HW_QUEUES=2` | 392.35 ± 1.78 | 391.55 ± 1.05 |
| q8 | `GPU_MAX_HW_QUEUES=8` | 391.27 ± 1.50 | 392.41 ± 1.06 |
| force_cublas_env | `GGML_CUDA_FORCE_CUBLAS=1` | 391.32 ± 1.36 | 404.04 ± 0.98 |

The two base controls differ by 3.0 % (390.48 vs 378.82), and the inert
`GGML_CUDA_FORCE_CUBLAS` env lands at 404.04 in r2: non-interleaved run-to-run
thermal/transient drift is ±3 %, so this round cannot resolve <1 %. No log
matched `ROCBLAS|hipblaslt|error|warn` in any of the 12 runs.

## Phase A2 — same-batch A/B/B/A depth-0 confirmation

Same command form, 12 runs, order A=B=base, B=arm; `pp2048@d0`, t/s mean ± sd:

| arm | A1 | B1 | B2 | A2 | paired Δ B1/A1 | paired Δ B2/A2 | mean Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ROCBLAS_USE_HIPBLASLT=1` | 391.26 ± 2.51 | 390.53 ± 0.82 | 392.21 ± 1.50 | 391.72 ± 1.67 | **−0.19 %** | **+0.13 %** | **−0.03 %** |
| `GPU_MAX_HW_QUEUES=1` | 390.68 ± 1.45 | 389.65 ± 2.16 | 389.60 ± 3.20 | 391.59 ± 0.75 | **−0.26 %** | **−0.51 %** | **−0.39 %** |
| `GPU_MAX_HW_QUEUES=8` | 386.88 ± 1.86 | 388.73 ± 1.98 | 396.53 ± 0.89 | 391.75 ± 1.72 | **+0.48 %** | **+1.22 %** | **+0.85 %** |

All logs: exit 0, no `ROCBLAS|hipblaslt|error|warn` lines. `GPU_MAX_HW_QUEUES=8`
is above the documented recommended max and does not meet the pre-registered
promotion criterion (≥ +1.0 % in **both** in-run B/A directions; B1/A1 is only
+0.48 %, and its side means are 392.63 vs 389.32, +0.85 %, within the observed
run spread). `GPU_MAX_HW_QUEUES=1` is consistently slightly slower (−0.39 %).
`ROCBLAS_USE_HIPBLASLT=1` is indistinguishable from base in both directions.

## Verdict

No runtime library knob is a lever on this stack. All three arms are null or
slightly slower, so no 16K/64K/decode confirmation was run (pre-registered stop
after Phase A2), no env was added to `bench/suite.json`/the wrapper, and no code
or docs config changed. `GGML_CUDA_FORCE_CUBLAS` remains a compile-time option;
a separate build was not made because the env arm is a no-op and upstream RDNA
#18537 selects MMQ over dequant+hipBLAS for a reason (forcing BLAS would move
the 68 % matmul slice off the faster path). `ROCBLAS_USE_HIPBLASLT` cannot be
tested meaningfully on this ROCm 10.2/rocBLAS 5.8 stack (literal absent, bundle
lacks hipBLASLt). `GPU_MAX_HW_QUEUES` stays at the default 4. CHECKLIST task 0
is closed; no STACK/patch change.
