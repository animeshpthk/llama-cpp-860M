# Qwen4 decode small-weight side-stream prefetch — rejected at Stage-0

Question: can strix `e59e505d` + `28caec64` small decode-weight side-stream L2
prefetch (`GGML_CUDA_DECODE_WEIGHT_PREFETCH`) speed up Qwen4-35B-A3B IQ4_XS
decode on gfx1152 (8 CU, 1 MiB L2), or does the 32 MB-cache/40-CU gfx1151 win
fail to transfer?

**Verdict: rejected at Stage-0, no production patch.** On the amended,
debug-free candidate the prefetch kernel executes as intended but **slows
untraced `tg128@d0` by 9.1 %** (both paired directions), and consumes 18.1 % of
traced kernel time itself. The plan's pre-registered Stage-0 stop rule fired;
Tier-0 exactness gates and Tier-1 d0/16K/64K matrix were not run. No retuning
in this iteration.

## Setup

- Plan `bench/results/TUNING-PLAN-iter33.md` (incl. "Stage-0 amendment after
  first run"); reviewer accept `bench/results/TUNING-VERDICT-iter33.md` and
  addendum; raw evidence `bench/results/TUNING-EVIDENCE-iter33.md`.
- Probe: default-off generic `GGML_CUDA_DECODE_WEIGHT_PREFETCH` side-stream
  read-only L2 prefetch of small decode weights in
  `ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
  `src/llama-context.cpp`; worktree `llama-iter33` branch
  `iter33-qwen4-decode-prefetch` from baseline `d830ee1d3`; final diff
  `/tmp/opencode/iter33.diff` sha256 `2614ba57...`, 3 files, +194/0.
- Candidate binaries under `$BENCH_SRC/llama-iter33/build/bin`:
  - `llama-bench` `79eba1c72efb5da013d8ed964147af6312b446137336bc483ab8bac1d6a1c104`
  - `libggml-hip.so.1.3.0` `860d2463b0c0130889301612486bd3b39eaa90427e75b972c0e612f86f298d39`
  - `libllama.so.1.2.0` `71211c35222a2a835119815848414060b3cca829ee9e3fc285ff2427ff6d5b44`
  - `llama-server` `18f369421ac602f49d34d1df4bd9a446b117cac86d107e47e15118c403c12110`
- Static proof: 174/174 objects; 164 baseline device TUs unchanged (metadata,
  symbols, outer `.text`; 0 non-path disasm diffs); exactly one new read-only
  `ggml_cuda_prefetch_kernel` (8 VGPR, 16 SGPR, 0 spills); debug strings absent;
  baseline `igpu-build` / `build-igpu/bin` untouched.
- First Stage-0 run stopped before the kernel launched: the `>4` per-`MUL_MAT`
  prefill guard tripped on Qwen4 PLE matmuls (`ggml_nrows(src1)=16` from
  flattened PLE heads at `n_tokens=1`). Diagnostics removed and the guard was
  amended to use `MUL_MAT_ID` `src[2]->ne[1]` token count when the graph has
  routed experts (dense fallback unchanged); re-reviewed accept. The first
  stop run and diagnostics are retained in `TUNING-EVIDENCE-iter33.md`.

## Stage-0 re-run on amended binary (2026-12-20)

All runs via `bench/run.py`, `gpu-first`, `MemoryMax=27G`, sequential tester
alone; fixed env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; arm
`GGML_CUDA_DECODE_WEIGHT_PREFETCH=0` (off) vs `=1` (on). Pre/post `pgrep`
empty, `performance` profile, clocks untouched, no rc failures/traps/OOM.

### d0 decode trace path check (`run.py p`, `--tg 128`, `--dev ROCm0`)

| tag | arm | rc | sclk | traced t/s (diagnostic) | total kernel calls | bins median | `ggml_cuda_prefetch_kernel` |
|---|---|---:|---|---:|---:|---:|---|
| `iter33-s0b-trace-tg-d0-off` | off | 0 | 2063/2977 MHz | 21.77 ± 0.00 | 229,613 | 38.1 ms/bin | 0 lines |
| `iter33-s0b-trace-tg-d0-on` | on | 0 | 1680/2980 MHz | 19.97 ± 0.00 | 244,963 | 49.8 ms/bin | **15,480 lines**: 15,350 calls, 76.8 µs mean, 1,179.2 ms, **18.1 %** of traced kernel time |

The prefetch kernel fires (path fixed) but adds launches and time; the `on`
trace median bin is 49.8 ms vs 38.1 ms (`+30.7 %`, traced diagnostic only).

### Quick untraced same-binary `tg128@d0` r3 order-reversed block (`--gtt-trace`)

Order: off r1, on r1, on r2, off r2 (`iter33-s0b-tg128-*`), all rc0:

| order | tag | arm | t/s | sd | sclk | GTT base / peak / tail (MiB) |
|---:|---|---|---:|---:|---|---|
| 1 | `iter33-s0b-tg128-off-r1` | off | 23.51 | 0.71 | 2248/3000 MHz | 77.5 / 19116.9 / 19116.9 |
| 2 | `iter33-s0b-tg128-on-r1` | on | 21.34 | 0.71 | 2249/2999 MHz | 18733.5 / 19117.3 / 19117.3 |
| 3 | `iter33-s0b-tg128-on-r2` | on | 21.39 | 0.77 | 2113/3000 MHz | 77.5 / 19117.3 / 19117.3 |
| 4 | `iter33-s0b-tg128-off-r2` | off | 23.50 | 0.69 | 2207/3000 MHz | 18733.5 / 19211.5 / 19211.5 |

- Off mean **23.505 t/s** vs on mean **21.365 t/s** = **−9.10 %**.
- Both directions regress: r1 21.34 vs 23.51 = −9.23 %; r2 21.39 vs 23.50 =
  −8.98 % — far beyond the pre-registered >1 % stop threshold.
- No on-specific GTT growth or OOM (peaks 19116.9–19211.5 MiB across arms; the
  one higher peak is off-r2); no capacity claim or return.

## Why the hypothesis is falsified

- The prefetch kernel truly runs in the decode graph (15,350 launches per
  128-token trace) yet costs 76.8 µs mean per launch and 18.1 % of traced kernel
  time; untraced decode slows ~9.1 % in both directions.
- On gfx1152's 8 CUs / 1 MiB L2, these small-weight reads compete for the same
  ~100–128 GB/s roof and cache capacity instead of hiding latency; strix's
  +7.9 % on gfx1151 (40 CU / 32 MB last-level cache) does not transfer.
- Per the plan's pre-registered stop rule ("combined quick ratio ≤+0.5 %, either
  direction regresses >1 %, or prefetch kernel absent/serialized → stop with no
  production patch and skip Tier-0/Tier-1; do not silently retune segment
  thresholds/block count"), the arm is rejected at Stage-0.

## Disposition / follow-up

- Probe worktree `llama-iter33` and branch `iter33-qwen4-decode-prefetch`
  deleted after preserving `/tmp/opencode/iter33.diff`; raw runs preserved under
  `$BENCH_ROOT/results/runs/iter33-*`; debug artifacts only in `/tmp/opencode/`.
- Baseline `igpu-build` (`d830ee1d3`) and `build-igpu/bin` unchanged; no
  patches/manifest/BENCHMARKS/README changes.
- Do **not** reopen side-stream small-weight prefetch or retune its thresholds
  without a new mechanism/evidence on gfx1152; no Tier-0/Tier-1 quality/speed
  matrix was spent (gates were not run because Stage-0 failed).
- Re-ranked next high target: `muse-adaptive-draft-length` (strix
  `--spec-draft-adaptive`; upstream issue #34109); then medium
  `qwen4-shortrow-q8-matvec` (check existing `_fq` `mul_mat_vec_q8_0_fq_rows`
  coverage first) and `gdn-chunk-fusion-v2`.
