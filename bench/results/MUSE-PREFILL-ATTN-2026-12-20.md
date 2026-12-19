# Muse Glimmer 1.5 prefill attention probe — REJECTED at Stage-0 (2026-12-20)

Status: **rejected at Tier-2 Stage-0; no production patch, no KLD/PPL and no
real-model e2e/trace.** The candidate probe worktree and branch were deleted
after the measurement; baseline source/build are untouched. Raw evidence:
`bench/results/TUNING-PLAN-iter29.md`, `TUNING-EVIDENCE-iter29.md` (raw
127-invocation tester record), `TUNING-VERDICT-iter29.md`; candidate diff
saved at `/tmp/opencode/iter29.diff`; raw runs
`$BENCH_ROOT/results/runs/iter29-*`.

## Question

Muse Glimmer 1.5's selected prefill global-attention kernel is
`flash_attn_ext_f16<128,128,8,8,...F16,F16>` (8×8 = 64 columns; 256/107
VGPR/SGPR, **72 VGPR + 19 SGPR spills, 292 B/thread private**, 19,264 static
instructions), and the direct q8_0 tile sibling
`flash_attn_tile<128,128,8,8,...Q8_0,Q8_0>` is spill-free (216/41, 0 spills,
33,792 B LDS, 6,071 static instr) but rejected by the ordinary dispatcher at
`Q*GQA > 64`. See `MUSE-ISA-2026-12-19.md` and
`MUSE-PROFILE-2026-12-19.md`: at d64K the flash kernel is 9.94 s of a 29.48 s
`pp2048` timed batch (33.7%, global layers 8.99 s, SWA flat 0.95 s; q8_0→F16
dequant only 0.22%). Does reducing spills by changing the compiled D128
WMMA decomposition at equal 64-column block count, narrowing the tile, or
using the direct q8_0 tile beat the baseline attention op?

## Probe and validation

- **Mechanism (generic host-only gate):** default-off RDNA3.5
  `GGML_CUDA_FA_RDNA35_D128_CFG` in `fattn.cu`, no new kernels/templates/config
  rows, mapping already-compiled D128 kernels:
  - `0`: baseline `8×8` (64 columns; 72/19 spills).
  - `1`: ncols2=4 → `<128,128,16,4>` (64 columns; 49/18 spills, 200 B).
  - `2`: ncols2=2 → `<128,128,32,2>` (64 columns; 70/18 spills, 232 B).
  - `3`: direct q8_0 tile `<128,128,8,8,Q8_0,Q8_0>` (q8_0/q8_0 eligible only;
    0 spills).
  - `4`: half-width control ncols2=4 + 32/ncols2 → `<128,128,8,4>` (32
    columns; 18/8 spills, 76 B).
- **Prior art anchor:** iter26 had already rejected fixed-`ncols2` narrower
  WMMA widths and direct tile on Nanbeige D128 GQA6 (1.25–2.24× slower).
  Upstream #31234 (in baseline) chose its 64-Q-column direct-tile cutoff
  because RDNA4 R9700 dequantization per tile was slower above it. This probe
  tested the remaining distinct Muse GQA16 question: equal 64-column
  decomposition (8×8 vs 16×4 vs 32×2) plus direct q8 tile at GQA16.
- **Build/static:** candidate source worktree `llama-iter29` based on
  `d830ee1d3`, canonical dual Vulkan+HIP build rc 0; candidate
  `test-backend-ops` SHA-256
  `f1ccf14fd3c8dd46a18dc2b7f46ceaee3268da5b2a93008e915b50cede7424ea`.
  Host-only diff: 174/174 CUDA objects match; 10645/10645 device kernel
  metadata notes equal; zero device symbol/function diffs; prefix-map
  controlled rebuild reproduces every target `<8×8>`, `<16×4>`, `<32×2>`,
  `<8×4>` and tile kernel `.text`; candidate `fattn.cu` device `.text` is
  byte-identical to baseline. Reviewer accepted for Stage-0 measurement;
  no blocking findings.
- **Correctness (Tier 1, tester via `run.py op --test`, gpu-first):** full
  `FLASH_ATTN_EXT --test` gates 0–4 each **4717/4717 passed**, 3/3 backends,
  no FAIL/ERROR/trap/NO_DEVICE_CODE/fallback/warn markers. New `iter29_tag=1/2`
  eval rows 1/1 passed each gate; invalid values `-1/999/abc` warn once and
  behave as 0; 46 ineligible-shape representative invocations passed. Total
  127 invocations, 23,647/23,647 case executions passed, all rc 0.
  (Existing `test_flash_attn_ext_kv_rows` fixture rows report
  `not supported [ROCm0]` in the full log as before; supported `kv_rows=1`
  coverage was run through the indexed-bias fixture.)

## Stage-0 op perf (the decisive Tier 2 screen)

Shape: `FLASH_ATTN_EXT(hsk=128,hsv=128,nh=2,nr23=[16,1])` = **D128 GQA16**
(Muse's 32 Q / 2 KV heads), Q tokens `nb=512` (matches ub512 prefill block),
mask=1, sinks=0, max_bias=0, logit_softcap=0, prec=f32; q8_0/q8_0 and F16/F16
controls. Reported `us/run` is `test-backend-ops perf` through `bench/run.py
op`; each `(type, kv)` block ran one interleaved cycle in gate order
`0,1,2,3,4,4,3,2,1,0`. A lower number is better; percentage is arm vs gate 0
(mean of the two gate-0 observations), so **+ means slower**.

| K/V | kv cells | gate0 us/run | g1 16×4 | g2 32×2 | g3 direct q8 tile | g4 8×4 |
|---|---:|---:|---:|---:|---:|---:|
| q8_0 | 2560 | 6114.99 | 6421.35 (+5.0%) | 7260.69 (+18.7%) | 14513.26 (+137.3%) | 7931.57 (+29.7%) |
| q8_0 | 16384 | 36011.09 | 38628.56 (+7.3%) | 44328.91 (+23.1%) | 84843.67 (+135.6%) | 49537.84 (+37.6%) |
| **q8_0** | **65536** | **150863.93** | **163620.08 (+8.5%)** | **186352.75 (+23.5%)** | **339668.83 (+125.1%)** | **216040.30 (+43.2%)** |
| f16 | 2560 | 5892.52 | 6291.60 (+6.8%) | 7116.65 (+20.8%) | 5911.76 (+0.3%)† | 7825.34 (+32.8%) |
| f16 | 16384 | 35020.11 | 37591.06 (+7.3%) | 43619.39 (+24.6%) | 34685.79 (−1.0%)† | 48221.96 (+37.7%) |
| f16 | 65536 | 147390.36 | 159704.57 (+8.4%) | 182675.75 (+23.9%) | 149475.36 (+1.4%)† | 209735.60 (+42.3%) |

† Gate 3 is
ineligible for F16/F16 by design, so it falls back to baseline (the ~±1 %
spread is normal drift; gate 0 first-vs-last at F16 d16K was −4.1 %, so that
block's drift is larger than the effect).

Decisive q8_0 d64K direction checks (arm/gate-0 ratio; >1 = slower):
- g1 (16×4, same 64 cols, spills 72/19→49/18): mean **0.922× speed**
  (1.085× slower); forward 1.073×, reverse 1.096× slower.
- g2 (32×2, same 64 cols): mean 1.235× slower; forward 1.239×, reverse
  1.231×.
- g3 (direct q8_0 tile): mean 2.251× slower; forward 2.267×, reverse 2.236×.
- g4 (8×4, 32 cols): mean 1.432× slower; forward 1.428×, reverse 1.436×.

The pre-registered Stage-0 bar was **≥1.08× faster** than gate 0 on q8_0
kv65536 in both interleaved directions, F16 consistent, and no >1 %
shallow/deep regression. **No arm comes close; the best arm (g1) is 8.5 %
slower, not faster.** The same ordering holds at kv2560 and kv16384 and in
the F16 controls (except the intentionally ineligible F16 gate 3 no-op).
Per the plan's stop rule, Tier 3 (KLD/PPL) and Tier 4 (real-model trace/e2e)
were not run and no production patch was made.

## Verdict

**Reject the width/decomposition/direct-q8-tile hypothesis for Muse D128
GQA16 prefill attention.** The selected 8×8 kernel's 72+19 spills and 292 B
private scratch are not the bottleneck: reducing spills at the same 64-column
width (16×4) or halving width (8×4) loses reuse/geometry and is 8.5–43 %
slower; 32×2 with almost unchanged spills is 23.5 % slower; and the
spill-free direct q8 tile is 2.25× slower in the op (consistent with prior
#31234 R9700 and iter26 D128 results — dot2/pk-FMA and per-tile dequant do not
compete with the F16 WMMA path here). Do not reopen D128 prefill
attention-width/tile probes without a different mechanism. The candidate
worktree/branch is deleted; baseline `igpu-build` `d830ee1d3` and its binaries
are unchanged. Raw runs remain under `$BENCH_ROOT/results/runs/iter29-*`.

Re-ranked next targets: keep **`muse-profile-dflash`** high (decode draft/
verify/feature/lattice breakdown), **`q4-mulmat-ubatch`** medium (shallow
Q4_K MMQ scheduling/L2 is the remaining prefill lever, not spills), and the
D256 `wmma-d256-spill-probe` only for other model classes. No KLD/PPL/e2e or
`BENCHMARKS.md` row is produced by this rejected Stage-0 probe.
