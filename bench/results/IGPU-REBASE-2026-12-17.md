# igpu mainline rebase benchmark — 2026-12-17

Status: **complete** — overnight run 2026-12-16 22:24 → 2026-12-17 03:23 IST;
igpu series rebased onto upstream master, benchmarked against a matching stock
upstream build, release checklist PASS, and moved to tag **`igpu-20261217`**
(`3bbb570ad9`, pushed to `origin`). Evidence/raw runs kept as below.

## Builds / provenance

- **Base**: upstream master `98c03e148c` (2026-12-17 00:50 +0900).
- **Ours (`igpu-next`, moved to tag `igpu-20261217` at `3bbb570ad9`)**:
  `upstream/master` + 9 patches in `patches/series` (including refreshed
  GDN-chunk test context and `mmvq-fq.cu` split-header includes for upstream's
  `common.cuh` split). Worktree source
  `/var/home/fine/gitclones/igpu-build`, dual build
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu` (Vulkan + HIP gfx1152),
  build 2026-12-16 22:09 IST.
- **Upstream reference**: stock `98c03e148c` worktree
  `/var/home/fine/llama-swap/bench/direct/src/llama-upstream-dual`, dual build
  in `build/` 22:00-22:01 IST.
- **Release-check baselines**: same-tree single-backend builds
  `build-igpu-vk` and `build-igpu-hip` (22:16-22:21 IST).
- Runner: tester subagent, `bench/run.py` only, `ovn-20261216-qwen` /
  `ovn-20261216-gemma` plans (`bench/suite.ovn-20261216-{qwen,gemma}.json` (copies also under `$BENCH_ROOT/results/`)),
  `-r 5`, q8_0 KV, `-fa on`, `-ngl 999 -t 7 -lm mmap -lzm on -ot
  per_layer_token_embd=CPU`, `gpu-first`, 27G memory guard, clocks maxed
  2986-3000 MHz. Models: Qwen4-35B-A3B UD-IQ4_XS and Gemma-4 E4B QAT Q4_K_XL.
  Ours HIP arms hold shipped gates `GGML_CUDA_MMVQ_FQ=2
  GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`; upstream arms ungated.
  Raw runs under `$BENCH_ROOT/results/runs/ovn-20261216-{qwen,gemma}/`,
  stage logs `$BENCH_ROOT/results/overnight-*.log`.

## Prefill `pp2048` (t/s, mean of 5, 95% CI = 1.242·sd in BENCHMARKS.md)

### Qwen4-35B-A3B

| depth | ours HIP | upstream HIP | ours VK | upstream VK | ours/up HIP | ours/up VK |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 405.81 | 352.60 | 343.66 | 348.47 | +15.09 % | -1.38 % |
| 16K | 307.90 | 270.41 | 265.93 | 263.34 | +13.86 % | +0.98 % |
| 32K | 288.55 | 214.08 | 248.59 | 248.24 | +34.79 % | +0.14 % |
| 64K | 269.02 | 152.12 | 232.39 | 232.00 | +76.85 % | +0.17 % |
| 128K | 249.14 | 97.81 | 212.96 | 212.27 | +154.72 % | +0.33 % |

### Gemma-4 E4B QAT Q4_K_XL

| depth | ours HIP | upstream HIP | ours VK | upstream VK | ours/up HIP | ours/up VK |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 941.65 | 942.47 | 1021.81 | 1020.44 | -0.09 % | +0.13 % |
| 16K | 574.09 | 575.76 | 674.62 | 674.14 | -0.29 % | +0.07 % |
| 32K | 419.41 | 418.82 | 509.08 | 509.35 | +0.14 % | -0.05 % |
| 64K | 273.36 | 273.54 | 332.88 | 331.69 | -0.07 % | +0.36 % |
| 128K | 161.23 | 161.31 | 198.53 | 199.33 | -0.05 % | -0.40 % |

## Decode `tg128` (t/s, mean of 5, depth fill before timing)

### Qwen4-35B-A3B

| depth | ours HIP | upstream HIP | ours VK | upstream VK | ours/up HIP | ours/up VK |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.74 | 21.35 | 23.09 | 23.15 | +11.19 % | -0.26 % |
| 16K | 23.21 | 19.72 | 22.40 | 22.23 | +17.70 % | +0.76 % |
| 32K | 22.83 | 18.16 | 21.23 | 21.35 | +25.72 % | -0.56 % |
| 64K | 21.99 | 15.60 | 19.77 | 19.98 | +40.96 % | -1.05 % |
| 128K | 20.41 | 12.42 | 17.48 | 17.71 | +64.33 % | -1.30 % |

### Gemma-4 E4B QAT Q4_K_XL

| depth | ours HIP | upstream HIP | ours VK | upstream VK | ours/up HIP | ours/up VK |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 31.20 | 31.27 | 32.78 | 32.86 | -0.22 % | -0.24 % |
| 16K | 27.35 | 27.85 | 26.04 | 26.01 | -1.80 % | +0.12 % |
| 32K | 24.71 | 25.58 | 22.18 | 22.15 | -3.40 % | +0.14 % |
| 64K | 20.68 | 21.97 | 16.94 | 16.86 | -5.87 % | +0.47 % |
| 128K | 15.65 | 17.26 | 11.52 | 11.52 | -9.33 % | +0.00 % |

Gemma HIP decode is slower on the gated ours arm at depth (up to -9.3 % at
128K) while Vulkan is flat. Same-binary attribution (build-igpu, `tg128 -r 5`,
gates all off vs all on, order on/off balanced): d64K **20.55 off vs 20.66 on
(+0.54 %)**; d128K **15.66 off vs 15.58 on (-0.51 %)** — the three shipped env
gates are **not** the cause; the gap comes from carried code on dense Gemma HIP
decode (follow-up target, not a Qwen-path gate). Logs
`$BENCH_ROOT/results/runs/gemma-gate-d{64k,128k}-{off,on}/`; raw summaries in
`$BENCH_ROOT/results/runs/gemma-gate-*`. Qwen decode is improved by the carried
decode gates.

Follow-up KV-type attribution (`tg128 -r 5`, ROCm0, same binaries, raw
`$BENCH_ROOT/results/runs/gemma-kvdiff-*`):

| depth | KV | ours t/s | upstream t/s | ours − up |
|---:|---|---:|---:|---:|
| 64K | q8_0 | 20.63 ± 0.07 | 21.48 ± 0.14 | −3.96 % |
| 64K | f16 | 18.73 ± 0.07 | 18.67 ± 0.05 | +0.32 % |
| 128K | q8_0 | 15.53 ± 0.04 | 17.08 ± 0.10 | −9.07 % |
| 128K | f16 | 14.14 ± 0.04 | 14.13 ± 0.05 | +0.07 % |

The gap is **q8_0 KV only**: f16 KV is parity at both depths, ruling out
general Gemma HIP decode/matvec/combine overhead and pointing at the carried
q8_0 KV attention path (the dense q8_0 tile loader modified by patch 8 and/or
the carried FA changes around patch 4). f16 parity with identical sclk
(2947–2980/3000 MHz) confirms the effect tracks the q8_0 cache path.

## Quality gates (same-binary controls and ours vs upstream, q8_0)

| pair | mean KLD | max KLD | 99.9 % KLD | top-p |
|---|---:|---:|---:|---:|
| Qwen ours-hip vs upstream-hip | -0.000009 | 0.000001 | 0.000000 | 100.000 % |
| Qwen ours-vk vs upstream-vk | 0.000001 | 0.000054 | 0.000048 | 100.000 % |
| Qwen ours-hip control | -0.000009 | 0.000001 | 0.000000 | 100.000 % |
| Qwen ours-vk control | 0.000001 | 0.000054 | 0.000048 | 100.000 % |
| Qwen ours-vk vs ours-hip (backend context) | 0.024050 | 0.980039 | 0.677952 | 94.020 % |
| Qwen upstream-vk vs upstream-hip (context) | 0.024050 | 0.980039 | 0.677952 | 94.020 % |
| Qwen q8_0→q4_0 HIP (context) | 0.030683 | 1.077027 | 0.753542 | 93.137 % |
| Qwen q8_0→q4_0 VK (context) | 0.028567 | 0.848519 | 0.815229 | 94.118 % |
| Gemma ours-hip control | -0.000000 | 0.000051 | 0.000050 | 100.000 % |
| Gemma upstream-hip control | -0.000000 | 0.000051 | 0.000050 | 100.000 % |
| Gemma ours-hip vs upstream-hip | -0.000000 | 0.000051 | 0.000050 | 100.000 % |
| Gemma ours-vk vs upstream-vk | 0.000000 | 0.000063 | 0.000054 | 100.000 % |
| Gemma ours-vk vs ours-hip (backend context) | 0.001108 | 0.094732 | 0.017756 | 98.627 % |
| Gemma upstream-vk vs upstream-hip (context) | 0.001108 | 0.094732 | 0.017756 | 98.627 % |
| Gemma ctx1536 chunks1 ours-hip vs upstream-hip | -0.000000 | 0.000050 | 0.000046 | 100.000 % |

The cross-backend and q4_0 families are context, not gates: ours matches
upstream's backend drift identically on Qwen and Gemma. Gemma's `Mean PPL(base)`
column in the KLD tool is the known uint16 base-log-prob reconstruction drift
(ours test PPL matches the save-logits run; same as iter20).

## Gemma single- and multi-stream serving (`run.py server`, np1/np4, ctx16384, pp512, tg128, reps3, q8_0, ROCm0, cache_prompt + ignore_eos)

| tag | summary decode t/s | cold rep decode | warm reps decode | cache_n | prompt t/s (mean) | max stream lat |
|---|---:|---:|---:|---:|---:|---:|
| ours np1 distinct | 28.74 ± 2.10 | 26.32 | 29.87 / 30.04 | 0 → 413 | 29.43 | 4.85 s |
| upstream np1 distinct | 28.87 ± 1.99 | 26.57 | 30.14 / 29.90 | 0 → 413 | 29.71 | 4.82 s |
| ours np4 distinct kvu0 | 83.58 ± 13.26 | 68.27 | 90.96 / 91.51 | 0 → 1654 | 76.78 | 7.50 s |
| upstream np4 distinct kvu0 | 83.51 ± 13.79 | 67.59 | 91.63 / 91.31 | 0 → 1654 | 76.04 | 7.57 s |
| ours np4 shared kvu0 | 82.50 ± 16.41 | 63.55 | 92.00 / 91.94 | 0 → 2048 | 85.38 | 8.05 s |
| upstream np4 shared kvu0 | 82.75 ± 15.08 | 65.34 | 91.53 / 91.40 | 0 → 2048 | 87.77 | 7.83 s |
| ours np4 kvu1 distinct | 80.02 ± 11.10 | 67.21 | 86.44 / 86.42 | 0 → 1654 | 75.50 | 7.62 s |
| ours np4 kvu1 shared | 70.38 ± 6.02 | 63.44 | 73.81 / 73.90 | 0 → 1020 | 183.99 | 8.07 s |

Summary `value` is aggregate decode throughput over all reps (cold rep
included); warm reps give ~91 t/s aggregate / ~22.8 t/s per stream for np4
distinct and ~30 t/s single-stream. Gemma matches upstream across prefill and
serving (HIP q8_0 decode is the open follow-up above); `--kvu` shared again hits only ~2/4 slots on non-unified
per-slot cache. (`ctx = 16384` is per-slot capacity; 4× sees all 4 slots.)

## Release checklist and tag

`bench/tools/igpu_release.py` on `build-igpu` vs same-tree single-backend
`build-igpu-vk` / `build-igpu-hip`: **VERDICT PASS** (detail
`bench/results/igpu-CHECKLIST-20261217.md`; raw
`$BENCH_ROOT/results/igpu-checklist-20261217/`). 16K pp2048 dual vs single:
Vulkan 264.82/264.22 vs 264.81/264.64 (**−0.08 %**), HIP 297.50/300.50 vs
299.59/307.46 (**−1.49 %**, inside ±3 % box resolution); 64K pp2048 dual
Vulkan 228.17, HIP 275.94; 8K PPL identical (Vulkan 1.8332, HIP 1.8385);
FLASH_ATTN_EXT ops 6194/6194 Vulkan and 4560/4560 HIP on both dual and single
with 0 fails. Device check with bundle shows ROCm0 + Vulkan0. `BASE=98c03e148c
SKIP_BUILD=1 bench/igpu_update.sh --push` applied the updated 9-patch series
cleanly (20 commits incl. CI workflow), force-pushed `origin igpu` to
`3bbb570ad9`, and tagged **`igpu-20261217`**.
