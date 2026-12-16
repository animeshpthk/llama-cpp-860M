# Gemma-4 E4B draft/mmproj memory accounting (2026-12-16)

Status: **done** for memory/load accounting (GTT footprint only; these runs are
too short to ramp clocks and are **not** performance evidence). Follow-up is the
sustained, warmed speed/acceptance cost-benefit and dense-model profiling.

## Files and harness changes

- Downloaded BF16 files into `/var/home/fine/gitclones/llama.cpp/models/`:
  `mtp-gemma-4-E4B-it-BF16.gguf` (164 MiB; 23 BF16 tensors + 26 F32, 78M params)
  and `gemma-4-E4B-it-dspark-BF16.gguf` (1.1 GiB; 33 BF16 tensors, 1.02 GiB
  payload). Deleted the old 57 MiB Q4_0 `mtp-gemma-4-E4B-it.gguf`;
  `GemmaE4BChat` config now points at the BF16 MTP. `GemmaE4BDspark` remains on
  Q8_0 pending cost-benefit.
- `bench/run.py server` now forwards `--mmproj`, `--draft-model`,
  `--spec-type`, `--spec-draft-n-max` and records `draft_n`/`draft_n_accepted`
  (`9c216d16d`); DRM sysfs path is resolved dynamically (`card1` here, not
  `card0`; `bf643584b`). `--ignore-eos` from `2f3ad1054`.

## Method

Tester subagent, sequential `bench/run.py server` arms, each `rc=0`, no OOM or
errors. Common: Gemma-4 E4B QAT Q4_K_XL target, `np=1 -c 32768 -b/ub default`,
`q8_0` KV, `pp64/tg16/reps1`, `--cache-prompt --ignore-eos --prefix distinct
--gtt-trace --hold-s 2 --lv 4`, shipped gates fixed on
(`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`).
GTT sampled from `/sys/class/drm/card1/device/mem_info_gtt_used` at 0.1 s;
baseline is the first sample (includes idle system/llama-swap), tail median is
the loaded idle plateau. All `sclk` stayed low (avg 885–1199 / max 1525–1928
MHz), confirming the workloads did not heat/ramp the GPU; ignore their t/s.

| arm | config | gtt base -> tail MiB | server footprint (tail-base) | incremental vs base+mmproj |
|---|---|---:|---:|---:|
| `serv4-gemma-mem2-base-nomm` | target only | 578.1 -> 3726.4 | 3148.2 MiB (3.07 GiB) | — |
| `serv4-gemma-mem2-base-mm` | target + mmproj BF16 | 614.1 -> 4826.1 | 4212.0 MiB (4.11 GiB) | 0 |
| `serv4-gemma-mem2-mtp-mm` | + MTP draft BF16 | 542.7 -> 4971.1 | 4428.5 MiB (4.32 GiB) | **+216.5 MiB** |
| `serv4-gemma-mem2-dspark-q8-mm` | + dspark Q8_0 | 538.7 -> 6629.4 | 6090.7 MiB (5.95 GiB) | **+1878.7 MiB** |
| `serv4-gemma-mem2-dspark-bf16-mm` | + dspark BF16 | 538.7 -> 7150.9 | 6612.2 MiB (6.46 GiB) | **+2400.2 MiB** |

Baselines drifted ~36–75 MiB between arms from idle system state; absolute
loaded tails give the same ordering: mmproj +1099.7 MiB over target-only, MTP
+145.0 MiB over base+mmproj, dspark Q8 +1803.3 MiB, dspark BF16 +2324.8 MiB
(+521.5 MiB over Q8).

### Server buffer breakdown (`-lv 4`)

- Target GPU model buffer: **2493.32 MiB**; host CPU_Mapped 360.00 + 1512.00 MiB.
  KV at 32768 cells: 272.00 MiB non-SWA (4 layers) + 21.25 MiB SWA (1024 cells,
  20 layers) = **293.25 MiB** q8_0. Compute 140.09 MiB.
- mmproj BF16 worst-case estimate **1101.80 MiB** (model 945.51 + ROCm compute
  143.65 + host compute 7.64).
- MTP BF16 draft: model **148.77 MiB** (CPU 128.00) + KV 68.00 + SWA 3.19 MiB +
  compute 53.00 MiB (~273 MiB of buffers; measured incremental ~0.2 GiB).
- dspark Q8_0: model **554.11 MiB** + KV 128.00 + SWA 30.00 MiB + layer-input
  100 MiB + compute up to ~1030–1040 MiB (~1.8–1.9 GiB total).
- dspark BF16: model **1042.73 MiB** (vs 554.11 Q8), rest same (~2.3–2.4 GiB
  total; +~0.5 GiB over Q8).

Smoke draft acceptance on the tiny 16-token run (not evidence): MTP BF16
`7 accepted / 23 generated` (0.304, mean len 2.00); dspark Q8 `6 / 29` (0.207,
mean len 1.75); dspark BF16 same acceptance as Q8 on this single tiny request.

## Raw runs

`$BENCH_ROOT/results/runs/serv4-gemma-mem2-{base-nomm,base-mm,mtp-mm,dspark-q8-mm,dspark-bf16-mm}/`
(each has `summary.tsv`, server log, `gtt-trace-*.json`). First pass
`serv4-gemma-mem-*` is discarded for GTT (card0 bug; logs kept).

## Verdict

At `ctx=32768`, q8_0 KV, `np=1`, base Gemma-4 E4B + BF16 mmproj uses **~4.11
GiB GTT**, MTP BF16 adds only **~0.2 GiB**, dspark Q8_0 **~1.8 GiB**, dspark
BF16 **~2.4 GiB**. All fit with large margin in 22.35 GiB GTT; no memory reason
to drop mmproj or prefer Q8_0 dspark before timing. Next: warmed sustained
`np=1`/`np=4` speed + acceptance comparison for base vs MTP BF16 vs dspark
Q8/BF16 (with clocks verified ramped), then dense-model kernel profiling.
