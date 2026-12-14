# TUNING-EVIDENCE iter13 — concat tile (PR #28303 port), raw measurement record

Tester session 2026-12-14, 14:50:29 → 15:40:00 +0530 (49 min 31 s). Matrix as given by
`bench/results/CONCAT-TILE-2026-12-14.md` (the verdict) and `HISTORY.md`. Raw evidence
only: no verdict, no recommendation, no interpretation beyond arithmetic on the printed rows.

## Session parameters

| item | value |
|---|---|
| binary | `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin` |
| binary sha (run.py `bin_sha`) | `fb7c8e9798f4+dirty` (dirty = `ggml/src/ggml-cuda/concat.cu`, `tests/test-backend-ops.cpp`) |
| backend / device | `ROCm0` (`--dev ROCm0` on every arm); build also exposes `Vulkan0` |
| KV | `-ctk q8_0 -ctv q8_0` on both sides of every A/B |
| gate | `GGML_CUDA_CONCAT_TILE=0|1`, same binary |
| model | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` |
| corpus (KLD/PPL) | `$BENCH_ROOT/results/corpus-large.txt` |
| TuneD | `gpu-first`, active (see Preconditions) |
| entry point | `bench/run.py` only; exit code asserted per arm (all 0) |
| memory guard | `systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0` (run.py `GUARD`) |
| console log | `bench/results/tuning-evidence-iter13.log` (297 lines, verbatim) |

`llama-bench` flags added by `run.py lb_flags` for every `b`/`p` arm:
`-p <pp> -n <tg> -d <depth> -r <reps> -fa on -ngl 999 -t 7 -lm mmap -lzm on
-ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 --device ROCm0 [-ub N]`.
`llama-perplexity` flags (`ppl_flags`): `-m MODEL -f CORPUS -c <ctx> --chunks <n> -fa on -ngl 999
-t 7 -lm mmap -lzm on -ot per_layer_token_embd=CPU -ub <ub> -ctk q8_0 -ctv q8_0 --device ROCm0`.

### Preconditions (verbatim findings)

- `pgrep -af "[l]lama-bench|[l]lama-perplexity|[r]ocprofv3|[n]inja|[c]c1plus|[h]ipcc"` → empty
  before the session and empty between every arm (exit 1 from pgrep).
- `tuned-adm active` **failed at session start**: `tuned.service` was
  `failed (Result: oom-kill) since Mon 2026-12-14 04:31:08 IST` (the 2026-12-14 OOM),
  `Cannot talk to TuneD daemon via DBus. Is TuneD daemon running?`.
  `systemctl start tuned` was allowed by polkit; after that:
  `Current active profile: gpu-first`, `systemctl is-active tuned` → `active`,
  `/sys/firmware/acpi/platform_profile` → `performance`,
  `scaling_max_freq` = 3500000 on all 16 policies. No other host setting changed.
- `BENCH_ALLOW_BUSY` was **not** set and `run.py` never refused.
- No build, `llama-quantize` or compressor ran during the session.

## 1–4. `llama-bench` arms (`pp2048` at depth, `-ub` as listed)

`prompt_n` is **not printed by `llama-bench`** (it is a `llama-server`/prefill field); the shape
column is the only batch identifier the harness prints. Raw rows are `t/s ± sd`.

| tag | shape | ub | gate | reps | t/s ± sd | sclk | log |
|---|---|---:|---:|---:|---|---|---|
| iter13-a512off | pp2048@d16384 | 512 | 0 | 5 | **296.29 ± 1.76** | 2550/3000 MHz | `$BENCH_ROOT/results/runs/iter13-a512off/abs-pp2048@d16384-1.log` |
| iter13-a512on | pp2048@d16384 | 512 | 1 | 5 | **278.91 ± 19.84** | 2545/3000 MHz | `.../iter13-a512on/abs-pp2048@d16384-1.log` |
| iter13-a64off | pp2048@d65536 | 512 | 0 | 5 | **265.89 ± 0.88** | 2853/3000 MHz | `.../iter13-a64off/abs-pp2048@d65536-1.log` |
| iter13-a64on | pp2048@d65536 | 512 | 1 | 5 | **264.33 ± 1.14** | 2824/3000 MHz | `.../iter13-a64on/abs-pp2048@d65536-1.log` |
| iter13-a512on-r | pp2048@d16384 | 512 | 1 | 5 | **292.57 ± 6.76** | 2574/3000 MHz | `.../iter13-a512on-r/abs-pp2048@d16384-1.log` |
| iter13-a512off-r | pp2048@d16384 | 512 | 0 | 5 | **296.67 ± 0.83** | 2633/3000 MHz | `.../iter13-a512off-r/abs-pp2048@d16384-1.log` |
| iter13-a64on-r | pp2048@d65536 | 512 | 1 | 5 | **262.54 ± 1.18** | 2831/3000 MHz | `.../iter13-a64on-r/abs-pp2048@d65536-1.log` |
| iter13-a64off-r | pp2048@d65536 | 512 | 0 | 5 | **266.15 ± 0.76** | 2830/3000 MHz | `.../iter13-a64off-r/abs-pp2048@d65536-1.log` |
| iter13-b1024off | pp2048@d16384 | 1024 | 0 | 5 | **256.80 ± 0.83** | 2649/3000 MHz | `.../iter13-b1024off/abs-pp2048@d16384-1.log` |
| iter13-b1024on | pp2048@d16384 | 1024 | 1 | 5 | **233.59 ± 1.34** | 2634/3000 MHz | `.../iter13-b1024on/abs-pp2048@d16384-1.log` |
| iter13-b2048off | pp2048@d16384 | 2048 | 0 | 5 | **241.27 ± 1.01** | 2630/3000 MHz | `.../iter13-b2048off/abs-pp2048@d16384-1.log` |
| iter13-b2048on | pp2048@d16384 | 2048 | 1 | 5 | **239.87 ± 1.92** | 2645/3000 MHz | `.../iter13-b2048on/abs-pp2048@d16384-1.log` |
| iter13-tg-off | pp2048 + tg128@d16384 | 512 (default) | 0 | 3 | pp **296.43 ± 0.48**, tg **20.25 ± 0.14** | 2602/3000 MHz | `.../iter13-tg-off/abs-pp2048-tg128@d16384-1.log` |
| iter13-tg-on | pp2048 + tg128@d16384 | 512 (default) | 1 | 3 | pp **297.87 ± 0.52**, tg **20.25 ± 0.09** | 2618/3000 MHz | `.../iter13-tg-on/abs-pp2048-tg128@d16384-1.log` |

Command lines (verbatim, from the session log; `$BIN` = the binary dir above):

```
run.py b abs iter13-a512off  $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-a512on   $BIN/llama-bench 16384 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-a64off   $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-a64on    $BIN/llama-bench 65536 --pp 2048 --ub 512  --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-a512on-r  $BIN/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-a512off-r $BIN/llama-bench 16384 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-a64on-r   $BIN/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-a64off-r  $BIN/llama-bench 65536 --pp 2048 --ub 512 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-b1024off $BIN/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-b1024on  $BIN/llama-bench 16384 --pp 2048 --ub 1024 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-b2048off $BIN/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-b2048on  $BIN/llama-bench 16384 --pp 2048 --ub 2048 --reps 5 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
run.py b abs iter13-tg-off $BIN/llama-bench 16384 --tg 128 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=0
run.py b abs iter13-tg-on  $BIN/llama-bench 16384 --tg 128 --kv q8_0 --dev ROCm0 --env GGML_CUDA_CONCAT_TILE=1
```

Two harness notes on the decode arms (raw):
- the given command has no `--pp 0`, so `run.py` used its default `--pp 2048` and each
  invocation produced **both** a `pp2048 @ d16384` row and a `tg128 @ d16384` row (both quoted above);
- because the given command has no `--reps`, both decode arms ran at the `run.py` default
  `-r 3`; and `summary.tsv` for those two tags records the **pp** row (296.43 / 297.87),
  because `parse_lb` takes the first `pp|tg` row in the log. The `tg128` values above are
  read from the raw logs.

### Paired deltas (arithmetic on the rows above; `on/off − 1`)

| pair | off (t/s) | on (t/s) | Δ on vs off |
|---|---:|---:|---:|
| 16K, ub 512, order 1 (off→on) | 296.29 | 278.91 | **−5.87 %** |
| 16K, ub 512, order 2 (on→off, reversed) | 296.67 | 292.57 | **−1.38 %** |
| 64K, ub 512, order 1 | 265.89 | 264.33 | **−0.59 %** |
| 64K, ub 512, order 2 (reversed) | 266.15 | 262.54 | **−1.36 %** |
| 16K, ub 1024 | 256.80 | 233.59 | **−9.04 %** |
| 16K, ub 2048 | 241.27 | 239.87 | **−0.58 %** |
| decode tg128@16K | 20.25 ± 0.14 | 20.25 ± 0.09 | **0.00 %** (identical to 2 dp) |

Within-arm dispersion to read these against: the `a512on` arm reported **± 19.84 t/s** (6.6 % of
the mean), every other ub-512/1024/2048 arm reported sd ≤ 1.92 t/s. The `a512on` log is intact
(5 reps, no error, no clock dip recorded by the in-run sampler: 2545/3000 MHz).

## 5. Per-kernel traces (`run.py p`, `-r 1`, rocprofv3 1.4.2, container `steambox`)

Bins are cut exactly as `bench/tools/trace_bins.py` does it (every `--qsa 10` indexer calls =
one ubatch). Per-kernel numbers below are read from the CSVs those runs produced
(`concat` kernels only; the gdn/elemwise bucket totals are in the `.txt` each run.py printed).
"ms/ub" = sum over the ubatch bin, median over bins.

### ub 512 (`t512off` / `t512on`), 40 bins each

| kernel | gate | calls/ub | calls total | ms/ub (median) | per-call ms (median / min / max) | grid (work-items) | wg | LDS | VGPR |
|---|---|---:|---:|---:|---|---|---|---:|
| `concat_non_cont<uint32_t,0>` | 0 | **31** | 1240 | **42.585** | 1.336 / 1.288 / 10.686 | 2097152×1×1 | 256×1 | 0 | 24 |
| `concat_cont<uint32_t,0>` | 0 | 10 | 400 | 0.184 | 0.018 / 0.014 / 0.023 | 131072×1×1 | 256×1 | 0 | 16 |
| **all concat** | 0 | **41** | 1640 | **42.766** | — | — | — | — | — |
| `concat_non_cont<uint32_t,0>` | 1 | **30** | 1200 | **42.064** | 1.372 / 1.324 / 1.969 | 2097152×1×1 | 256×1 | 0 | 24 |
| `concat_f32_transpose` | 1 | **1** | 40 | **0.803** | 0.803 / 0.770 / 0.943 | 8192×128×1 | 32×8 | 4608 | 16 |
| `concat_cont<uint32_t,0>` | 1 | 10 | 400 | 0.194 | 0.019 / 0.015 / 0.024 | 131072×1×1 | 256×1 | 0 | 16 |
| **all concat** | 1 | **41** | 1640 | **43.064** | — | — | — | — | — |
| ub total (all kernels) | 0 | — | — | **1557.2** (min 1273.9 / max 1707.4) | | | | | |
| ub total (all kernels) | 1 | — | — | **1508.7** (min 1271.3 / max 1712.0) | | | | | |

### ub 1024 (`t1024off` / `t1024on`), 20 bins each

| kernel | gate | calls/ub | calls total | ms/ub (median) | per-call ms (median / min / max) | grid (work-items) | wg | LDS | VGPR |
|---|---|---:|---:|---:|---|---|---|---:|
| `concat_non_cont<uint32_t,0>` | 0 | **31** | 620 | **114.791** | 3.763 / 2.613 / 36.922 | 2097152×1×1 | 256×1 | 0 | 24 |
| `concat_cont<uint32_t,0>` | 0 | 10 | 200 | 0.373 | 0.038 / 0.034 / 0.042 | 262144×1×1 | 256×1 | 0 | 16 |
| **all concat** | 0 | **41** | 820 | **115.164** | — | — | — | — | — |
| `concat_non_cont<uint32_t,0>` | 1 | **30** | 600 | **531.296** | **18.244** / 2.960 / 19.883 | 2097152×1×1 | 256×1 | 0 | 24 |
| `concat_f32_transpose` | 1 | **1** | 20 | **1.842** | 1.842 / 1.801 / 2.067 | 8192×256×1 | 32×8 | 4608 | 16 |
| `concat_cont<uint32_t,0>` | 1 | 10 | 200 | 0.413 | 0.042 / 0.038 / 0.045 | 262144×1×1 | 256×1 | 0 | 16 |
| **all concat** | 1 | **41** | 820 | **533.590** | — | — | — | — | — |
| ub total (all kernels) | 0 | — | — | **3324.8** (min 2876.1 / max 3696.1) | | | | | |
| ub total (all kernels) | 1 | — | — | **3872.4** (min 3415.5 / max 4272.2) | | | | | |

### Concat calls per ubatch (the count Risk 4 says was never established)

Per-ubatch distribution, full bins (the tail bin of each trace is a partial graph: 27 old-path calls, 9 `concat_cont`, 0 tile):

| trace | per-ubatch (tile, old-path) | bins |
|---|---|---|
| t512off | (0, 31) | 39 full + 1 partial (27 old) |
| t512on | **(1, 30)** | 39 full + 1 partial (27 old) |
| t1024off | (0, 31) | 19 full + 1 partial (27 old) |
| t1024on | **(1, 30)** | 19 full + 1 partial (27 old) |

Total per full ubatch = **41 concat kernels**: 31 copies with a transposed `src1`
(`concat_non_cont<uint32_t,0>`, the conv-state copies) plus 10 `concat_cont<uint32_t,0>`.
With the gate on, **exactly 1 of the 31** becomes `concat_f32_transpose` and **30 stay on
`concat_non_cont`** — the same 30 in every full bin, at both ub 512 and ub 1024.

### Does `concat_f32_transpose` appear, and where

- gate 1: **yes**, 1 call in every full ubatch bin of both traces (`t512on`: 40 calls over 40 bins;
  `t1024on`: 20 calls over 20 bins), grid `8192×128×1` at ub 512 and `8192×256×1` at ub 1024,
  workgroup 32×8, `LDS_Block_Size` 4608, VGPR 16.
- gate 0: **not present** in either trace.
- The other 30 transposed copies per ubatch keep `concat_non_cont<uint32_t,0>` with an identical
  grid (`2097152×1×1`, workgroup 256×1, LDS 0, VGPR 24) in all four traces.

Raw CSV / printed log per trace:
`$BENCH_ROOT/results/runs/iter13-t512off/trace-pp2048@d16384_kernel_trace.csv`,
`.../iter13-t512on/...`, `.../iter13-t1024off/...`, `.../iter13-t1024on/...` (+ `.txt` bucket tables).

## 6. Op correctness (`run.py op ... --test`)

| tag | op | gate | result | log |
|---|---|---:|---|---|
| iter13-cat1 | CONCAT | 1 | **357/357 passed**, `3/3 backends passed`, `OK` | `$BENCH_ROOT/results/runs/iter13-cat1/op-CONCAT.log` |
| iter13-cat0 | CONCAT | 0 | **357/357 passed**, `3/3 backends passed`, `OK` | `$BENCH_ROOT/results/runs/iter13-cat0/op-CONCAT.log` |

`Backend 1/3: ROCm0` runs the cases; `Backend 2/3: Vulkan0` / `3/3: CPU` print `Skipping`.
No `FAIL` and no `error` line in either log. Transposed (`v=16`) cases present in the run
(verbatim from the log), including the plan's required coverage:
`CONCAT(type=f32,ne_a=[9,8192,1,1],ne_b_d={512,1024,2048},dim=0,v=16)`,
`CONCAT(type=f32,ne_a=[9,8192,2,1],ne_b_d={512,1024,2048},dim=0,v=16)`,
`CONCAT(type=f32,ne_a=[3,8192,2,1],ne_b_d={512,1024,2048},dim=0,v=16)`,
`CONCAT(type=f32,ne_a=[3,64,1,2],ne_b_d={512,1024,2048},dim=0,v=16)` (`ne[3] = 2`),
`CONCAT(type=f32,ne_a=[3,64,1,1],ne_b_d={1,31,32,511,512,513,1537,2048},dim=0,v=16)`,
`CONCAT(type=f32,ne_a=[1,{31,32,33,64,65,96,97,128,129},1,1],...,v=16)`.

## 7. KLD

Base = same binary, `GGML_CUDA_CONCAT_TILE=0`; test = `GGML_CUDA_CONCAT_TILE=1`; q8_0/q8_0;
`--dev ROCm0`. Base logits: `$BENCH_ROOT/results/kld-base-iter13-{kld-std,kld-512,kld-hist}.kld`.

| tag | shape | Mean KLD | Median KLD | 99.9 % KLD | Max KLD | Same top p | Mean PPL(Q) / PPL(base) |
|---|---|---:|---:|---:|---:|---:|---|
| iter13-kld-std | `--ctx 512 --chunks 4` | **−0.000009 ± 0.000000** | −0.000008 | 0.000000 | **0.000001** | **100.000 ± 0.000 %** | 5.950622 / 5.950698 |
| iter13-kld-512 | `--ctx 512 --chunks 1` | **0.000001 ± 0.000001** | 0.000000 | 0.000041 | **0.000042** | **100.000 ± 0.000 %** | 4.069245 / 4.069240 |
| iter13-kld-hist | `--ctx 2048 --chunks 1` | **−0.000011 ± 0.000000** | −0.000009 | 0.000000 | **0.000004** | **100.000 ± 0.000 %** | 7.108479 / 7.101549 |

Also in the three test logs: `Mean Δp 0.000 ± 0.000 %`; `Maximum Δp` 0.000 % (kld-std, kld-hist)
and 0.004 % at 99.9 % 0.003 % (kld-512). kld-hist `Cor(ln(PPL(Q)),ln(PPL(base))) = 100.00 %`;
`Mean ln(PPL(Q)/PPL(base)) = +0.000975 ± 0.000715` on a mean-KLD of −1.1e-5.
`-ub` is fixed at 512 by `ppl_flags` in every KLD arm; `--chunks 1` at ctx 2048 is 4 ubatches.

## 8. Chunked vs single-shot PPL (`run.py ppl`, gate 1 on both)

| tag | shape | per-chunk PPL | Final estimate | log |
|---|---|---|---:|---|
| iter13-ppl-chunked | `--ctx 2048 --chunks 1 --ub 512` | `[1]7.1085,` | **7.1085 ± 0.58437** | `.../iter13-ppl-chunked/ppl-ctx2048-ub512-chunks1.log` |
| iter13-ppl-single | `--ctx 2048 --chunks 1 --ub 2048` | `[1]7.0754,` | **7.0754 ± 0.58500** | `.../iter13-ppl-single/ppl-ctx2048-ub2048-chunks1.log` |

`--ub 2048` **did not** OOM: the arm ran to completion in 27 s under the 27 G guard
(`perplexity: calculating perplexity over 1 chunks, n_ctx=2048, batch_size=2048, n_seq=1`,
`9.66 seconds per pass`; the `--ub 512` arm prints `6.89 seconds per pass`). The `--ub 1024`
fallback was therefore **not** run. Eval rates differ because of the ubatch, as printed.

For cross-reference (same shape, gate **0**, from the KLD arm): `iter13-kld-hist/kld-base.log`
`Final estimate: PPL = 7.1085 +/- 0.58437` at `--ctx 2048 --chunks 1 -ub 512`.

## 9. Exit status, refusals, failures

- 25 invocations, **25 × exit 0** (12 prefill, 4 traces, 2 decode, 2 op, 3 KLD, 2 PPL).
  Per-arm exit codes and wall times are in `/tmp/opencode/iter13/status.tsv` and in the log
  (`===== ARM <tag> exit=0 elapsed=<n>s`).
- **No** `run.py` busy-refusal, **no** OOM, **no** timeout, **no** failed/missing kernel,
  **no** KLD or op failure. Nothing was retried or discarded.
- Wall time per arm (s): 115, 118, 295, 295, 114, 110, 292, 288, 124, 139, 129, 129, 83, 84,
  88, 102, 118, 117, 14, 13, 56, 42, 58, 24, 27.
- Shared environment warning present in **all** perplexity logs (both gates, so it is on both
  sides of every KLD/PPL pair), verbatim:
  `resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is
  assigned to device CPU (usually due to missing support)` /
  `Flash Attention over K/V rows not supported, set to disabled`.
- In-run sclk sampling (0.5 s) reported, per arm, `sclk <mean>/<max>` as tabulated above;
  the 16K arms sampled 2545–2649 MHz mean, the 64K arms 2824–2853 MHz mean, all with 3000 MHz max.

## 10. Log index

```
bench/results/tuning-evidence-iter13.log                                   full session console
/tmp/opencode/iter13/status.tsv                                            per-arm exit + elapsed
/tmp/opencode/iter13/driver.py                                             session driver (calls run.py only)
/tmp/opencode/iter13/concat_per_kernel.py                                  per-bin concat table from a trace CSV
/tmp/opencode/iter13/concat_shapes.py                                      per-kernel grid/wg/lds/vgpr/per-call stats
$BENCH_ROOT/results/runs/iter13-<tag>/                                     per-arm raw logs + summary.tsv
$BENCH_ROOT/results/runs/iter13-t{512,1024}{off,on}/trace-pp2048@d16384.*  trace CSV, agent info, log, .txt
$BENCH_ROOT/results/kld-base-iter13-*.kld                                  base logits, gate 0
```
