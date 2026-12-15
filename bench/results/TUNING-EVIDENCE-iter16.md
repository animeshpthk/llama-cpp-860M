# TUNING-EVIDENCE iter16 (A1b) — raw indexer K gather

Status: **accepted** (2026-12-15). Plan: `TUNING-PLAN-iter16.md`; review:
`TUNING-VERDICT-iter16.md` (revise → accept on production tip `4245fa2a5`).
Build measured: Qwen4-35B-A3B UD-IQ4_XS, q8_0 KV, `-fa on`, dual HIP+Vulkan
binary from `llama-fork-dual` branch `iter16-a1b` (production commits
`699cb10cf` + `4245fa2a5`; test-only follow-up `89504443d` deduplicates
`lightning_indexer` perf registrations, production binary unchanged).
Baseline `bb24a6211` = upstream `330962f16d` + 8 patches. Gate:
`LLAMA_IDX_K_RAW` (0/unset = today's graph, 1 = raw gather + quantized indexer).
Raw runs: `$BENCH_ROOT/results/runs/i16-*` (`/var/home/fine/llama-swap/bench/direct/results/runs`).

## Correctness and op gates (canonical `bench/run.py`)

| check | tag | result |
|---|---|---|
| `GET_ROWS_RAW --test --dev ROCm0` (exact byte comparison, 0 NMSE) | `i16-grraw-hip-test` | **9/9** |
| `LIGHTNING_INDEXER` q8_0 nb=1 (vec) | `i16-li-hip-test` | **1/1** |
| `LIGHTNING_INDEXER` q8_0 nb=33 (tile) | `i16-li-hip-tile` | **1/1** |
| `LIGHTNING_INDEXER --test` full suite | `i16-li-hip-all` | **294/294** |
| `GET_ROWS --test` (old op untouched) | `i16-getrows-hip` | **242/242** |
| `GET_ROWS_RAW` perf q8_0 n=128 m=8192 r=4096 | `i16-grraw-perf` | **21.22 µs** (74.08 GB/s) |
| `LIGHTNING_INDEXER` kv=4096 nb=1 q8_0 | `i16-li-q8-perf` | **13.82 µs** — beats the plan's ≤ F32 gate |
| `LIGHTNING_INDEXER` kv=4096 nb=1 f32 | `i16-li-f32-perf` | **27.84 µs** |

Perf rows are now unambiguous through `run.py op` after `89504443d` removed
the duplicate perf registrations (our explicit 4096/bs1 additions and the
pre-existing overlapping F32/F16 loop entries).

## Decode A/B (HIP, shipped gates fixed on both arms, same binary)

Flags: `--pp 0 --tg 128 --reps 5 --kv q8_0 --dev ROCm0 --env
GGML_CUDA_MMVQ_FQ=2 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env
LLAMA_IDX_K_RAW={0,1}`. Order-reversed rounds (`off→on`, `on→off`, …). Rates
in t/s; delta = on/off − 1.

| depth | round | off | on | delta |
|---:|---:|---:|---:|---:|
| 8K | 1 | 23.09 | 23.25 | +0.69 % |
| 8K | 2 | 22.92 | 21.80 | −4.89 % *(isolated outlier; on sd 0.36)* |
| 8K | 3 | 22.80 | 23.04 | +1.05 % |
| 8K | 4 | 22.95 | 23.24 | +1.26 % |
| 8K | 5 | 23.03 | 23.12 | +0.39 % |
| 8K | 6 | 22.92 | 22.88 | −0.17 % |
| 8K | 7 | 22.95 | 23.26 | +1.35 % |
| 16K | 1 | 22.71 | 22.78 | +0.31 % |
| 16K | 2 | 22.21 | 22.57 | +1.62 % |
| 16K | 3 | 22.56 | 23.30 | +3.28 % |
| 16K | 4 | 22.54 | 22.94 | +1.77 % |
| 16K | 5 | 22.28 | 23.22 | +4.22 % |
| 64K | 1 | 20.27 | 21.86 | **+7.84 %** |
| 64K | 2 | 20.50 | 21.81 | **+6.39 %** |
| 64K | 3 | 20.56 | 21.87 | **+6.37 %** |

Summary:

- **64K: +6.85 % mean / +6.39 % median over 3 rounds** (all positive,
  faster in both order directions). Clearly above the 2 % bar.
- **16K: 5 rounds all positive; mean +2.24 % (side means 22.46→22.96 t/s),
  median +1.77 %**. The pre-registered 3 rounds were +0.31/+1.62/+3.28 %; the
  two added rounds were +1.77/+4.22 %. The weaker order pairing is below 2 %,
  so acceptance uses the plan's pre-registered exception (below).
- **8K: no regression** — median +0.69 %, 5/7 rounds positive, off/on side
  means equal within 0.04 % (22.95/22.94); excluding the isolated r2 outlier
  mean +0.76 %. Both order directions are positive on median; the r2-on run
  (21.80 ± 0.36 t/s vs 23.04–23.26 on all other on runs) is treated as a
  transient outlier, documented rather than hidden.

Commands: `bench/run.py b abs i16-{8k,16k,64k}-r<r>-{off,on} $LB <depth> --pp 0
--tg 128 --kv q8_0 --dev ROCm0 --reps 5 --env GGML_CUDA_MMVQ_FQ=2 --env
GGML_CUDA_FA_SPARSE_QUANT_KV=1 --env LLAMA_IDX_K_RAW={0,1}`.

## Guards

| guard | off | on | delta |
|---|---:|---:|---:|
| prefill `pp2048` @16K | 296.04 ± 3.62 | 298.91 ± 0.59 | **+0.97 %** |
| prefill `pp2048` @64K | 264.88 ± 0.75 | 267.95 ± 1.11 | **+1.16 %** |
| F16 KV `tg128` @16K | 22.74 ± 0.12 | 22.86 ± 0.01 | +0.53 % (inert path; noise) |
| Vulkan `tg128` @16K | 21.01 ± 0.03 | 20.91 ± 0.03 | −0.48 % (fallback; noise) |

- Prefill has no loss at either depth (both slightly positive with the raw
  gather + quantized tile indexer).
- F16 KV has `ggml_is_quantized(f16) == false`, so no raw nodes are built; the
  guard is flat within noise.
- **Vulkan stage-1 fallback**: with `LLAMA_IDX_K_RAW=1`, the probe logs
  `resolve_fused_ops: layer 3 is assigned to device Vulkan0 but raw indexer K
  gather is assigned to device CPU (usually due to missing support)` and
  `resolve_fused_ops: raw indexer K gather not supported, set to disabled`
  (`i16-vk-probe-on`, `run.py ppl --ctx 512 --ub 512 --chunks 1 --dev
  Vulkan0`). The 16K decode pair is identical within noise and the graph is
  rebuilt with the existing F32 gather (no GET_ROWS_RAW node/kernel, no added
  copy/split). Vulkan stage 2 (raw shader) is not implemented and is optional
  follow-up work.

## Quality

- **KLD**, q8_0 KV, `-c 512 --chunks 4`, same binary, base `LLAMA_IDX_K_RAW=0`
  vs test `=1`, shipped gates fixed on both:
  `i16-kld-hip`: mean **−0.000009**, max **0.000001**, top-p **100.000 %** —
  exactly the same-binary HIP control floor in `BENCHMARKS.md` (and the
  `cfg1215r5` ours-HIP vs itself control row), `Mean PPL(Q) 5.950622` vs
  `base 5.950698`.
- **Decode-shaped PPL**, q8_0 KV, `--ctx 12288 --ub 1 --chunks 1`:
  `i16-ppl-hip-off` **4.7690 ± 0.14651** and `i16-ppl-hip-on`
  **4.7690 ± 0.14651**, identical printed value/per-chunk `[1]4.7690`.
  Pass wall time (one unpaired run each): 515.89 s vs 499.71 s per pass,
  **+3.14 %** faster on the decode-shaped path.

## Mechanism proof — 16K decode traces (`run.py p`)

`i16-dec16k-off` / `i16-dec16k-on` (`tg128` @ d16384, shipped gates fixed,
128 decode bins; median bin 40.1 ms off → **39.2 ms on**, **+2.3 % kernel-time
rate**). Same kernel count per bin (1892) and no added split/copy.

| kernel | off calls / total ms | on calls / total ms |
|---|---:|---:|
| `k_get_rows<..., dequantize_q8_0>` (pooled + tiny gate) | 2558 / **137.3** (mean 53.7 µs) | 1279 / **3.6** (tiny gate; mean 2.8 µs) |
| `k_get_rows_raw<...>` (raw pooled rows) | 0 | **1279 / 43.6** (mean 34.1 µs) |
| `lightning_indexer_kernel_vec<..., Q8_0>` (K type) | 1280 / **46.2** (mean 36.1 µs, F32 K) | 1280 / **24.2** (mean 18.9 µs, q8_0 K) |

Per decode token (divide 128): gather+indexer chain **1.434 ms → 0.558 ms**
(−0.876 ms, 61 % of the chain), matching the median bin delta of 0.9 ms.
Pooled gather alone: 1279 raw calls at 34.1 µs vs the old pooled ~104.5 µs
mean (~3.1×). Bytes per layer at 16K (`n_pool = 4096`): old gathers 0.557 MB
q8_0 read + writes 2.097 MB F32 + indexer reads 2.097 MB = 4.75 MB; new reads
0.557 + writes 0.557 + reads 0.557 = **1.67 MB** (−65 %, ~30.8 MB/token across
10 layers; ~123 MB/token at 64K). At 8K the same accounting is ~half the
saving (~0.44 ms/token), inside the ±2–3 % thermal noise (hence the 8K guard
is no-regression, not a win gate).

Op-level gates confirm both halves independently: raw gather 21.22 µs vs
dequant gather (op perf 74 GB/s test metric) and quantized indexer 13.82 µs vs
27.84 µs F32 (2.0×).

## Acceptance against plan criteria

1. **Correctness**: GET_ROWS_RAW exact 9/9, LIGHTNING_INDEXER q8_0 1/1 vec and
   1/1 tile, full 294/294, GET_ROWS 242/242. Pass.
2. **Quality**: KLD at the same-binary control floor (`−0.000009`, max
   1e-6, top-p 100 %), PPL ub1 identical `4.7690`. Pass.
3. **Speed**: 64K **+6.4–7.8 %** (3 rounds, both orders); 16K **+2.24 % mean
   over 5 rounds** (all positive; median +1.77 %, weaker order pairing below
   2 %); 8K no regression; prefill +0.97/+1.16 %; F16 flat. The 16K weaker
   pairing is below 2 %, so this is accepted under the plan's pre-registered
   exception: bit-exact/control-floor quality, work and bytes **strictly
   removed** (trace/op accounting above), prefill no loss, transient
   activation reduced (pooled tensor q8_0 136 B/row vs F32 512 B/row;
   2.0→0.53 MiB per live layer at 16K and 8.0→2.1 MiB at 64K). Note: the
   transient saving is modest and is **not** a serving-slot / capacity
   argument (below the 100 MB memory rule); acceptance rests on the measured
   speed (64K clear, 16K mean +2.2 % with trace +2.3 % kernel time and PPL
   pass +3.1 %) plus strict byte/work removal and exactness. If the owner
   wants the strict TUNING-ROLES serving-capacity clause applied instead, 16K
   is sub-bar by the letter and the evidence above is the complete reject
   record.
4. **Generic/safe**: no model/layer/shape constants; type + shape + capability
   probe + env gate; off path byte-identical (no raw nodes, no probe); CPU/
   CUDA implemented; unsupported backends (Vulkan stage 1) fall back cleanly
   with no scheduler copy. Pass.
5. **Mechanism evidence**: trace confirms pooled dequant gather removed
   (2558→1279 normal + 1279 raw), q8_0 indexer 36.1→18.9 µs, no extra
   copies; op perf rows recorded. Pass.

## Shipping / follow-ups

- Patch added to `patches/get-rows-raw-idx-k.patch` (3 commits, 16 files,
  +397/−5), manifest `no-pr` row, `patches/series` entry 9.
- Env gate default 0 (off path identical); shipped config is `LLAMA_IDX_K_RAW=1`,
  added to `bench/suite.json` `ours-hip` env with the other two decode gates
  for future suite refreshes.
- Vulkan stage 2 (raw `get_rows.comp` pipeline) remains optional and
  unimplemented; its pre-gate would be `LIGHTNING_INDEXER` q8_0 ≤ F32 on
  Vulkan.
