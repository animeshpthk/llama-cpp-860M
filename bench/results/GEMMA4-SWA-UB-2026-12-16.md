# Gemma-4 E4B SWA/cache ubatch accounting (2026-12-16)

Status: **done** — quick accounting probe for exact attention idea #1.
Question: does SWA attention time scale with the `-ub`-dependent SWA cache
allocation, confirming that kernels scan masked-out cells instead of skipping
them?

## Method

Tester subagent, 3 sequential `bench/run.py p` traces (one GPU owner) on
`llama-fork-dual` build `fca76e14b`, model
`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, depth 0, `pp2048 -r 3`, q8_0 KV,
`--marker softcap_f32`, with `--ub 256`, `512`, `2048`. `llama-bench` keeps
`-b 2048` (one 2048-token batch per rep); only internal ubatch size changes.
Per trace the marker fires once per batch (warmup bin 0 + 3 timed bins); the
table below averages the 3 timed bins. Clocks ramped (`sclk max` 2996–2997 MHz);
`gpu-first` active.

## Results (per 2048-token prefill, timed mean)

| `-ub` | SWA cache cells | total ms | SWA `fattn_ext_f16<256,256,16,4>` ms | full `fattn_tile<512,512,8,4>` ms | all flash ms | `mul_mat_q` ms | llama-bench t/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 768 | 2099.0 | 92.60 (160 calls) | 120.79 (32 calls) | 219.94 | 1549.58 | 957.09 ± 6.17 |
| 512 | 1024 | 2146.3 | 114.73 (80 calls) | 126.65 (16 calls) | 248.18 | 1578.48 | 940.87 ± 3.00 |
| 2048 | 2560 | 2203.9 | 135.02 (20 calls) | 118.14 (4 calls) | 262.44 | 1626.24 | 906.28 ± 1.68 |

Cache cells = `GGML_PAD(n_swa + n_ubatch, 256)` with `n_swa = 512`
(768 / 1024 / 2560). All flash rows include `flash_attn_combine_results`
(~6.3–6.9 ms). Raw traces:
`$BENCH_ROOT/results/runs/gemma4-ub{256,512,2048}-d0/`.

## Verdict

- **SWA is not bounded to its 512-token window in work:** its time grows
  92.6 → 114.7 → 135.0 ms as the `-ub`-dependent SWA cache grows
  768 → 1024 → 2560 cells. At `ub=2048`, `Q->ne[1] >= 1024` already enables the
  existing trailing `scan_mask` (`KV_max`), yet leading masked cells still cost.
- **At production `-ub 512`, `scan_mask` is off** (`Q->ne[1] = 512`, one
  sequence, `kv_rows` off), so SWA scans its whole 1024-cell cache though only
  ~512 cells per query are valid. Full attention also scans future masked cells
  at depth 0.
- This confirms the target for per-tile `KV_min` + `KV_max` masked-block
  skipping and enabling the scan at `Q->ne[1] = 512`.
- Side observation (not SWA): `mul_mat_q` Q4_0 also slows with larger `-ub`
  (1549.6 → 1626.2 ms, +4.9 %), so smaller ubatch was faster at depth 0 here;
  separate target if revisited.
