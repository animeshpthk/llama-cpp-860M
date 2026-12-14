# Where does a Qwen4 decode token go at 16K?

**Question.** For HIP decode on this APU, which kernel family holds the time, so
the next decode iteration attacks the right one. Supersedes the "decode residual
is the vector-kernel gap" hand-wave in `CHECKLIST.md` §3 with a measured split.

## Method

- Trace: `BENCH_ROOT/results/runs/iter10-dec-off/trace-tg128@d16384_kernel_trace.csv`
  (Qwen4-35B-A3B IQ4_XS, q8_0 KV, `run.py p iter10-dec-off BIN 16384 --tg 128`,
  binary `14c8f565c` + the (then) stage-A port; gate off, so behaviour is the
  shipped series).
- Bins: inter-dispatch gaps > 100 µs cut single-token bins (the harness bucketer
  needs indexer calls and works for Qwen4, but gap cutting is the same code path
  used for the non-indexer models). 344 bins total, 122 of one size = the decode
  tokens; the last 64 were used.
- Per-call times from one trace drift ~10–20 %; the **launch counts are exact**.

## Result, per decode token at 16K (45.0 ms/token, 2204 kernels)

| family | ms/token | share | launches/token |
|---|---:|---:|---:|
| `mul_mat_vec_q` / `mul_mat_vec_f` (MMVQ) | 37.1 | **82.5 %** | **~555** |
| quantize (`q8_1`, `mmq`) | 2.8 | 6.1 % | 453 |
| attention (`flash_attn_tile` + indexer) | 0.8 | 1.7 % | 20 |
| GDN / norms / router / rope / copies | 1.4 | 3.2 % | — |

Top single kernels: `mul_mat_vec_q<type 8>` 222 calls @ 47.9 µs (10.6 ms),
`<type 14>` 81 @ 101.7 (8.2), `<type 13>` 30 @ 223.4 (6.7), `<type 23>` 40 @ 99.1
(4.0), `<type 12>` 40 @ 96.9 (3.9), plus two `mul_mat_vec_f` variants (22 + 80
calls, 2.6 ms). `222 × 128 = 28 416`, i.e. the `28 420` type-8 launches in
CHECKLIST §3a.

## Scaling with depth (published rows, `tg128`)

8K 20.33 t/s = 49.2 ms · 16K 20.03 = 49.9 · 64K 18.32 = 54.6.

The wall is ~constant with depth; the 8K→64K delta is ~5.4 ms total, which bounds
attention + KV traffic there (≈10 % of the token, ~2 % at 16K). **Decode is not
attention-bound on this model**; sparse attention is already the decode kernel
(7th patch, `GGML_CUDA_FA_TILE_DECODE`), so its remaining levers (`n_kv_max`,
`V_cols_per_iter`, the whole-cache f16 conversion) are single-digit.

## Consequence for the iteration ranking

Decode's headroom is in the **launch count of single-row matvecs**: ~555 launches
per token at 48–223 µs each, where 1-row work of that size should not cost that
much. CHECKLIST §3a (`_fq` split, −111 launches/token), §3b (grouped
single-column matvecs sharing one activation read) and §3c (routed-expert fusion)
are the levers; §3f/§3e are fallbacks. If even half of each call is fixed cost,
that is 4–11 % at 16K and more at 64K — an order above what prefill norm folding
(3.3 % total trace share) can return.

Caveat: the ms split is structure from one trace; a per-call cost can be genuine
bandwidth rather than launch overhead. The plans must check bytes/call against
the 89 GB/s ceiling before promising a win.

Plans that cite this: `TUNING-PLAN-iter12.md` (decode matvec wall),
`TUNING-PLAN-iter11.md` (prefill norm + scalar folding).
