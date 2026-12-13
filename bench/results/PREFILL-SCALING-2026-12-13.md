# Our prefill loses 12 % with depth; theirs loses 3.4 %

> **Correction (2026-12-13, later the same day).** The indexer attribution below
> is wrong. The 4.13 ms/call figure it extrapolates came from a single trace whose
> per-call times drift ~1.8x between runs; the same tag binary reads 2.16 ms/call
> when traced back to back. Bucketing one trace by ubatch (36 depths, no cross-run
> drift) puts the whole selection at 2.2 % of a 16K ubatch, and a tuned kernel is
> worth ~1 % at 64K. The indexer is near its roof (40-46 % of the 2.45 TF f32
> peak). Depth loss: ~51 % selection (indexer + top-k), ~6 % unexplained.
> See `PREFILL-INDEXER-ROOF-2026-12-13.md`.

Release binary `igpu-20261213` (HIP), Qwen4 IQ4_XS, q8_0 KV, `-r 3`.

| depth | pp512 | pp2048 | pp4096 |
|---:|---:|---:|---:|
| 16K | 256.39 | 268.32 | - |
| 64K | 222.58 | 235.71 | 230.86 |

Strix (retuned for gfx1152), same shapes:

| depth | pp2048 |
|---:|---:|
| 16K | 224.81 |
| 32K | 224.49 |
| 64K | 216.76 |

- Ours: 268.3 -> 235.7 at pp2048, **-12.1 %** from 16K to 64K.
- Theirs: 224.8 -> 216.8, **-3.4 %**.

## It is not the mask

The full `[n_kv, n_q]` mask was the first suspect. It is wrong: at 64K the
prompt sizes are flat (222.6 / 235.7 / 230.9 for pp512/2048/4096, within 6 % and
not monotone). If the mask term scaled with `n_q`, pp4096 would be clearly
worse. The cost is per KV row, not per query.

## What is per KV row: the indexer

`lightning_indexer_kernel_tile<8, 64, 128, 4, type>` (upstream
`ggml/src/ggml-cuda/lightning-indexer.cu`) is 243 ms in the 16 s prefill window
at 16K (63 calls). It scores the selection over the whole cache, so it scales
with `n_kv`: about 0.97 s at 64K, i.e. **+0.73 s**, which is most of the
measured +1.06 s depth penalty. The sparse FA gather is flat (`n_sel = 2051`
constant), so it is not the cause.

## What they do differently

`qsa_prefill` / `qsa_decode` plus `qsa_prefix_limits` bound the selection
budget (`QSA_MASKLESS_MAX_KV`, ratio, prefix strip) instead of scoring and
materialising the full cache mask for every layer. That is the mechanism behind
their flat curve, and it is a bounded-selection problem, not a kernel-speed
problem.

## Next

Iterate on the selection cost, not on their MoE tiles:
1. measure the indexer share at depth (16K trace now; 32K trace is above the
   self-imposed cap, so use e2e subtraction);
2. cheapest first: bound the selection window / budget like `qsa_prefix_limits`
   and check the KLD gate, since a narrower budget changes numerics;
3. only then consider porting their QSA kernels.
Decode stays parked as agreed.

## Follow-up: the strix port does not apply (scoped 2026-12-13)

Our tree already has the compact selection: `build_qsa_sel` uses
`ggml_lightning_indexer` -> `qsa_top_k_rows` -> a row list feeding
`FLASH_ATTN_KV_ROWS`; the full mask is only the fallback.

Windowed 16K prefill, selection kernels only:

| | ours | strix |
|---|---:|---:|
| indexer | 243.5 ms | - |
| top-k radix family | 104 ms | 28 ms |
| qsa_decode_partial | - | 5053 ms |
| total | ~0.35 s | ~5.1 s |

Their flat depth curve is bought with a 5 s constant in `qsa_decode_partial`
(attention over the selected set), not a cheaper selector. We are faster at 16K
by 18 % and still faster at 64K (235.7 vs 216.8); porting it would trade 16K
speed for a curve that never overtakes. The port is exact, not an approximation,
so the quality concern does not apply - it is simply the wrong trade.

Remaining exact lever: the indexer kernel itself (`lightning_indexer_kernel_tile`,
243 ms at 16K, scales with n_kv) and the model's `indexer_kpool` pooling.
