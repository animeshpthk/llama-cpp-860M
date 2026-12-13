# The indexer is near its roof and worth 4.4 % of 64K — not the depth loss

Prefill step 1 (roof) and step 2 (tune) of the 2026-12-13 handoff. Answer: do not
tune it, and the earlier attribution of the depth loss to this kernel was wrong.

Release binary `igpu-20261213` (`dc63455b8`), HIP/ROCm0, Qwen4 35B-A3B IQ4_XS,
q8_0 KV, `-fa on`, `-p 2048 -n 0 -d 16384`.

## Step 1 - hparams and the roof

From the GGUF (`gguf-py`):

| key | value |
|---|---|
| `qwen4exp.attention.indexer.head_count` | 4 |
| `qwen4exp.attention.indexer.key_length` | 128 |
| `qwen4exp.attention.indexer.top_k` | 2048 |
| `qwen4exp.attention.compress_ratios` | 4 on 11 of the 41 layers (`kpool`) |
| `qwen4exp.block_count` / `nextn_predict_layers` | 41 / 1 |

So `lightning_indexer_kernel_tile<8, 64, 128, 4, F32>` is the `n_head == 4` shape,
`K_VECS_PER_BLOCK = 64`, one call per QSA layer per ubatch: 11 layers x 4 ubatches
= 44 calls for the measured prompt.

Work per call = `512 tokens x n_pool x 4 heads x 128 embd x 2`, `n_pool = n_kv/4`:

| depth | n_pool | GFLOP/call | ms/call | GF/s | of measured peak | of instruction-mix ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 16K | 4096 | 2.15 | 2.16 | 994 | **40.6 %** | 66 % |
| 18.4K | 4608 | 2.42 | 2.16 | 1117 | **45.6 %** | 74 % |

- Measured pure-FMA f32 peak on this box: **2.45-2.50 TF** (`sclk` 2.6-2.7 GHz
  under load, 512 lanes x 2 x 2.6 GHz = 2.66 TF nominal).
- Instruction-mix ceiling of the shipped tile, per `c` step and thread: 2 `LDS.32`
  (keys) + 4 `LDS.64` broadcasts (queries) + 4 `cvt` + 16 `FFMA` = 26 issue slots
  for 16 MACs = **61.5 %** of peak.
- The kernel therefore runs at **~2/3 of its own ceiling**. It is not far from
  the roof; the remaining headroom is ~1.5x theoretical, ~1.3x measured (below).

### The 4.13 ms/call figure in `PREFILL-SCALING-2026-12-13.md` is wrong

That number came from the `ab-ours` trace, where the windowed per-call mean read
4.04-4.13 ms. Today's back-to-back traces of the **same tag binary** read
2.16 ms/call at the same shape (`ixt-tag`, `ixt-new`, 86-89 s spans). Per-call
trace times drift ~1.8x between trace runs (instrumentation + clock state), so a
single windowed trace cannot be used for kernel-cost attribution. The
ubatch-bucketed analysis below replaces it.

## Step 2 - the tuned variant (built, measured, not shipped)

Microbench of the inner loop at the real shape (`bench/tools/ixbench`, n_pool
4096 and 16384, same mask/weight epilogue, 20 reps):

| variant | 16K ms | 64K ms | % of f32 peak |
|---|---:|---:|---:|
| 8-token tile, q f32 (shipped shape, replica) | 3.18 | 12.37 | 28 % |
| 8-token tile, q f16 | 2.40 | 9.65 | 37 % |
| 16-token tile, q f16 | 2.23 | 9.12 | 39 % |
| 32-token tile, q f16 | 2.17 | 10.27 | 40 % |
| 32-token tile, q f16, `fdot2` | **1.66** | **6.64** | **53 %** |
| 32-token tile, 16 warps, `fdot2` | 1.73 | 6.56 | 53 % |

The winner: 32 tokens per block (8 key lanes x 8 keys per thread), queries staged
as `half2`, and `__builtin_amdgcn_fdot2`, which gfx11 issues as
`v_dual_dot2acc_f32_f16`. The f16 x f16 product is exact in the f32 accumulator,
so the only numerics change is that `q` is rounded to f16 once when staged
(verified against a reference: max rel err 3.7e-7, i.e. f32 summation order).

Ported into `lightning-indexer.cu` (AMD-gated 32-token tile + packed path, other
backends untouched), built: 48.75 KB group segment, no spills.

**Result: no resolvable e2e change at 16K.** Order-reversed pairs, tag vs new:

| run | tag | new |
|---|---:|---:|
| 1 | 266.60 | 264.79 |
| 2 | 266.64 | 251.01 (box noise; the same binary ran 264.79 minutes earlier) |

The indexer is 1.1 % of the 16K prompt, so a 1.3x kernel is a ~0.3 % e2e effect —
below the noise floor. Source reverted; the variant is kept as
`bench/tools/ixbench` so it can be re-applied to a future series.

## What does scale with depth (new instrument)

Bucket one 16K trace by ubatch: the trace grows the cache monotonically, so each
ubatch is a different depth and no cross-run drift enters. Per 512-token ubatch:

| n_kv | flash_attn | matmul | gdn | elemwise | indexer | top-k | other |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 39 | 1062 | 187 | 195 | 1.7 | 1.3 | 207 |
| 9216 | 264 | 1061 | 187 | 202 | 16.6 | 12.3 | 210 |
| 18432 | 436 | 1186 | 206 | 207 | 23.8 | 19.3 | 226 |

- Flash attention is what grows, but only up to `n_kv ~ 9.5K`: below that the
  graph runs the dense masked `flash_attn_ext_f16` (3.6 -> 24 ms/call with depth),
  above it the sparse `flash_attn_tile` of PR #32741. The sparse path is
  **flat at 38-40 ms/call** from 9.5K to 18.4K.
- The selection kernels keep growing (3.0 -> 43 ms per ubatch, indexer + top-k)
  and are the *only* terms still growing at 18K: **2.2 % of the ubatch**.
- Everything else is depth-flat within +/-5 %.

Untraced e2e from 16K to 64K is +253 ms per 512-token ubatch (1920 -> 2173 ms).
Selection scaling accounts for +129 ms (indexer +71, top-k +58) = **51 %**. The
other **~124 ms/ubatch (6 %) is not explained by any kernel that scales up to
18.4K**.

## Conclusion

1. The indexer is near its roof (40-46 % of peak, 2/3 of its instruction-mix
   ceiling) and its entire budget at 64K is **4.4 % of e2e**. The best variant
   (1.3x on the kernel, 2.5x in isolation against a replica) is worth **~1 %**
   e2e at 64K. Both stop conditions of the handoff apply: near-roof **and** <5 %.
2. The depth loss is **half** selection (indexer + top-k, 4.4 % + 3.6 %), not
   "the indexer" as `PREFILL-SCALING` stated, and **6 % is still unexplained**.
3. If prefill is resumed, the next probe is the residual 6 %: untraced pp2048 at
   `d = 16K / 32K / 48K / 64K` to separate a per-row scan (linear) from a
   threshold effect. The prime suspect is the sparse FA row gather - it is the
   only other depth-touching path, and its selected cells spread over 4x the
   address space at 64K. Only if that probe lands >=5 % is prefill worth another
   iteration; otherwise decode (strix +17 %) is the better target.
