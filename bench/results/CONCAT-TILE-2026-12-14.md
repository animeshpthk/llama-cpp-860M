# Concat tile (PR #28303 port): does the strided transpose explain the ubatch penalty?

**Question.** `pp2048@16K` is 296.3 t/s at `-ub 512` and 256.8 at `-ub 1024`. The
iter13 plan attributed most of that gap (57 %) to `concat_non_cont`, the strided
transposed F32 copy that builds the GDN/PLE conv state, and proposed porting
upstream **PR #28303** (32×32 LDS-tiled transpose) behind `GGML_CUDA_CONCAT_TILE`.

**Answer.** No, on both counts. The tile is a measured **regression** (−1.4 to
−5.9 % at `-ub 512`, **−9.0 % at `-ub 1024`**), and the attribution that motivated
it does not reproduce on the shipped binary: the concat is **9.5 %** of the
ubatch penalty, not 57 %. Rejected; the diff is deleted.

## e2e, same binary, gate off vs on (`-r 5`, `pp2048`, q8_0 KV, ROCm0)

| shape | off | on | Δ | order |
|---|---:|---:|---:|---|
| 16K, ub 512 | 296.29 ± 1.76 | 278.91 ± 19.84 | **−5.87 %** | off→on |
| 16K, ub 512 | 296.67 ± 0.83 | 292.57 ± 6.76 | **−1.38 %** | on→off |
| 64K, ub 512 | 265.89 ± 0.88 | 264.33 ± 1.14 | −0.59 % | off→on |
| 64K, ub 512 | 266.15 ± 0.76 | 262.54 ± 1.18 | −1.36 % | on→off |
| 16K, ub 1024 | 256.80 ± 0.83 | 233.59 ± 1.34 | **−9.04 %** | off→on |
| 16K, ub 2048 | 241.27 ± 1.01 | 239.87 ± 1.92 | −0.58 % | off→on |
| 16K, tg128 | 20.25 ± 0.14 | 20.25 ± 0.09 | 0.00 % | — |

The sign is negative in **both orders and both depths**, so this is not the
±0.6 % noise floor. `a512on`'s ±19.84 sd is a single noisy arm; the reversed pair
is tight and still negative.

## The kernel moved, and that is the problem

Per-ubatch traces, gate 0 vs gate 1, same session (median of 39/19 full bins):

| ub | gate | `concat_non_cont` | `concat_f32_transpose` | per call, old | per call, tile |
|---:|---:|---|---|---:|---:|
| 512 | 0 | 31 calls, 42.59 ms | — | 1.374 ms | — |
| 512 | 1 | **30 calls, 42.06 ms** | **1 call, 0.803 ms** | 1.402 ms | **0.803 ms (1.7×)** |
| 1024 | 0 | 31 calls, 114.87 ms | — | 3.703 ms | — |
| 1024 | 1 | **30 calls, 531.30 ms** | **1 call, 1.842 ms** | **17.71 ms** | 1.842 ms |

Two findings, both fatal to the plan's premise:

1. **The guard admits exactly 1 of 31 calls per ubatch** (39/39 bins at ub 512,
   19/19 at ub 1024; 41 concat calls per ubatch total = 31 transposed + 10
   `concat_cont`). The plan assumed the whole 42.6 ms was the pathological
   pattern. It is not: 30 of the 31 copies have a shape or stride the guard
   rejects. Which clause rejects them is **not established** — it needs a
   host-side print of the rejected `ne`/`nb` tuples, and it is not worth one,
   because of finding 2.
2. **Even perfect coverage cannot reach the 2 % bar.** The tile is 1.7× on the
   one call it takes, not the 3× the falsifier demands, and not the 5.5× the PR
   measured on gfx1151. Best case with all 31 calls tiled: 31 × 1.336 → 31 × 0.80
   ≈ 16.6 ms/ub saved = **0.032 ms/token = 1.0 %** of the 3.375 ms/token. Below
   the bar before any interaction cost.

At `-ub 1024` the change is worse than useless: the 30 old-path calls go
3.70 → **17.71 ms each (4.8×)** with the tile enabled, and the ubatch total rises
16 % (`3.32` → `3.87 s`), which is the −9 % e2e. The tile kernel's write pattern
appears to destroy whatever L2/TLB locality the old copies were getting. That
interaction is **unexplained** and is the strongest reason not to try a second
copy variant.

## Corrected attribution (gate-0 traces, shipped binary, same session)

Per-token cost, `pp2048@16K`:

| | ub 512 | ub 1024 | Δ |
|---|---:|---:|---:|
| total (trace) | 3.408 ms | 3.712 ms | **+0.304 (+8.9 %)** |
| `mul_mat_q<IQ4_XS, 16>` → `<IQ4_XS, 32>` | 0.475 | **0.945** | **+0.470** |
| `concat_non_cont` | 0.083 | 0.112 | +0.029 (**9.5 %** of the delta) |
| everything else | — | — | −0.195 (the `J=16` kernel disappears) |

So the plan's numbers were right about the **J-tile** and wrong about the copy:
the IQ4_XS 32-column instantiation is the whole penalty, and the concat is a
2.4 % line item at `-ub 512` that costs 9.5 % of the *difference*.

The plan's `concat_non_cont` figure (510.89 ms/ub at `-ub 1024`) came from the
older `14c8f565c07f+dirty` trace and does not reproduce — it is **114.87 ms/ub**
on the shipped binary, 4.4× smaller. The ubatch penalty itself also shrank:
e2e `-ub 1024` was 227.4 t/s in that session and is **256.80** now, i.e. −13.3 %
against `-ub 512` rather than −34 %.

## Correctness (all clean — the mechanism was sound, the arithmetic was not)

- `test-backend-ops test -o CONCAT`: **357/357** on ROCm0, both gate states, incl.
  the new `state_width = 9`, `channels = 8192`, `ne[2] = 2` and `ne[3] = 2` cases;
  `AMD_LOG_LEVEL=3` confirms the tile launches on exactly those shapes.
- KLD base(gate 0) → test(gate 1): standard −0.000009 / max 1e-6 / top-p 100 %;
  `--ctx 512 --chunks 1` +0.000001 / 4.2e-5 / 100 %; **history arm
  `--ctx 2048 --chunks 1` −0.000011 / 4e-6 / 100 %**.
- Chunked-vs-single-shot: 7.1085 (`-ub 512`, 4 ubatches) vs 7.0754 (`-ub 2048`).

## Verdict

**Reject and delete.** The falsifier fired (tile 1.7× < 3×), the accept criterion
(≥2 % paired e2e) is negative in both orders, and the corrected attribution shows
the target was never the copy. The diff was uncommitted; it is reverted, not
archived — #28303 is still open upstream and remains the right shape for a tree
where the copy *is* the cost.

## What this leaves

1. **`-ub 512` has no remaining ≥2 % prefill item in this trace.** The largest
   single kernel line is the dense MoE tile, which improves per token as ubatch
   grows; the concat is 2.4 %; everything else is flat.
2. **The ubatch penalty is the IQ4_XS `J = 32` instantiation** (+0.470 ms/token,
   155 % of the net penalty). That is iter13's **Change B**, and it can only
   matter if larger ubatches are ever wanted — it cannot move the shipped
   `-ub 512` number, where `J = 16` runs.
3. **Eliminating the concat is still the only way to touch the copy**
   (the conv reads state + x with an offset), but the ceiling is 1.0 % at
   `-ub 512`, so it is not worth the interface change.
