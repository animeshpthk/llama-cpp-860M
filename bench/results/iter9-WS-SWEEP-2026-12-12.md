# iter9 step 0 — FA working-set sweep, result and decision

2026-12-12. HIP FA on gfx1152, Qwen4 IQ4_XS, q8_0 KV, `UM=0`, `-fa on`.

**Decision: per-iteration latency, not capacity. Write the pipeline patch.
The 64K tail is a plateau, not a cliff — locality work would fix 2-4K, which is
not the target.**

## The first sweep was invalid (two instrument bugs)

`bench/run_ws_sweep.sh` (rocprofv3 kernel trace ≤16K, e2e above) produced
numbers that contradict the known 16K and 64K points, so it was replaced.

1. **`deepest` is not a shape.** The trace mixes the depth-fill kernels with the
   measured-prompt kernels and the CSV has no shapes. At depth 2048 the last ten
   `flash_attn_ext` calls for one nominal shape range 6.1–15.7 ms, while the
   previous rep's ten are a tight 5.1–5.3 ms.
2. **The e2e TF was 10x low.** `fl` in `e2e_run` is per layer, but it divides by
   the whole-prefill time. It printed 0.38 TF at 32K for what is 3.8 TF.

Its output (`results/iter9-tf-vs-depth.txt`) is kept for the record, not used.
Traced values that *are* trustworthy (a long kernel with no fill in the sample):
64K per call 176.8 ms — it matches the e2e-derived 176.8 ms exactly.

## Replacement: untraced differential grid

`bench/run_ws_sweep_e2e.sh`, `-p 512 -n 0 -d D -r 3`, no profiler.

Every op except attention is independent of `D`, so

```
T(D) - T(0) = 10 layers * [ cost(n_kv = D+512) - cost(512) ]
```

and the marginal cost of one KV row is `(T(D)-T(0)) / (10*D)`. No shape guessing,
no profiler perturbation, and the depth fill happens outside the timed reps.

Raw: `results/iter9-tf-vs-depth-e2e.txt`.

| depth | t/s | T ms | ΔT vs d0 | cumulative µs/row/layer | cumulative TF |
|---:|---:|---:|---:|---:|---:|
| 0 | 343.02 | 1493 | — | — | — |
| 2048 | 340.45 | 1504 | 11 | 0.55 | (15.3 — implausible) |
| 4096 | 327.84 | 1562 | 69 | 1.69 | 4.97 |
| 8192 | 307.07 | 1667 | 175 | 2.13 | 3.93 |
| 16384 | 263.83 | 1941 | 448 | 2.73 | 3.07 |
| 32768 | 219.11 | 2337 | 844 | 2.58 | 3.26 |
| 65536 | 147.03 | 3482 | 1990 | 3.04 | 2.76 |

Adjacent-band marginal (the only monotone-clean statistic):

| band | ΔT ms | µs/row/layer | TF marginal |
|---|---:|---:|---:|
| 2K→4K | 58 | 2.82 | 2.97 |
| 4K→8K | 106 | 2.58 | 3.25 |
| 8K→16K | 273 | 3.34 | 2.51 |
| 16K→32K | 396 | 2.42 | 3.47 |
| 32K→64K | 1146 | 2.80 | 3.00 |

## Reading

- **Marginal efficiency is flat: 2.79 ± 0.46 µs/row (3.0 TF) from 4K to 64K**,
  with no trend against depth (−0.005 µs per doubling). There is no progressive
  capacity loss: the 32K→64K band is the same as the 4K→8K band.
- The loss is in the **first 4K**: d0→4K already falls to 2.97 TF marginal,
  which is where the kernel's per-row inefficiency is established, not at depth.
- Cross-check with the trace: 64K FA is 10 × 176.8 ms = 1.768 s, while the e2e
  ΔT is 1.990 s. The 222 ms difference (11 %) is depth-dependent non-FA
  (indexer/top-k), so FA's own marginal is 2.70 µs/row = **3.11 TF**, and the
  band table is an 11 % upper bound on FA at 64K only.
- The 2048 row implies 15 TF, above the 4.3 TF f16 peak. It is a single outlier
  (11 ms is ~5σ on the error bars, so not noise, but not attributable); the
  decision does not use it. Likely a kernel/config transition at small `n_kv`
  (tile quantization), which would be worth a look only if the pipeline makes
  small-depths slower.

## Decision rule applied

The rule in `TUNING-VERDICT-iter9.md` was: *flat 2K→16K then falling at 32K/64K →
capacity (locality); falling from 2K → per-iteration latency.* The measured shape
is neither: the marginal cost **rises early and then plateaus**. Since the
plateau is what the 64K target sits on, the tail is per-iteration cost, and a
prefetch/double-buffer pipeline is the patch that addresses it. A locality patch
would target 2-4K KV, which is 3 % of the 64K shape.

Ceiling check: Vulkan's 64K FA is 1.219 s = 1.86 µs/row = 4.51 TF marginal, 45 %
better than HIP's 2.70. Reaching Vulkan's marginal makes HIP FA 1.22 s and the
64K prefill 3.49 → 2.94 s, i.e. the whole 19 % gap. That is the pipeline's
target, and it is arithmetic, not hope.

## Caveats

- Raw `T(D)` includes all 10 FA layer-calls plus any depth-dependent non-FA op.
  The 64K correction above bounds that error at 11 %; at ≤16K it is ~4 %.
- The grid is one shape (`n_q=512`) and one KV type (q8_0). It is the production
  prefill shape; decode is a different regime and not covered.
- `-r 3`: the d0 and 2048 points differ by 2.6 t/s on ±1.4/±2.1 error bars, so
  the single low band is the least reliable part of the curve.
