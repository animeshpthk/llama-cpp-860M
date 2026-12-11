# Roofline and peak measurement

The roofline is the **measured** peak of the op class on this device, on the day
of the run — not a vendor table and not a different SKU. Official numbers are a
sanity bound; measured numbers are the denominator.

## Protocol

1. Same binary, driver, Mesa/LLVM, kernel and stock config
   (`platform_profile=balanced`, `dpm=auto`) as the tuning loop.
2. Large shapes that saturate: f32/f16 4096^3; q8_0/q5_K/q6_K at 4096^3 and at
   the hot model shapes; DRAM copy/add of 1–4 GiB; FA at 8K dense and 16K sparse.
3. Allocate once; 3 warmups; 10 timed reps; synchronize per rep; report median,
   p95 and the clock sampled before/after.
4. Report achieved TFLOPS/TOPS, GB/s useful and (where known) actual sectors,
   arithmetic intensity, and the percentage of the validated peak.
5. Store git SHA, branch/patch, Mesa/LLVM/kernel, sclk/mclk/uclk, temperature,
   power, shader hash and date. Rerun before a large search; updates change the
   peak.

## Current numbers (to be replaced by `peak_ops`)

| class | peak used | source | measured | % | notes |
|---|---:|---|---:|---:|---|
| FP32 | 3.072 TF | 512 SP x 2 x 3.0 GHz | 2.23–2.31 TF | 73–75% | f32 GEMM lines, 16K log |
| FP16 | 6.144 TF | 2x FP32 | 3.44–4.91 TF | 56–80% | FA lines, not GEMM |
| int8 | 12.3 TOPS | 2x FP16, derived | 3.54–3.65 TF | 29–30% | q5_K line / weighted MMQ |
| DRAM | 128 GB/s | 128-bit LPDDR5 | pending | — | stream test |

The int8 row is the open question: if the real dot peak is 6.144 TOPS, the
same 3.65 TF is 59%, and the MMQ headroom is much smaller. The toy `q8_0` MMQ
plus a raw `v_dot4` microbench settle it. Until then, label the 12.3 figure
**derived, not measured**.

## Deficit ranking

For each op:

```
deficit_ms = time_ms * (1 - achieved / peak_class)
share     = time_op / time_block
priority  = deficit_ms (or deficit_ms * share for portfolio ranking)
```

Use the correct class: compute-bound MMQ/FA against the int8/FP16 peak;
matvec/MoE against `128 GB/s * intensity`, not TOPS. Sparse FA uses gather bytes
and `n_sel`, not the dense-equivalent GFLOPS from the logger.

## Re-run policy

The peak table is versioned by date and environment. Re-measure before a new
iteration if Mesa/LLVM/kernel changed, if the power profile changed, or if the
previous measurement is older than the current tuning window. Never compare a
new op time against an old peak measured under different clocks.


## Sources

- Official SKU: AMD Ryzen AI 7 350 product page and the ROCm GPU specifications
  (see `HARDWARE-gfx1152.md` for URLs). 8 CU / 512 SP / 3.0 GHz / 128-bit.
- Measured: `results/logs/llama-bench-ev-iter4-perf-base-16384.log`; f32
  2234.05 GFLOPS at m=256 n=512 k=2048, q5_K 3540.56 GFLOPS at m=12288 n=512
  k=2048, dense FA 4907.87 GFLOPS. The iter5 plan's 3.65 TF is the weighted
  q8_0+q5_K+q6_K average from that block.
- The int8 12.3 TOPS is **not** an official iGPU quote; it is 2x FP16 and must
  be validated by `peak_ops`.
