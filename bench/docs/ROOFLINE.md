# Roofline and peak measurement

The roofline is the **measured** peak of the op class on this device, on the day
of the run — not a vendor table and not a different SKU. Official numbers are a
sanity bound; measured numbers are the denominator.

## Protocol

1. Same binary, driver, Mesa/LLVM, kernel and stock config
   (the `gpu-first` profile in `bench/host/`: 65 W ceiling, CPU capped at 3.5 GHz).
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
| FP32 | 6.14 TF | TechPowerUp | 3.23–3.61 TF | 52–59% | 4096³/2048³, ~2.9 GHz |
| FP16 | 12.29 TF | TechPowerUp | 4.26–4.34 TF | 35% | 4096³ |
| int8 | 12.29 TOPS | TechPowerUp | 4.89–5.47 TF | 40–44% | q8_0 MMQ; not a pure dot |
| DRAM | 128 GB/s | `amdgpu_top` | 93.7 mixed / 101.4 read / 93.0 write GB/s (PMU 2026-12-20); 102.3 f32 add (2026-12-11 proxy) | 73–79% | `dram_add`/`dram_read`/`dram_write` |

The 3.072/6.144 FP32/FP16 set is disproven: f32 measures 3.23 TF at 2.9 GHz,
already above 3.072. The 24.6 int8 figure was 2x the TechPowerUp 12.29 TOPS.
The remaining open item is the *achieved* MMQ fraction: q8_0×f32 is an MMQ
with dequant, not a raw int8 dot, so 5.47 TF is the practical toy ceiling.

### Size sweep (performance, 8 s burn, ~2.9 GHz)

| type | 2048³ | 4096³ | 8192³ |
|---|---:|---:|---:|
| f32 | 3.61 | 3.18 | 3.26 |
| f16 | 4.31 | 4.34 | 3.85 |
| q8_0 | 4.35 | 5.47 | 5.36 |

4096³ is representative; 2048³ is too small for q8_0; 8192³ is not better.
The f32→f16→q8_0 ratios are 1.3–1.7x, not 2x, because all three kernels sit at
35–59% of the vendor peak. Use the measured toy values as the practical
roofline, and the vendor values as the upper bound.

Balanced vs performance was NOT within 2% once the CPU was pinned: the 30 W
`balanced` budget capped prefill 8-10 % below the 65 W `performance` budget
(measured 2026-12-13, `bench/host/README.md`). Keep the `gpu-first` profile for all
evidence. q5_K FFN throttles inside the case (1.79 GHz), so record per-case
clocks and do not compare its 3.67 TF to a 2.8 GHz case.

### 2026-12-14: the ceiling for *our* shapes (`m=4096, k=14336`)

`test-backend-ops perf -o MUL_MAT`, ROCm0, one case per type:

| type | n | time | achieved | against |
|---|---:|---:|---:|---|
| iq4_xs | 1 | 330.25 µs | ~100 GB/s | DRAM 102 (98 %) |
| iq4_xs | 8 | 790.20 µs | 1.19 TF | 21 % of its own n=512 |
| iq4_xs | 512 | 10.42 ms | **5.77 TF** | above the 4096³ f16 (4.34) and q8_0 (5.47) rows |
| q5_K / q6_K / q8_0 / f16 | 1 | 444 / 509 / 671 / 1449 µs | 91 / 94 / 88 / 81 GB/s | DRAM 102 |

Two things follow. The 4096³ f16 row above is a *matmul-as-implemented* figure
(4.34 TF), not the dot2 peak: our IQ4_XS MMQ at n=512 reaches 5.77 TF, ~97 % of
512 lanes x 4 FLOP x 2.9 GHz. So the practical compute ceiling for prefill is
**~5.8 TF**, and the model runs at 3.2-3.8 TF (55-65 %) because each expert sees
16 rows. And at n=1 every type is already at the memory roof, which is why decode
has no compute headroom to chase.

The int8 dp4a path in the same tree measures 5.47 TF for q8_0 (4096³) against
4.34 for f16, i.e. ~1.26x, not the 2x the instruction count suggests - and dp4a
covers only Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, not IQ4_XS or the K-quants.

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
- Measured: `$BENCH_ROOT/results/logs/llama-bench-ev-iter4-perf-base-16384.log`; f32
  2234.05 GFLOPS at m=256 n=512 k=2048, q5_K 3540.56 GFLOPS at m=12288 n=512
  k=2048, dense FA 4907.87 GFLOPS. The iter5 plan's 3.65 TF is the weighted
  q8_0+q5_K+q6_K average from that block.
- TechPowerUp lists 12.29 TOPS int8 (third-party, 2x FP16); our q8_0 MMQ
  measures ~5.47 TF practical, so the vendor number is an upper bound, not the
  roofline denominator.
