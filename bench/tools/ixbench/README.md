# Qwen4 indexer tile microbench

Standalone HIP harness for the shape of `lightning_indexer_kernel_tile`
(4 heads x 128 embd, 8/16/32 tokens per block, 64 keys per block, f32 keys in,
f32 scores out, mask + head weights in the epilogue). Build and run inside the
ROCm container:

```
hipcc -O3 --offload-arch=gfx1152 -o ixbench4 ixbench4.cu && ./ixbench4
hipcc -O3 --offload-arch=gfx1152 -o ixcheck  ixcheck.cu  && ./ixcheck
```

`ixbench4` prints GF/s and % of the 2.45 TF f32 peak measured on this box for
each variant, at n_pool 4096 (16K depth) and 16384 (64K depth). `ixcheck`
validates the 32-token/`fdot2` layout against an f16-rounded reference
(max rel err 3.7e-7 from f32 summation order alone).

Measured 2026-12-13 (gfx1152, `sclk` 2.6 GHz): shipped 8-token/f32 shape 28 % of
peak, 32-token + `fdot2` 53 %. The e2e effect is ~1 % at 64K because the whole
indexer is 4.4 % of that prompt - see `bench/results/PREFILL-INDEXER-ROOF-2026-12-13.md`.
