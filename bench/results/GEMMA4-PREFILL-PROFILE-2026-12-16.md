# Gemma-4 E4B dense prefill profile ladder (2026-12-16)

Status: **done** for base prefill profiling (no draft, no mmproj, CHECKLIST §4
follow-up). This profiles the measured `llama-fork-dual` build `fca76e14b`;
shipped gates fixed on (`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1
LLAMA_IDX_K_RAW=1`). No code changes were made to the model/kernels.

## Method

Tester subagent, sequential `bench/run.py p` through `rocprofv3 --kernel-trace`
with `llama-bench -p 2048 -n 0 -d D -r 3`, model
`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, `q8_0` KV, `-fa on -ngl 999 -t 7 -lm
mmap -lzm on -ot per_layer_token_embd=CPU`, `--marker softcap_f32`
(`7b106b950`), `--allow-deep-trace` for D > 16K.

- Gemma has no lightning indexer; `softcap_f32` occurs once per `llama_decode`
  batch, so each trace bin is one 2048-token batch (4 internal 512-token
  ubatches). The final 3 bins are the 3 timed `pp2048` repetitions at depth
  (first bin warmup, middle bins depth fill). All numbers below are the mean of
  those 3 timed bins; per-bin span matches the 2048-token prefill time.
- Clocks were ramped to the 3000 MHz ceiling (`sclk avg/max` from summary):
  d0 2408/2994, d8192 2711/3000, d16384 2814/3000, d32768 2891/3000,
  d65536 2955/3000, d131072 2980/3000 MHz. No failures, OOM, or leftover
  processes; all depths succeeded including 64K and 128K (128K rocprof run
  513.7 s, 287,764 CSV rows; the old Qwen 16K cap was the only prior limit).

## Results (per 2048-token prefill at depth)

| depth | pp2048 t/s | total ms | matmul ms (%) | flash_attn ms (%) | elemwise ms | quant ms |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **955.2** | 2122.3 | 1562.7 (73.6 %) | 248.6 (11.7 %) | 231.7 | 79.3 |
| 8K | **715.5** | 2841.0 | 1572.9 (55.4 %) | 946.2 (33.3 %) | 240.6 | 81.3 |
| 16K | **575.7** | 3534.4 | 1589.1 (45.0 %) | 1620.7 (45.9 %) | 240.2 | 84.3 |
| 32K | **419.1** | 4862.7 | 1582.7 (32.5 %) | 2959.3 (60.9 %) | 238.1 | 82.6 |
| 64K | **273.8** | 7453.6 | 1574.6 (21.1 %) | 5556.3 (74.5 %) | 239.5 | 83.1 |
| 128K | **162.2** | 12592.7 | 1574.9 (12.5 %) | 10693.5 (84.9 %) | 240.9 | 83.2 |

Classes here separate `quantize_mmq_q8_1`/dequantize/set_rows from matmul;
`matmul` is `mul_mat_q`/`mul_mat_vec`/Cijk/gemm only, and `flash_attn` includes
all `flash_attn*`/combine kernels. Runtime setup is <0.1 ms/rep.

### Kernel drivers (per 2048-token prefill, 3-rep mean)

- **`mul_mat_q<Q4_0,128,…>`** (868 calls): **1549–1574 ms**, essentially
  constant at every depth. At depth 0 this is 73.6 % of prefill; it stays flat
  while attention grows.
- **`flash_attn_tile<512,512,8,4, Q8_0,Q8_0>`** (16 calls): **127.5 ms @0 →
  1489 ms @16K → 2822 ms @32K → 5417 ms @64K → 10547 ms @128K**. This is the
  full-attention path (4 non-SWA KV layers, head dim 512, GQA 4, q8_0 KV) and
  is ~linear in depth (~80 ms per 1K depth).
- **`flash_attn_ext_f16<256,256,16,4>`** (80 calls): **124–127 ms, flat**
  (20 SWA layers; window 512 hides depth).
- **`unary_gated_op_kernel<gelu>`** (96 calls): **90–92 ms, flat**.
- **`quantize_mmq_q8_1`** (868 calls): **73–78 ms, flat**.
- **`rms_norm_f32<1024,…>`** (342+192 calls) and other elemwise: **~240 ms total,
  flat**.
- No indexer/top-k/GDN kernels; `elemwise + quant + matmul` is constant, so all
  depth slope is full attention.

## Bottleneck verdict

1. **≤8K: weight-matmul bound.** `mul_mat_q` (Q4_0) is 55–74 % of prefill
   (1560 ms/2048 tokens); any fixed-kernel improvement there lifts shallow
   prefill.
2. **16K: crossover.** Full attention (`flash_attn_tile`, 45.9 %) matches
   matmul (45.0 %).
3. **≥32K: full-attention tile bound.** `flash_attn_tile<512,512,8,4>` grows
   linearly and is 61 % @32K, 74 % @64K, 85 % @128K. Prefill falls from 955 to
   162 t/s (5.9×) almost entirely because of this one kernel shape; matmul,
   elemwise, quant, and SWA attention are flat.
4. The obvious first target for deep-context Gemma-4 E4B is the full-attention
   tile kernel (`head_dim=512`, 4 layers, q8_0 KV) — e.g. compare its
   arithmetic/bandwidth efficiency against other tile/GQA layouts and check
   prior art for 512-dim q8_0 FA; second target is Q4_0 `mul_mat_q` for shallow
   depths. Do not assume the Qwen sparse/indexer path applies (Gemma has no
   indexer); these are dense full/SWA layers.

## Raw runs

All `$BENCH_ROOT/results/runs/gemma4-prof-d{0,8192,16384,32768,65536,131072}/`:
each has `summary.tsv`, `trace-pp2048@d*_kernel_trace.csv`, trace `.log`, and
`.txt` (the `.txt` header carries model/depth/reps/marker; its `n_kv` column
labels assume 512-token bins and are not the 2048-token batch depth). A earlier
`gemma4-prof-explore-d0pp512` trace was only for marker discovery.
