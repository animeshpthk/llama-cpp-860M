# TUNING-EVIDENCE — iter14 step 0 (decode traces)

Raw evidence only. Two decode kernel traces on the shipped 8-patch build. No
interpretation, no verdict.

## Preconditions (recorded at session start, 2026-12-14)

- `pgrep -af "[l]lama-bench|[l]lama-perplexity|[r]ocprofv3|[n]inja|[c]c1plus|[h]ipcc"` → **empty** (exit 1).
  (The in-log re-check matched only its own `bash -c` wrapper whose argv contains the
  bracketed pattern text; no real bench/compiler process was running. The standalone
  pre-check above returned no matches.)
- `tuned-adm active` → `Current active profile: gpu-first`; `systemctl is-active tuned` → `active`
  (daemon up, not restarted this session).
- `/sys/firmware/acpi/platform_profile` → `performance`.
- Repo `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`:
  - `git status --short` → **empty**
  - `HEAD` → `fb7c8e9798f487e7e971331c1638ecfc018df886`
  - `run.py` printed `sha=fb7c8e9798f4` for both traces (clean, no `+dirty`).
- Binary: `$BIN/llama-bench` where
  `BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
  (mtime `Dec 14 15:50`).

## Commands (run back-to-back, same session, no build in between)

```
BIN=/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin
python3 bench/run.py p iter14-dec8k   $BIN/llama-bench  8192 --tg 128 --dev ROCm0 --kv q8_0
python3 bench/run.py p iter14-dec16k  $BIN/llama-bench 16384 --tg 128 --dev ROCm0 --kv q8_0
```

`run.py p` forces `-p 0` when `--tg` is set (no `--pp` passed). Trace post-processing:
`bench/tools/trace_bins.py --decode --steps 128 --qsa 10 --tokens 1` (keeps the last
128 per-token bins; per-token columns below = summed over those 128 bins ÷ 128).

Env arms (both runs identical):
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` (`run.py` BASE_ENV); **no** extra `--env`.
- Container runtime: `distrobox enter steambox`, `LD_LIBRARY_PATH=/opt/rocm/lib`,
  `PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin`.
- Memory guard: `systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0`.

---

## Depth 8192 — tag `iter14-dec8k`

| field | value |
|---|---|
| command | `python3 bench/run.py p iter14-dec8k $BIN/llama-bench 8192 --tg 128 --dev ROCm0 --kv q8_0` |
| shape | `tg128@d8192` |
| env arms | `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`; container `steambox`; guard `MemoryMax=27G` |
| binary sha | `fb7c8e9798f4` (clean) |
| sclk sample | `2180/2995 MHz` (mean/max) |
| raw value ± sd | `trace-tg128@d8192_kernel_trace.csv`, sd n/a (single trace) |
| decode bins | 145 total, 128 kept (last 128); median 44.8 ms/bin |
| log | `results/runs/iter14-dec8k/trace-tg128@d8192.log` |
| table | `results/runs/iter14-dec8k/trace-tg128@d8192.txt` |
| summary | `results/runs/iter14-dec8k/summary.tsv` |
| exit | 0 |

| kernel | calls/token | µs/call | ms/token | share % |
|---|---:|---:|---:|---:|
| `void mul_mat_vec_q<(ggml_type)8, 1, false, false` | 221.85 | 48.6 | 10.780 | 24.0 |
| `void mul_mat_vec_q<(ggml_type)14, 1, false, fals` | 80.95 | 103.9 | 8.414 | 18.7 |
| `void mul_mat_vec_q<(ggml_type)13, 1, false, fals` | 29.98 | 224.8 | 6.738 | 15.0 |
| `void mul_mat_vec_q<(ggml_type)23, 1, true, false` | 39.98 | 98.9 | 3.955 | 8.8 |
| `void mul_mat_vec_q<(ggml_type)12, 1, false, fals` | 39.98 | 98.0 | 3.919 | 8.7 |
| `void gated_delta_net_cuda<128, false, false, fal` | 29.98 | 47.8 | 1.434 | 3.2 |
| `void mul_mat_vec_f<__hip_bfloat16, float, 1, 256` | 21.97 | 59.5 | 1.308 | 2.9 |
| `void mul_mat_vec_f<float, float, 1, 256, false,` | 79.95 | 16.3 | 1.305 | 2.9 |
| `void mul_mat_vec_q<(ggml_type)8, 1, true, false,` | 39.98 | 28.3 | 1.131 | 2.5 |
| `void dequantize_block_q8_0_f16<true, true>(void` | 20.00 | 50.1 | 1.002 | 2.2 |
| `void quantize_q8_1<float>(float const*, void*, l` | 452.70 | 1.6 | 0.745 | 1.7 |
| `void flash_attn_tile<256, 256, 1, 8, false, fals` | 10.00 | 70.6 | 0.706 | 1.6 |
| `void k_get_rows<32, 1, &(dequantize_q8_0(void co` | 19.98 | 28.0 | 0.559 | 1.2 |
| `void dsv4_hc_post<false, true, float>(float cons` | 79.95 | 3.6 | 0.290 | 0.6 |
| `void topk_moe_cuda<256, false>(float const*, flo` | 39.98 | 6.5 | 0.259 | 0.6 |
| `void ssm_conv_state_f32<128ul, 4ul>(ggml_cuda_ss` | 29.98 | 7.3 | 0.220 | 0.5 |
| `void rms_norm_f32<float, 512, 1, true, true, fal` | 83.92 | 2.6 | 0.214 | 0.5 |
| `void lightning_indexer_kernel_vec<8, 64, 128l, 4` | 10.00 | 19.8 | 0.198 | 0.4 |
| `void dsv4_hc_pre<true, float>(float const*, floa` | 79.95 | 2.3 | 0.188 | 0.4 |
| `void top_k_radix_select<256, 8>(int const*, top_` | 40.00 | 3.6 | 0.143 | 0.3 |
| `moe_weighted_reduction_f32(float const*, float c` | 39.98 | 3.5 | 0.141 | 0.3 |
| `void k_bin_bcast<&(op_add(float, float)), float,` | 74.94 | 1.6 | 0.120 | 0.3 |
| `void unary_op_kernel<&(op_silu(float)), float>(f` | 81.94 | 1.3 | 0.108 | 0.2 |
| `void scale_f32<float>(float const*, float*, floa` | 92.93 | 1.1 | 0.106 | 0.2 |
| `_ZL16k_set_rows_quantIfl10block_q8_0Li32ETnPFvPK` | 39.97 | 2.4 | 0.095 | 0.2 |
| `void rms_norm_f32<float, 32, 1, true, true, fals` | 39.97 | 2.1 | 0.084 | 0.2 |
| `void unary_gated_op_kernel<&(op_sigmoid(float)),` | 40.98 | 2.0 | 0.082 | 0.2 |
| `void k_bin_bcast<&(op_mul(float, float)), float,` | 42.95 | 1.8 | 0.077 | 0.2 |
| `void rms_norm_mul_rope_f32<256, false, float, tr` | 19.98 | 3.5 | 0.070 | 0.2 |
| `void unary_op_kernel<&(op_sigmoid(float)), float` | 40.97 | 1.5 | 0.061 | 0.1 |
| `void top_k_radix_histogram<256, 8>(float const*,` | 40.00 | 1.3 | 0.052 | 0.1 |
| `void cpy_scalar<&(void cpy_1_scalar<float, float` | 10.99 | 4.7 | 0.052 | 0.1 |
| `void top_k_mask_kernel<__half>(__half const*, in` | 10.00 | 5.0 | 0.050 | 0.1 |
| `__amd_rocclr_copyBuffer` | 24.88 | 1.8 | 0.045 | 0.1 |
| `void flash_attn_mask_to_sparse_indices<1, false,` | 10.00 | 4.2 | 0.042 | 0.1 |
| `void concat_cont<unsigned int, 0>(unsigned int c` | 10.98 | 3.4 | 0.037 | 0.1 |
| `void fwht_cuda<256, float>(float const*, float*,` | 19.98 | 1.7 | 0.034 | 0.1 |
| `void flash_attn_combine_results<256>(float const` | 10.00 | 3.2 | 0.032 | 0.1 |
| `void rms_norm_mul_rope_f32<64, false, float, tru` | 9.99 | 3.0 | 0.030 | 0.1 |
| `void fwht_cuda<64, float>(float const*, float*,` | 19.99 | 1.4 | 0.028 | 0.1 |
| `void rope_multi<true, false, float, float>(float` | 9.99 | 2.6 | 0.026 | 0.1 |
| `void fill_kernel<float>(float*, long, float)` | 19.98 | 1.3 | 0.026 | 0.1 |
| `void top_k_radix_gather<256, 8>(float const*, in` | 10.00 | 2.1 | 0.021 | 0.0 |
| `void fill_kernel<__half>(__half*, long, __half)` | 9.99 | 1.4 | 0.014 | 0.0 |
| `top_k_radix_init(top_k_radix_state*, int, int)` | 10.00 | 1.2 | 0.012 | 0.0 |
| `void k_get_rows_float<float, float>(float const*` | 3.00 | 3.2 | 0.009 | 0.0 |
| `void k_bin_bcast<&(op_repeat(float, float)), flo` | 1.98 | 3.0 | 0.006 | 0.0 |
| `void conv2d_dw_kernel<__half, whcn_layout>(float` | 0.99 | 5.7 | 0.005 | 0.0 |
| `void unary_op_kernel<&(op_abs(float)), float>(fl` | 0.99 | 1.5 | 0.002 | 0.0 |
| `void reduce_rows_f32<false>(float const*, float*` | 0.99 | 1.5 | 0.002 | 0.0 |
| `void unary_op_kernel<&(op_sgn(float)), float>(fl` | 0.99 | 1.4 | 0.002 | 0.0 |
| `void unary_op_kernel<&(op_sqrt(float)), float>(f` | 0.99 | 1.4 | 0.002 | 0.0 |
| `void op_clamp_kernel<float>(float const*, float*` | 0.99 | 1.3 | 0.002 | 0.0 |
| **TOTAL** | **2203.4** | | **44.980** | **100.0** |

kernels/token = **2203.4**; per-token total = **44.980 ms**; implied **22.23 tokens/s**

**Per-token total: 44.980 ms; implied 22.23 tokens/s** (trace check vs published
44.46 ms @ 8K).

---

## Depth 16384 — tag `iter14-dec16k`

| field | value |
|---|---|
| command | `python3 bench/run.py p iter14-dec16k $BIN/llama-bench 16384 --tg 128 --dev ROCm0 --kv q8_0` |
| shape | `tg128@d16384` |
| env arms | `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`; container `steambox`; guard `MemoryMax=27G` |
| binary sha | `fb7c8e9798f4` (clean) |
| sclk sample | `2437/2997 MHz` (mean/max) |
| raw value ± sd | `trace-tg128@d16384_kernel_trace.csv`, sd n/a (single trace) |
| decode bins | 161 total, 128 kept (last 128); median 45.3 ms/bin |
| log | `results/runs/iter14-dec16k/trace-tg128@d16384.log` |
| table | `results/runs/iter14-dec16k/trace-tg128@d16384.txt` |
| summary | `results/runs/iter14-dec16k/summary.tsv` |
| exit | 0 |

| kernel | calls/token | µs/call | ms/token | share % |
|---|---:|---:|---:|---:|
| `void mul_mat_vec_q<(ggml_type)8, 1, false, false` | 221.85 | 47.7 | 10.580 | 23.4 |
| `void mul_mat_vec_q<(ggml_type)14, 1, false, fals` | 80.95 | 101.7 | 8.230 | 18.2 |
| `void mul_mat_vec_q<(ggml_type)13, 1, false, fals` | 29.98 | 225.4 | 6.758 | 14.9 |
| `void mul_mat_vec_q<(ggml_type)23, 1, true, false` | 39.98 | 98.6 | 3.941 | 8.7 |
| `void mul_mat_vec_q<(ggml_type)12, 1, false, fals` | 39.98 | 97.8 | 3.908 | 8.6 |
| `void gated_delta_net_cuda<128, false, false, fal` | 29.98 | 46.3 | 1.389 | 3.1 |
| `void mul_mat_vec_f<__hip_bfloat16, float, 1, 256` | 21.97 | 58.6 | 1.288 | 2.8 |
| `void mul_mat_vec_f<float, float, 1, 256, false,` | 79.95 | 15.9 | 1.273 | 2.8 |
| `void mul_mat_vec_q<(ggml_type)8, 1, true, false,` | 39.98 | 27.9 | 1.114 | 2.5 |
| `void dequantize_block_q8_0_f16<true, true>(void` | 20.00 | 53.7 | 1.075 | 2.4 |
| `void k_get_rows<32, 1, &(dequantize_q8_0(void co` | 19.98 | 53.6 | 1.070 | 2.4 |
| `void quantize_q8_1<float>(float const*, void*, l` | 452.70 | 1.6 | 0.737 | 1.6 |
| `void flash_attn_tile<256, 256, 1, 8, false, fals` | 10.00 | 70.5 | 0.705 | 1.6 |
| `void lightning_indexer_kernel_vec<8, 64, 128l, 4` | 10.00 | 35.6 | 0.356 | 0.8 |
| `void dsv4_hc_post<false, true, float>(float cons` | 79.95 | 3.6 | 0.287 | 0.6 |
| `void topk_moe_cuda<256, false>(float const*, flo` | 39.98 | 6.5 | 0.261 | 0.6 |
| `void ssm_conv_state_f32<128ul, 4ul>(ggml_cuda_ss` | 29.98 | 7.3 | 0.219 | 0.5 |
| `void rms_norm_f32<float, 512, 1, true, true, fal` | 83.92 | 2.5 | 0.214 | 0.5 |
| `void dsv4_hc_pre<true, float>(float const*, floa` | 79.95 | 2.4 | 0.193 | 0.4 |
| `void top_k_radix_select<256, 8>(int const*, top_` | 40.00 | 3.8 | 0.152 | 0.3 |
| `moe_weighted_reduction_f32(float const*, float c` | 39.98 | 3.5 | 0.138 | 0.3 |
| `void k_bin_bcast<&(op_add(float, float)), float,` | 74.94 | 1.6 | 0.119 | 0.3 |
| `void unary_op_kernel<&(op_silu(float)), float>(f` | 81.94 | 1.3 | 0.109 | 0.2 |
| `void scale_f32<float>(float const*, float*, floa` | 92.93 | 1.2 | 0.109 | 0.2 |
| `_ZL16k_set_rows_quantIfl10block_q8_0Li32ETnPFvPK` | 39.97 | 2.5 | 0.099 | 0.2 |
| `void rms_norm_f32<float, 32, 1, true, true, fals` | 39.97 | 2.1 | 0.084 | 0.2 |
| `void unary_gated_op_kernel<&(op_sigmoid(float)),` | 40.98 | 1.9 | 0.078 | 0.2 |
| `void k_bin_bcast<&(op_mul(float, float)), float,` | 42.95 | 1.8 | 0.077 | 0.2 |
| `void rms_norm_mul_rope_f32<256, false, float, tr` | 19.98 | 3.5 | 0.070 | 0.2 |
| `void unary_op_kernel<&(op_sigmoid(float)), float` | 40.97 | 1.5 | 0.062 | 0.1 |
| `void top_k_radix_histogram<256, 8>(float const*,` | 40.00 | 1.5 | 0.060 | 0.1 |
| `void top_k_mask_kernel<__half>(__half const*, in` | 10.00 | 5.3 | 0.052 | 0.1 |
| `void cpy_scalar<&(void cpy_1_scalar<float, float` | 10.99 | 4.6 | 0.051 | 0.1 |
| `__amd_rocclr_copyBuffer` | 23.89 | 1.9 | 0.046 | 0.1 |
| `void flash_attn_mask_to_sparse_indices<1, false,` | 10.00 | 4.4 | 0.045 | 0.1 |
| `void concat_cont<unsigned int, 0>(unsigned int c` | 10.98 | 3.3 | 0.036 | 0.1 |
| `void fwht_cuda<256, float>(float const*, float*,` | 19.98 | 1.6 | 0.031 | 0.1 |
| `void flash_attn_combine_results<256>(float const` | 10.00 | 3.1 | 0.030 | 0.1 |
| `void rms_norm_mul_rope_f32<64, false, float, tru` | 9.99 | 3.0 | 0.030 | 0.1 |
| `void rope_multi<true, false, float, float>(float` | 9.99 | 2.6 | 0.026 | 0.1 |
| `void fwht_cuda<64, float>(float const*, float*,` | 19.99 | 1.3 | 0.026 | 0.1 |
| `void fill_kernel<float>(float*, long, float)` | 19.98 | 1.2 | 0.025 | 0.1 |
| `void top_k_radix_gather<256, 8>(float const*, in` | 10.00 | 2.2 | 0.023 | 0.0 |
| `void fill_kernel<__half>(__half*, long, __half)` | 9.99 | 1.6 | 0.016 | 0.0 |
| `top_k_radix_init(top_k_radix_state*, int, int)` | 10.00 | 1.2 | 0.012 | 0.0 |
| `void k_get_rows_float<float, float>(float const*` | 3.00 | 2.6 | 0.008 | 0.0 |
| `void k_bin_bcast<&(op_repeat(float, float)), flo` | 1.98 | 2.9 | 0.005 | 0.0 |
| `void conv2d_dw_kernel<__half, whcn_layout>(float` | 0.99 | 5.7 | 0.005 | 0.0 |
| `void unary_op_kernel<&(op_abs(float)), float>(fl` | 0.99 | 1.5 | 0.002 | 0.0 |
| `void unary_op_kernel<&(op_sqrt(float)), float>(f` | 0.99 | 1.5 | 0.002 | 0.0 |
| `void reduce_rows_f32<false>(float const*, float*` | 0.99 | 1.4 | 0.002 | 0.0 |
| `void unary_op_kernel<&(op_sgn(float)), float>(fl` | 0.99 | 1.4 | 0.002 | 0.0 |
| `void op_clamp_kernel<float>(float const*, float*` | 0.99 | 1.2 | 0.002 | 0.0 |
| **TOTAL** | **2202.4** | | **45.233** | **100.0** |

kernels/token = **2202.4**; per-token total = **45.233 ms**; implied **22.11 tokens/s**

**Per-token total: 45.233 ms; implied 22.11 tokens/s** (trace check vs published
44.88 ms @ 16K).

---

## Requested kernel call-outs (name exactly as emitted by trace_bins, 48-char truncation)

Both depths, same set unless noted:

- **get_rows variants:** `k_get_rows<32, 1, &(dequantize_q8_0(void co` (19.98 calls/token)
  and `k_get_rows_float<float, float>(float const*` (3.00 calls/token).
- **dequantize_block_\*:** `dequantize_block_q8_0_f16<true, true>(void` (20.00 calls/token);
  no other `dequantize_block_*` appears.
- **mul_mat_vec\* instances (with type id):**
  - `mul_mat_vec_q<(ggml_type)8, 1, false, false` (id 8, false)
  - `mul_mat_vec_q<(ggml_type)8, 1, true, false,` (id 8, true)
  - `mul_mat_vec_q<(ggml_type)12, 1, false, fals` (id 12)
  - `mul_mat_vec_q<(ggml_type)13, 1, false, fals` (id 13)
  - `mul_mat_vec_q<(ggml_type)14, 1, false, fals` (id 14)
  - `mul_mat_vec_q<(ggml_type)23, 1, true, false` (id 23, true)
  - `mul_mat_vec_f<float, float, 1, 256, false,`
  - `mul_mat_vec_f<__hip_bfloat16, float, 1, 256`
- **flash_attn / fattn / sparse:** `flash_attn_tile<256, 256, 1, 8, false, fals`,
  `flash_attn_mask_to_sparse_indices<1, false,`, `flash_attn_combine_results<256>(float const`.
- **indexer:** `lightning_indexer_kernel_vec<8, 64, 128l, 4`.
- **quantize:** `quantize_q8_1<float>`; **`quantize_mmq_q8_1` did not appear** in either trace.
- **engram / PLE path:** no kernel name contains `per_layer`, `ple`, or `engram`. The only
  tensor-reading gather kernels present are the two `get_rows` variants above
  (`k_get_rows<32,…dequantize_q8_0` and `k_get_rows_float<float,float>`); kernel names carry
  no tensor-name, so the `per_layer_token_embd` reader is not named explicitly in the trace.
- **rms_norm_\*:** `rms_norm_f32<float, 512, 1, true, true, fal`, `rms_norm_f32<float, 32, 1, true, true, fals`,
  `rms_norm_mul_rope_f32<256, false, float, tr`, `rms_norm_mul_rope_f32<64, false, float, tru`.
- **rope / cpy / bin_bcast:** `rope_multi<true, false, float, float>(float`, `cpy_scalar<&(void cpy_1_scalar<float, float`,
  `__amd_rocclr_copyBuffer`, `k_bin_bcast<&(op_add…`, `k_bin_bcast<&(op_mul…`, `k_bin_bcast<&(op_repeat…`.

## Raw console log

`bench/results/tuning-evidence-iter14-step0.log` (full stdout/stderr incl. per-bin listing).

---

## 128K probe (decode memory-flatness, r=1)

Purpose: decode t/s vs depth (16K/64K/128K) at q8_0 KV, one sample per point plus a
repeat of the 128K point. Not the benchmark suite, not iter14's arms. Raw rows only.

### Preconditions (recorded at session start, 2026-12-14 ~17:54)

- `bench/run.py` busy guard: no `ninja/cc1plus/hipcc/llama-quantize/xz` and no
  `llama-bench/llama-perplexity/llama-server` process. (The naive `pgrep -af` matches its
  own `bash -c` wrapper whose argv contains the pattern text — same artifact noted in the
  step0 evidence; an executable-basename scan identical to `run.py`'s
  `package_busy()/gpu_busy()` returned `idle` before every arm.)
- `tuned-adm active` → `Current active profile: gpu-first`; `systemctl is-active tuned` → `active`;
  `/sys/firmware/acpi/platform_profile` → `performance`.
- Binary dir: `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`
  `llama-bench` mtime `2026-12-14T15:50:35`, sha256
  `6b6a075b246160447b02084d4f197e3043ff771c5221ea37c610079bfcf261ca`.
- Worktree `git status --short` at session start (uncommitted):
  `M ggml/src/ggml-cuda/fattn-tile.cu`, `M .../fattn-tile.cuh`, `M .../fattn.cu`,
  `M .../template-instances/generate_cu_files.py`, plus untracked
  `fattn-tile-instance-q8_0-q8_0-*.cu`; `HEAD` `fb7c8e9798f4`.
  `run.py` printed `sha=fb7c8e9798f4+dirty` (dirty = the tracked-file edits).
  **Note:** the modified sources are mtime 17:52–17:53, *after* the 15:50 binary, so the
  uncommitted env-gated change is not in the measured binary. `--env
  GGML_CUDA_FA_SPARSE_QUANT_KV=0` was passed on every arm anyway, as instructed.
- Command shape per arm (default `--pp 2048`, then `--tg 128`):
  `python3 bench/run.py b abs <TAG> $BIN/llama-bench <depth> --tg 128 --reps 1 --dev ROCm0
   --kv q8_0 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0`

Note on the harness summary field: `run.py`'s `parse_lb` takes the **first** matching row in
the log, which is `pp2048` (it runs before `tg128`), so `summary.tsv`'s `value` is the prefill
rate. Both rows are quoted verbatim below from each raw log.

### Rows (raw, verbatim from each `abs-*.log`; value ± sd as printed)

| tag | depth | shape row | t/s ± sd | run.py summary `value` | sclk |
|---|---|---|---|---|---|
| `i14-probe-16k` | 16384 | `pp2048 @ d16384` | 297.69 ± 0.00 | 297.69 (pp row) | sclk 2473/3000MHz |
| `i14-probe-16k` | 16384 | `tg128 @ d16384` | 19.92 ± 0.00 | — | (same run) |
| `i14-probe-64k` | 65536 | `pp2048 @ d65536` | 267.10 ± 0.00 | 267.10 (pp row) | sclk 2834/3000MHz |
| `i14-probe-64k` | 65536 | `tg128 @ d65536` | 17.21 ± 0.00 | — | (same run) |
| `i14-probe-128k` | 131072 | `pp2048 @ d131072` | 233.97 ± 0.00 | 233.97 (pp row) | sclk 2904/3000MHz |
| `i14-probe-128k` | 131072 | `tg128 @ d131072` | 15.65 ± 0.00 | — | (same run) |
| `i14-probe-128k-r2` | 131072 | `pp2048 @ d131072` | 235.76 ± 0.00 | 235.76 (pp row) | sclk 2901/3000MHz |
| `i14-probe-128k-r2` | 131072 | `tg128 @ d131072` | 16.27 ± 0.00 | — | (same run) |

Exit status: all four arms `rc=0` (console logs below). No failure/OOM/guard refusal at 128K.
Busy scan `idle` before each arm and after the last; `tuned-adm active` = `gpu-first` and
`/sys/firmware/acpi/platform_profile` = `performance` before and after.

### Raw log paths

- `/var/home/fine/llama-swap/bench/direct/results/runs/i14-probe-16k/abs-pp2048-tg128@d16384-1.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/i14-probe-64k/abs-pp2048-tg128@d65536-1.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/i14-probe-128k/abs-pp2048-tg128@d131072-1.log`
- `/var/home/fine/llama-swap/bench/direct/results/runs/i14-probe-128k-r2/abs-pp2048-tg128@d131072-1.log`
- Harness console (scratch): `/tmp/opencode/i14-128k/arm16k.console.log`, `arm64k.console.log`,
  `arm128k.console.log`, `arm128k-r2.console.log`

### Worktree drift during the probe (recorded, not acted on)

- At session start the worktree `git status --short` listed 4 modified tracked files
  (`fattn-tile.cu`, `fattn-tile.cuh`, `fattn.cu`, `generate_cu_files.py`) + 8 untracked
  `fattn-tile-instance-q8_0-q8_0-*.cu`.
- After the last arm the same status additionally lists `M tests/test-backend-ops.cpp`
  (not present at start; not touched by the tester, no build run). `HEAD` unchanged
  `fb7c8e9798f4`.
- Measured binary unchanged throughout: `build/bin/llama-bench` mtime
  `2026-12-14T15:50:35`, sha256
  `6b6a075b246160447b02084d4f197e3043ff771c5221ea37c610079bfcf261ca`; `run.py` printed
  `sha=fb7c8e9798f4+dirty` on all four rows. The added `test-backend-ops.cpp` edit was
  never compiled into it.
- Bench repo (`/var/home/fine/gitclones/llama-cpp-860M`) `HEAD` advanced to `e47907cbc`
  (AGENTS.md commit by another session) during the probe; tester made **no commits**. The
  only tester change is this append to
  `bench/results/TUNING-EVIDENCE-iter14-step0.md`.
