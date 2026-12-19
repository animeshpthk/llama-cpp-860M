# Nanbeige decode ceiling and KV fallback — diagnostic (2026-12-19)

Status: **diagnostic complete** (baseline `98ab422e0`, no code changes).
Question: what bounds Nanbeige decode at d0/16K/64K, and is the mixed
q8_0/q5_1 whole-cache F16 fallback material? Raw runs:
`$BENCH_ROOT/results/runs/diag-nanbeige-*`; scratch:
`/tmp/opencode/diag-tester/` (`bins-decode-*.txt`,
`decode-analysis-summary.txt`). All runs via `bench/run.py` by the tester only,
`gpu-first`, fixed env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, baseline
SHAs from `bench/HANDOFF.md`.

## Model weight traffic: looped layers double active bytes

Nanbeige has 22 physical blocks looped twice = 44 logical layers. This doubles
weight reads per token relative to the file size:

| tensor group | unique bytes | reads/token | active GB/token |
|---|---:|---:|---:|
| Q6_K block weights (132 tensors, 22 blocks) | 2.411 GB | x2 (loop) | **4.823** |
| Q8_0 block weights (22 block tensors) | 0.222 GB | x2 (loop) | **0.445** |
| Q8_0 output logits head | 0.542 GB | x1 | **0.542** |
| Q8_0 token_embd | 0.542 GB | row only | ~0 |
| **total active** | | | **~5.810 GB/token** |

File size is 3.72 GB (3.46 GiB), but decode reads ~5.81 GB/token; the
difference is mostly the twice-executed 22-layer weight stack.

## Decode scaling and GTT (`tg128`, reps=3)

| KV | d0 t/s | d16K t/s | d64K t/s | GTT peak d16K / d64K |
|---|---:|---:|---:|---|---|
| q8_0/q5_1 | 15.04 | 1.68 | 0.38 | 5.35 / 9.23 GiB |
| q8_0/q8_0 | 15.21 | 7.39 | 1.75 | 5.50 / 10.13 GiB |
| f16/f16 | 15.44 | 4.09 | — | 6.79 GiB / — |

Mixed/control throughput ratio: **0.989 d0, 0.227 d16K, 0.217 d64K**.

## d0 decode-only trace — q8_0/q8_0, 63.80 ms/token

Method: `run.py p --no-bins`, then offline per-token split with
`trace_bins.py --marker k_bin_bcast --decode --steps 128` and the last 128
complete marker-to-marker intervals (no fill kernels in decode).

| kernel class | ms/tok | % | effective BW |
|---|---:|---:|---:|
| Q6_K matvec (`mul_mat_vec_q`, 14 variants) | 50.89 | **79.76 %** | 4.823 GB / 50.89 ms = **94.8 GB/s** |
| Q8_0 matvec | 10.45 | 16.38 % | 0.987 GB / 10.45 ms = **94.4 GB/s** |
| q8_0 attention (`flash_attn_ext_vec`) | 1.27 | 1.99 % | — |
| elemwise/norm/rope/misc | 1.17 | 1.83 % | — |
| **total kernel time** | **63.80** | 100 % | 5.810 GB / 63.80 ms = **91.1 GB/s** |

Measured practical DRAM roof is **102 GB/s**; measured Q6_K matvec roof is
**94 GB/s** (`bench/docs/ROOFLINE.md`). The d0 per-token time is therefore
**at the memory roof**, not a matvec kernel deficiency. The b `abs` wall rate
(15.21 t/s = 65.75 ms/tok) corresponds to ~88.4 GB/s including launch/wall
overhead. E4B comparison is not apples-to-apples: E4B's Q4_K_XL active bytes
and CPU-offloaded per-layer embeddings differ, and Nanbeige's loop doubles its
active weight traffic. Reducing d0 decode time requires reducing active bytes
or loop executions, not retuning the matvec kernels.

## d16K decode-only traces — fallback is material and GQA6 attention is inefficient

| kernel class | q8_0/q8_0 | q8_0/q5_1 |
|---|---:|---:|
| total ms/token | **129.38** (7.39 t/s) | **568.56** (1.68 t/s) |
| `flash_attn_ext_vec` | 63.92 (49.4 %, Q8_0/Q8_0 types) | 410.57 (72.2 %, **F16/F16 types**) |
| matvec total | 63.35 (49.0 %) | 62.22 (10.9 %) |
| `dequantize_block<32,2,q5_1>` | 0 | 68.94 (12.1 %) |
| `dequantize_block_q8_0_f16` | 0 | 24.51 (4.3 %) |
| other/attention combine/elemwise | ~2.1 | ~2.5 |

- **Mixed q8_0/q5_1 fallback:** no compiled q8_0-q5_1 vec template, so decode
  dequantizes the whole cache to F16 per layer per token (44 calls of each
  conversion kernel = **93.45 ms/tok, 16.4 %**) and then runs the much slower
  F16/F16 vec kernel (**410.57 ms/tok**, 6.42× the native Q8_0/Q8_0 vec
  kernel). Total mixed decode is **4.39× slower at 16K** than q8_0/q8_0, and
  **4.6× slower at 64K** (0.38 vs 1.75 t/s). Conversion and slow attention are
  both real and material. `convert_unary_cont_vec4` / Q6_K prefill kernels are
  absent from decode intervals.
- **Native q8_0/q8_0 at 16K:** matvec time (63.35 ms) equals the active-weight
  memory roof (~5.81 GB at ~92 GB/s). `flash_attn_ext_vec<128,1,Q8_0,Q8_0>`
  takes **63.92 ms/tok = 49.4 %**, although one-read q8_0 KV at 16K is only
  **1.57 GB/token** (~16.7 ms at 94 GB/s). The kernel is therefore ~4× above
  its single-read traffic floor, consistent with GQA6 rereading KV across
  query heads (RDNA3.5 sparse-tile cutoff is GQA>=8; Nanbeige is GQA6 and stays
  on the vec path). Fixing that sharing/kernel inefficiency could move 16K
  decode toward ~12 t/s (80 ms/tok) and 64K from 1.75 toward ~8 t/s.
- **F16/F16 control at 16K:** uses `flash_attn_tile` for 181.03 ms/tok (74.4 %)
  and is slower (4.09 t/s) than q8_0/q8_0 despite being natively supported;
  not a solution.

## Verdict / next moves

1. **Short-context decode ceiling is memory-bandwidth bound at the active-byte
   level** (~5.81 GB/token, looped twice; Q6_K and Q8_0 matvec both at
   94-95 GB/s vs 94/102 GB/s roofs). No matvec kernel headroom exists;
   lower-bit weights are blocked by owner decision, and loop architecture is
   model-defined.
2. **Mixed q8_0/q5_1 is not usable at depth.** For production, switching KV to
   q8_0/q8_0 is an immediate ~4.4-4.6× decode-floor fix at 16K/64K, at the cost
   of ~0.14 GiB GTT at 16K / ~0.9 GiB at 64K (5.50 vs 5.35, 10.13 vs 9.23 GiB
   peak). Native q5_1 FA support would recover q5_1 config toward q8_0/q8_0
   performance (only ~17 % KV byte savings), not beyond it.
3. **Real long-context floor lever:** the GQA6 Q8_0 decode attention vec kernel
   (`flash_attn_ext_vec<128,1,Q8_0,Q8_0>`) at 49 % of 16K decode and ~4× its
   traffic floor. Next planner target: prior-art + generic Stage-0 probe of
   GQA-sharing/tile decode path for D128 GQA6 q8_0/q8_0 (existing
   `GGML_CUDA_FA_TILE_DECODE` threshold is GQA>=8; test generic mechanics, not
   model constants). Re-evaluate after that; do not spend another iteration on
   Q6_K matvec or blanket MMQ thresholds.
