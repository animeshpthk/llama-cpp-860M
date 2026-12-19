# Muse Glimmer 1.5 runtime depth profile — 2026-12-19

Status: **depth profile measured at d0/d16K/d64K for prefill and decode; d256K/d384K
are labelled projections from the measured linear global-attention slope, not
measurements.** No source/config change. Follows the ISA audit
`MUSE-ISA-2026-12-19.md`; raw runs under
`$BENCH_ROOT/results/runs/muse-prof-*` (`/var/home/fine/llama-swap/bench/direct/results/runs/`).

## Method

- Baseline source `/var/home/fine/gitclones/igpu-build` HEAD `d830ee1d3`
  (upstream `075e6c75d9` + 6 patches), build13526, binary
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench`
  sha256 `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`.
  `run.py` recorded bin sha `e4173235558c` (bench repo HEAD at measurement).
- Model `/var/home/fine/gitclones/llama.cpp/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  (15,686,273,120 B; 418 Q4_K + 313 F32, no Q6_K; 52 layers = 13 global D128
  GQA16 + 39 SWA-2048), `q8_0/q8_0` KV, gpu-first TuneD profile, ROCm0.
- All runs through `bench/run.py p` by the `tester` subagent only, `--ub 512
  --batch 2048 -r 3`, env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`. `-r 3`
  gives warmup + 3 timed batches; the last three marker bins are the timed
  set. Marker is `softcap_f32` (observed once per 2048-token prefill batch and
  once per decode token; note `--tokens 2048` makes the printed n_kv labels
  start at 2048, so fill bins are 2048-token decoded chunks and timed bins at
  d16K/d64K sit at depth D with n_kv up to D+2048). No `op_tanh` kernel
  appears in the trace; the graph emits `softcap_f32`.
- Commands (tags `muse-prof-d0`, `muse-prof-d16k`, `muse-prof-d64k`; decode
  `muse-prof-tg-d0`, `muse-prof-tg-d16k`, `muse-prof-tg-d64k`):

```
bench/run.py p muse-prof-d16k .../llama-bench 16384 \
  --model .../Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --pp 2048 --tg 0 --ub 512 --batch 2048 -r 3 --dev ROCm0 \
  --marker softcap_f32 --tokens 2048 \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1
# d64k also --allow-deep-trace (64K fill ~13 min; wall 924 s prefill, 901 s decode)
# decode traces use --tg 128 --allow-deep-trace (d0/d16K no deep flag)
```

Trace wall/kernel totals: d0 prefill 99 s / 4 bins; d16K 277 s / 12 bins
(warmup + 8 fill + 3 timed); d64K 924 s / 36 bins (warmup + 32 fill + 3
timed). Decode traces: d0 97 s, d16K 270 s, d64K 901 s, each keeping the last
128 decode bins. `muse-prof-explore-d0` (r1, `--no-bins`, 55.6 s) was the
marker inventory run only. Clocks: prefill d0 2671/3000, d16K 2889/3000,
d64K 2962/3000 MHz; decode d0 2620/3000, d16K 2870/3000, d64K 2957/3000 MHz.

## Measured results (r3, per 2048-token prefill batch / per decode token)

### Prefill `pp2048`

Trace-log `llama-bench` values: d0 **101.08 ± 0.73 t/s**, d16K **90.13 ±
0.01**, d64K **69.33 ± 0.13**. Timed-bin kernel sums:

| depth | batch ms | matmul ms (%) | flash_attn ms (%) | q8_0→F16 dequant ms (%) | other ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 20,226.3 | 18,154.1 (**89.8%**) | 713.6 (**3.5%**) | 4.01 (0.02%) | 1,354.6 |
| 16K | 22,676.3 | 18,096.7 (**79.8%**) | 3,186.2 (**14.1%**) | 21.94 (0.10%) | 1,371.4 |
| 64K | 29,483.9 | 18,107.5 (**61.4%**) | 9,938.4 (**33.7%**) | 66.19 (0.22%) | 1,371.9 |

Timed d64K top kernels per batch: `mul_mat_q<(ggml_type)12,128,...>` (Q4_K
J128) 18,107.5 ms / 1,644 calls (61.4%); `flash_attn_ext_f16<128,128,8,8,...>`
9,938.4 ms / 208 calls (33.7%); `unary_gated_op_kernel<op_silu>` 430.5 ms
(1.5%); `quantize_mmq_q8_1` 388.6 ms (1.3%); `rms_norm` variants ~0.32 s;
`dequantize_block_q8_0_f16` 66.2 ms (0.22%); `mul_mat_vec_q<Q4_K,1,false...>`
(output head on 4 tokens?) 10.9 ms. Matmul, quantize_mmq, norms, silu and
output are flat across depth; all growth is `flash_attn_ext_f16`.

#### Global vs SWA split inside `flash_attn_ext_f16`

Each ubatch has 52 attention calls: 39 SWA layers and 13 global layers. Per
2048-token batch (4 ubatches) that is 156 SWA calls + 52 global calls.

| depth | SWA calls (mean) | SWA sum ms | global calls (mean) | global sum ms | dequant SWA calls / sum | dequant global calls / sum |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 208 calls total; all layers see small KV | 713.6 total | — | — | 416 calls total | 4.01 total |
| 16K | 156 (6.05 ms) | 943.8 | 52 (43.12 ms) | **2,242.4** | 312 / 6.6 ms | 104 / 15.4 ms |
| 64K | 156 (6.07 ms) | 946.5 | 52 (172.92 ms) | **8,991.9** | 312 / 6.59 ms | 104 / 59.6 ms |

- The 39 SWA layers are **flat at ~0.95 s/batch** once the 2048-token window
  is full (cache size 2560 cells). The 13 global layers are linear in depth:
  mean global call **43.12 → 172.92 ms for 4× n_kv (4.01×)**, so 2.24 s →
  8.99 s/batch from d16K to d64K.
- Whole-cache q8_0→F16 conversion (`dequantize_block_q8_0_f16<false,false>`)
  is present for all 52 layers (K and V = 416 calls/batch) but is **0.22% of
  prefill at d64K** (66 ms vs 29.5 s), and 0.67% of attention time. Even at
  deep context the conversion/geometry highlighted in the ISA audit is
  second-order; the dominant prefill cost is the spilled
  `flash_attn_ext_f16<128,128,8,8>` kernel's linear work on 13 global layers.

### Decode `tg128`

Trace-log `llama-bench` values: d0 **5.34 ± 0.03 t/s**, d16K **5.25 ± 0.01**,
d64K **5.00 ± 0.00**. Kernel sums per token (last 128 marker bins):

| depth | kernel ms/tok | matvec ms (%) | flash_attn ms (%) | other ms |
|---:|---:|---:|---:|---:|
| 0 | 182.55 | 179.33 (**98.2%**) | 0.731 (0.4%) | 2.49 |
| 16K | 186.87 | 179.41 (**96.0%**) | 4.857 (2.6%) | 2.60 |
| 64K | 196.46 | 179.40 (**91.3%**) | 14.374 (7.3%) | 2.69 |

Matvec breakdown (stable at every depth):
- `mul_mat_vec_q<Q4_K,1,true,false,false>` (fused gate/up path): 52 calls/tok,
  mean **1,777.9 µs**, **92.45 ms/tok (50.7% at d0)**.
- `mul_mat_vec_q<Q4_K,1,false,false,false>`: 313 calls/tok, mean **277.8 µs**,
  **86.94 ms/tok (47.6% at d0)**; 6 projections ×52 layers + LM head.
- No `mul_mat_vec_q_kq_wide`/MMVQ-FQ kernel appears: the `MMVQ_FQ=2` gate
  declines Muse's Q4_K geometry as predicted by `MUSE-ISA-2026-12-19.md`.
- Separate `quantize_q8_1<float>` is 105 calls/tok ×3.69 µs = **0.388 ms/tok
  (0.2%)**; norms/rope/fwht/quantize all-in other ≈2.69 ms/tok (1.3%).
- Active bytes/token from the GGUF header: layer Q4_K 14.1602 GB + output head
  0.7565 GB + token row 3.7 KB = **14.9167 GB/token**. At 179.4 ms/tok
  matvec that is **83.2 GB/s effective** (vs practical DRAM ~94–102 GB/s),
  so decode is memory-bandwidth bound; the 0.2% activation-quantize launch
  and register-spill hypotheses are not material.

#### Decode attention split (selected `flash_attn_tile<128,128,1,8,Q8_0,Q8_0>`)

| depth | tile total ms/tok | SWA 39 calls mean / sum | global 13 calls mean / sum | combine ms/tok |
|---:|---:|---:|---:|---:|
| 0 | 0.614 | 52 calls mean 11.8 µs | (same kernel; all KV ≤2K) | 0.118 |
| 16K | 4.714 | 40.81 µs / **1.592** | 240.2 µs / **3.123** | 0.143 |
| 64K | 14.230 | 41.08 µs / **1.602** | 971.4 µs / **12.628** | 0.145 |

Global decode attention grows 4.04× from d16K to d64K (linear in n_kv), SWA
is flat at 1.60 ms/tok. At d64K decode still spends **91.3% in the Q4_K
matvec**, 7.3% in attention (of which 88% is the 13 global layers), 0.2% in
`quantize_q8_1`, and 1.3% elsewhere.

## Depth projection to d256K/d384K (not measured)

Fitting the measured timed prefill point pair d16K→d64K
(`flash_ms = 935.5 + 0.13737 * depth_tokens`; d0 is below the saturated
SWA/linear region because its KV is tiny), and holding non-flash at
~19.52 s/batch:

| depth | projected flash ms/batch | projected total ms | projected pp t/s | flash share |
|---:|---:|---:|---:|---:|
| 16K (measured) | 3,186 | 22,676 | 90.1 | 14.1% |
| 64K (measured) | 9,938 | 29,484 | 69.3 | 33.7% |
| 256K (projected) | ~36,950 | ~56,470 | ~36.3 | ~65.4% |
| 384K (projected) | ~54,950 | ~74,470 | ~27.5 | ~73.8% |

Decode projection: global tile time scales linearly from 240.2 µs/call at
d16K and 971.4 µs/call at d64K (~0.193 µs per depth token per call), while
matvec 179.4 ms, SWA 1.60 ms, other 2.69 ms and ~3.5 ms wall overhead stay
flat: projected no-draft decode kernel time ~233.6 ms/tok and wall ~237.1
ms/tok (~4.2 t/s) at 256K, and kernel ~258.2 ms/tok and wall ~261.7 ms/tok
(~3.8 t/s) at 384K. These are model projections, not measurements; a full
256K/384K trace requires a ~85/~156 min depth fill at the measured per-batch
scaling, and should be run only if a deep change is being gated (or use
`run.py b abs` with the same fill, not a scratch script).

## Verdict / next action

- **Where time goes:** prefill is weight-matmul-bound shallow (89.8% MMQ at
  d0) and crosses to global full-attention-bound with depth (33.7% at d64K;
  projected ~65–74% at 256K–384K). The 39 SWA layers are flat ~0.95 s/batch;
  the 13 global layers drive the entire depth slope. Decode is flat-Q4_K
  matvec bandwidth bound (179.4 ms/tok, ~83 GB/s effective, 98.2%→91.3% at
  d0→d64K); only decode attention grows (global tile 3.12→12.63 ms/tok from
  16K→64K), and it is still ≤7.3% at64K.
- **ISA candidate ranking refined:** at d64K, q8_0→F16 conversion is only
  0.22% of prefill and `quantize_q8_1` is 0.2% of decode, so **do not** spend
  an iteration on conversion or MMVQ-FQ alone. The only material depth lever
  is the prefill global-attention WMMA kernel (`flash_attn_ext_f16<128,128,8,8>`
  with 72 VGPR + 19 SGPR spills, 292 B private per the ISA audit) — and it
  only matters e2e at deep prompts (≈0.9 ms/token batch growth per 1K depth);
  shallow prefill remains ~90% Q4_K MMQ (`q4-mulmat-ubatch` is the shallow
  lever). Any prefill-attention change needs planner/prior-art + Stage-0 +
  real trace/e2e at both shallow and deep depth + exact KLD/PPL.
- **Deep (256K/384K) measurements** remain projected here (~1.4–2.6 h single
  depth fill at measured slope). Treat 384K production decode/wall only as
  an expectation (~3.8 t/s no-draft baseline; DFlash/MTP draft benefit is
  separate, `muse-profile-dflash`), not as measured baseline.
- **No source or patch change** from this profile. Raw artifacts:
  `$BENCH_ROOT/results/runs/{muse-prof-explore-d0,muse-prof-d0,muse-prof-d16k,
  muse-prof-d64k,muse-prof-tg-d0,muse-prof-tg-d16k,muse-prof-tg-d64k}/`
  (summary.tsv, trace CSV/TXT/log; sizeable CSVs; host log copies
  `/tmp/opencode/muse-prof-*.log`).
