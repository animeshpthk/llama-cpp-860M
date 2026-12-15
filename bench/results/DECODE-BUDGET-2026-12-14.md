# Where does a Qwen4 decode token go at 16K?

**Question.** For HIP decode on this APU, which kernel family holds the time, so
the next decode iteration attacks the right one. Supersedes the "decode residual
is the vector-kernel gap" hand-wave in `CHECKLIST.md` §3 with a measured split.

## Method

- Trace: `BENCH_ROOT/results/runs/iter10-dec-off/trace-tg128@d16384_kernel_trace.csv`
  (Qwen4-35B-A3B IQ4_XS, q8_0 KV, `run.py p iter10-dec-off BIN 16384 --tg 128`,
  binary `14c8f565c` + the (then) stage-A port; gate off, so behaviour is the
  shipped series).
- Bins: inter-dispatch gaps > 100 µs cut single-token bins (the harness bucketer
  needs indexer calls and works for Qwen4, but gap cutting is the same code path
  used for the non-indexer models). 344 bins total, 122 of one size = the decode
  tokens; the last 64 were used.
- Per-call times from one trace drift ~10–20 %; the **launch counts are exact**.

## Result, per decode token at 16K (45.0 ms/token, 2204 kernels)

| family | ms/token | share | launches/token |
|---|---:|---:|---:|
| `mul_mat_vec_q` / `mul_mat_vec_f` (MMVQ) | 37.1 | **82.5 %** | **~555** |
| quantize (`q8_1`, `mmq`) | 2.8 | 6.1 % | 453 |
| attention (`flash_attn_tile` + indexer) | 0.8 | 1.7 % | 20 |
| GDN / norms / router / rope / copies | 1.4 | 3.2 % | — |

Top single kernels: `mul_mat_vec_q<type 8>` 222 calls @ 47.9 µs (10.6 ms),
`<type 14>` 81 @ 101.7 (8.2), `<type 13>` 30 @ 223.4 (6.7), `<type 23>` 40 @ 99.1
(4.0), `<type 12>` 40 @ 96.9 (3.9), plus two `mul_mat_vec_f` variants (22 + 80
calls, 2.6 ms). `222 × 128 = 28 416`, i.e. the `28 420` type-8 launches in
CHECKLIST §3a.

## Scaling with depth (published rows, `tg128`)

8K 20.33 t/s = 49.2 ms · 16K 20.03 = 49.9 · 64K 18.32 = 54.6.

The wall is ~constant with depth; the 8K→64K delta is ~5.4 ms total, which bounds
attention + KV traffic there (≈10 % of the token, ~2 % at 16K). **Decode is not
attention-bound on this model**; sparse attention is already the decode kernel
(7th patch, `GGML_CUDA_FA_TILE_DECODE`), so its remaining levers (`n_kv_max`,
`V_cols_per_iter`, the whole-cache f16 conversion) are single-digit.

## Consequence for the iteration ranking

Decode's headroom is in the **launch count of single-row matvecs**: ~555 launches
per token at 48–223 µs each, where 1-row work of that size should not cost that
much. CHECKLIST §3a (`_fq` split, −111 launches/token), §3b (grouped
single-column matvecs sharing one activation read) and §3c (routed-expert fusion)
are the levers; §3f/§3e are fallbacks. If even half of each call is fixed cost,
that is 4–11 % at 16K and more at 64K — an order above what prefill norm folding
(3.3 % total trace share) can return.

Caveat: the ms split is structure from one trace; a per-call cost can be genuine
bandwidth rather than launch overhead. The plans must check bytes/call against
the 89 GB/s ceiling before promising a win.

Outcomes of the work this fed: `HISTORY.md` iter11 and iter12 entries.

## Correction after E1/E2/E4 (2026-12-14, same day)

The "42 % of DRAM / latency-bound" reading above was derived from a
bytes-per-token estimate (3B active at 4.5 bpw). Op-level measurement refutes
it, and the plan that follows from the corrected numbers is different.

**E2 — `test-backend-ops perf -o MUL_MAT`, ROCm0, m=4096 k=14336** (shape chosen
because the enumerator has no m=2048/k=2048 case; `run.py op` for every row):

| type_a | n=1 | implied GB/s | n=8 | n=512 |
|---|---:|---:|---:|---:|
| iq4_xs | 330.25 µs | **~100** | 790.20 µs / 1.19 TFLOPS | 10 422.85 µs / **5.77 TFLOPS** |
| q4_K | 366.9 / 361.7 µs (two rows, cannot select) | ~92 | 588.6 / 567.3 µs | — |
| q5_K | 444.40 µs | 91 | 665.72 µs / 1.41 TFLOPS | — |
| q6_K | 509.21 µs | 94 | 783.72 µs / 1.20 TFLOPS | — |
| q8_0 | 670.55 µs | 88 | 778.98 µs / 1.21 TFLOPS | — |
| f16 | 1448.81 µs | 81 | 1312.43 µs / 0.72 TFLOPS | — |

So **the decode matvec is already at the memory ceiling** (88–100 of 102 GB/s
measured, 128 theoretical). Decode cannot be won with bandwidth; the remaining
items are the launch gap (`_fq`, 1.7 ms/token ≈ 3.5 %) and KV/attention
(~10 % at 64K). The earlier "latency-bound at 42 %" claim is withdrawn.

**The prefill gap is tile size, not reuse.** The same kernel goes from 1.19
TFLOPS at n=8 to 5.77 TFLOPS at n=512, and Qwen4's MoE (`512 × top-8 / 256`
experts) sits at **16 rows per expert**, i.e. the n=8–16 regime. Note 5.77
TFLOPS is 2.3× the fp32 ALU peak, so the WMMA path is doing its job.

**E1 — ubatch sweep, `pp2048@d16384`, `-r 5`:** 304.73 and 294.72 (two `-ub 512`
controls, 3.3 % drift), **227.43 at `-ub 1024`**, **241.54 at `-ub 2048`**;
decode 20.03 at 512 vs 20.15 at 2048. More rows per weight read is **21–25 %
worse**, so the weight-reuse hypothesis is dead and something ub-sensitive
dominates above 512.

**E4 — WMMA on vs off** (`GGML_HIP_NO_MMQ_WMMA`, same source): 64K `pp2048`
266.96 / 265.41 (on) vs 275.38 / 266.42 (off); `tg128@16K` 20.29 / 20.91 vs
20.25 / 20.36. A wash. Do not disable. The 16K rounds are discarded: a container
restart killed one arm and clocks fell to 2068 MHz (sd 22.76 t/s on the off arm).

Next discriminator: a per-kernel trace at `-ub 512` vs `-ub 1024` to see what
eats the MoE tile gain. See CHECKLIST §0.

## The engram (PLE n-gram table): disk footprint and cache hit rate, nothing else

`per_layer_token_embd.weight` is `[128, 160 003 584]`, **Q8_0, 20.27 GiB** — 52 %
of the 39.31 GiB file and 96 % of all Q8_0 bytes (the other 302 Q8_0 tensors are
0.82 GiB together). It is the PLE table: `ple.ngram_size 3`,
`heads_per_ngram 8`, 16 heads × 10 M rows × 128 values.

**It is not resident RAM.** With `-lm mmap` and `-ot per_layer_token_embd=CPU`,
llama.cpp keeps the tensor file-backed and demand-pages it; `llama-model-loader`
warns that this combination is slower than `--load-mode none`
(`llama-model-loader.cpp:1399`). The 20.27 GiB is disk plus page cache, not an
anonymous allocation (this contradicts the "anonymous CPU buffer" wording in
AGENTS.md — verify with one RSS measurement before either claim is kept).

| per decode token | Q8_0 (now) | Q4_K | bf16 |
|---|---:|---:|---:|
| bytes read (~65 rows × 128 values) | 8.8 KB | 4.7 KB | 16.6 KB |
| at 20 tok/s | 176 KB/s | 94 KB/s | 332 KB/s |
| on-disk footprint | 20.27 GiB | ~10.7 GiB | ~38 GiB |

So even bf16 is ~0.03 % of any NVMe's bandwidth: **throughput never binds here.**
What the format changes is footprint and therefore the page-cache hit rate.

**Correction (2026-12-16).** This document originally attributed
`k_get_rows` (0.86 ms) + `dequantize_block_q8_0_f16` (1.07 ms) ≈ 1.9 ms/token
(4.3 % at 16K) to the PLE engram. That attribution was wrong: the iter14 decode
trace and call-chain attribution assign the 20 `k_get_rows` calls/token to the
QSA indexer's K gather (`TUNING-EVIDENCE-iter16.md`, A1b) and the 20
`dequantize_block_q8_0_f16` calls/token to the sparse tile's listed rows
(`TUNING-PLAN-iter14.md`, A1); no kernel name in the trace identifies the PLE
reader. **Do not quote the 1.9 ms/token / 4.3 % engram figure.**

Consequences:

- The engram's decode cost is not separately identified in the kernel trace; the
  4.3 % figure was the indexer K gather plus sparse-tile listed-row conversion.
- **bf16 is affordable** (0.03 % of disk bandwidth) — it is a quality upgrade with
  a disk-footprint cost, not a speed trade.
- Re-quantizing it does **not** buy PPL/ubatch headroom; the `-ub 512` rule rests
  on the original OOM evidence, not on this tensor.
- Speed, if ever wanted, comes from caching hot n-gram rows close to the GPU, not
  from fewer bits.
