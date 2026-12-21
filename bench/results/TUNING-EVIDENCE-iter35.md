# TUNING-EVIDENCE — iter35 (Stage-1 calibration record + Stage-3 tester matrix, raw)

Raw evidence only; no verdict or interpretation.

## Pre / post checks

Pre (`2026-12-20T20:29:17+0530`):
- `pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"` -> empty (rc 1); no `ninja|cc1plus|hipcc|llama-quantize|xz|zstd`.
- `tuned-adm active` -> `Current active profile: gpu-first`; `/sys/firmware/acpi/platform_profile` -> `performance`.
- `BENCH_ALLOW_BUSY` unset.
- GPU owner: tester subagent alone; all Stage-3 runs sequential through `bench/run.py` only, `BENCH_ALLOW_BUSY` never set; no repo files edited by tester. Scratch/logs: `/tmp/opencode/iter35-tester/`.

Post (`2026-12-21T00:01:47+0530` / re-checked `00:02:06+0530`):
- same pgrep -> empty (rc 1); no hog processes.
- `tuned-adm active` -> `gpu-first`; platform_profile -> `performance`; `BENCH_ALLOW_BUSY` unset.
- Repo status (`git status --porcelain`): 4 pre-existing entries only (`M CHECKLIST.md`, `M bench/checklist.json`, `?? bench/results/TUNING-PLAN-iter35.md`, `?? bench/results/TUNING-VERDICT-iter35.md`); repo HEAD `0486a007a2eb`.

## Binary / library SHAs (pre and post identical)

```
757dc6fb54d22f28cd62ada466e088fef855c10bdeaf073976fe7073a0ca06d1  /tmp/opencode/iter35-dist/bin/llama-bench
370e4166bdc581a214ea2ddd450082eb313ab5428ce2368b217fc94c9fffe437  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0 (and .so)
cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb  /tmp/opencode/iter35-dist/bin/llama-perplexity
1e8a8cc8483119412b691969898ba9904050209bfe19fea173d3f5d507d6fab5  /tmp/opencode/iter35-dist/bin/test-backend-ops
cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench
1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/libggml-hip.so.1.3.0
```

Gemma model present: `/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` (4,215,775,776 bytes). Qwen default `BENCH_MODEL` from `.env` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`).

Common env arms on gate arms: `--env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>`. All raw dirs under `R=/var/home/fine/llama-swap/bench/direct/results/runs/<TAG>/`; exact argv for every Stage-3 run is recorded in `/tmp/opencode/iter35-tester/<stage>.log`. `run.py` supplies the canonical llama-bench/ppl flags and `MemoryMax=27G` scope guard (`MemorySwapMax=0`).

---

## Stage-1 calibration record (earlier session; 5/8 runs, stopped/cross-reference to plan)

Baseline `build-igpu/bin/llama-bench` only (`d830ee1d3` base, SHA above), Gemma E4B q8_0 `tg128 -r 5`; 5/8 runs completed (64K 4 runs 19:26->19:39; 128K r1 19:40->19:48); remaining 3/8 not run per plan/owner amendment. Logs `/tmp/opencode/iter35-logs/iter35-cal-*.log`; raw dirs `R/iter35-cal-gemma-q8-*`. verifier SHA column in Stage-1 `summary.tsv` reads `3c87baf21f10+dirty` (run.py `bin_sha` from bench repo HEAD; binary SHA is `cd6ea43b...` above).

| tag | shape | depth | value t/s | sd | sclk | rc | raw dir / summary row |
|---|---|---:|---:|---:|---|---:|---|
| `iter35-cal-gemma-q8-d64k-r1` | `pp0-tg128@d65536` | 65536 | 20.51 | 0.17 | 2942/3000 MHz | 0 | `R/iter35-cal-gemma-q8-d64k-r1/` (`abs-pp0-tg128@d65536-1.log`, `summary.tsv`, row 19:30:11) |
| `iter35-cal-gemma-q8-d64k-r2` | `pp0-tg128@d65536` | 65536 | 20.63 | 0.25 | 2942/3000 MHz | 0 | `R/iter35-cal-gemma-q8-d64k-r2/` (row 19:33:28) |
| `iter35-cal-gemma-q8-d64k-r2b` | `pp0-tg128@d65536` | 65536 | 20.90 | 0.10 | 2946/3000 MHz | 0 | `R/iter35-cal-gemma-q8-d64k-r2b/` (row 19:36:45) |
| `iter35-cal-gemma-q8-d64k-r1b` | `pp0-tg128@d65536` | 65536 | 21.40 | 0.11 | 2938/3000 MHz | 0 | `R/iter35-cal-gemma-q8-d64k-r1b/` (row 19:39:59) |
| `iter35-cal-gemma-q8-d128k-r1` | `pp0-tg128@d131072` | 131072 | 16.65 | 0.12 | 2974/3000 MHz | 0 | `R/iter35-cal-gemma-q8-d128k-r1/` (row 19:48:55) |

Raw `summary.tsv` rows (verbatim):
```
2026-12-20T19:30:11+0530	iter35-cal-gemma-q8-d64k-r1	abs	pp0-tg128@d65536	ROCm0	5	20.51	0.17	llama-bench	3c87baf21f10+dirty	sclk 2942/3000MHz	
2026-12-20T19:33:28+0530	iter35-cal-gemma-q8-d64k-r2	abs	pp0-tg128@d65536	ROCm0	5	20.63	0.25	llama-bench	3c87baf21f10+dirty	sclk 2942/3000MHz	
2026-12-20T19:36:45+0530	iter35-cal-gemma-q8-d64k-r2b	abs	pp0-tg128@d65536	ROCm0	5	20.90	0.10	llama-bench	3c87baf21f10+dirty	sclk 2946/3000MHz	
2026-12-20T19:39:59+0530	iter35-cal-gemma-q8-d64k-r1b	abs	pp0-tg128@d65536	ROCm0	5	21.40	0.11	llama-bench	3c87baf21f10+dirty	sclk 2938/3000MHz	
2026-12-20T19:48:55+0530	iter35-cal-gemma-q8-d128k-r1	abs	pp0-tg128@d131072	ROCm0	5	16.65	0.12	llama-bench	3c87baf21f10+dirty	sclk 2974/3000MHz	
```

---

## Stage-3 tester matrix (2026-12-20T20:29:17+0530 -> 2026-12-21T00:02:06+0530)

### 1. Traces / correctness

#### `iter35-trace16-g0` / `iter35-trace16-g1` (rc=0)

Command pattern (stages `trace`, `/tmp/opencode/iter35-tester/trace.log`):
```
./bench/run.py p <tag> /tmp/opencode/iter35-dist/bin/llama-bench 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

| tag | rc | elapsed | sclk | raw |
|---|---:|---:|---|---|
| `iter35-trace16-g0` | 0 | 95.1 s | 2352/3000 MHz | `R/iter35-trace16-g0/` (`trace-tg128@d16384.txt`, `trace-tg128@d16384_kernel_trace.csv`, `trace-tg128@d16384.log`, `sys-trace-tg128@d16384.json`, `summary.tsv`) |
| `iter35-trace16-g1` | 0 | 84.3 s | 2508/3000 MHz | `R/iter35-trace16-g1/` (same files) |

Trace bins summary (`trace-tg128@d16384.txt`):
- g0: bins 161 total, keeping 128 (last 128); 128 decode bins median **40.2 ms/bin**; TOTAL 243277 kernels / 5254.6 ms; by class: matmul=4368.6 ms, elemwise=378.5 ms, gdn=208.7 ms, other=134.3 ms, flash_attn=102.1 ms, top-k=37.9 ms, indexer=24.5 ms. Kept-bin rows: `dequantize_block_q8_0_f16<true, true>` 2560 calls, mean 51.0 us, total 130.6 ms (2.5%); `flash_attn_tile<256, 256, 1, 8, false, fals...` 1280 calls, mean 72.1 us, total 92.3 ms (1.8%).
- g1: bins 161 total, keeping 128; decode bins median **38.7 ms/bin**; TOTAL 240717 kernels / 5057.6 ms; by class: matmul=4334.9 ms, elemwise=247.1 ms, gdn=208.7 ms, other=120.9 ms, flash_attn=84.6 ms, top-k=37.5 ms, indexer=23.8 ms. Kept-bin rows: `flash_attn_tile<256, 256, 1, 8, false, fals...` 1280 calls, mean 58.5 us, total 74.8 ms (1.5%); `dequantize_block_q8_0_f16<true, true>` absent.
- Full kernel-name counts over the entire CSV (all bins, not only kept 128):
  - g0: `dequantize_block_q8_0_f16<true, true>` 2560; `dequantize_block_q8_0_f16<false, false>` 640; `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,false>` 10; `flash_attn_tile<256,256,1,8,false,false,F16,F16,false,true>` 1440; `stream_k_fixup` 0.
  - g1: `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,true>` 1280; `flash_attn_tile<256,256,1,8,false,false,F16,F16,false,true>` 160; `flash_attn_tile<256,256,1,8,false,false,Q8_0,Q8_0,false,false>` 10; `dequantize_block_q8_0_f16<true, true>` 0; `dequantize_block_q8_0_f16<false, false>` 640; `stream_k_fixup` 0.

#### `iter35-op-fa-test-g0` / `iter35-op-fa-test-g1` (rc=0)

Command pattern (`optest.log`):
```
./bench/run.py op <tag> /tmp/opencode/iter35-dist/bin/test-backend-ops FLASH_ATTN_EXT --test --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

| tag | rc | elapsed | result | sclk (summary) | raw/log |
|---|---:|---:|---|---|---|
| `iter35-op-fa-test-g0` | 0 | 161.1 s | **4719/4719 passed**, 3/3 backends | 1396/2131 MHz | `R/iter35-op-fa-test-g0/op-FLASH_ATTN_EXT.log` |
| `iter35-op-fa-test-g1` | 0 | 158.0 s | **4719/4719 passed**, 3/3 backends | 1406/2110 MHz | `R/iter35-op-fa-test-g1/op-FLASH_ATTN_EXT.log` |

New `n_kv_max=2051` cases printed OK in both logs (e.g. g0 lines 6073-6076):
`hsk=256,hsv=256,nh=2,nr23=[8,1],kv=16384,nb=1,...q8_0/q8_0...n_kv_max=2051`; `kv=8192,nb=1`; `kv=16384,nb=4`; `kv=16384,nb=1 F16/F16`.

#### `iter35-op-q8-sparse-g0` / `iter35-op-q8-sparse-g1` (rc=0)

```
./bench/run.py op <tag> /tmp/opencode/iter35-dist/bin/test-backend-ops FLASH_ATTN_EXT --test --dev ROCm0 --case n_kv_max=2051 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

| tag | rc | elapsed | result | sclk | log |
|---|---:|---:|---|---|---|
| `iter35-op-q8-sparse-g0` | 0 | 3.0 s | 4/4 passed | 695/895 MHz | `R/iter35-op-q8-sparse-g0/op-FLASH_ATTN_EXT-n_kv_max_2051.log` |
| `iter35-op-q8-sparse-g1` | 0 | 3.0 s | 4/4 passed | 765/910 MHz | `R/iter35-op-q8-sparse-g1/op-FLASH_ATTN_EXT-n_kv_max_2051.log` |

Reviewer-suggested `(128,128,1,4)` sparse coverage: **not selectable** — source `tests/test-backend-ops/attention.cpp` has no head128/GQA4 (`nh=1,nr23={4,1}`) case with `n_kv_max>0`; only F16 dense cases at lines 1984 and 2085. Not run.

---

### 2. Exactness

#### `iter35-ppl-decode-g0` / `iter35-ppl-decode-g1` — failed rc=2 (child killed rc=-9, kernel OOM)

```
./bench/run.py ppl <tag> /tmp/opencode/iter35-dist/bin/llama-perplexity --ctx 12288 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

| tag | rc | elapsed | last log line | log |
|---|---:|---:|---|---|
| `iter35-ppl-decode-g0` | 2 (child -9) | 513.5 s | `perplexity: calculating perplexity over 1 chunks, n_ctx=12288, batch_size=2048, n_seq=1` | `R/iter35-ppl-decode-g0/ppl-ctx12288-ub1-chunks1.log` (3953 B, 38 lines; no summary.tsv) |
| `iter35-ppl-decode-g1` | 2 (child -9) | 436.0 s | same | `R/iter35-ppl-decode-g1/ppl-ctx12288-ub1-chunks1.log` (3953 B, 38 lines; no summary.tsv) |

Both killed by kernel OOM killer; `journalctl` records `run-p3959208-i20651981.scope: Failed with result 'oom-kill'` at `20:52:00` (gate0) and `run-p4005136-i20761926.scope: Failed with result 'oom-kill'` at `20:59:16` (gate1); session.slice services including `llama-swap.service`, `dbus-broker`, `pipewire`, `xdg-*`, etc. also killed/restarted. Logs preserve 38 lines each (identical apart from tokenization timing line: g0 `415.248 ms`, g1 `346.815 ms`). No retry or workaround performed.

#### `iter35-kld-null-g0` / `iter35-kld-null-g1` (rc=0)

```
./bench/run.py k <tag> /tmp/opencode/iter35-dist/bin/llama-perplexity /tmp/opencode/iter35-dist/bin/llama-perplexity --ctx 512 --chunks 4 --kv q8_0 --dev ROCm0 --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=0 --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=<0 for g0 | 1 for g1>
```

| tag | rc | elapsed | Mean KLD | Max KLD | 99.9% | Median | Same top p | Mean PPL(Q)/(base) | log/raw |
|---|---:|---:|---|---|---|---|---|---|---|
| `iter35-kld-null-g0` | 0 | 64.6 s | -0.000009 ± 0.000000 | 0.000001 | 0.000000 | -0.000008 | 100.000 ± 0.000 % | 5.950622±0.473494 / 5.950698±0.473502 | `R/iter35-kld-null-g0/kld-base.log`, `kld-test.log`; base logits `results/kld-base-iter35-kld-null-g0.kld` 506,589,172 B |
| `iter35-kld-null-g1` | 0 | 62.2 s | -0.000009 ± 0.000000 | 0.000001 | 0.000000 | -0.000008 | 100.000 ± 0.000 % | same | `R/iter35-kld-null-g1/kld-base.log`, `kld-test.log`; logits 506,589,172 B |

Raw `summary.tsv` rows:
```
2026-12-20T21:01:12+0530	iter35-kld-null-g0	kld	ctx512-chunks4	GPU	4	-0.000009	0.000001	llama-perplexity/llama-perplexity	-		base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0
2026-12-20T21:02:14+0530	iter35-kld-null-g1	kld	ctx512-chunks4	GPU	4	-0.000009	0.000001	llama-perplexity/llama-perplexity	-		base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

#### `iter35-gemma-kld-g0` / `iter35-gemma-kld-g1` (rc=0; `BENCH_MODEL=<gemma model>` env override)

Same `run.py k` pattern with `--ctx 512 --chunks 4 --kv q8_0 --dev ROCm0`, base env gate0, test env gate0 (`g0`) / gate1 (`g1`):
```
BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf ./bench/run.py k <tag> /tmp/opencode/iter35-dist/bin/llama-perplexity /tmp/opencode/iter35-dist/bin/llama-perplexity --ctx 512 --chunks 4 --kv q8_0 --dev ROCm0 --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_FA_SPARSE_QUANT_KV=0 --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_FA_SPARSE_QUANT_KV=<0 for g0 | 1 for g1>
```

| tag | rc | elapsed | Mean KLD | Max KLD | 99.9% | Median | Same top p | Mean PPL(Q)/(base) | log/raw |
|---|---:|---:|---|---|---|---|---|---|---|
| `iter35-gemma-kld-g0` | 0 | 18.9 s | -0.000000 ± 0.000000 | 0.000051 | 0.000050 | -0.000000 | 100.000 ± 0.000 % | 32.832053±3.982764 / 32.101416±3.798719 | `R/iter35-gemma-kld-g0/kld-base.log`, `kld-test.log`; logits 534,790,132 B |
| `iter35-gemma-kld-g1` | 0 | 16.9 s | -0.000000 ± 0.000000 | 0.000051 | 0.000050 | -0.000000 | 100.000 ± 0.000 % | same | `R/iter35-gemma-kld-g1/kld-base.log`, `kld-test.log`; logits 534,790,132 B |

Raw `summary.tsv` rows:
```
2026-12-20T21:02:38+0530	iter35-gemma-kld-g0	kld	ctx512-chunks4	GPU	4	-0.000000	0.000051	llama-perplexity/llama-perplexity	-		base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0
2026-12-20T21:02:55+0530	iter35-gemma-kld-g1	kld	ctx512-chunks4	GPU	4	-0.000000	0.000051	llama-perplexity/llama-perplexity	-		base=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0 test=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

---

### 3. Wall-clock (all rc=0)

#### Qwen4 target bracket `iter35-qwen-g{0,1}-d{8,16,64}k-r{1,2}`

Command pattern (`wallqwen.log`), default Qwen model:
```
./bench/run.py b abs <tag> /tmp/opencode/iter35-dist/bin/llama-bench <depth> --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

Order per depth: g0-r1, g1-r1, g1-r2, g0-r2. Raw log per tag: `R/<tag>/abs-pp0-tg128@d<depth>-1.log` (+ `sys-abs-...json`, `summary.tsv`).

| depth | tag | t/s ± sd | sclk | rc |
|---:|---|---:|---|---:|
| 8K | `iter35-qwen-g0-d8k-r1` | 23.30 ± 0.13 | 2538/3000 | 0 |
| 8K | `iter35-qwen-g1-d8k-r1` | 23.93 ± 0.13 | 2555/3000 | 0 |
| 8K | `iter35-qwen-g1-d8k-r2` | 24.01 ± 0.12 | 2533/3000 | 0 |
| 8K | `iter35-qwen-g0-d8k-r2` | 23.27 ± 0.15 | 2583/3000 | 0 |
| 16K | `iter35-qwen-g0-d16k-r1` | 23.08 ± 0.02 | 2687/3000 | 0 |
| 16K | `iter35-qwen-g1-d16k-r1` | 23.56 ± 0.22 | 2615/3000 | 0 |
| 16K | `iter35-qwen-g1-d16k-r2` | 23.67 ± 0.11 | 2695/3000 | 0 |
| 16K | `iter35-qwen-g0-d16k-r2` | 22.99 ± 0.06 | 2629/3000 | 0 |
| 64K | `iter35-qwen-g0-d64k-r1` | 21.79 ± 0.06 | 2873/3000 | 0 |
| 64K | `iter35-qwen-g1-d64k-r1` | 22.35 ± 0.05 | 2869/3000 | 0 |
| 64K | `iter35-qwen-g1-d64k-r2` | 22.40 ± 0.05 | 2870/3000 | 0 |
| 64K | `iter35-qwen-g0-d64k-r2` | 21.78 ± 0.05 | 2850/3000 | 0 |

No r3/r4 runs triggered.

#### Gemma candidate gate0 vs baseline `build-igpu` (`b pair`, A=candidate gate0, B=baseline)

```
./bench/run.py b pair <tag> /tmp/opencode/iter35-dist/bin/llama-bench /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench <depth> --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
```

Order executed by `run.py b pair`: A1, B1, B2, A2.

| tag | A arms (t/s ± sd) | B arms (t/s ± sd) | printed paired / mean | sclk | rc/elapsed | raw |
|---|---|---|---:|---|---:|---|
| `iter35-gemma-q8-g0-vs-base-d64k` | 22.05±0.07, 22.01±0.07 | 22.01±0.23, 22.01±0.03 | -0.18% / +0.00% mean -0.09% | 2936/3000 | 0 / 776.7 s | `R/iter35-gemma-q8-g0-vs-base-d64k/{A,B}-pp0-tg128@d65536-{1,2}.log` |
| `iter35-gemma-q8-g0-vs-base-d128k` | 17.04±0.04, 17.12±0.12 | 17.07±0.02, 17.05±0.02 | +0.18% / -0.41% mean -0.12% | 2979/3000 | 0 / 2190.6 s | `R/iter35-gemma-q8-g0-vs-base-d128k/{A,B}-pp0-tg128@d131072-{1,2}.log` |

Raw `summary.tsv` rows:
```
2026-12-20T21:46:24+0530	iter35-gemma-q8-g0-vs-base-d64k	pair	pp0-tg128@d65536	ROCm0	5	A=22.05,22.01	B=22.01,22.01	llama-bench/llama-bench	-/0486a007a2eb+dirty	sclk 2936/3000MHz	 sys=sclk 2936/3000MHz mclk 862/1000MHz fclk 1106/2000MHz socclk 819/1472MHz gpuT 68.5/74.0C PPT 35.2/40.4W cpuT 69.4/72.4C cpuF 965/2556MHz cpuFmax 2797/3519MHz
2026-12-20T22:22:55+0530	iter35-gemma-q8-g0-vs-base-d128k	pair	pp0-tg128@d131072	ROCm0	5	A=17.04,17.12	B=17.07,17.05	llama-bench/llama-bench	-/0486a007a2eb+dirty	sclk 2979/3000MHz	 sys=sclk 2979/3000MHz mclk 825/1000MHz fclk 1040/2000MHz socclk 769/1472MHz gpuT 69.3/75.0C PPT 35.0/40.1W cpuT 70.2/72.6C cpuF 934/2142MHz cpuFmax 2786/3511MHz
```

#### Gemma candidate gate0 vs gate1 same-binary

Command pattern (`gemmasame.log`):
```
./bench/run.py b abs <tag> /tmp/opencode/iter35-dist/bin/llama-bench <depth> --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```

Order `g0-r1,g1-r1,g1-r2,g0-r2`. Log `R/<tag>/abs-pp0-tg128@d<depth>-1.log`.

| depth | tag | t/s ± sd | sclk | rc |
|---:|---|---:|---|---:|
| 16K | `iter35-gemma-q8-g0-d16k-r1` | 28.08 ± 0.71 | 2783/3000 | 0 |
| 16K | `iter35-gemma-q8-g1-d16k-r1` | 28.16 ± 0.45 | 2813/3000 | 0 |
| 16K | `iter35-gemma-q8-g1-d16k-r2` | 28.25 ± 0.38 | 2819/3000 | 0 |
| 16K | `iter35-gemma-q8-g0-d16k-r2` | 28.31 ± 0.22 | 2840/3000 | 0 |
| 64K | `iter35-gemma-q8-g0-d64k-r1` | 21.57 ± 0.17 | 2949/3000 | 0 |
| 64K | `iter35-gemma-q8-g1-d64k-r1` | 22.00 ± 0.36 | 2944/3000 | 0 |
| 64K | `iter35-gemma-q8-g1-d64k-r2` | 22.06 ± 0.15 | 2950/3000 | 0 |
| 64K | `iter35-gemma-q8-g0-d64k-r2` | 22.09 ± 0.18 | 2952/3000 | 0 |
| 128K | `iter35-gemma-q8-g0-d128k-r1` | 17.05 ± 0.05 | 2980/3000 | 0 |
| 128K | `iter35-gemma-q8-g1-d128k-r1` | 17.10 ± 0.03 | 2981/3000 | 0 |
| 128K | `iter35-gemma-q8-g1-d128k-r2` | 17.06 ± 0.03 | 2979/3000 | 0 |
| 128K | `iter35-gemma-q8-g0-d128k-r2` | 17.08 ± 0.03 | 2981/3000 | 0 |

#### Gemma f16 64K gate0/gate1

Same abs pattern with `--kv f16` (`gemmaf16.log`), order `g0-r1,g1-r1,g1-r2,g0-r2`:

| tag | t/s ± sd | sclk | rc |
|---|---:|---|---:|
| `iter35-gemma-f16-g0-d64k-r1` | 19.26 ± 0.06 | 2949/3000 | 0 |
| `iter35-gemma-f16-g1-d64k-r1` | 19.23 ± 0.04 | 2952/3000 | 0 |
| `iter35-gemma-f16-g1-d64k-r2` | 19.25 ± 0.06 | 2949/3000 | 0 |
| `iter35-gemma-f16-g0-d64k-r2` | 19.17 ± 0.12 | 2951/3000 | 0 |

---

### 4. Prefill guards `pp2048 --tg 0 --kv q8_0` (all rc=0)

Order `g0-r1,g1-r1,g1-r2,g0-r2`. Command pattern (`prefill.log`, `prefill64.log`):
```
./bench/run.py b abs <tag> /tmp/opencode/iter35-dist/bin/llama-bench <depth> --pp 2048 --tg 0 --kv q8_0 --dev ROCm0 --reps 5 [--model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf] --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>
```
Log `R/<tag>/abs-pp2048@d<depth>-1.log`.

| shape | tag | pp2048 t/s ± sd | sclk | rc |
|---|---|---:|---|---:|
| Qwen 16K | `iter35-pp2048-g0-qwen16k-r1` | 303.19 ± 0.45 | 2639/3000 | 0 |
| Qwen 16K | `iter35-pp2048-g1-qwen16k-r1` | 315.08 ± 0.29 | 2633/3000 | 0 |
| Qwen 16K | `iter35-pp2048-g1-qwen16k-r2` | 300.94 ± 0.62 | 2711/3000 | 0 |
| Qwen 16K | `iter35-pp2048-g0-qwen16k-r2` | 302.70 ± 1.92 | 2648/3000 | 0 |
| Gemma 16K | `iter35-pp2048-g0-gemma16k-r1` | 555.48 ± 2.03 | 2784/3000 | 0 |
| Gemma 16K | `iter35-pp2048-g1-gemma16k-r1` | 560.73 ± 1.92 | 2826/3000 | 0 |
| Gemma 16K | `iter35-pp2048-g1-gemma16k-r2` | 561.78 ± 10.49 | 2820/3000 | 0 |
| Gemma 16K | `iter35-pp2048-g0-gemma16k-r2` | 563.31 ± 10.59 | 2813/3000 | 0 |
| Qwen 64K | `iter35-pp2048-g0-qwen64k-r1` | 271.37 ± 1.06 | 2841/3000 | 0 |
| Qwen 64K | `iter35-pp2048-g1-qwen64k-r1` | 270.97 ± 0.76 | 2856/3000 | 0 |
| Qwen 64K | `iter35-pp2048-g1-qwen64k-r2` | 271.80 ± 0.55 | 2863/3000 | 0 |
| Qwen 64K | `iter35-pp2048-g0-qwen64k-r2` | 270.53 ± 0.65 | 2869/3000 | 0 |

---

### 5. Invalid/unset env + GTT

Invalid-env probes (`invalid.log`): `run.py op <tag> test-backend-ops FLASH_ATTN_EXT --test --dev ROCm0 --case n_kv_max=2051` with env:
- `iter35-invalid-env-unset`: only `MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` — rc=0, 4/4 passed, sclk 682/911; warning count 0.
- `iter35-invalid-env-0`: + `GGML_CUDA_FA_SPARSE_QUANT_KV=0` — rc=0, 4/4, sclk 814/941; warning 0.
- `iter35-invalid-env-2`: + `=2` — rc=0, 4/4, sclk 786/931; log line 6: `GGML_CUDA_FA_SPARSE_QUANT_KV: invalid value "2" (expected 0 or 1), disabling` (count 1).
- `iter35-invalid-env-bad`: + `=garbage` — rc=0, 4/4, sclk 777/885; line 6: `GGML_CUDA_FA_SPARSE_QUANT_KV: invalid value "garbage" (expected 0 or 1), disabling` (count 1).

Logs: `R/iter35-invalid-env-*/op-FLASH_ATTN_EXT-n_kv_max_2051.log`.

GTT (`gtt.log`, reps=1, d8192 tg128, `--gtt-trace`; command pattern `./bench/run.py b abs <tag> /tmp/opencode/iter35-dist/bin/llama-bench 8192 --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 1 --gtt-trace --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>`):

| tag | t/s ± sd | sclk | gtt note | raw json |
|---|---:|---|---|---|
| `iter35-gtt-g0` | 22.84 ± 0.00 | 2271/3000 | `gtt_base=78.0MiB gtt_peak=19708.3MiB gtt_tail=19708.3MiB` | `R/iter35-gtt-g0/gtt-trace-abs-pp0-tg128@d8192-1.json` (baseline_bytes 81768448, peak/tail 20665679872) |
| `iter35-gtt-g1` | 23.60 ± 0.00 | 2394/3000 | `gtt_base=18734.0MiB gtt_peak=19707.5MiB gtt_tail=19707.5MiB` | `R/iter35-gtt-g1/gtt-trace-abs-pp0-tg128@d8192-1.json` |

---

## Failures / elapsed

- **Failed:** `iter35-ppl-decode-g0` (rc=2 / child rc=-9 SIGKILL OOM, 513.5 s) and `iter35-ppl-decode-g1` (rc=2 / child rc=-9 SIGKILL OOM, 436.0 s). Kernel OOM-kill in journald at 20:52:00 and 20:59:16; unrelated session services (including `llama-swap.service`) were also OOM-killed and restarted. Logs preserved, no retry.
- All other 61 Stage-3 tag directories completed rc=0; no timeouts.
- Stage-3 windows (`/tmp/opencode/iter35-tester/*.log`): trace 20:34:45->20:37:44; optarget 20:37:54->20:38:00; optest 20:38:03->20:43:22; ppl 20:43:27->20:59:17; kldnull 21:00:07->21:02:14; kldgemma 21:02:19->21:02:55; wallqwen 21:03:42->21:33:19; gemmapair 21:33:27->22:22:55; gemmasame 22:23:01->23:15:33; gemmaf16 23:15:38->23:29:44; prefill 23:29:49->23:40:24; prefill64 23:40:28->23:59:29; invalid 23:59:35->23:59:47; gtt 23:59:50->00:01:35. Session start 20:29:17, post-check 00:02:06.
- All non-trace timing runs have `sys-*.json` sidecars written by `run.py` (clock/temp/PPT/CPU sensors) alongside raw logs; not treated as a gate.

---

## Stage-3b — streaming perplexity validation

Raw evidence only; no verdict or interpretation. Stopped after the decode stage; no server fallback, no retries, no GPU runs after the decode stage. Exact argv/timestamps/rcs in `/tmp/opencode/iter35-tester/pplstream.log`; raw dirs under `R=/var/home/fine/llama-swap/bench/direct/results/runs/`.

### Pre / post checks

Pre (`2026-12-21T00:09:07+0530`):
- `pgrep -af "[l]lama-bench|[l]lama-perplexity|[l]lama-server|[l]lama-mtmd-cli|[r]ocprofv3"` -> empty (rc 1); `ninja|cc1plus|hipcc|llama-quantize|xz|zstd` -> none.
- `tuned-adm active` -> `Current active profile: gpu-first`; `/sys/firmware/acpi/platform_profile` -> `performance`; `BENCH_ALLOW_BUSY` unset.
- `systemctl is-active llama-swap` -> `inactive` (system-scope unit not found); `systemctl --user is-active llama-swap` -> `active` (PID 4006704, active since 20:59:21); `curl http://127.0.0.1:8080/health` -> `OK`.
- Candidate worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter35` HEAD `d830ee1d37c6`; `git diff -- tools/perplexity/perplexity.cpp` lines = 0; status: `M ggml/cmake/common.cmake`, `M ggml/src/ggml-cuda/fattn-common.cuh`, `M ggml/src/ggml-cuda/fattn-tile.cu`, `M ggml/src/ggml-cuda/fattn-tile.cuh`, `M tests/test-backend-ops/attention.cpp`, `?? ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu`.
- `diff -rq /tmp/opencode/iter35-dist/bin /tmp/opencode/iter35-ppl-stream-dist/bin` -> only `libllama-perplexity-impl.so` differs.

Post (`2026-12-21T00:28:07+0530`, re-checked):
- same pgrep -> empty (rc 1); no hog processes; `tuned-adm active` = `gpu-first`; platform_profile = `performance`; `BENCH_ALLOW_BUSY` unset.
- `systemctl --user is-active llama-swap` = `active`; health `OK`.
- `journalctl --since "2026-12-21 00:10:00" --until "2026-12-21 00:29:00"` grep `oom-kill|out of memory|killed process|Failed with result` -> no matching lines (only `Started run-...scope` lines for parity/decode runs); no OOM/service kills in window.
- `git -C .../llama-iter35 diff -- tools/perplexity/perplexity.cpp | wc -l` = 0.
- `diff -rq` stream dist vs candidate dist re-checked: only `libllama-perplexity-impl.so` differs.

SHAs (pre and post identical):
```
757dc6fb54d22f28cd62ada466e088fef855c10bdeaf073976fe7073a0ca06d1  /tmp/opencode/iter35-ppl-stream-dist/bin/llama-bench
370e4166bdc581a214ea2ddd450082eb313ab5428ce2368b217fc94c9fffe437  /tmp/opencode/iter35-ppl-stream-dist/bin/libggml-hip.so.1.3.0
68d446ca892f7d9036f77cc012565f888ada4ce83de32f880aba9ffdb2b93e2b  /tmp/opencode/iter35-ppl-stream-dist/bin/libllama-perplexity-impl.so
cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb  /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
757dc6fb54d22f28cd62ada466e088fef855c10bdeaf073976fe7073a0ca06d1  /tmp/opencode/iter35-dist/bin/llama-bench
370e4166bdc581a214ea2ddd450082eb313ab5428ce2368b217fc94c9fffe437  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0
25d5bce66303f37625aeb747b7d8673899a5808a6ac521260cde568a4a2c256f  /tmp/opencode/iter35-dist/bin/libllama-perplexity-impl.so
cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb  /tmp/opencode/iter35-dist/bin/llama-perplexity
```

### Parity: stock vs streaming, ctx2304 batch2048 ub512 chunks1 gate1

Commands (tags as directed):
```
./bench/run.py ppl iter35-ppl-parity-stock /tmp/opencode/iter35-dist/bin/llama-perplexity --ctx 2304 --batch 2048 --ub 512 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
./bench/run.py ppl iter35-ppl-parity-stream /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity --ctx 2304 --batch 2048 --ub 512 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

| tag | rc | elapsed | printed per-chunk | Final estimate | log | summary.tsv |
|---|---:|---:|---|---|---|---|
| `iter35-ppl-parity-stock` | 0 | 38.0 s | `[1]7.0939,` | `PPL = 7.0939 +/- 0.53335` | `R/iter35-ppl-parity-stock/ppl-ctx2304-ub512-chunks1.log` (4088 B) | `2026-12-21T00:10:09+0530	iter35-ppl-parity-stock	ppl	ctx2304-ub512-chunks1	ROCm0	1	7.0939	0.53335	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1` |
| `iter35-ppl-parity-stream` | 0 | 33.5 s | `[1]7.0939,` | `PPL = 7.0939 +/- 0.53335` | `R/iter35-ppl-parity-stream/ppl-ctx2304-ub512-chunks1.log` (4087 B) | `2026-12-21T00:10:43+0530	iter35-ppl-parity-stream	ppl	ctx2304-ub512-chunks1	ROCm0	1	7.0939	0.53335	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1` |

Both logs print `n_ctx=2304, batch_size=2048, n_seq=1` (`num_batches=2`). Timestamp-stripped line diff between stock and stream logs: `diff_rc=0` (byte-identical text).

### Decode-shaped streaming same-binary gate0/gate1 (`--ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0`)

Commands:
```
./bench/run.py ppl iter35-ppl-decode-stream-g0 /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
./bench/run.py ppl iter35-ppl-decode-stream-g1 /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity --ctx 12288 --batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

| tag | rc | elapsed | pass line | printed per-chunk | Final estimate | log | summary.tsv |
|---|---:|---:|---|---|---|---|---|
| `iter35-ppl-decode-stream-g0` | 0 | 525.3 s | `499.15 seconds per pass - ETA 8.32 minutes` | `[1]4.7690,` | `PPL = 4.7690 +/- 0.14651` | `R/iter35-ppl-decode-stream-g0/ppl-ctx12288-ub1-chunks1.log` (4091 B) | `2026-12-21T00:19:38+0530	iter35-ppl-decode-stream-g0	ppl	ctx12288-ub1-chunks1	ROCm0	1	4.7690	0.14651	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0` |
| `iter35-ppl-decode-stream-g1` | 0 | 500.3 s | `472.46 seconds per pass - ETA 7.87 minutes` | `[1]4.7646,` | `PPL = 4.7646 +/- 0.14682` | `R/iter35-ppl-decode-stream-g1/ppl-ctx12288-ub1-chunks1.log` (4090 B) | `2026-12-21T00:27:58+0530	iter35-ppl-decode-stream-g1	ppl	ctx12288-ub1-chunks1	ROCm0	1	4.7646	0.14682	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1` |

sclk field blank for `ppl` in `summary.tsv`. Timestamp-stripped log diff (`g0` vs `g1`, `diff_rc=1`):
```
37c37
< I perplexity: tokenization took 342.318 ms
---
> I perplexity: tokenization took 353.59 ms
39,41c39,41
< I perplexity: 499.15 seconds per pass - ETA 8.32 minutes
< [1]4.7690,
< I Final estimate: PPL = 4.7690 +/- 0.14651
---
> I perplexity: 472.46 seconds per pass - ETA 7.87 minutes
> [1]4.7646,
> I Final estimate: PPL = 4.7646 +/- 0.14682
```

### Elapsed / process state

- Parity stage 00:09:31 -> 00:10:43 (2/2 rc=0, elapsed 38.0 s + 33.5 s = 71.5 s).
- Decode stage 00:10:53 -> 00:27:59 (2/2 rc=0, elapsed 525.3 s + 500.3 s = 1025.6 s).
- Both decode arms rc=0; no OOM/service kill in the 00:10:00–00:29:00 journal window; llama-swap user unit active, health OK; SHAs unchanged; numeric lines differ at 4 dp between g0 and g1 (raw diff above). Stopped after decode stage; no retry, no server fallback run.

## Stage-3e-4 reduced final re-gate (2026-12-21, iter35f-*)

Raw evidence only; no verdict or interpretation. Owner-approved reduced Stage-3e-4 matrix (supersedes earlier full re-run requirement for final Stage-3e). Fresh tags `iter35f-*`; raw dirs `R=/var/home/fine/llama-swap/bench/direct/results/runs/<TAG>/`; window `2026-12-21T10:07:34+0530` -> `2026-12-21T11:18:37+0530`. All commands through `bench/run.py`; no repo files edited by tester.

### Pre / post checks

Pre (`/tmp/opencode/iter35-tester/iter35f-precheck.log`, `2026-12-21T10:07:34+0530`):
- `pgrep -af "llama-perplexity|llama-bench|llama-server|llama-mtmd-cli|rocprofv3"` -> empty; `pgrep -af "ninja|cc1plus|hipcc|llama-quantize|xz|zstd"` -> empty.
- `tuned-adm active` -> `Current active profile: gpu-first`; `/sys/firmware/acpi/platform_profile` -> `performance`; `BENCH_ALLOW_BUSY` -> `<unset>`.
- `systemctl --user is-active llama-swap` -> `active`; `curl http://127.0.0.1:8080/health` -> `OK`.
- No existing `iter35f-*` run dirs.

Progress checks (`/tmp/opencode/iter35-tester/iter35f-progress-checks.log`): health `active`/`OK`; `gpu-first`; `performance`; `BENCH_ALLOW_BUSY=<unset>`; no bench procs between stages; journal windows no oom-kill/out-of-memory/killed-process/failed-result lines; candidate and stream `libggml-hip.so.1.3.0` sha stayed `148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16`.

Post (`/tmp/opencode/iter35-tester/iter35f-postcheck.log`, `2026-12-21T11:18:29+0530`):
- `pgrep` bench/cpu-heavy -> empty; `tuned-adm active` -> `gpu-first`; platform_profile -> `performance`; `BENCH_ALLOW_BUSY=<unset>`.
- `llama-swap` -> `active`; health -> `OK`.
- Journal `2026-12-21 10:07:00` -> `11:20:00` (readable): no oom-kill/out-of-memory/killed-process/failed-result lines; failed `run-*scope` lines -> none.
- Worktree `/var/home/fine/llama-swap/bench/direct/src/llama-iter35`: HEAD `d830ee1d37c6e1c64e6a813772e1677fbb951804`; `git diff -- tools/perplexity/perplexity.cpp | wc -l` = 0; status `M ggml/cmake/common.cmake`, `M ggml/src/ggml-cuda/fattn-common.cuh`, `M ggml/src/ggml-cuda/fattn-tile.cu`, `M ggml/src/ggml-cuda/fattn-tile.cuh`, `M tests/test-backend-ops/attention.cpp`, `?? ggml/src/ggml-cuda/template-instances/fattn-tile-sparse-quant.cu`.
- Bench repo `/var/home/fine/gitclones/llama-cpp-860M` status: `M CHECKLIST.md`, `M bench/checklist.json`, `?? bench/results/TUNING-EVIDENCE-iter35.md`, `?? bench/results/TUNING-PLAN-iter35.md`, `?? bench/results/TUNING-VERDICT-iter35.md`; HEAD `0486a007a2eb276efa8803f29901e57a47a8af3a`.

SHAs pre and post identical:
```
148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0
757dc6fb54d22f28cd62ada466e088fef855c10bdeaf073976fe7073a0ca06d1  /tmp/opencode/iter35-dist/bin/llama-bench
85e82dc4c3939c19e4340d95e958ae45835527d6594865137ec91dcdaab4caaa  /tmp/opencode/iter35-dist/bin/test-backend-ops
cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb  /tmp/opencode/iter35-dist/bin/llama-perplexity
25d5bce66303f37625aeb747b7d8673899a5808a6ac521260cde568a4a2c256f  /tmp/opencode/iter35-dist/bin/libllama-perplexity-impl.so
148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16  /tmp/opencode/iter35-ppl-stream-dist/bin/libggml-hip.so.1.3.0
cab317f36112a2beb193c895f46658e0727b93ea1bcef6912f7d0f8ab4bd03bb  /tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity
68d446ca892f7d9036f77cc012565f888ada4ce83de32f880aba9ffdb2b93e2b  /tmp/opencode/iter35-ppl-stream-dist/bin/libllama-perplexity-impl.so
cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench
1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/libggml-hip.so.1.3.0
```
`diff -rq /tmp/opencode/iter35-dist/bin /tmp/opencode/iter35-ppl-stream-dist/bin` -> only `libllama-perplexity-impl.so` differs.

### 1. Exactness (streaming tool `/tmp/opencode/iter35-ppl-stream-dist/bin/llama-perplexity`)

Logs: `/tmp/opencode/iter35-tester/iter35f-ex1a_g1.log`, `iter35f-ex1b_g0.log`, `iter35f-ex1c_12288.log`. Args: `--batch 2048 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<g>` plus `--ctx 8192` or `--ctx 12288`.

| tag | ctx / gate | rc | elapsed | printed numeric lines | summary value ± sd | raw/log |
|---|---|---:|---:|---|---|---|
| `iter35f-ctx8192-g1` | 8192 / 1 | 0 | 352.0 s | `n_ctx=8192, batch_size=2048, n_seq=1`; `[1]7.3911,`; `Final estimate: PPL = 7.3911 +/- 0.29910` | `7.3911 ± 0.29910` | `R/iter35f-ctx8192-g1/ppl-ctx8192-ub1-chunks1.log`, `summary.tsv` |
| `iter35f-ctx8192-g0` | 8192 / 0 | 0 | 360.9 s | `n_ctx=8192, batch_size=2048, n_seq=1`; `[1]7.3911,`; `Final estimate: PPL = 7.3911 +/- 0.29910` | `7.3911 ± 0.29910` | `R/iter35f-ctx8192-g0/ppl-ctx8192-ub1-chunks1.log`, `summary.tsv` |
| `iter35f-ctx12288-g0` | 12288 / 0 | 0 | 531.5 s | `n_ctx=12288, batch_size=2048, n_seq=1`; `[1]4.7690,`; `Final estimate: PPL = 4.7690 +/- 0.14651` | `4.7690 ± 0.14651` | `R/iter35f-ctx12288-g0/ppl-ctx12288-ub1-chunks1.log`, `summary.tsv` |
| `iter35f-ctx12288-g1` | 12288 / 1 | 0 | 527.3 s | `n_ctx=12288, batch_size=2048, n_seq=1`; `[1]4.7690,`; `Final estimate: PPL = 4.7690 +/- 0.14651` | `4.7690 ± 0.14651` | `R/iter35f-ctx12288-g1/ppl-ctx12288-ub1-chunks1.log`, `summary.tsv` |

Timestamp-stripped ctx8192 log diff (`g0` vs `g1`): only timing/tokenization lines differ:
```
37c37
< I perplexity: tokenization took 352.173 ms
---
> I perplexity: tokenization took 402.555 ms
39c39
< I perplexity: 333.13 seconds per pass - ETA 5.55 minutes
---
> I perplexity: 322.28 seconds per pass - ETA 5.37 minutes
```
ctx8192 g0, g1, and prior control `[1]7.3911,` / `7.3911 ± 0.29910` all identical at 4 dp. ctx12288 g0/g1 printed per-chunk and PPL lines identical at 4 dp (including sd). Summary rows:
```
2026-12-21T10:13:43+0530	iter35f-ctx8192-g1	ppl	ctx8192-ub1-chunks1	ROCm0	1	7.3911	0.29910	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1
2026-12-21T10:19:49+0530	iter35f-ctx8192-g0	ppl	ctx8192-ub1-chunks1	ROCm0	1	7.3911	0.29910	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0
2026-12-21T10:28:47+0530	iter35f-ctx12288-g0	ppl	ctx12288-ub1-chunks1	ROCm0	1	4.7690	0.14651	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=0
2026-12-21T10:37:34+0530	iter35f-ctx12288-g1	ppl	ctx12288-ub1-chunks1	ROCm0	1	4.7690	0.14651	llama-perplexity	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_FA_SPARSE_QUANT_KV=1
```

### 2. Trace16 (`iter35f-trace16-g0/g1`)

Log `/tmp/opencode/iter35-tester/iter35f-trace16.log`. Command pattern: `./bench/run.py p <tag> /tmp/opencode/iter35-dist/bin/llama-bench 16384 --pp 0 --tg 128 --dev ROCm0 --kv q8_0 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<0|1>`.

| tag | rc | elapsed | sclk | raw dir files |
|---|---:|---:|---|---|
| `iter35f-trace16-g0` | 0 | 83.0 s | 2512/2999 MHz | `R/iter35f-trace16-g0/{trace-tg128@d16384.txt, trace-tg128@d16384_kernel_trace.csv, trace-tg128@d16384.log, sys-trace-tg128@d16384.json, summary.tsv}` |
| `iter35f-trace16-g1` | 0 | 80.1 s | 2420/2998 MHz | `R/iter35f-trace16-g1/{same files}` |

Trace `.txt` summaries:
- g0: 128 decode bins median `39.3 ms/bin`; TOTAL `243277 kernels / 5218.8 ms`; by class `matmul=4300.8 ms elemwise=405.6 ms gdn=208.2 ms other=137.8 ms flash_attn=101.5 ms top-k=39.9 ms indexer=25.0 ms`; `dequantize_block_q8_0_f16<true, true>` `2560 calls mean 54.9 us total 140.6 ms 2.7%`; `flash_attn_tile<256, 256, 1, 8, false, fals` `1280 calls mean 71.4 us total 91.4 ms 1.8%`.
- g1: 128 decode bins median `38.6 ms/bin`; TOTAL `240717 kernels / 5088.2 ms`; by class `matmul=4341.5 ms elemwise=255.4 ms gdn=213.2 ms other=125.3 ms flash_attn=88.8 ms top-k=39.3 ms indexer=24.7 ms`; no `dequantize_block_q8_0_f16` row; `flash_attn_tile<256, 256, 1, 8, false, fals` `1280 calls mean 61.5 us total 78.8 ms 1.5%`; `stream_k_fixup` absent.

Raw CSV metadata (CSV columns: `LDS_Block_Size, Scratch_Size, VGPR_Count, Accum_VGPR_Count, SGPR_Count, Workgroup_Size_{X,Y,Z}, Grid_Size_{X,Y,Z}`; no private/spills columns present in rocprof CSV):
```
g0:
calls=1280 flash_attn_tile<256,256,1,8,false,false,(ggml_type)1,(ggml_type)1,false,true>  LDS=21504 Scratch=40 VGPR=160 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(32,48,2)
calls=160  flash_attn_tile<256,256,1,8,false,false,(ggml_type)1,(ggml_type)1,false,true>  LDS=21504 Scratch=40 VGPR=160 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(16384,24,2)
calls=10   flash_attn_tile<256,256,1,8,false,false,(ggml_type)8,(ggml_type)8,false,false> LDS=13312 Scratch=0  VGPR=112 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(32,32,2)
calls=2560 dequantize_block_q8_0_f16<true,true>  LDS=2560 Scratch=0 VGPR=16  Accum_VGPR=0 SGPR=128 WG=(32,1,1) Grid=multi_grid
calls=640  dequantize_block_q8_0_f16<false,false> LDS=2560 Scratch=0 VGPR=64  Accum_VGPR=0 SGPR=128 WG=(32,1,1) Grid=multi_grid
g1:
calls=1280 flash_attn_tile<256,256,1,8,false,false,(ggml_type)8,(ggml_type)8,false,true>  LDS=13312 Scratch=0  VGPR=144 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(32,48,2)
calls=160  flash_attn_tile<256,256,1,8,false,false,(ggml_type)1,(ggml_type)1,false,true>  LDS=21504 Scratch=40 VGPR=160 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(16384,24,2)
calls=10   flash_attn_tile<256,256,1,8,false,false,(ggml_type)8,(ggml_type)8,false,false> LDS=13312 Scratch=0  VGPR=112 Accum_VGPR=0 SGPR=128 WG=(32,4,1) Grid=(32,32,2)
calls=640  dequantize_block_q8_0_f16<false,false> LDS=2560 Scratch=0 VGPR=64  Accum_VGPR=0 SGPR=128 WG=(32,1,1) Grid=multi_grid
(dequantize_block_q8_0_f16<true,true> absent)
```
`stream_k_fixup` rows absent in both trace summaries/CSVs.

### 3. Correctness tests (`iter35f-op-*`)

Log `/tmp/opencode/iter35-tester/iter35f-op.log`. Commands: `./bench/run.py op <tag> /tmp/opencode/iter35-dist/bin/test-backend-ops FLASH_ATTN_EXT --test --dev ROCm0 [--case n_kv_max=2051] --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<g>`.

| tag | rc | elapsed | result | sclk | raw/log |
|---|---:|---:|---|---|---|
| `iter35f-op-fa-test-g0` | 0 | 158.7 s | `4721/4721 passed` (3/3 backends) | 1453/2172 MHz | `R/iter35f-op-fa-test-g0/op-FLASH_ATTN_EXT.log`, `summary.tsv` |
| `iter35f-op-fa-test-g1` | 0 | 160.4 s | `4721/4721 passed` (3/3) | 1450/2128 MHz | `R/iter35f-op-fa-test-g1/op-FLASH_ATTN_EXT.log`, `summary.tsv` |
| `iter35f-op-q8-sparse-g0` | 0 | 3.6 s | `6/6 passed` (3/3) | 962/1230 MHz | `R/iter35f-op-q8-sparse-g0/op-FLASH_ATTN_EXT-n_kv_max_2051.log`, `summary.tsv` |
| `iter35f-op-q8-sparse-g1` | 0 | 2.9 s | `6/6 passed` (3/3) | 908/1021 MHz | `R/iter35f-op-q8-sparse-g1/op-FLASH_ATTN_EXT-n_kv_max_2051.log`, `summary.tsv` |

New head128 cases printed OK in both `op-fa-test` logs:
```
FLASH_ATTN_EXT(hsk=128,hsv=128,nh=2,nr23=[8,1],kv=16384,nb=1,...,type_K=q8_0,type_V=q8_0,...,n_kv_max=2051,...): OK
FLASH_ATTN_EXT(hsk=128,hsv=128,nh=2,nr23=[12,1],kv=16384,nb=1,...,type_K=q8_0,type_V=q8_0,...,n_kv_max=2051,...): OK
```
Targeted log printed 6 OK cases (head256 GQA8 kv16384 nb1; kv8192 nb1; kv16384 nb4; F16/F16; head128 GQA8 kv16384; head128 GQA12 kv16384), all `n_kv_max=2051`.

### 4. KLD controls (`iter35f-kld-*`)

Log `/tmp/opencode/iter35-tester/iter35f-kld.log`. Commands: `./bench/run.py k <tag> /tmp/opencode/iter35-dist/bin/llama-perplexity /tmp/opencode/iter35-dist/bin/llama-perplexity --ctx 512 --chunks 4 --kv q8_0 --dev ROCm0 --env-base ...=0 --env-test ...<g>`; Gemma tags with `BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`.

| tag | rc | elapsed | Mean KLD ± sd | Max KLD | 99.9% KLD | Median KLD | Same top p | PPL(Q) / PPL(base) | raw |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| `iter35f-kld-null-g0` | 0 | 59.0 s | `-0.000009 ± 0.000000` | `0.000001` | `0.000000` | `-0.000008` | `100.000 ± 0.000 %` | `5.950622 ± 0.473494` / `5.950698 ± 0.473502` | `R/iter35f-kld-null-g0/{kld-base.log,kld-test.log,summary.tsv}`; logits `results/kld-base-iter35f-kld-null-g0.kld` 506,589,172 B |
| `iter35f-kld-null-g1` | 0 | 58.3 s | `-0.000009 ± 0.000000` | `0.000001` | `0.000000` | `-0.000008` | `100.000 ± 0.000 %` | same | `R/iter35f-kld-null-g1/...`; logits 506,589,172 B |
| `iter35f-gemma-kld-g0` | 0 | 17.4 s | `-0.000000 ± 0.000000` | `0.000051` | `0.000050` | `-0.000000` | `100.000 ± 0.000 %` | `32.832053 ± 3.982764` / `32.101416 ± 3.798719` | `R/iter35f-gemma-kld-g0/...`; logits `results/kld-base-iter35f-gemma-kld-g0.kld` 534,790,132 B |
| `iter35f-gemma-kld-g1` | 0 | 17.5 s | `-0.000000 ± 0.000000` | `0.000051` | `0.000050` | `-0.000000` | `100.000 ± 0.000 %` | same | `R/iter35f-gemma-kld-g1/...`; logits 534,790,132 B |

### 5. Qwen wall brackets (`iter35f-qwen-*`)

Logs `/tmp/opencode/iter35-tester/iter35f-qwen16.log`, `iter35f-qwen64.log`. Command pattern: `./bench/run.py b abs <tag> /tmp/opencode/iter35-dist/bin/llama-bench <depth> --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=<g>`; order `g0-r1,g1-r1,g1-r2,g0-r2` per depth. Raw `R/<tag>/abs-pp0-tg128@d<depth>-1.log`, `sys-...json`, `summary.tsv`.

| depth | tag | t/s ± sd | sclk | rc / elapsed |
|---:|---|---:|---|---|
| 16K | `iter35f-qwen-g0-d16k-r1` | `23.26 ± 0.07` | 2673/3000 MHz | 0 / 97.5 s |
| 16K | `iter35f-qwen-g1-d16k-r1` | `23.12 ± 0.06` | 2602/3000 MHz | 0 / 97.1 s |
| 16K | `iter35f-qwen-g1-d16k-r2` | `22.11 ± 0.20` | 2526/3000 MHz | 0 / 98.0 s |
| 16K | `iter35f-qwen-g0-d16k-r2` | `22.63 ± 0.60` | 2536/3000 MHz | 0 / 98.7 s |
| 64K | `iter35f-qwen-g0-d64k-r1` | `21.18 ± 0.18` | 2663/3000 MHz | 0 / 284.8 s |
| 64K | `iter35f-qwen-g1-d64k-r1` | `21.68 ± 0.12` | 2676/3000 MHz | 0 / 280.4 s |
| 64K | `iter35f-qwen-g1-d64k-r2` | `21.82 ± 0.10` | 2699/2999 MHz | 0 / 279.6 s |
| 64K | `iter35f-qwen-g0-d64k-r2` | `21.33 ± 0.15` | 2665/2998 MHz | 0 / 273.8 s |

### 6. Guard spot

Gemma same-binary 16K bracket (`iter35f-gemma-q8-*`, log `/tmp/opencode/iter35-tester/iter35f-gemma16.log`). `b abs` pattern with `--model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`; order `g0-r1,g1-r1,g1-r2,g0-r2`.

| tag | t/s ± sd | sclk | rc / elapsed | raw |
|---|---:|---|---|---|
| `iter35f-gemma-q8-g0-d16k-r1` | `27.50 ± 0.17` | 2735/3000 MHz | 0 / 50.9 s | `R/iter35f-gemma-q8-g0-d16k-r1/abs-pp0-tg128@d16384-1.log`, summary |
| `iter35f-gemma-q8-g1-d16k-r1` | `27.46 ± 0.10` | 2633/2924 MHz | 0 / 51.0 s | `R/iter35f-gemma-q8-g1-d16k-r1/...` |
| `iter35f-gemma-q8-g1-d16k-r2` | `27.40 ± 0.16` | 2616/2925 MHz | 0 / 51.0 s | `R/iter35f-gemma-q8-g1-d16k-r2/...` |
| `iter35f-gemma-q8-g0-d16k-r2` | `27.42 ± 0.22` | 2628/2921 MHz | 0 / 51.2 s | `R/iter35f-gemma-q8-g0-d16k-r2/...` |

Gemma 64K candidate-gate0 vs baseline `iter35f-gemma-q8-g0-vs-base-d64k`: **not run / pending**. At `11:17:58` (end of Gemma 16K bracket) remaining time to 11:30 cutoff was ~12.0 min; prior observed duration of the four-run `b pair` 64K cell was 776.7 s (`iter35-gemma-q8-g0-vs-base-d64k`, Stage-3 evidence) ≈ 12.9 min, so it was not started under the no-cross-cutoff rule. No tag/raw dir created.

### 7. Optional invalid-env probes (run; log `/tmp/opencode/iter35-tester/iter35f-invalid.log`)

`./bench/run.py op <tag> /tmp/opencode/iter35-dist/bin/test-backend-ops FLASH_ATTN_EXT --test --dev ROCm0 --case n_kv_max=2051 --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 [--env GGML_CUDA_FA_SPARSE_QUANT_KV=...]`

| tag | env | rc / elapsed | result | warning / log |
|---|---|---|---|---|
| `iter35f-invalid-env-unset` | gate unset | 0 / 3.1 s | `6/6 passed` | none; `R/iter35f-invalid-env-unset/op-FLASH_ATTN_EXT-n_kv_max_2051.log` |
| `iter35f-invalid-env-0` | `=0` | 0 / 3.4 s | `6/6 passed` | none; `R/iter35f-invalid-env-0/...` |
| `iter35f-invalid-env-2` | `=2` | 0 / 2.8 s | `6/6 passed` | `GGML_CUDA_FA_SPARSE_QUANT_KV: invalid value "2" (expected 0 or 1), disabling`; `R/iter35f-invalid-env-2/...` |
| `iter35f-invalid-env-bad` | `=garbage` | 0 / 3.4 s | `6/6 passed` | `GGML_CUDA_FA_SPARSE_QUANT_KV: invalid value "garbage" (expected 0 or 1), disabling`; `R/iter35f-invalid-env-bad/...` |

### Pending / skipped / waived (raw record)

- Pending (not run, cutoff): `iter35f-gemma-q8-g0-vs-base-d64k` (Gemma 64K `b pair` candidate gate0 vs baseline) — could not finish before 11:30 (remaining ~12.0 min at `11:17:58` vs ~12.9 min prior observed), not started.
- Not run optional/waived: reverse ctx12288 repeat pair; 8K shallow wall cell; GTT; prefill; Gemma 128K baseline/same-binary, Gemma 64K same-binary, Gemma f16 64K, pp2048 prefill guards (waived per owner-approved reduced Stage-3e-4 matrix with dense 28/28 device-ELF/disassembly/metadata + `.hip_fatbin` exact-prefix proof as substitute).
- Executed reduced cells: exactness ctx8192 (g1, g0), ctx12288 pair (g0, g1), trace16 (g0, g1), full FLASH_ATTN_EXT tests (`4721/4721` both gates), `n_kv_max=2051` (`6/6` both gates), null + Gemma KLD (both gates), Qwen 16K/64K brackets, Gemma 16K bracket, optional invalid-env probes. All rc=0; journal no OOM/service kills; SHAs unchanged pre/post.
- Scratch logs: `/tmp/opencode/iter35-tester/iter35f-{precheck,postcheck,progress-checks,ex1a_g1,ex1b_g0,ex1c_12288,trace16,op,kld,qwen16,qwen64,gemma16,invalid}.log`.
- Window elapsed: `2026-12-21T10:07:34+0530` -> `2026-12-21T11:18:37+0530` (~71 min).

### Revived pending cell: Gemma 64K guard spot (`iter35f-gemma-q8-g0-vs-base-d64k`, 2026-12-21 15:34–15:48)

Raw evidence only. Executes the reduced Stage-3e-4 guard-spot cell left pending at the 11:30 cutoff (see pending note above). Logs `/tmp/opencode/iter35-tester/iter35f-gemma64pair.log`, `iter35f-gemma64pair-precheck.log`, `iter35f-gemma64pair-postcheck.log`.

**Daemon / host state (pre, `2026-12-21T15:34:03+0530`):**
- `systemctl is-active tuned` -> `failed`; `systemctl is-failed tuned` -> `failed`; status: `Active: failed (Result: oom-kill) since Mon 2026-12-21 12:41:08 IST`, Main PID 1987 `code=killed, signal=KILL`.
- `tuned-adm active` -> `Cannot talk to TuneD daemon via DBus. Is TuneD daemon running?` / `It seems that tuned daemon is not running, preset profile is not activated.` / `Preset profile: gpu-first` (`rc=0`).
- Start attempt: `systemctl start tuned` -> `Failed to start tuned.service: Access denied` (`rc=4`); after attempt `tuned` still `failed`, `tuned-adm active` same DBus error.
- Sticky sysfs verified with `./bench/tools/gpu_first.py --show`: `platform_profile performance`, `boost 1`, all policies `policy0..policy15 epp=balance_power gov=powersave max_khz=3500000`. DPM (`card1`): `/sys/class/drm/card1/device/power_dpm_force_performance_level` = `auto`, `/sys/class/drm/card1/device/power_dpm_state` = `performance`.
- `llama-swap` user service `active`, health `OK`; `pgrep` bench/cpu-heavy empty; `BENCH_ALLOW_BUSY=<unset>`; no existing `iter35f-gemma-q8-g0-vs-base-d64k` run dir.

**SHAs (pre and post identical):**
```
148c6cbff1979ccadca6afb0e127d9e472088c510a1899f05952de20a15f7e16  /tmp/opencode/iter35-dist/bin/libggml-hip.so.1.3.0
757dc6fb54d22f28cd62ada466e088fef855c10bdeaf073976fe7073a0ca06d1  /tmp/opencode/iter35-dist/bin/llama-bench
cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench
1db9ef3d3268b67b4f12b67a5b37e246252aabbe11e1d0f3503d282f983a5aeb  /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/libggml-hip.so.1.3.0
```
Gemma model `/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` (4,215,775,776 B).

**Command (`iter35f-gemma64pair.log`):**
```
./bench/run.py b pair iter35f-gemma-q8-g0-vs-base-d64k /tmp/opencode/iter35-dist/bin/llama-bench /var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin/llama-bench 65536 --pp 0 --tg 128 --kv q8_0 --dev ROCm0 --reps 5 --model /var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_FA_SPARSE_QUANT_KV=0
```
(A = candidate gate0 `iter35-dist/bin/llama-bench`, B = baseline `build-igpu/bin/llama-bench`; `run.py` pair order A1, B1, B2, A2.)

| tag | rc | elapsed | printed pair line | sclk | raw dir |
|---|---:|---:|---|---|---|
| `iter35f-gemma-q8-g0-vs-base-d64k` | 0 | 800.2 s (`15:34:32` -> `15:47:52`) | `A 21.65/21.61  B 21.73/21.68  paired +0.37% / +0.32%  mean +0.35%` | 2716/3000 MHz | `R/iter35f-gemma-q8-g0-vs-base-d64k/` |

Raw arms (logs `R/iter35f-gemma-q8-g0-vs-base-d64k/{A,B}-pp0-tg128@d65536-{1,2}.log`, sidecars `sys-{A,B}-pp0-tg128@d65536-{1,2}.json`, `summary.tsv`):
- `A-pp0-tg128@d65536-1.log`: `21.65 ± 0.09` t/s (`gemma4 E4B Q4_0`, ROCm,Vulkan, ngl 999, threads 7, q8_0/q8_0, fa 1, ROCm0, ot `per_layer_token_embd=CPU`, mmap, `tg128 @ d65536`; build `d830ee1d3 (13526)`).
- `A-pp0-tg128@d65536-2.log`: `21.61 ± 0.17` t/s.
- `B-pp0-tg128@d65536-1.log`: `21.73 ± 0.07` t/s.
- `B-pp0-tg128@d65536-2.log`: `21.68 ± 0.09` t/s.
- `sys-*` sidecars present (93,628 / 95,175 / 94,137 / 94,255 B).

Raw `summary.tsv` row:
```
2026-12-21T15:47:52+0530	iter35f-gemma-q8-g0-vs-base-d64k	pair	pp0-tg128@d65536	ROCm0	5	A=21.65,21.61	B=21.73,21.68	llama-bench/llama-bench	-/0486a007a2eb+dirty	sclk 2716/3000MHz	 sys=sclk 2716/3000MHz mclk 983/1000MHz fclk 1360/2000MHz socclk 1000/1472MHz gpuT 66.6/76.0C PPT 32.3/46.5W cpuT 67.6/71.8C cpuF 1357/2375MHz cpuFmax 2356/3525MHz
```

**Post-check (`2026-12-21T15:48:04+0530`, `iter35f-gemma64pair-postcheck.log`):**
- `pgrep` bench/cpu-heavy -> empty; `llama-swap` -> `active`, health `OK`; `BENCH_ALLOW_BUSY=<unset>`.
- `systemctl is-active tuned` -> `active`; `systemctl is-failed tuned` -> `active`; `tuned-adm active` -> `Current active profile: gpu-first` (`rc=0`) (state changed from pre; not by tester).
- `gpu_first.py --show` -> `platform_profile performance`, `boost 1`, policies `epp=balance_power gov=powersave max_khz=3500000`; DPM card1 `force=auto`, `state=performance`.
- Journal `15:30:00–15:49:00` (readable): no oom-kill/out-of-memory/killed-process/failed-result lines; no failed `run-*scope` lines.
- SHAs identical to pre; repo/worktree unchanged (bench HEAD `0486a007a2eb276efa8803f29901e57a47a8af3a`; `llama-iter35` HEAD `d830ee1d37c6e1c64e6a813772e1677fbb951804`, `tools/perplexity/perplexity.cpp` diff 0 lines); only this evidence file edited.
