# TUNING-EVIDENCE — iter31 (Stage-0a baseline diagnostic, raw)

Raw Stage-0a evidence only; no D1/D2 interpretation or verdict.

## Host / preconditions / binary

- Repo: `/var/home/fine/gitclones/llama-cpp-860M`
- Binary: `/tmp/opencode/iter31-dist/bin/test-backend-ops`
- Binary SHA-256: `f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9` (matches expected `f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9`)
- Host observed: `Linux secureblue 7.3.9-300.secureblue.1.fc45.x86_64 #1 SMP PREEMPT_DYNAMIC Mon Dec 14 14:12:23 UTC 2026 x86_64 GNU/Linux`
- `tuned-adm active` (start and end of session): `gpu-first`
- `/sys/firmware/acpi/platform_profile` (start and end of session): `performance`
- Busy scan before start: no `llama-bench`, `llama-perplexity`, `llama-server`, `llama-mtmd-cli`, `rocprofv3`, `test-backend-ops`, `ninja`, `cc1plus`, `hipcc`, `llama-quantize`, `xz`, `zstd` processes (own-shell/self matches excluded). `BENCH_ALLOW_BUSY` not set.
- Device: `--dev ROCm0`; log reports `AMD Radeon 860M Graphics, gfx1152 (0x1152), VMM: no, Wave Size: 32, VRAM: 22888 MiB`.
- `run.py op` summary `.sha` field = `-` and `.sclk` field empty for every row (harness does not record them in `op` mode). Sysfs `/sys/class/drm/card1/device/pp_dpm_sclk` read once at end of session: `0: 600Mhz`, `1: 650Mhz *`, `2: 3000Mhz` (current `650Mhz`). No per-run sysfs sclk sampling was performed.
- Total invocations: 24; total sum of per-invocation wall times: 50.05 s (first summary timestamp 2026-12-20T10:39:54+0530, last 2026-12-20T10:40:50+0530).

## Env gate (fixed on every invocation)

`--env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0`

## Raw commands

All 24 invocations were run via `bench/run.py op` from the repo root, sequentially, with this exact form:

```bash
bench/run.py op iter31-s0a-ffnup-n256-c0-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n512-c1-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n1024-c2-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n2048-c3-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n2048-c4-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n1024-c5-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n512-c6-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffnup-n256-c7-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffnup_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n256-c0-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n512-c1-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n1024-c2-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n2048-c3-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n2048-c4-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n1024-c5-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n512-c6-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-ffndown-n256-c7-k10240 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=ffndown_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n256-c0-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n512-c1-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n1024-c2-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n2048-c3-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n2048-c4-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n2048" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n1024-c5-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n1024" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n512-c6-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n512" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
bench/run.py op iter31-s0a-attnq-n256-c7-k2560 /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 --case "iter31_tag=attnq_n256" --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
```

## Full result table

TFLOPS column is the exact printed value (ANSI codes around it stripped for the table; raw log contains ANSI bold/blue). `us/run` is the exact value parsed by `run.py` from the single matching perf row. Per-token `us/N` is arithmetic only.

| shape | c | N | k | tag | rc | us/run | per-token us/N | GFLOP/run | TFLOPS (printed) | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| ffnup | 0 | 256 | 2560 | `iter31-s0a-ffnup-n256-c0-k2560` | 0 | 2185.78 | 8.5382 | 13.42 | 6.14 | 2.66 |
| ffnup | 1 | 512 | 2560 | `iter31-s0a-ffnup-n512-c1-k2560` | 0 | 4371.49 | 8.5381 | 26.84 | 6.14 | 1.84 |
| ffnup | 2 | 1024 | 2560 | `iter31-s0a-ffnup-n1024-c2-k2560` | 0 | 9154.22 | 8.9397 | 53.69 | 5.86 | 1.87 |
| ffnup | 3 | 2048 | 2560 | `iter31-s0a-ffnup-n2048-c3-k2560` | 0 | 18184.87 | 8.8793 | 107.37 | 5.90 | 2.03 |
| ffnup | 4 | 2048 | 2560 | `iter31-s0a-ffnup-n2048-c4-k2560` | 0 | 18053.16 | 8.8150 | 107.37 | 5.95 | 1.91 |
| ffnup | 5 | 1024 | 2560 | `iter31-s0a-ffnup-n1024-c5-k2560` | 0 | 9240.29 | 9.0237 | 53.69 | 5.81 | 2.00 |
| ffnup | 6 | 512 | 2560 | `iter31-s0a-ffnup-n512-c6-k2560` | 0 | 4402.31 | 8.5983 | 26.84 | 6.10 | 1.83 |
| ffnup | 7 | 256 | 2560 | `iter31-s0a-ffnup-n256-c7-k2560` | 0 | 2200.75 | 8.5967 | 13.42 | 6.10 | 2.45 |
| ffndown | 0 | 256 | 10240 | `iter31-s0a-ffndown-n256-c0-k10240` | 0 | 2225.57 | 8.6936 | 13.42 | 6.03 | 1.97 |
| ffndown | 1 | 512 | 10240 | `iter31-s0a-ffndown-n512-c1-k10240` | 0 | 4497.67 | 8.7845 | 26.84 | 5.97 | 2.40 |
| ffndown | 2 | 1024 | 10240 | `iter31-s0a-ffndown-n1024-c2-k10240` | 0 | 9101.95 | 8.8886 | 53.69 | 5.90 | 1.97 |
| ffndown | 3 | 2048 | 10240 | `iter31-s0a-ffndown-n2048-c3-k10240` | 0 | 18224.47 | 8.8987 | 107.37 | 5.89 | 2.05 |
| ffndown | 4 | 2048 | 10240 | `iter31-s0a-ffndown-n2048-c4-k10240` | 0 | 18197.51 | 8.8855 | 107.37 | 5.90 | 2.04 |
| ffndown | 5 | 1024 | 10240 | `iter31-s0a-ffndown-n1024-c5-k10240` | 0 | 9175.82 | 8.9608 | 53.69 | 5.85 | 1.87 |
| ffndown | 6 | 512 | 10240 | `iter31-s0a-ffndown-n512-c6-k10240` | 0 | 4498.42 | 8.7860 | 26.84 | 5.97 | 2.49 |
| ffndown | 7 | 256 | 10240 | `iter31-s0a-ffndown-n256-c7-k10240` | 0 | 2225.83 | 8.6946 | 13.42 | 6.03 | 2.46 |
| attnq | 0 | 256 | 2560 | `iter31-s0a-attnq-n256-c0-k2560` | 0 | 877.06 | 3.4260 | 5.37 | 6.12 | 1.94 |
| attnq | 1 | 512 | 2560 | `iter31-s0a-attnq-n512-c1-k2560` | 0 | 1768.29 | 3.4537 | 10.74 | 6.07 | 1.82 |
| attnq | 2 | 1024 | 2560 | `iter31-s0a-attnq-n1024-c2-k2560` | 0 | 3725.70 | 3.6384 | 21.47 | 5.76 | 1.83 |
| attnq | 3 | 2048 | 2560 | `iter31-s0a-attnq-n2048-c3-k2560` | 0 | 7564.47 | 3.6936 | 42.95 | 5.68 | 2.44 |
| attnq | 4 | 2048 | 2560 | `iter31-s0a-attnq-n2048-c4-k2560` | 0 | 7608.31 | 3.7150 | 42.95 | 5.65 | 1.79 |
| attnq | 5 | 1024 | 2560 | `iter31-s0a-attnq-n1024-c5-k2560` | 0 | 3641.63 | 3.5563 | 21.47 | 5.90 | 2.36 |
| attnq | 6 | 512 | 2560 | `iter31-s0a-attnq-n512-c6-k2560` | 0 | 1767.58 | 3.4523 | 10.74 | 6.07 | 2.28 |
| attnq | 7 | 256 | 2560 | `iter31-s0a-attnq-n256-c7-k2560` | 0 | 876.83 | 3.4251 | 5.37 | 6.12 | 1.75 |

## Per-run validation details (full printed perf rows, log paths, summary.tsv row)

Every log contained exactly one `MUL_MAT(` perf row matching `iter31_tag=<shape>_n<N>`, `Backend ROCm0: OK`, `3/3 backends passed`, and no warning/error/fail/invalid/trap/no_device_code/NaN/abort lines (grep scan). Vulkan0 and CPU printed `Skipping` as normal for `--dev ROCm0`.

### `iter31-s0a-ffnup-n256-c0-k2560`

- rc: `0`; wall: `2.66 s`
- tag prefix: `iter31_tag=ffnup_n256`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n256-c0-k2560/op-MUL_MAT-iter31_tag_ffnup_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   464 runs -  2185.78 us/run -  13.42 GFLOP/run -   6.14 TFLOPS`
- summary.tsv row: `2026-12-20T10:39:54+0530	iter31-s0a-ffnup-n256-c0-k2560	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2185.78	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n512-c1-k2560`

- rc: `0`; wall: `1.84 s`
- tag prefix: `iter31_tag=ffnup_n512`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n512-c1-k2560/op-MUL_MAT-iter31_tag_ffnup_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   232 runs -  4371.49 us/run -  26.84 GFLOP/run -   6.14 TFLOPS`
- summary.tsv row: `2026-12-20T10:39:56+0530	iter31-s0a-ffnup-n512-c1-k2560	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4371.49	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n1024-c2-k2560`

- rc: `0`; wall: `1.87 s`
- tag prefix: `iter31_tag=ffnup_n1024`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n1024-c2-k2560/op-MUL_MAT-iter31_tag_ffnup_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 110 runs -  9154.22 us/run -  53.69 GFLOP/run -   5.86 TFLOPS`
- summary.tsv row: `2026-12-20T10:39:58+0530	iter31-s0a-ffnup-n1024-c2-k2560	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	9154.22	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n2048-c3-k2560`

- rc: `0`; wall: `2.03 s`
- tag prefix: `iter31_tag=ffnup_n2048`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n2048-c3-k2560/op-MUL_MAT-iter31_tag_ffnup_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  55 runs - 18184.87 us/run - 107.37 GFLOP/run -   5.90 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:00+0530	iter31-s0a-ffnup-n2048-c3-k2560	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	18184.87	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n2048-c4-k2560`

- rc: `0`; wall: `1.91 s`
- tag prefix: `iter31_tag=ffnup_n2048`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n2048-c4-k2560/op-MUL_MAT-iter31_tag_ffnup_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  56 runs - 18053.16 us/run - 107.37 GFLOP/run -   5.95 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:02+0530	iter31-s0a-ffnup-n2048-c4-k2560	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	18053.16	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n1024-c5-k2560`

- rc: `0`; wall: `2.00 s`
- tag prefix: `iter31_tag=ffnup_n1024`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n1024-c5-k2560/op-MUL_MAT-iter31_tag_ffnup_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 110 runs -  9240.29 us/run -  53.69 GFLOP/run -   5.81 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:04+0530	iter31-s0a-ffnup-n1024-c5-k2560	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	9240.29	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n512-c6-k2560`

- rc: `0`; wall: `1.83 s`
- tag prefix: `iter31_tag=ffnup_n512`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n512-c6-k2560/op-MUL_MAT-iter31_tag_ffnup_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   228 runs -  4402.31 us/run -  26.84 GFLOP/run -   6.10 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:06+0530	iter31-s0a-ffnup-n512-c6-k2560	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4402.31	us/run	test-backend-ops	-		`

### `iter31-s0a-ffnup-n256-c7-k2560`

- rc: `0`; wall: `2.45 s`
- tag prefix: `iter31_tag=ffnup_n256`; shape m,k: `10240,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffnup-n256-c7-k2560/op-MUL_MAT-iter31_tag_ffnup_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   456 runs -  2200.75 us/run -  13.42 GFLOP/run -   6.10 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:09+0530	iter31-s0a-ffnup-n256-c7-k2560	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2200.75	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n256-c0-k10240`

- rc: `0`; wall: `1.97 s`
- tag prefix: `iter31_tag=ffndown_n256`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n256-c0-k10240/op-MUL_MAT-iter31_tag_ffndown_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 456 runs -  2225.57 us/run -  13.42 GFLOP/run -   6.03 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:14+0530	iter31-s0a-ffndown-n256-c0-k10240	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2225.57	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n512-c1-k10240`

- rc: `0`; wall: `2.40 s`
- tag prefix: `iter31_tag=ffndown_n512`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n512-c1-k10240/op-MUL_MAT-iter31_tag_ffndown_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4497.67 us/run -  26.84 GFLOP/run -   5.97 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:17+0530	iter31-s0a-ffndown-n512-c1-k10240	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4497.67	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n1024-c2-k10240`

- rc: `0`; wall: `1.97 s`
- tag prefix: `iter31_tag=ffndown_n1024`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n1024-c2-k10240/op-MUL_MAT-iter31_tag_ffndown_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               110 runs -  9101.95 us/run -  53.69 GFLOP/run -   5.90 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:19+0530	iter31-s0a-ffndown-n1024-c2-k10240	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9101.95	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n2048-c3-k10240`

- rc: `0`; wall: `2.05 s`
- tag prefix: `iter31_tag=ffndown_n2048`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n2048-c3-k10240/op-MUL_MAT-iter31_tag_ffndown_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                55 runs - 18224.47 us/run - 107.37 GFLOP/run -   5.89 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:21+0530	iter31-s0a-ffndown-n2048-c3-k10240	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18224.47	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n2048-c4-k10240`

- rc: `0`; wall: `2.04 s`
- tag prefix: `iter31_tag=ffndown_n2048`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n2048-c4-k10240/op-MUL_MAT-iter31_tag_ffndown_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                55 runs - 18197.51 us/run - 107.37 GFLOP/run -   5.90 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:23+0530	iter31-s0a-ffndown-n2048-c4-k10240	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18197.51	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n1024-c5-k10240`

- rc: `0`; wall: `1.87 s`
- tag prefix: `iter31_tag=ffndown_n1024`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n1024-c5-k10240/op-MUL_MAT-iter31_tag_ffndown_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               110 runs -  9175.82 us/run -  53.69 GFLOP/run -   5.85 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:25+0530	iter31-s0a-ffndown-n1024-c5-k10240	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9175.82	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n512-c6-k10240`

- rc: `0`; wall: `2.49 s`
- tag prefix: `iter31_tag=ffndown_n512`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n512-c6-k10240/op-MUL_MAT-iter31_tag_ffndown_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4498.42 us/run -  26.84 GFLOP/run -   5.97 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:28+0530	iter31-s0a-ffndown-n512-c6-k10240	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4498.42	us/run	test-backend-ops	-		`

### `iter31-s0a-ffndown-n256-c7-k10240`

- rc: `0`; wall: `2.46 s`
- tag prefix: `iter31_tag=ffndown_n256`; shape m,k: `2560,10240`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-ffndown-n256-c7-k10240/op-MUL_MAT-iter31_tag_ffndown_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 456 runs -  2225.83 us/run -  13.42 GFLOP/run -   6.03 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:30+0530	iter31-s0a-ffndown-n256-c7-k10240	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2225.83	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n256-c0-k2560`

- rc: `0`; wall: `1.94 s`
- tag prefix: `iter31_tag=attnq_n256`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n256-c0-k2560/op-MUL_MAT-iter31_tag_attnq_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1159 runs -   877.06 us/run -   5.37 GFLOP/run -   6.12 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:36+0530	iter31-s0a-attnq-n256-c0-k2560	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	877.06	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n512-c1-k2560`

- rc: `0`; wall: `1.82 s`
- tag prefix: `iter31_tag=attnq_n512`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n512-c1-k2560/op-MUL_MAT-iter31_tag_attnq_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    570 runs -  1768.29 us/run -  10.74 GFLOP/run -   6.07 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:38+0530	iter31-s0a-attnq-n512-c1-k2560	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1768.29	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n1024-c2-k2560`

- rc: `0`; wall: `1.83 s`
- tag prefix: `iter31_tag=attnq_n1024`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n1024-c2-k2560/op-MUL_MAT-iter31_tag_attnq_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  270 runs -  3725.70 us/run -  21.47 GFLOP/run -   5.76 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:40+0530	iter31-s0a-attnq-n1024-c2-k2560	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3725.70	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n2048-c3-k2560`

- rc: `0`; wall: `2.44 s`
- tag prefix: `iter31_tag=attnq_n2048`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n2048-c3-k2560/op-MUL_MAT-iter31_tag_attnq_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  135 runs -  7564.47 us/run -  42.95 GFLOP/run -   5.68 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:42+0530	iter31-s0a-attnq-n2048-c3-k2560	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7564.47	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n2048-c4-k2560`

- rc: `0`; wall: `1.79 s`
- tag prefix: `iter31_tag=attnq_n2048`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n2048-c4-k2560/op-MUL_MAT-iter31_tag_attnq_n2048.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  132 runs -  7608.31 us/run -  42.95 GFLOP/run -   5.65 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:44+0530	iter31-s0a-attnq-n2048-c4-k2560	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7608.31	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n1024-c5-k2560`

- rc: `0`; wall: `2.36 s`
- tag prefix: `iter31_tag=attnq_n1024`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n1024-c5-k2560/op-MUL_MAT-iter31_tag_attnq_n1024.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  275 runs -  3641.63 us/run -  21.47 GFLOP/run -   5.90 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:46+0530	iter31-s0a-attnq-n1024-c5-k2560	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3641.63	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n512-c6-k2560`

- rc: `0`; wall: `2.28 s`
- tag prefix: `iter31_tag=attnq_n512`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n512-c6-k2560/op-MUL_MAT-iter31_tag_attnq_n512.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    570 runs -  1767.58 us/run -  10.74 GFLOP/run -   6.07 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:49+0530	iter31-s0a-attnq-n512-c6-k2560	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1767.58	us/run	test-backend-ops	-		`

### `iter31-s0a-attnq-n256-c7-k2560`

- rc: `0`; wall: `1.75 s`
- tag prefix: `iter31_tag=attnq_n256`; shape m,k: `4096,2560`
- log: `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0a-attnq-n256-c7-k2560/op-MUL_MAT-iter31_tag_attnq_n256.log`
- matching `MUL_MAT(` rows: 1
- printed row: `MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1159 runs -   876.83 us/run -   5.37 GFLOP/run -   6.12 TFLOPS`
- summary.tsv row: `2026-12-20T10:40:50+0530	iter31-s0a-attnq-n256-c7-k2560	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	876.83	us/run	test-backend-ops	-		`

## Failures / anomalies

- None observed: all 24 invocations rc=0, exactly one matching perf row each, no warning/error/failure marker in any log.
- Note (not a failure): `summary.tsv` `sha` field is `-` and `sclk` field is empty on all rows because `bench/run.py op` does not populate them; binary SHA-256 above is from direct `sha256sum` of the invoked binary before/after the matrix (same value).
- Note (not a failure): `/tmp/opencode/iter31-s0a/manifest.tsv` holds the raw manifest captured during the run (the embedded summary-row column in that scratch TSV was tab-truncated; the full `summary.tsv` rows are quoted below and in each run dir).


---

# iter31 Tier-1 correctness gate + Stage-0b A/B op sweep (2026-12-20, tester session 2)

Raw evidence only; no verdict/interpretation. Stage-0a section above is retained unchanged.

## Session preconditions and binary

- Repo: `/var/home/fine/gitclones/llama-cpp-860M`
- Binary: `/tmp/opencode/iter31-dist/bin/test-backend-ops`
- Binary SHA-256 (verified at session start and end): `f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9` (matches expected)
- `tuned-adm active` at session start: `Current active profile: gpu-first` (rc=0, daemon responsive)
- `/sys/firmware/acpi/platform_profile` at session start: `performance`
- Busy scan before start: no `llama-bench`, `llama-perplexity`, `llama-server`, `llama-mtmd-cli`, `rocprofv3`, `test-backend-ops`, `ninja`, `cc1plus`, `hipcc`, `llama-quantize`, `xz`, `zstd` processes (own shell command line excluded). `BENCH_ALLOW_BUSY` not set.
- Device: `--dev ROCm0`; log reports `AMD Radeon 860M Graphics, gfx1152 (0x1152), VMM: no, Wave Size: 32, VRAM: 22888 MiB`.
- Sysfs sclk `/sys/class/drm/card*/device/pp_dpm_sclk` at session start (idle read): `0: 600Mhz *`, `1: 1100Mhz`, `2: 3000Mhz` (card1 path per prior session; sampled again in Phase B).
- Env fixed on every Phase A invocation: `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, plus `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=<gate|invalid>`.
- Measurement entry point: `bench/run.py op` only, run sequentially from repo root.

## PHASE A — Tier-1 correctness (33 invocations, all rc=0)

### Exact command pattern

```bash
bench/run.py op <TAG> /tmp/opencode/iter31-dist/bin/test-backend-ops <OP> --test --dev ROCm0 --case "<CASE>" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=<GATE>
```

### Phase A result table

| tag | op | --case | gate | rc | pass count (parsed) | backends | ROCm0 OK | warning occurrences | failure markers | log |
|---|---|---|---|---|---|---|---:|---:|---:|---|
| `iter31-t1-q4-full-g0` | MUL_MAT | `type_a=q4_0` | `0` | 0 | 134/134 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q4-full-g0/op-MUL_MAT-type_a_q4_0.log` |
| `iter31-t1-q4-full-g1` | MUL_MAT | `type_a=q4_0` | `1` | 0 | 134/134 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q4-full-g1/op-MUL_MAT-type_a_q4_0.log` |
| `iter31-t1-eval-m128-n256-g0` | MUL_MAT | `iter31_tag=eval_m128_n256` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n256-g0/op-MUL_MAT-iter31_tag_eval_m128_n256.log` |
| `iter31-t1-eval-m128-n256-g1` | MUL_MAT | `iter31_tag=eval_m128_n256` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n256-g1/op-MUL_MAT-iter31_tag_eval_m128_n256.log` |
| `iter31-t1-eval-m128-n300-g0` | MUL_MAT | `iter31_tag=eval_m128_n300` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n300-g0/op-MUL_MAT-iter31_tag_eval_m128_n300.log` |
| `iter31-t1-eval-m128-n300-g1` | MUL_MAT | `iter31_tag=eval_m128_n300` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n300-g1/op-MUL_MAT-iter31_tag_eval_m128_n300.log` |
| `iter31-t1-eval-m128-n512-g0` | MUL_MAT | `iter31_tag=eval_m128_n512` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n512-g0/op-MUL_MAT-iter31_tag_eval_m128_n512.log` |
| `iter31-t1-eval-m128-n512-g1` | MUL_MAT | `iter31_tag=eval_m128_n512` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n512-g1/op-MUL_MAT-iter31_tag_eval_m128_n512.log` |
| `iter31-t1-eval-m128-n1024-g0` | MUL_MAT | `iter31_tag=eval_m128_n1024` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n1024-g0/op-MUL_MAT-iter31_tag_eval_m128_n1024.log` |
| `iter31-t1-eval-m128-n1024-g1` | MUL_MAT | `iter31_tag=eval_m128_n1024` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n1024-g1/op-MUL_MAT-iter31_tag_eval_m128_n1024.log` |
| `iter31-t1-eval-m128-n2048-g0` | MUL_MAT | `iter31_tag=eval_m128_n2048` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n2048-g0/op-MUL_MAT-iter31_tag_eval_m128_n2048.log` |
| `iter31-t1-eval-m128-n2048-g1` | MUL_MAT | `iter31_tag=eval_m128_n2048` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m128-n2048-g1/op-MUL_MAT-iter31_tag_eval_m128_n2048.log` |
| `iter31-t1-eval-m129-n256-g0` | MUL_MAT | `iter31_tag=eval_m129_n256` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n256-g0/op-MUL_MAT-iter31_tag_eval_m129_n256.log` |
| `iter31-t1-eval-m129-n256-g1` | MUL_MAT | `iter31_tag=eval_m129_n256` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n256-g1/op-MUL_MAT-iter31_tag_eval_m129_n256.log` |
| `iter31-t1-eval-m129-n300-g0` | MUL_MAT | `iter31_tag=eval_m129_n300` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n300-g0/op-MUL_MAT-iter31_tag_eval_m129_n300.log` |
| `iter31-t1-eval-m129-n300-g1` | MUL_MAT | `iter31_tag=eval_m129_n300` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n300-g1/op-MUL_MAT-iter31_tag_eval_m129_n300.log` |
| `iter31-t1-eval-m129-n512-g0` | MUL_MAT | `iter31_tag=eval_m129_n512` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n512-g0/op-MUL_MAT-iter31_tag_eval_m129_n512.log` |
| `iter31-t1-eval-m129-n512-g1` | MUL_MAT | `iter31_tag=eval_m129_n512` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n512-g1/op-MUL_MAT-iter31_tag_eval_m129_n512.log` |
| `iter31-t1-eval-m129-n1024-g0` | MUL_MAT | `iter31_tag=eval_m129_n1024` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n1024-g0/op-MUL_MAT-iter31_tag_eval_m129_n1024.log` |
| `iter31-t1-eval-m129-n1024-g1` | MUL_MAT | `iter31_tag=eval_m129_n1024` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n1024-g1/op-MUL_MAT-iter31_tag_eval_m129_n1024.log` |
| `iter31-t1-eval-m129-n2048-g0` | MUL_MAT | `iter31_tag=eval_m129_n2048` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n2048-g0/op-MUL_MAT-iter31_tag_eval_m129_n2048.log` |
| `iter31-t1-eval-m129-n2048-g1` | MUL_MAT | `iter31_tag=eval_m129_n2048` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m129-n2048-g1/op-MUL_MAT-iter31_tag_eval_m129_n2048.log` |
| `iter31-t1-eval-m64-n256-g0` | MUL_MAT | `iter31_tag=eval_m64_n256` | `0` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m64-n256-g0/op-MUL_MAT-iter31_tag_eval_m64_n256.log` |
| `iter31-t1-eval-m64-n256-g1` | MUL_MAT | `iter31_tag=eval_m64_n256` | `1` | 0 | 1/1 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-eval-m64-n256-g1/op-MUL_MAT-iter31_tag_eval_m64_n256.log` |
| `iter31-t1-q8-full-g0` | MUL_MAT | `type_a=q8_0` | `0` | 0 | 129/129 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q8-full-g0/op-MUL_MAT-type_a_q8_0.log` |
| `iter31-t1-q8-full-g1` | MUL_MAT | `type_a=q8_0` | `1` | 0 | 129/129 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q8-full-g1/op-MUL_MAT-type_a_q8_0.log` |
| `iter31-t1-q4k-full-g0` | MUL_MAT | `type_a=q4_K` | `0` | 0 | 159/159 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q4k-full-g0/op-MUL_MAT-type_a_q4_K.log` |
| `iter31-t1-q4k-full-g1` | MUL_MAT | `type_a=q4_K` | `1` | 0 | 159/159 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-q4k-full-g1/op-MUL_MAT-type_a_q4_K.log` |
| `iter31-t1-id-q4-g0` | MUL_MAT_ID | `type_a=q4_0` | `0` | 0 | 146/146 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-id-q4-g0/op-MUL_MAT_ID-type_a_q4_0.log` |
| `iter31-t1-id-q4-g1` | MUL_MAT_ID | `type_a=q4_0` | `1` | 0 | 146/146 | 3/3 | yes | 0 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-id-q4-g1/op-MUL_MAT_ID-type_a_q4_0.log` |
| `iter31-t1-invalid--1` | MUL_MAT | `iter31_tag=eval_m128_n256` | `-1` | 0 | 1/1 | 3/3 | yes | 1 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-invalid--1/op-MUL_MAT-iter31_tag_eval_m128_n256.log` |
| `iter31-t1-invalid-999` | MUL_MAT | `iter31_tag=eval_m128_n256` | `999` | 0 | 1/1 | 3/3 | yes | 1 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-invalid-999/op-MUL_MAT-iter31_tag_eval_m128_n256.log` |
| `iter31-t1-invalid-abc` | MUL_MAT | `iter31_tag=eval_m128_n256` | `abc` | 0 | 1/1 | 3/3 | yes | 1 | 0 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-t1-invalid-abc/op-MUL_MAT-iter31_tag_eval_m128_n256.log` |

Phase A aggregate validation: **ALL 33 ROWS MATCH EXPECTED (pass count, 3/3 backends, ROCm0 OK, marker=0, warning count as expected)**.

### Targeted eval row verification

Every targeted eval log contained exactly one printed `MUL_MAT(...)` row with the intended `iter31_tag=eval_<m>_n<N>` and `OK`; example line shape: `MUL_MAT(type_a=q4_0,type_b=f32,m=128,n=256,k=256,...,iter31_tag=eval_m128_n256): OK`. Counts: m128_n{256,300,512,1024,2048} and m129_n{256,300,512,1024,2048} and m64_n256 all 1 matching row per log, each `1/1 tests passed`, `3/3 backends passed` (ROCm0 OK; Vulkan0/CPU Skipping).

### Invalid gate value warning details

Each invalid-value log has exactly one warning line (regex `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER: unknown value` count = 1), emitted once before `Testing 3 devices`, and the zero-argument words `warning`/`warn` do NOT appear in the message text (exact strings below):

```text
iter31-t1-invalid--1:  GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER: unknown value '-1'. Available: '0', '1'.
iter31-t1-invalid-999: GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER: unknown value '999'. Available: '0', '1'.
iter31-t1-invalid-abc: GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER: unknown value 'abc'. Available: '0', '1'.
```

All three invalid-value runs: rc=0, `1/1 tests passed` (equal to targeted gate0 `iter31-t1-eval-m128-n256-g0`), `3/3 backends passed`, zero failure markers.

### Phase A summary.tsv rows (quoted from each run dir)

```tsv
2026-12-20T10:45:05+0530	iter31-t1-q4-full-g0	op-test	MUL_MAT:type_a=q4_0	ROCm0	1	134/134	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:14+0530	iter31-t1-q4-full-g1	op-test	MUL_MAT:type_a=q4_0	ROCm0	1	134/134	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:23+0530	iter31-t1-eval-m128-n256-g0	op-test	MUL_MAT:iter31_tag=eval_m128_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:24+0530	iter31-t1-eval-m128-n256-g1	op-test	MUL_MAT:iter31_tag=eval_m128_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:25+0530	iter31-t1-eval-m128-n300-g0	op-test	MUL_MAT:iter31_tag=eval_m128_n300	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:26+0530	iter31-t1-eval-m128-n300-g1	op-test	MUL_MAT:iter31_tag=eval_m128_n300	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:27+0530	iter31-t1-eval-m128-n512-g0	op-test	MUL_MAT:iter31_tag=eval_m128_n512	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:28+0530	iter31-t1-eval-m128-n512-g1	op-test	MUL_MAT:iter31_tag=eval_m128_n512	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:29+0530	iter31-t1-eval-m128-n1024-g0	op-test	MUL_MAT:iter31_tag=eval_m128_n1024	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:31+0530	iter31-t1-eval-m128-n1024-g1	op-test	MUL_MAT:iter31_tag=eval_m128_n1024	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:31+0530	iter31-t1-eval-m128-n2048-g0	op-test	MUL_MAT:iter31_tag=eval_m128_n2048	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:33+0530	iter31-t1-eval-m128-n2048-g1	op-test	MUL_MAT:iter31_tag=eval_m128_n2048	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:34+0530	iter31-t1-eval-m129-n256-g0	op-test	MUL_MAT:iter31_tag=eval_m129_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:35+0530	iter31-t1-eval-m129-n256-g1	op-test	MUL_MAT:iter31_tag=eval_m129_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:36+0530	iter31-t1-eval-m129-n300-g0	op-test	MUL_MAT:iter31_tag=eval_m129_n300	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:38+0530	iter31-t1-eval-m129-n300-g1	op-test	MUL_MAT:iter31_tag=eval_m129_n300	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:38+0530	iter31-t1-eval-m129-n512-g0	op-test	MUL_MAT:iter31_tag=eval_m129_n512	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:39+0530	iter31-t1-eval-m129-n512-g1	op-test	MUL_MAT:iter31_tag=eval_m129_n512	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:41+0530	iter31-t1-eval-m129-n1024-g0	op-test	MUL_MAT:iter31_tag=eval_m129_n1024	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:42+0530	iter31-t1-eval-m129-n1024-g1	op-test	MUL_MAT:iter31_tag=eval_m129_n1024	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:44+0530	iter31-t1-eval-m129-n2048-g0	op-test	MUL_MAT:iter31_tag=eval_m129_n2048	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:45+0530	iter31-t1-eval-m129-n2048-g1	op-test	MUL_MAT:iter31_tag=eval_m129_n2048	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:45+0530	iter31-t1-eval-m64-n256-g0	op-test	MUL_MAT:iter31_tag=eval_m64_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:45:47+0530	iter31-t1-eval-m64-n256-g1	op-test	MUL_MAT:iter31_tag=eval_m64_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:45:59+0530	iter31-t1-q8-full-g0	op-test	MUL_MAT:type_a=q8_0	ROCm0	1	129/129	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:46:03+0530	iter31-t1-q8-full-g1	op-test	MUL_MAT:type_a=q8_0	ROCm0	1	129/129	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:46:10+0530	iter31-t1-q4k-full-g0	op-test	MUL_MAT:type_a=q4_K	ROCm0	1	159/159	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:46:19+0530	iter31-t1-q4k-full-g1	op-test	MUL_MAT:type_a=q4_K	ROCm0	1	159/159	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:46:27+0530	iter31-t1-id-q4-g0	op-test	MUL_MAT_ID:type_a=q4_0	ROCm0	1	146/146	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=0
2026-12-20T10:46:34+0530	iter31-t1-id-q4-g1	op-test	MUL_MAT_ID:type_a=q4_0	ROCm0	1	146/146	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=1
2026-12-20T10:46:41+0530	iter31-t1-invalid--1	op-test	MUL_MAT:iter31_tag=eval_m128_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=-1
2026-12-20T10:46:43+0530	iter31-t1-invalid-999	op-test	MUL_MAT:iter31_tag=eval_m128_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=999
2026-12-20T10:46:44+0530	iter31-t1-invalid-abc	op-test	MUL_MAT:iter31_tag=eval_m128_n256	ROCm0	1	1/1	passed	test-backend-ops	-		env=GGML_CUDA_MMVQ_FQ=2,LLAMA_IDX_K_RAW=1,GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=abc
```

### Phase A failures / anomalies

- None. All 33 invocations rc=0, expected pass counts (full Q4_0 134/134 both gates; Q8_0 129/129 both gates; Q4_K 159/159 both gates; MUL_MAT_ID Q4_0 146/146 both gates; all 22 targeted eval runs 1/1 with intended tag row; invalid values 1/1 with one warning each), 3/3 backends passed, zero failure markers.
- Note: `run.py op` summary `.sha` field is `-` and `.sclk` field empty (harness limitation, same as Stage-0a); binary SHA verified directly before/after.
### PHASE B — Stage-0b A/B perf sweep (64 invocations, all rc=0)

All 64 perf invocations used the same binary (`test-backend-ops`, SHA-256 `f44e51d3f556e441cd0d27929986304a295c08994e845aba5fbca8422c7550a9`), fixed env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, arm env `GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=<0|1>`, `--dev ROCm0`, executed sequentially via `bench/run.py op` from repo root. `BENCH_ALLOW_BUSY` was not set.

Exact command form per row:

```bash
bench/run.py op <RUN_TAG> /tmp/opencode/iter31-dist/bin/test-backend-ops MUL_MAT --dev ROCm0 \
  --case "iter31_tag=<shape>_n<N>" \
  --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 \
  --env GGML_CUDA_MMQ_RDNA35_DENSE_ROWINNER=<GATE>
```

Cycle 1: shapes `ffnup` (m=10240,k=2560), `ffndown` (m=2560,k=10240), `attnq` (m=4096,k=2560) × N=256,512,1024,2048, arms order `0,1,1,0` per shape/N block, run tags `iter31-s0b-<shape>-n<N>-g<0|1>-c1-s<0..3>` = 48 runs. Cycle 2 (mandatory): `ffnup`, `ffndown` at N=512,2048, same `0,1,1,0` order, tags `...-c2-s<0..3>` = 16 runs. No cycle 3 run (not instructed).

Row validation per invocation: rc=0; exactly 1 printed `MUL_MAT(` row; full shape prefix (`type_a=q4_0,type_b=f32,m,k,n,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=<shape>_n<N>`) matched; `3/3 backends passed` present; `Backend ROCm0: OK` present; marker scan (`FAIL|ERROR|trap|NO_DEVICE_CODE|fallback|fatal|warning|warn`, case-insensitive) count 0; run-dir `summary.tsv` us value equals parsed us/run.

### Clock sampling method

`/sys/class/drm/card1/device/pp_dpm_sclk` was read by the orchestration driver immediately before launching each `bench/run.py op`, repeatedly every 0.15 s while the invocation was running (stored as a list of active-state MHz readings; active state = line containing `*` in the sysfs file), and immediately after the process exited. Reads are tiny sysfs text reads. Raw before/after active readings are listed in the main table; full raw state strings and full during-run reading lists are in the clock appendix below. Note: the active line jumped among states including 600/650-ish, ~1000–2400 MHz during short ~1–2 s timed runs; idle before/after could be ~650 MHz or ~2000–2300 MHz. Raw samples only; no clock claim is made here.

Full per-row JSON records (including exact raw sclk strings and wall/start/end times): `/tmp/opencode/iter31-test/phaseB_c1.jsonl` and `/tmp/opencode/iter31-test/phaseB_c2.jsonl`.

### Full 64-row raw table (ordered cycle, shape, N, s)

| shape | N | cycle | s | gate | run tag | case tag | rc | us/run | printed TFLOPS | us/N | row validation | sclk before→after (MHz) | during sclk min/mean/max (MHz, n) | wall (s) | log path |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|---|---|---:|---|
| ffnup | 256 | 1 | 0 | 0 | `iter31-s0b-ffnup-n256-g0-c1-s0` | `iter31_tag=ffnup_n256` | 0 | 2196.12 | 6.11 | 8.5786 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 600→1939 | 600/1009/2100 (n=18) | 2.714 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n256-g0-c1-s0/op-MUL_MAT-iter31_tag_ffnup_n256.log` |
| ffnup | 256 | 1 | 1 | 1 | `iter31-s0b-ffnup-n256-g1-c1-s1` | `iter31_tag=ffnup_n256` | 0 | 2243.98 | 5.98 | 8.7655 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1935→2162 | 1275/1783/2349 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n256-g1-c1-s1/op-MUL_MAT-iter31_tag_ffnup_n256.log` |
| ffnup | 256 | 1 | 2 | 1 | `iter31-s0b-ffnup-n256-g1-c1-s2` | `iter31_tag=ffnup_n256` | 0 | 2241.42 | 5.99 | 8.7555 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2162→2012 | 1087/1667/2245 (n=17) | 2.562 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n256-g1-c1-s2/op-MUL_MAT-iter31_tag_ffnup_n256.log` |
| ffnup | 256 | 1 | 3 | 0 | `iter31-s0b-ffnup-n256-g0-c1-s3` | `iter31_tag=ffnup_n256` | 0 | 2213.28 | 6.06 | 8.6456 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2009→2251 | 1423/1879/2404 (n=12) | 1.810 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n256-g0-c1-s3/op-MUL_MAT-iter31_tag_ffnup_n256.log` |
| ffnup | 512 | 1 | 0 | 0 | `iter31-s0b-ffnup-n512-g0-c1-s0` | `iter31_tag=ffnup_n512` | 0 | 4372.25 | 6.14 | 8.5396 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2251→2065 | 1422/1929/2391 (n=14) | 2.111 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g0-c1-s0/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 1 | 1 | 1 | `iter31-s0b-ffnup-n512-g1-c1-s1` | `iter31_tag=ffnup_n512` | 0 | 4358.37 | 6.16 | 8.5124 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2065→2018 | 1335/1854/2374 (n=14) | 2.110 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g1-c1-s1/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 1 | 2 | 1 | `iter31-s0b-ffnup-n512-g1-c1-s2` | `iter31_tag=ffnup_n512` | 0 | 4449.86 | 6.03 | 8.6911 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2018→2012 | 1314/1834/2370 (n=14) | 2.110 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g1-c1-s2/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 1 | 3 | 0 | `iter31-s0b-ffnup-n512-g0-c1-s3` | `iter31_tag=ffnup_n512` | 0 | 4384.94 | 6.12 | 8.5643 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2009→2049 | 1310/1820/2352 (n=14) | 2.112 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g0-c1-s3/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 1024 | 1 | 0 | 0 | `iter31-s0b-ffnup-n1024-g0-c1-s0` | `iter31_tag=ffnup_n1024` | 0 | 9193.40 | 5.84 | 8.9779 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2049→2086 | 1023/1598/2264 (n=17) | 2.562 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n1024-g0-c1-s0/op-MUL_MAT-iter31_tag_ffnup_n1024.log` |
| ffnup | 1024 | 1 | 1 | 1 | `iter31-s0b-ffnup-n1024-g1-c1-s1` | `iter31_tag=ffnup_n1024` | 0 | 8725.36 | 6.15 | 8.5209 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2086→2149 | 1097/1655/2311 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n1024-g1-c1-s1/op-MUL_MAT-iter31_tag_ffnup_n1024.log` |
| ffnup | 1024 | 1 | 2 | 1 | `iter31-s0b-ffnup-n1024-g1-c1-s2` | `iter31_tag=ffnup_n1024` | 0 | 8805.47 | 6.10 | 8.5991 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2149→2119 | 1107/1682/2301 (n=16) | 2.410 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n1024-g1-c1-s2/op-MUL_MAT-iter31_tag_ffnup_n1024.log` |
| ffnup | 1024 | 1 | 3 | 0 | `iter31-s0b-ffnup-n1024-g0-c1-s3` | `iter31_tag=ffnup_n1024` | 0 | 9259.59 | 5.80 | 9.0426 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2119→2115 | 1100/1667/2297 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n1024-g0-c1-s3/op-MUL_MAT-iter31_tag_ffnup_n1024.log` |
| ffnup | 2048 | 1 | 0 | 0 | `iter31-s0b-ffnup-n2048-g0-c1-s0` | `iter31_tag=ffnup_n2048` | 0 | 17970.34 | 5.98 | 8.7746 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2115→2143 | 1053/1614/2292 (n=17) | 2.563 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g0-c1-s0/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 1 | 1 | 1 | `iter31-s0b-ffnup-n2048-g1-c1-s1` | `iter31_tag=ffnup_n2048` | 0 | 17426.09 | 6.16 | 8.5088 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2143→1965 | 1054/1645/2279 (n=18) | 2.714 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g1-c1-s1/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 1 | 2 | 1 | `iter31-s0b-ffnup-n2048-g1-c1-s2` | `iter31_tag=ffnup_n2048` | 0 | 17443.98 | 6.16 | 8.5176 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1965→2096 | 1279/1782/2318 (n=14) | 2.113 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g1-c1-s2/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 1 | 3 | 0 | `iter31-s0b-ffnup-n2048-g0-c1-s3` | `iter31_tag=ffnup_n2048` | 0 | 18370.89 | 5.84 | 8.9702 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2096→2209 | 1374/1883/2405 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g0-c1-s3/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffndown | 256 | 1 | 0 | 0 | `iter31-s0b-ffndown-n256-g0-c1-s0` | `iter31_tag=ffndown_n256` | 0 | 2187.72 | 6.14 | 8.5458 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2209→2256 | 1409/1899/2405 (n=13) | 1.963 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n256-g0-c1-s0/op-MUL_MAT-iter31_tag_ffndown_n256.log` |
| ffndown | 256 | 1 | 1 | 1 | `iter31-s0b-ffndown-n256-g1-c1-s1` | `iter31_tag=ffndown_n256` | 0 | 2204.02 | 6.09 | 8.6095 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2256→2093 | 1142/1734/2281 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n256-g1-c1-s1/op-MUL_MAT-iter31_tag_ffndown_n256.log` |
| ffndown | 256 | 1 | 2 | 1 | `iter31-s0b-ffndown-n256-g1-c1-s2` | `iter31_tag=ffndown_n256` | 0 | 2242.47 | 5.99 | 8.7596 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2093→1979 | 1076/1649/2256 (n=17) | 2.564 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n256-g1-c1-s2/op-MUL_MAT-iter31_tag_ffndown_n256.log` |
| ffndown | 256 | 1 | 3 | 0 | `iter31-s0b-ffndown-n256-g0-c1-s3` | `iter31_tag=ffndown_n256` | 0 | 2200.31 | 6.10 | 8.5950 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1979→2179 | 1293/1793/2368 (n=13) | 1.960 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n256-g0-c1-s3/op-MUL_MAT-iter31_tag_ffndown_n256.log` |
| ffndown | 512 | 1 | 0 | 0 | `iter31-s0b-ffndown-n512-g0-c1-s0` | `iter31_tag=ffndown_n512` | 0 | 4516.66 | 5.94 | 8.8216 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2179→2131 | 1116/1693/2313 (n=16) | 2.415 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g0-c1-s0/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 1 | 1 | 1 | `iter31-s0b-ffndown-n512-g1-c1-s1` | `iter31_tag=ffndown_n512` | 0 | 4525.25 | 5.93 | 8.8384 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2131→2058 | 1073/1643/2243 (n=17) | 2.566 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g1-c1-s1/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 1 | 2 | 1 | `iter31-s0b-ffndown-n512-g1-c1-s2` | `iter31_tag=ffndown_n512` | 0 | 4546.08 | 5.90 | 8.8791 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2058→2091 | 1078/1644/2277 (n=16) | 2.413 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g1-c1-s2/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 1 | 3 | 0 | `iter31-s0b-ffndown-n512-g0-c1-s3` | `iter31_tag=ffndown_n512` | 0 | 4489.12 | 5.98 | 8.7678 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2091→2204 | 1348/1852/2392 (n=13) | 1.958 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g0-c1-s3/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 1024 | 1 | 0 | 0 | `iter31-s0b-ffndown-n1024-g0-c1-s0` | `iter31_tag=ffndown_n1024` | 0 | 9134.75 | 5.88 | 8.9207 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2204→2076 | 1400/1895/2368 (n=14) | 2.111 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n1024-g0-c1-s0/op-MUL_MAT-iter31_tag_ffndown_n1024.log` |
| ffndown | 1024 | 1 | 1 | 1 | `iter31-s0b-ffndown-n1024-g1-c1-s1` | `iter31_tag=ffndown_n1024` | 0 | 9056.68 | 5.93 | 8.8444 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2076→1952 | 1030/1619/2273 (n=18) | 2.713 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n1024-g1-c1-s1/op-MUL_MAT-iter31_tag_ffndown_n1024.log` |
| ffndown | 1024 | 1 | 2 | 1 | `iter31-s0b-ffndown-n1024-g1-c1-s2` | `iter31_tag=ffndown_n1024` | 0 | 9013.35 | 5.96 | 8.8021 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1952→2118 | 1059/1603/2295 (n=16) | 2.412 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n1024-g1-c1-s2/op-MUL_MAT-iter31_tag_ffndown_n1024.log` |
| ffndown | 1024 | 1 | 3 | 0 | `iter31-s0b-ffndown-n1024-g0-c1-s3` | `iter31_tag=ffndown_n1024` | 0 | 9136.35 | 5.88 | 8.9222 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2118→2024 | 1081/1648/2245 (n=17) | 2.567 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n1024-g0-c1-s3/op-MUL_MAT-iter31_tag_ffndown_n1024.log` |
| ffndown | 2048 | 1 | 0 | 0 | `iter31-s0b-ffndown-n2048-g0-c1-s0` | `iter31_tag=ffndown_n2048` | 0 | 18200.69 | 5.90 | 8.8871 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2024→2133 | 1262/1781/2319 (n=14) | 2.111 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g0-c1-s0/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 1 | 1 | 1 | `iter31-s0b-ffndown-n2048-g1-c1-s1` | `iter31_tag=ffndown_n2048` | 0 | 17967.34 | 5.98 | 8.7731 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2133→2149 | 1298/1828/2343 (n=14) | 2.115 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g1-c1-s1/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 1 | 2 | 1 | `iter31-s0b-ffndown-n2048-g1-c1-s2` | `iter31_tag=ffndown_n2048` | 0 | 18096.88 | 5.93 | 8.8364 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2149→1990 | 1045/1639/2265 (n=18) | 2.716 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g1-c1-s2/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 1 | 3 | 0 | `iter31-s0b-ffndown-n2048-g0-c1-s3` | `iter31_tag=ffndown_n2048` | 0 | 18176.38 | 5.91 | 8.8752 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1990→1954 | 1008/1594/2273 (n=18) | 2.716 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g0-c1-s3/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| attnq | 256 | 1 | 0 | 0 | `iter31-s0b-attnq-n256-g0-c1-s0` | `iter31_tag=attnq_n256` | 0 | 876.49 | 6.13 | 3.4238 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1954→2160 | 1429/1904/2363 (n=12) | 1.809 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n256-g0-c1-s0/op-MUL_MAT-iter31_tag_attnq_n256.log` |
| attnq | 256 | 1 | 1 | 1 | `iter31-s0b-attnq-n256-g1-c1-s1` | `iter31_tag=attnq_n256` | 0 | 898.45 | 5.98 | 3.5096 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2160→2085 | 1115/1695/2268 (n=16) | 2.411 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n256-g1-c1-s1/op-MUL_MAT-iter31_tag_attnq_n256.log` |
| attnq | 256 | 1 | 2 | 1 | `iter31-s0b-attnq-n256-g1-c1-s2` | `iter31_tag=attnq_n256` | 0 | 898.91 | 5.97 | 3.5114 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2085→2250 | 1455/1920/2423 (n=12) | 1.811 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n256-g1-c1-s2/op-MUL_MAT-iter31_tag_attnq_n256.log` |
| attnq | 256 | 1 | 3 | 0 | `iter31-s0b-attnq-n256-g0-c1-s3` | `iter31_tag=attnq_n256` | 0 | 877.36 | 6.12 | 3.4272 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2250→2277 | 1550/1995/2448 (n=12) | 1.810 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n256-g0-c1-s3/op-MUL_MAT-iter31_tag_attnq_n256.log` |
| attnq | 512 | 1 | 0 | 0 | `iter31-s0b-attnq-n512-g0-c1-s0` | `iter31_tag=attnq_n512` | 0 | 1765.72 | 6.08 | 3.4487 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2277→2042 | 1203/1776/2293 (n=16) | 2.413 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n512-g0-c1-s0/op-MUL_MAT-iter31_tag_attnq_n512.log` |
| attnq | 512 | 1 | 1 | 1 | `iter31-s0b-attnq-n512-g1-c1-s1` | `iter31_tag=attnq_n512` | 0 | 1799.13 | 5.97 | 3.5139 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2042→2023 | 1118/1680/2268 (n=16) | 2.412 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n512-g1-c1-s1/op-MUL_MAT-iter31_tag_attnq_n512.log` |
| attnq | 512 | 1 | 2 | 1 | `iter31-s0b-attnq-n512-g1-c1-s2` | `iter31_tag=attnq_n512` | 0 | 1744.92 | 6.15 | 3.4080 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2023→2003 | 1120/1681/2275 (n=16) | 2.412 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n512-g1-c1-s2/op-MUL_MAT-iter31_tag_attnq_n512.log` |
| attnq | 512 | 1 | 3 | 0 | `iter31-s0b-attnq-n512-g0-c1-s3` | `iter31_tag=attnq_n512` | 0 | 1814.37 | 5.92 | 3.5437 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2003→2043 | 1414/1905/2402 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n512-g0-c1-s3/op-MUL_MAT-iter31_tag_attnq_n512.log` |
| attnq | 1024 | 1 | 0 | 0 | `iter31-s0b-attnq-n1024-g0-c1-s0` | `iter31_tag=attnq_n1024` | 0 | 3700.40 | 5.80 | 3.6137 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2043→2087 | 1435/1912/2394 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n1024-g0-c1-s0/op-MUL_MAT-iter31_tag_attnq_n1024.log` |
| attnq | 1024 | 1 | 1 | 1 | `iter31-s0b-attnq-n1024-g1-c1-s1` | `iter31_tag=attnq_n1024` | 0 | 3641.07 | 5.90 | 3.5557 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2087→2098 | 1086/1655/2277 (n=16) | 2.411 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n1024-g1-c1-s1/op-MUL_MAT-iter31_tag_attnq_n1024.log` |
| attnq | 1024 | 1 | 2 | 1 | `iter31-s0b-attnq-n1024-g1-c1-s2` | `iter31_tag=attnq_n1024` | 0 | 3616.18 | 5.94 | 3.5314 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2098→2083 | 1460/1934/2402 (n=13) | 1.960 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n1024-g1-c1-s2/op-MUL_MAT-iter31_tag_attnq_n1024.log` |
| attnq | 1024 | 1 | 3 | 0 | `iter31-s0b-attnq-n1024-g0-c1-s3` | `iter31_tag=attnq_n1024` | 0 | 3877.78 | 5.54 | 3.7869 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2083→2199 | 1466/1954/2398 (n=12) | 1.811 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n1024-g0-c1-s3/op-MUL_MAT-iter31_tag_attnq_n1024.log` |
| attnq | 2048 | 1 | 0 | 0 | `iter31-s0b-attnq-n2048-g0-c1-s0` | `iter31_tag=attnq_n2048` | 0 | 7580.25 | 5.67 | 3.7013 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2199→2070 | 1154/1721/2265 (n=16) | 2.413 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n2048-g0-c1-s0/op-MUL_MAT-iter31_tag_attnq_n2048.log` |
| attnq | 2048 | 1 | 1 | 1 | `iter31-s0b-attnq-n2048-g1-c1-s1` | `iter31_tag=attnq_n2048` | 0 | 7253.65 | 5.92 | 3.5418 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2070→2043 | 1135/1676/2262 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n2048-g1-c1-s1/op-MUL_MAT-iter31_tag_attnq_n2048.log` |
| attnq | 2048 | 1 | 2 | 1 | `iter31-s0b-attnq-n2048-g1-c1-s2` | `iter31_tag=attnq_n2048` | 0 | 7172.27 | 5.99 | 3.5021 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2043→2271 | 1441/1902/2418 (n=12) | 1.811 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n2048-g1-c1-s2/op-MUL_MAT-iter31_tag_attnq_n2048.log` |
| attnq | 2048 | 1 | 3 | 0 | `iter31-s0b-attnq-n2048-g0-c1-s3` | `iter31_tag=attnq_n2048` | 0 | 7548.32 | 5.69 | 3.6857 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2271→2300 | 1565/2019/2465 (n=12) | 1.811 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-attnq-n2048-g0-c1-s3/op-MUL_MAT-iter31_tag_attnq_n2048.log` |
| ffnup | 512 | 2 | 0 | 0 | `iter31-s0b-ffnup-n512-g0-c2-s0` | `iter31_tag=ffnup_n512` | 0 | 4433.66 | 6.05 | 8.6595 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 661→2014 | 652/1181/2165 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g0-c2-s0/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 2 | 1 | 1 | `iter31-s0b-ffnup-n512-g1-c2-s1` | `iter31_tag=ffnup_n512` | 0 | 4483.42 | 5.99 | 8.7567 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2010→2001 | 1123/1673/2269 (n=16) | 2.412 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g1-c2-s1/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 2 | 2 | 1 | `iter31-s0b-ffnup-n512-g1-c2-s2` | `iter31_tag=ffnup_n512` | 0 | 4406.75 | 6.09 | 8.6069 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2001→2138 | 1470/1935/2381 (n=12) | 1.809 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g1-c2-s2/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 512 | 2 | 3 | 0 | `iter31-s0b-ffnup-n512-g0-c2-s3` | `iter31_tag=ffnup_n512` | 0 | 4528.46 | 5.93 | 8.8446 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2138→2011 | 1083/1667/2258 (n=17) | 2.563 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n512-g0-c2-s3/op-MUL_MAT-iter31_tag_ffnup_n512.log` |
| ffnup | 2048 | 2 | 0 | 0 | `iter31-s0b-ffnup-n2048-g0-c2-s0` | `iter31_tag=ffnup_n2048` | 0 | 18572.78 | 5.78 | 9.0687 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2011→2103 | 1017/1581/2285 (n=17) | 2.562 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g0-c2-s0/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 2 | 1 | 1 | `iter31-s0b-ffnup-n2048-g1-c2-s1` | `iter31_tag=ffnup_n2048` | 0 | 17486.21 | 6.14 | 8.5382 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2103→2172 | 1103/1659/2310 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g1-c2-s1/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 2 | 2 | 1 | `iter31-s0b-ffnup-n2048-g1-c2-s2` | `iter31_tag=ffnup_n2048` | 0 | 17470.12 | 6.15 | 8.5303 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2172→1987 | 1127/1716/2313 (n=17) | 2.564 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g1-c2-s2/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffnup | 2048 | 2 | 3 | 0 | `iter31-s0b-ffnup-n2048-g0-c2-s3` | `iter31_tag=ffnup_n2048` | 0 | 18380.85 | 5.84 | 8.9750 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 1987→2114 | 1289/1781/2315 (n=14) | 2.109 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffnup-n2048-g0-c2-s3/op-MUL_MAT-iter31_tag_ffnup_n2048.log` |
| ffndown | 512 | 2 | 0 | 0 | `iter31-s0b-ffndown-n512-g0-c2-s0` | `iter31_tag=ffndown_n512` | 0 | 4497.39 | 5.97 | 8.7840 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2114→2092 | 1098/1669/2284 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g0-c2-s0/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 2 | 1 | 1 | `iter31-s0b-ffndown-n512-g1-c2-s1` | `iter31_tag=ffndown_n512` | 0 | 4495.00 | 5.97 | 8.7793 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2092→2067 | 1108/1672/2252 (n=16) | 2.414 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g1-c2-s1/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 2 | 2 | 1 | `iter31-s0b-ffndown-n512-g1-c2-s2` | `iter31_tag=ffndown_n512` | 0 | 4517.56 | 5.94 | 8.8234 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2067→2028 | 1050/1620/2237 (n=17) | 2.567 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g1-c2-s2/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 512 | 2 | 3 | 0 | `iter31-s0b-ffndown-n512-g0-c2-s3` | `iter31_tag=ffndown_n512` | 0 | 4469.12 | 6.01 | 8.7287 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2028→2049 | 1114/1655/2252 (n=16) | 2.415 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n512-g0-c2-s3/op-MUL_MAT-iter31_tag_ffndown_n512.log` |
| ffndown | 2048 | 2 | 0 | 0 | `iter31-s0b-ffndown-n2048-g0-c2-s0` | `iter31_tag=ffndown_n2048` | 0 | 18186.53 | 5.90 | 8.8801 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2049→2180 | 1352/1858/2378 (n=13) | 1.961 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g0-c2-s0/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 2 | 1 | 1 | `iter31-s0b-ffndown-n2048-g1-c2-s1` | `iter31_tag=ffndown_n2048` | 0 | 18083.75 | 5.94 | 8.8300 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2180→2165 | 1347/1860/2353 (n=14) | 2.110 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g1-c2-s1/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 2 | 2 | 1 | `iter31-s0b-ffndown-n2048-g1-c2-s2` | `iter31_tag=ffndown_n2048` | 0 | 18065.04 | 5.94 | 8.8208 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2165→2170 | 1314/1845/2363 (n=14) | 2.112 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g1-c2-s2/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |
| ffndown | 2048 | 2 | 3 | 0 | `iter31-s0b-ffndown-n2048-g0-c2-s3` | `iter31_tag=ffndown_n2048` | 0 | 18242.42 | 5.89 | 8.9074 | 1 row, shape OK, 3/3 backends, ROCm0 OK, markers 0 | 2170→2178 | 1301/1838/2372 (n=14) | 2.110 | `/var/home/fine/llama-swap/bench/direct/results/runs/iter31-s0b-ffndown-n2048-g0-c2-s3/op-MUL_MAT-iter31_tag_ffndown_n2048.log` |

### Full printed perf rows (ANSI stripped, one per invocation)

```text
iter31-s0b-ffnup-n256-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   456 runs -  2196.12 us/run -  13.42 GFLOP/run -   6.11 TFLOPS
iter31-s0b-ffnup-n256-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   448 runs -  2243.98 us/run -  13.42 GFLOP/run -   5.98 TFLOPS
iter31-s0b-ffnup-n256-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   448 runs -  2241.42 us/run -  13.42 GFLOP/run -   5.99 TFLOPS
iter31-s0b-ffnup-n256-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n256):                   456 runs -  2213.28 us/run -  13.42 GFLOP/run -   6.06 TFLOPS
iter31-s0b-ffnup-n512-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   232 runs -  4372.25 us/run -  26.84 GFLOP/run -   6.14 TFLOPS
iter31-s0b-ffnup-n512-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   232 runs -  4358.37 us/run -  26.84 GFLOP/run -   6.16 TFLOPS
iter31-s0b-ffnup-n512-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   228 runs -  4449.86 us/run -  26.84 GFLOP/run -   6.03 TFLOPS
iter31-s0b-ffnup-n512-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   232 runs -  4384.94 us/run -  26.84 GFLOP/run -   6.12 TFLOPS
iter31-s0b-ffnup-n1024-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 110 runs -  9193.40 us/run -  53.69 GFLOP/run -   5.84 TFLOPS
iter31-s0b-ffnup-n1024-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 116 runs -  8725.36 us/run -  53.69 GFLOP/run -   6.15 TFLOPS
iter31-s0b-ffnup-n1024-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 114 runs -  8805.47 us/run -  53.69 GFLOP/run -   6.10 TFLOPS
iter31-s0b-ffnup-n1024-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n1024):                 108 runs -  9259.59 us/run -  53.69 GFLOP/run -   5.80 TFLOPS
iter31-s0b-ffnup-n2048-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  56 runs - 17970.34 us/run - 107.37 GFLOP/run -   5.98 TFLOPS
iter31-s0b-ffnup-n2048-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  58 runs - 17426.09 us/run - 107.37 GFLOP/run -   6.16 TFLOPS
iter31-s0b-ffnup-n2048-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  58 runs - 17443.98 us/run - 107.37 GFLOP/run -   6.16 TFLOPS
iter31-s0b-ffnup-n2048-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  55 runs - 18370.89 us/run - 107.37 GFLOP/run -   5.84 TFLOPS
iter31-s0b-ffndown-n256-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 464 runs -  2187.72 us/run -  13.42 GFLOP/run -   6.14 TFLOPS
iter31-s0b-ffndown-n256-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 456 runs -  2204.02 us/run -  13.42 GFLOP/run -   6.09 TFLOPS
iter31-s0b-ffndown-n256-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 448 runs -  2242.47 us/run -  13.42 GFLOP/run -   5.99 TFLOPS
iter31-s0b-ffndown-n256-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=256,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n256):                 456 runs -  2200.31 us/run -  13.42 GFLOP/run -   6.10 TFLOPS
iter31-s0b-ffndown-n512-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4516.66 us/run -  26.84 GFLOP/run -   5.94 TFLOPS
iter31-s0b-ffndown-n512-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4525.25 us/run -  26.84 GFLOP/run -   5.93 TFLOPS
iter31-s0b-ffndown-n512-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 220 runs -  4546.08 us/run -  26.84 GFLOP/run -   5.90 TFLOPS
iter31-s0b-ffndown-n512-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4489.12 us/run -  26.84 GFLOP/run -   5.98 TFLOPS
iter31-s0b-ffndown-n1024-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               110 runs -  9134.75 us/run -  53.69 GFLOP/run -   5.88 TFLOPS
iter31-s0b-ffndown-n1024-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               112 runs -  9056.68 us/run -  53.69 GFLOP/run -   5.93 TFLOPS
iter31-s0b-ffndown-n1024-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               112 runs -  9013.35 us/run -  53.69 GFLOP/run -   5.96 TFLOPS
iter31-s0b-ffndown-n1024-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=1024,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n1024):               110 runs -  9136.35 us/run -  53.69 GFLOP/run -   5.88 TFLOPS
iter31-s0b-ffndown-n2048-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                55 runs - 18200.69 us/run - 107.37 GFLOP/run -   5.90 TFLOPS
iter31-s0b-ffndown-n2048-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                56 runs - 17967.34 us/run - 107.37 GFLOP/run -   5.98 TFLOPS
iter31-s0b-ffndown-n2048-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                56 runs - 18096.88 us/run - 107.37 GFLOP/run -   5.93 TFLOPS
iter31-s0b-ffndown-n2048-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                56 runs - 18176.38 us/run - 107.37 GFLOP/run -   5.91 TFLOPS
iter31-s0b-attnq-n256-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1159 runs -   876.49 us/run -   5.37 GFLOP/run -   6.13 TFLOPS
iter31-s0b-attnq-n256-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1121 runs -   898.45 us/run -   5.37 GFLOP/run -   5.98 TFLOPS
iter31-s0b-attnq-n256-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1121 runs -   898.91 us/run -   5.37 GFLOP/run -   5.97 TFLOPS
iter31-s0b-attnq-n256-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=256,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n256):                   1140 runs -   877.36 us/run -   5.37 GFLOP/run -   6.12 TFLOPS
iter31-s0b-attnq-n512-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    570 runs -  1765.72 us/run -  10.74 GFLOP/run -   6.08 TFLOPS
iter31-s0b-attnq-n512-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    560 runs -  1799.13 us/run -  10.74 GFLOP/run -   5.97 TFLOPS
iter31-s0b-attnq-n512-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    580 runs -  1744.92 us/run -  10.74 GFLOP/run -   6.15 TFLOPS
iter31-s0b-attnq-n512-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n512):                    560 runs -  1814.37 us/run -  10.74 GFLOP/run -   5.92 TFLOPS
iter31-s0b-attnq-n1024-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  275 runs -  3700.40 us/run -  21.47 GFLOP/run -   5.80 TFLOPS
iter31-s0b-attnq-n1024-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  275 runs -  3641.07 us/run -  21.47 GFLOP/run -   5.90 TFLOPS
iter31-s0b-attnq-n1024-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  280 runs -  3616.18 us/run -  21.47 GFLOP/run -   5.94 TFLOPS
iter31-s0b-attnq-n1024-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=1024,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n1024):                  260 runs -  3877.78 us/run -  21.47 GFLOP/run -   5.54 TFLOPS
iter31-s0b-attnq-n2048-g0-c1-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  132 runs -  7580.25 us/run -  42.95 GFLOP/run -   5.67 TFLOPS
iter31-s0b-attnq-n2048-g1-c1-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  138 runs -  7253.65 us/run -  42.95 GFLOP/run -   5.92 TFLOPS
iter31-s0b-attnq-n2048-g1-c1-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  141 runs -  7172.27 us/run -  42.95 GFLOP/run -   5.99 TFLOPS
iter31-s0b-attnq-n2048-g0-c1-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=4096,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=attnq_n2048):                  135 runs -  7548.32 us/run -  42.95 GFLOP/run -   5.69 TFLOPS
iter31-s0b-ffnup-n512-g0-c2-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   228 runs -  4433.66 us/run -  26.84 GFLOP/run -   6.05 TFLOPS
iter31-s0b-ffnup-n512-g1-c2-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   224 runs -  4483.42 us/run -  26.84 GFLOP/run -   5.99 TFLOPS
iter31-s0b-ffnup-n512-g1-c2-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   228 runs -  4406.75 us/run -  26.84 GFLOP/run -   6.09 TFLOPS
iter31-s0b-ffnup-n512-g0-c2-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=512,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n512):                   224 runs -  4528.46 us/run -  26.84 GFLOP/run -   5.93 TFLOPS
iter31-s0b-ffnup-n2048-g0-c2-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  54 runs - 18572.78 us/run - 107.37 GFLOP/run -   5.78 TFLOPS
iter31-s0b-ffnup-n2048-g1-c2-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  58 runs - 17486.21 us/run - 107.37 GFLOP/run -   6.14 TFLOPS
iter31-s0b-ffnup-n2048-g1-c2-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  58 runs - 17470.12 us/run - 107.37 GFLOP/run -   6.15 TFLOPS
iter31-s0b-ffnup-n2048-g0-c2-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=10240,n=2048,k=2560,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffnup_n2048):                  55 runs - 18380.85 us/run - 107.37 GFLOP/run -   5.84 TFLOPS
iter31-s0b-ffndown-n512-g0-c2-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4497.39 us/run -  26.84 GFLOP/run -   5.97 TFLOPS
iter31-s0b-ffndown-n512-g1-c2-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4495.00 us/run -  26.84 GFLOP/run -   5.97 TFLOPS
iter31-s0b-ffndown-n512-g1-c2-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4517.56 us/run -  26.84 GFLOP/run -   5.94 TFLOPS
iter31-s0b-ffndown-n512-g0-c2-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=512,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n512):                 224 runs -  4469.12 us/run -  26.84 GFLOP/run -   6.01 TFLOPS
iter31-s0b-ffndown-n2048-g0-c2-s0: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                55 runs - 18186.53 us/run - 107.37 GFLOP/run -   5.90 TFLOPS
iter31-s0b-ffndown-n2048-g1-c2-s1: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                56 runs - 18083.75 us/run - 107.37 GFLOP/run -   5.94 TFLOPS
iter31-s0b-ffndown-n2048-g1-c2-s2: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                56 runs - 18065.04 us/run - 107.37 GFLOP/run -   5.94 TFLOPS
iter31-s0b-ffndown-n2048-g0-c2-s3: MUL_MAT(type_a=q4_0,type_b=f32,m=2560,n=2048,k=10240,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0,iter31_tag=ffndown_n2048):                55 runs - 18242.42 us/run - 107.37 GFLOP/run -   5.89 TFLOPS
```

### Clock raw appendix (all 64 runs)

| run tag | before raw pp_dpm_sclk | during active MHz list (every 0.15 s) | after raw pp_dpm_sclk |
|---|---|---|---|
| `iter31-s0b-ffnup-n256-g0-c1-s0` | `0: 600Mhz * / 1: 1100Mhz  / 2: 3000Mhz  /` | [600,600,605,613,622,619,616,614,612,610,647,958,1243,1489,1700,1882,2039,2100] | `0: 600Mhz  / 1: 1939Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n256-g1-c1-s1` | `0: 600Mhz  / 1: 1935Mhz * / 2: 3000Mhz  /` | [1935,1748,1598,1465,1348,1275,1465,1679,1864,2022,2159,2278,2349] | `0: 600Mhz  / 1: 2162Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n256-g1-c1-s2` | `0: 600Mhz  / 1: 2162Mhz * / 2: 3000Mhz  /` | [2162,1942,1765,1611,1474,1351,1245,1155,1087,1137,1396,1621,1813,1980,2122,2245,2226] | `0: 600Mhz  / 1: 2012Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n256-g0-c1-s3` | `0: 600Mhz  / 1: 2009Mhz * / 2: 3000Mhz  /` | [2009,1812,1653,1515,1423,1527,1732,1910,2063,2194,2307,2404] | `0: 600Mhz  / 1: 2251Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g0-c1-s0` | `0: 600Mhz  / 1: 2251Mhz * / 2: 3000Mhz  /` | [2251,2022,1833,1667,1523,1422,1495,1706,1888,2043,2177,2292,2391,2294] | `0: 600Mhz  / 1: 2065Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g1-c1-s1` | `0: 600Mhz  / 1: 2065Mhz * / 2: 3000Mhz  /` | [2062,1857,1693,1549,1417,1335,1456,1671,1857,2017,2155,2272,2374,2235] | `0: 600Mhz  / 1: 2018Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g1-c1-s2` | `0: 600Mhz  / 1: 2018Mhz * / 2: 3000Mhz  /` | [2015,1818,1655,1514,1388,1314,1442,1661,1849,2009,2148,2267,2370,2233] | `0: 600Mhz  / 1: 2012Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g0-c1-s3` | `0: 600Mhz  / 1: 2009Mhz * / 2: 3000Mhz  /` | [2009,1811,1652,1511,1385,1310,1397,1622,1815,1981,2124,2246,2352,2267] | `0: 600Mhz  / 1: 2049Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n1024-g0-c1-s0` | `0: 600Mhz  / 1: 2049Mhz * / 2: 3000Mhz  /` | [2049,1844,1679,1537,1410,1297,1199,1115,1044,1023,1286,1526,1732,1909,2062,2194,2264] | `0: 600Mhz  / 1: 2086Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n1024-g1-c1-s1` | `0: 600Mhz  / 1: 2086Mhz * / 2: 3000Mhz  /` | [2086,1875,1709,1562,1432,1315,1215,1129,1097,1297,1535,1739,1916,2067,2198,2311] | `0: 600Mhz  / 1: 2149Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n1024-g1-c1-s2` | `0: 600Mhz  / 1: 2149Mhz * / 2: 3000Mhz  /` | [2149,1931,1753,1598,1460,1340,1237,1147,1107,1328,1561,1763,1935,2085,2212,2301] | `0: 600Mhz  / 1: 2119Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n1024-g0-c1-s3` | `0: 600Mhz  / 1: 2119Mhz * / 2: 3000Mhz  /` | [2119,1905,1732,1580,1445,1326,1225,1137,1100,1309,1546,1749,1924,2074,2204,2297] | `0: 600Mhz  / 1: 2115Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g0-c1-s0` | `0: 600Mhz  / 1: 2115Mhz * / 2: 3000Mhz  /` | [2115,1902,1733,1583,1447,1328,1226,1138,1075,1053,1251,1494,1705,1886,2042,2176,2292] | `0: 600Mhz  / 1: 2143Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g1-c1-s1` | `0: 600Mhz  / 1: 2143Mhz * / 2: 3000Mhz  /` | [2143,1930,1754,1600,1461,1340,1236,1147,1070,1054,1218,1467,1682,1867,2025,2161,2279,2173] | `0: 600Mhz  / 1: 1965Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g1-c1-s2` | `0: 600Mhz  / 1: 1965Mhz * / 2: 3000Mhz  /` | [1965,1773,1618,1485,1362,1279,1313,1549,1753,1928,2078,2207,2318,2315] | `0: 600Mhz  / 1: 2096Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g0-c1-s3` | `0: 600Mhz  / 1: 2096Mhz * / 2: 3000Mhz  /` | [2093,1884,1717,1571,1464,1374,1584,1782,1953,2099,2225,2333,2405] | `0: 600Mhz  / 1: 2209Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n256-g0-c1-s0` | `0: 600Mhz  / 1: 2209Mhz * / 2: 3000Mhz  /` | [2209,1982,1799,1640,1498,1409,1529,1736,1913,2065,2196,2308,2405] | `0: 600Mhz  / 1: 2256Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n256-g1-c1-s1` | `0: 600Mhz  / 1: 2256Mhz * / 2: 3000Mhz  /` | [2253,2024,1833,1671,1523,1393,1282,1187,1142,1392,1616,1810,1976,2120,2243,2281] | `0: 600Mhz  / 1: 2093Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n256-g1-c1-s2` | `0: 600Mhz  / 1: 2093Mhz * / 2: 3000Mhz  /` | [2090,1881,1708,1562,1427,1316,1215,1129,1076,1164,1420,1642,1831,1994,2135,2256,2189] | `0: 600Mhz  / 1: 1979Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n256-g0-c1-s3` | `0: 600Mhz  / 1: 1979Mhz * / 2: 3000Mhz  /` | [1976,1783,1626,1489,1369,1293,1451,1666,1853,2013,2152,2271,2368] | `0: 600Mhz  / 1: 2179Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g0-c1-s0` | `0: 600Mhz  / 1: 2179Mhz * / 2: 3000Mhz  /` | [2176,1955,1774,1618,1478,1355,1249,1158,1116,1330,1563,1764,1937,2086,2215,2313] | `0: 600Mhz  / 1: 2131Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g1-c1-s1` | `0: 600Mhz  / 1: 2131Mhz * / 2: 3000Mhz  /` | [2131,1915,1741,1590,1455,1335,1232,1144,1073,1085,1351,1581,1780,1950,2097,2223,2243] | `0: 600Mhz  / 1: 2058Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g1-c1-s2` | `0: 600Mhz  / 1: 2058Mhz * / 2: 3000Mhz  /` | [2058,1853,1689,1543,1413,1299,1202,1117,1078,1300,1537,1742,1918,2070,2200,2277] | `0: 600Mhz  / 1: 2091Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g0-c1-s3` | `0: 600Mhz  / 1: 2091Mhz * / 2: 3000Mhz  /` | [2088,1881,1709,1564,1430,1348,1510,1719,1898,2052,2184,2299,2392] | `0: 600Mhz  / 1: 2204Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n1024-g0-c1-s0` | `0: 600Mhz  / 1: 2204Mhz * / 2: 3000Mhz  /` | [2204,1978,1796,1635,1492,1400,1438,1657,1845,2007,2146,2265,2368,2296] | `0: 600Mhz  / 1: 2076Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n1024-g1-c1-s1` | `0: 600Mhz  / 1: 2076Mhz * / 2: 3000Mhz  /` | [2076,1867,1700,1555,1423,1308,1209,1123,1050,1030,1207,1457,1673,1859,2018,2156,2273,2158] | `0: 600Mhz  / 1: 1952Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n1024-g1-c1-s2` | `0: 600Mhz  / 1: 1952Mhz * / 2: 3000Mhz  /` | [1949,1760,1607,1472,1353,1247,1157,1079,1059,1277,1518,1725,1904,2056,2189,2295] | `0: 600Mhz  / 1: 2118Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n1024-g0-c1-s3` | `0: 600Mhz  / 1: 2118Mhz * / 2: 3000Mhz  /` | [2115,1903,1732,1580,1446,1328,1226,1138,1081,1116,1378,1605,1801,1969,2114,2238,2245] | `0: 600Mhz  / 1: 2024Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g0-c1-s0` | `0: 600Mhz  / 1: 2024Mhz * / 2: 3000Mhz  /` | [2021,1823,1661,1519,1392,1307,1262,1504,1712,1893,2047,2181,2296,2319] | `0: 600Mhz  / 1: 2133Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g1-c1-s1` | `0: 600Mhz  / 1: 2133Mhz * / 2: 3000Mhz  /` | [2130,1916,1744,1590,1453,1354,1298,1532,1738,1915,2067,2198,2310,2343] | `0: 600Mhz  / 1: 2149Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g1-c1-s2` | `0: 600Mhz  / 1: 2149Mhz * / 2: 3000Mhz  /` | [2146,1930,1756,1602,1466,1345,1240,1150,1073,1045,1186,1440,1658,1846,2007,2146,2265,2206] | `0: 600Mhz  / 1: 1990Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g0-c1-s3` | `0: 600Mhz  / 1: 1990Mhz * / 2: 3000Mhz  /` | [1990,1794,1643,1503,1378,1269,1175,1095,1035,1008,1205,1457,1672,1858,2017,2155,2273,2160] | `0: 600Mhz  / 1: 1954Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n256-g0-c1-s0` | `0: 600Mhz  / 1: 1954Mhz * / 2: 3000Mhz  /` | [1954,1763,1613,1480,1429,1647,1837,1999,2139,2259,2363,2359] | `0: 600Mhz  / 1: 2160Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n256-g1-c1-s1` | `0: 600Mhz  / 1: 2160Mhz * / 2: 3000Mhz  /` | [2157,1940,1761,1607,1466,1349,1244,1154,1115,1369,1596,1793,1961,2107,2231,2268] | `0: 600Mhz  / 1: 2085Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n256-g1-c1-s2` | `0: 600Mhz  / 1: 2085Mhz * / 2: 3000Mhz  /` | [2085,1876,1707,1559,1455,1575,1774,1945,2093,2220,2330,2423] | `0: 600Mhz  / 1: 2250Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n256-g0-c1-s3` | `0: 600Mhz  / 1: 2250Mhz * / 2: 3000Mhz  /` | [2247,2017,1830,1664,1550,1634,1824,1989,2131,2253,2357,2448] | `0: 600Mhz  / 1: 2277Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n512-g0-c1-s0` | `0: 600Mhz  / 1: 2277Mhz * / 2: 3000Mhz  /` | [2276,2041,1850,1684,1534,1403,1290,1203,1255,1500,1709,1890,2044,2178,2293,2259] | `0: 600Mhz  / 1: 2042Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n512-g1-c1-s1` | `0: 600Mhz  / 1: 2042Mhz * / 2: 3000Mhz  /` | [2039,1837,1670,1527,1399,1287,1191,1118,1192,1446,1662,1850,2010,2149,2268,2233] | `0: 600Mhz  / 1: 2023Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n512-g1-c1-s2` | `0: 600Mhz  / 1: 2023Mhz * / 2: 3000Mhz  /` | [2020,1822,1663,1521,1395,1284,1189,1120,1211,1460,1676,1862,2020,2158,2275,2216] | `0: 600Mhz  / 1: 2003Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n512-g0-c1-s3` | `0: 600Mhz  / 1: 2003Mhz * / 2: 3000Mhz  /` | [2003,1805,1648,1510,1414,1521,1729,1907,2059,2191,2305,2402,2268] | `0: 600Mhz  / 1: 2043Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n1024-g0-c1-s0` | `0: 600Mhz  / 1: 2043Mhz * / 2: 3000Mhz  /` | [2043,1839,1677,1534,1435,1501,1711,1892,2047,2180,2296,2394,2312] | `0: 600Mhz  / 1: 2087Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n1024-g1-c1-s1` | `0: 600Mhz  / 1: 2087Mhz * / 2: 3000Mhz  /` | [2087,1877,1708,1563,1430,1313,1213,1127,1086,1308,1544,1748,1923,2074,2203,2277] | `0: 600Mhz  / 1: 2098Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n1024-g1-c1-s2` | `0: 600Mhz  / 1: 2098Mhz * / 2: 3000Mhz  /` | [2098,1887,1717,1569,1460,1521,1727,1906,2058,2190,2304,2402,2308] | `0: 600Mhz  / 1: 2083Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n1024-g0-c1-s3` | `0: 600Mhz  / 1: 2083Mhz * / 2: 3000Mhz  /` | [2083,1874,1705,1557,1466,1675,1860,2020,2157,2275,2377,2398] | `0: 600Mhz  / 1: 2199Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n2048-g0-c1-s0` | `0: 600Mhz  / 1: 2199Mhz * / 2: 3000Mhz  /` | [2196,1972,1791,1634,1491,1366,1259,1175,1154,1411,1632,1824,1988,2130,2251,2265] | `0: 600Mhz  / 1: 2070Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n2048-g1-c1-s1` | `0: 600Mhz  / 1: 2070Mhz * / 2: 3000Mhz  /` | [2070,1862,1692,1546,1413,1299,1201,1135,1143,1400,1624,1816,1982,2124,2247,2262] | `0: 600Mhz  / 1: 2043Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n2048-g1-c1-s2` | `0: 600Mhz  / 1: 2043Mhz * / 2: 3000Mhz  /` | [2041,1839,1677,1532,1441,1562,1762,1936,2084,2213,2323,2418] | `0: 600Mhz  / 1: 2271Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-attnq-n2048-g0-c1-s3` | `0: 600Mhz  / 1: 2271Mhz * / 2: 3000Mhz  /` | [2268,2035,1843,1678,1565,1675,1861,2021,2158,2276,2378,2465] | `0: 600Mhz  / 1: 2300Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g0-c2-s0` | `0: 600Mhz  / 1: 661Mhz * / 2: 3000Mhz  /` | [661,653,657,660,652,683,934,1224,1473,1687,1871,2029,2165] | `0: 600Mhz  / 1: 2014Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g1-c2-s1` | `0: 600Mhz  / 1: 2010Mhz * / 2: 3000Mhz  /` | [2010,1812,1651,1515,1386,1276,1181,1123,1195,1447,1665,1852,2012,2150,2269,2219] | `0: 600Mhz  / 1: 2001Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g1-c2-s2` | `0: 600Mhz  / 1: 2001Mhz * / 2: 3000Mhz  /` | [1998,1803,1648,1516,1470,1685,1868,2027,2162,2280,2381,2377] | `0: 600Mhz  / 1: 2138Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n512-g0-c2-s3` | `0: 600Mhz  / 1: 2138Mhz * / 2: 3000Mhz  /` | [2135,1921,1745,1595,1457,1338,1234,1145,1083,1167,1423,1644,1834,1997,2137,2258,2224] | `0: 600Mhz  / 1: 2011Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g0-c2-s0` | `0: 600Mhz  / 1: 2011Mhz * / 2: 3000Mhz  /` | [2011,1812,1652,1512,1388,1279,1183,1102,1041,1017,1257,1500,1711,1891,2047,2181,2285] | `0: 600Mhz  / 1: 2103Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g1-c2-s1` | `0: 600Mhz  / 1: 2103Mhz * / 2: 3000Mhz  /` | [2100,1891,1720,1570,1435,1318,1217,1138,1103,1294,1531,1737,1914,2067,2198,2310] | `0: 600Mhz  / 1: 2172Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g1-c2-s2` | `0: 600Mhz  / 1: 2172Mhz * / 2: 3000Mhz  /` | [2172,1954,1775,1619,1478,1355,1249,1159,1127,1303,1539,1744,1919,2071,2201,2313,2194] | `0: 600Mhz  / 1: 1987Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffnup-n2048-g0-c2-s3` | `0: 600Mhz  / 1: 1987Mhz * / 2: 3000Mhz  /` | [1984,1790,1634,1495,1373,1289,1295,1534,1738,1915,2067,2198,2310,2315] | `0: 600Mhz  / 1: 2114Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g0-c2-s0` | `0: 600Mhz  / 1: 2114Mhz * / 2: 3000Mhz  /` | [2111,1899,1730,1581,1446,1327,1225,1137,1098,1323,1558,1760,1933,2083,2211,2284] | `0: 600Mhz  / 1: 2092Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g1-c2-s1` | `0: 600Mhz  / 1: 2092Mhz * / 2: 3000Mhz  /` | [2089,1880,1710,1564,1429,1313,1213,1131,1108,1371,1598,1795,1964,2109,2234,2252] | `0: 600Mhz  / 1: 2067Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g1-c2-s2` | `0: 600Mhz  / 1: 2067Mhz * / 2: 3000Mhz  /` | [2065,1860,1693,1547,1416,1301,1203,1118,1050,1081,1346,1580,1779,1949,2096,2222,2237] | `0: 600Mhz  / 1: 2028Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n512-g0-c2-s3` | `0: 600Mhz  / 1: 2028Mhz * / 2: 3000Mhz  /` | [2025,1825,1662,1520,1391,1281,1185,1114,1118,1382,1607,1802,1969,2114,2237,2252] | `0: 600Mhz  / 1: 2049Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g0-c2-s0` | `0: 600Mhz  / 1: 2049Mhz * / 2: 3000Mhz  /` | [2046,1845,1683,1538,1431,1352,1561,1761,1935,2084,2213,2322,2378] | `0: 600Mhz  / 1: 2180Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g1-c2-s1` | `0: 600Mhz  / 1: 2180Mhz * / 2: 3000Mhz  /` | [2180,1957,1776,1620,1482,1381,1347,1577,1776,1947,2095,2221,2330,2353] | `0: 600Mhz  / 1: 2165Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g1-c2-s2` | `0: 600Mhz  / 1: 2165Mhz * / 2: 3000Mhz  /` | [2162,1943,1766,1611,1474,1375,1314,1548,1752,1927,2077,2206,2317,2363] | `0: 600Mhz  / 1: 2170Mhz * / 2: 3000Mhz  /` |
| `iter31-s0b-ffndown-n2048-g0-c2-s3` | `0: 600Mhz  / 1: 2170Mhz * / 2: 3000Mhz  /` | [2170,1948,1771,1613,1473,1377,1301,1520,1727,1905,2058,2190,2303,2372] | `0: 600Mhz  / 1: 2178Mhz * / 2: 3000Mhz  /` |

### Per-run summary.tsv rows (quoted from each run dir)

```tsv
2026-12-20T10:47:40+0530	iter31-s0b-ffnup-n256-g0-c1-s0	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2196.12	us/run	test-backend-ops	-		
2026-12-20T10:47:42+0530	iter31-s0b-ffnup-n256-g1-c1-s1	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2243.98	us/run	test-backend-ops	-		
2026-12-20T10:47:44+0530	iter31-s0b-ffnup-n256-g1-c1-s2	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2241.42	us/run	test-backend-ops	-		
2026-12-20T10:47:46+0530	iter31-s0b-ffnup-n256-g0-c1-s3	op	MUL_MAT:iter31_tag=ffnup_n256	ROCm0	1	2213.28	us/run	test-backend-ops	-		
2026-12-20T10:47:48+0530	iter31-s0b-ffnup-n512-g0-c1-s0	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4372.25	us/run	test-backend-ops	-		
2026-12-20T10:47:50+0530	iter31-s0b-ffnup-n512-g1-c1-s1	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4358.37	us/run	test-backend-ops	-		
2026-12-20T10:47:53+0530	iter31-s0b-ffnup-n512-g1-c1-s2	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4449.86	us/run	test-backend-ops	-		
2026-12-20T10:47:55+0530	iter31-s0b-ffnup-n512-g0-c1-s3	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4384.94	us/run	test-backend-ops	-		
2026-12-20T10:47:57+0530	iter31-s0b-ffnup-n1024-g0-c1-s0	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	9193.40	us/run	test-backend-ops	-		
2026-12-20T10:48:00+0530	iter31-s0b-ffnup-n1024-g1-c1-s1	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	8725.36	us/run	test-backend-ops	-		
2026-12-20T10:48:02+0530	iter31-s0b-ffnup-n1024-g1-c1-s2	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	8805.47	us/run	test-backend-ops	-		
2026-12-20T10:48:05+0530	iter31-s0b-ffnup-n1024-g0-c1-s3	op	MUL_MAT:iter31_tag=ffnup_n1024	ROCm0	1	9259.59	us/run	test-backend-ops	-		
2026-12-20T10:48:07+0530	iter31-s0b-ffnup-n2048-g0-c1-s0	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	17970.34	us/run	test-backend-ops	-		
2026-12-20T10:48:10+0530	iter31-s0b-ffnup-n2048-g1-c1-s1	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	17426.09	us/run	test-backend-ops	-		
2026-12-20T10:48:12+0530	iter31-s0b-ffnup-n2048-g1-c1-s2	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	17443.98	us/run	test-backend-ops	-		
2026-12-20T10:48:14+0530	iter31-s0b-ffnup-n2048-g0-c1-s3	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	18370.89	us/run	test-backend-ops	-		
2026-12-20T10:48:16+0530	iter31-s0b-ffndown-n256-g0-c1-s0	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2187.72	us/run	test-backend-ops	-		
2026-12-20T10:48:18+0530	iter31-s0b-ffndown-n256-g1-c1-s1	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2204.02	us/run	test-backend-ops	-		
2026-12-20T10:48:21+0530	iter31-s0b-ffndown-n256-g1-c1-s2	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2242.47	us/run	test-backend-ops	-		
2026-12-20T10:48:23+0530	iter31-s0b-ffndown-n256-g0-c1-s3	op	MUL_MAT:iter31_tag=ffndown_n256	ROCm0	1	2200.31	us/run	test-backend-ops	-		
2026-12-20T10:48:25+0530	iter31-s0b-ffndown-n512-g0-c1-s0	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4516.66	us/run	test-backend-ops	-		
2026-12-20T10:48:28+0530	iter31-s0b-ffndown-n512-g1-c1-s1	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4525.25	us/run	test-backend-ops	-		
2026-12-20T10:48:30+0530	iter31-s0b-ffndown-n512-g1-c1-s2	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4546.08	us/run	test-backend-ops	-		
2026-12-20T10:48:32+0530	iter31-s0b-ffndown-n512-g0-c1-s3	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4489.12	us/run	test-backend-ops	-		
2026-12-20T10:48:34+0530	iter31-s0b-ffndown-n1024-g0-c1-s0	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9134.75	us/run	test-backend-ops	-		
2026-12-20T10:48:37+0530	iter31-s0b-ffndown-n1024-g1-c1-s1	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9056.68	us/run	test-backend-ops	-		
2026-12-20T10:48:39+0530	iter31-s0b-ffndown-n1024-g1-c1-s2	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9013.35	us/run	test-backend-ops	-		
2026-12-20T10:48:42+0530	iter31-s0b-ffndown-n1024-g0-c1-s3	op	MUL_MAT:iter31_tag=ffndown_n1024	ROCm0	1	9136.35	us/run	test-backend-ops	-		
2026-12-20T10:48:44+0530	iter31-s0b-ffndown-n2048-g0-c1-s0	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18200.69	us/run	test-backend-ops	-		
2026-12-20T10:48:46+0530	iter31-s0b-ffndown-n2048-g1-c1-s1	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	17967.34	us/run	test-backend-ops	-		
2026-12-20T10:48:49+0530	iter31-s0b-ffndown-n2048-g1-c1-s2	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18096.88	us/run	test-backend-ops	-		
2026-12-20T10:48:52+0530	iter31-s0b-ffndown-n2048-g0-c1-s3	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18176.38	us/run	test-backend-ops	-		
2026-12-20T10:48:53+0530	iter31-s0b-attnq-n256-g0-c1-s0	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	876.49	us/run	test-backend-ops	-		
2026-12-20T10:48:56+0530	iter31-s0b-attnq-n256-g1-c1-s1	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	898.45	us/run	test-backend-ops	-		
2026-12-20T10:48:58+0530	iter31-s0b-attnq-n256-g1-c1-s2	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	898.91	us/run	test-backend-ops	-		
2026-12-20T10:49:00+0530	iter31-s0b-attnq-n256-g0-c1-s3	op	MUL_MAT:iter31_tag=attnq_n256	ROCm0	1	877.36	us/run	test-backend-ops	-		
2026-12-20T10:49:02+0530	iter31-s0b-attnq-n512-g0-c1-s0	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1765.72	us/run	test-backend-ops	-		
2026-12-20T10:49:04+0530	iter31-s0b-attnq-n512-g1-c1-s1	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1799.13	us/run	test-backend-ops	-		
2026-12-20T10:49:07+0530	iter31-s0b-attnq-n512-g1-c1-s2	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1744.92	us/run	test-backend-ops	-		
2026-12-20T10:49:09+0530	iter31-s0b-attnq-n512-g0-c1-s3	op	MUL_MAT:iter31_tag=attnq_n512	ROCm0	1	1814.37	us/run	test-backend-ops	-		
2026-12-20T10:49:11+0530	iter31-s0b-attnq-n1024-g0-c1-s0	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3700.40	us/run	test-backend-ops	-		
2026-12-20T10:49:13+0530	iter31-s0b-attnq-n1024-g1-c1-s1	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3641.07	us/run	test-backend-ops	-		
2026-12-20T10:49:15+0530	iter31-s0b-attnq-n1024-g1-c1-s2	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3616.18	us/run	test-backend-ops	-		
2026-12-20T10:49:17+0530	iter31-s0b-attnq-n1024-g0-c1-s3	op	MUL_MAT:iter31_tag=attnq_n1024	ROCm0	1	3877.78	us/run	test-backend-ops	-		
2026-12-20T10:49:19+0530	iter31-s0b-attnq-n2048-g0-c1-s0	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7580.25	us/run	test-backend-ops	-		
2026-12-20T10:49:22+0530	iter31-s0b-attnq-n2048-g1-c1-s1	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7253.65	us/run	test-backend-ops	-		
2026-12-20T10:49:24+0530	iter31-s0b-attnq-n2048-g1-c1-s2	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7172.27	us/run	test-backend-ops	-		
2026-12-20T10:49:25+0530	iter31-s0b-attnq-n2048-g0-c1-s3	op	MUL_MAT:iter31_tag=attnq_n2048	ROCm0	1	7548.32	us/run	test-backend-ops	-		
2026-12-20T10:49:31+0530	iter31-s0b-ffnup-n512-g0-c2-s0	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4433.66	us/run	test-backend-ops	-		
2026-12-20T10:49:33+0530	iter31-s0b-ffnup-n512-g1-c2-s1	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4483.42	us/run	test-backend-ops	-		
2026-12-20T10:49:35+0530	iter31-s0b-ffnup-n512-g1-c2-s2	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4406.75	us/run	test-backend-ops	-		
2026-12-20T10:49:37+0530	iter31-s0b-ffnup-n512-g0-c2-s3	op	MUL_MAT:iter31_tag=ffnup_n512	ROCm0	1	4528.46	us/run	test-backend-ops	-		
2026-12-20T10:49:40+0530	iter31-s0b-ffnup-n2048-g0-c2-s0	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	18572.78	us/run	test-backend-ops	-		
2026-12-20T10:49:42+0530	iter31-s0b-ffnup-n2048-g1-c2-s1	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	17486.21	us/run	test-backend-ops	-		
2026-12-20T10:49:45+0530	iter31-s0b-ffnup-n2048-g1-c2-s2	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	17470.12	us/run	test-backend-ops	-		
2026-12-20T10:49:47+0530	iter31-s0b-ffnup-n2048-g0-c2-s3	op	MUL_MAT:iter31_tag=ffnup_n2048	ROCm0	1	18380.85	us/run	test-backend-ops	-		
2026-12-20T10:49:49+0530	iter31-s0b-ffndown-n512-g0-c2-s0	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4497.39	us/run	test-backend-ops	-		
2026-12-20T10:49:52+0530	iter31-s0b-ffndown-n512-g1-c2-s1	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4495.00	us/run	test-backend-ops	-		
2026-12-20T10:49:54+0530	iter31-s0b-ffndown-n512-g1-c2-s2	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4517.56	us/run	test-backend-ops	-		
2026-12-20T10:49:57+0530	iter31-s0b-ffndown-n512-g0-c2-s3	op	MUL_MAT:iter31_tag=ffndown_n512	ROCm0	1	4469.12	us/run	test-backend-ops	-		
2026-12-20T10:49:59+0530	iter31-s0b-ffndown-n2048-g0-c2-s0	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18186.53	us/run	test-backend-ops	-		
2026-12-20T10:50:01+0530	iter31-s0b-ffndown-n2048-g1-c2-s1	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18083.75	us/run	test-backend-ops	-		
2026-12-20T10:50:03+0530	iter31-s0b-ffndown-n2048-g1-c2-s2	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18065.04	us/run	test-backend-ops	-		
2026-12-20T10:50:05+0530	iter31-s0b-ffndown-n2048-g0-c2-s3	op	MUL_MAT:iter31_tag=ffndown_n2048	ROCm0	1	18242.42	us/run	test-backend-ops	-		
```

### Phase B totals / failures / anomalies

- Invocations: 64 (cycle 1 = 48, cycle 2 = 16); all rc=0.
- Validation: all 64 runs had exactly one matching `MUL_MAT` row with exact expected shape fields/tag, `3/3 backends passed`, `Backend ROCm0: OK`, 0 marker lines, and matching `summary.tsv` us value.
- Total wall time sum (driver-measured per invocation): 144.483 s; first start `2026-12-20T10:47:37+05:30`, last end `2026-12-20T10:50:05+05:30`.
- Failures/anomalies: none in rc/row/backend/marker validation. No retries performed. No cycle 3 run (cycle-3 is conditional and not instructed).
- Clock observation (raw only): during-run sysfs active sclk dipped mid-run in many samples (e.g. to ~1000–1500 MHz) and returned toward ~2300–2400 MHz; before/after readings varied between ~650 and ~2300 MHz. See raw appendix.
- `run.py op` summary `.sha` = `-` and `.sclk` empty per row (harness limitation); binary SHA verified directly before/after session.
