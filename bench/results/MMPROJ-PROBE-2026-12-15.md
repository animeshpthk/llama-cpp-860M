<!-- Raw evidence for the mmproj probe. No verdict, no recommendations. -->
# MMPROJ probe — image projector path (raw evidence)

File name requested as `MMPROJ-PROBE-2026-12-15.md`; the session date is **Mon Dec 14 2026** (all timestamps
below are 2026-12-14 +05:30). No analysis beyond arithmetic on printed values. Raw per-arm logs are embedded
verbatim (ANSI stripped) in `mmproj-probe-2026-12-15.log`.

## Preconditions and clash protocol

- `tuned-adm active` → `Current active profile: gpu-first`; `systemctl is-active tuned` → `active`.
- `/sys/firmware/acpi/platform_profile` → `performance`.
- At session start one GPU job was running (another session's correctness pass):
  `3128647 ... test-backend-ops test -o FLASH_ATTN_EXT -b ROCm0` (plus its distrobox/podman wrappers).
  I waited for it; it exited before arm 1. The pre-check at 18:40:46 and **every** post-check listed `(none)`.
- `llama-swap` (PID 2981427, Go proxy) and `describe_image.py` helpers are resident but do not match the
  watchdog pattern `[n]inja|[c]c1plus|[h]ipcc|[t]est-backend-ops|[l]lama-(bench|perplexity|cli|mtmd)`;
  no model server activity appeared during any arm.
- No build / quantize / compressor ran in this session. Source edits appeared in the other worktree after the
  binary was built (see Binary), but there was no compile and no GPU process.
- Clock/power were sampled **at arm start and immediately after exit** (not during the run):
  start samples 804–839 MHz, post-exit samples 913–1996 MHz. No rival process appeared inside any arm.

## Binary

- Path: `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin/llama-mtmd-cli`
- `sha256` (computed by me): `3a1a82849049cb106120f42baa826b47db5b249dd85bd372881b689ccc9339f4`
- The binary does **not** print a sha. `--version` prints:
  ```
  version: 1.1.1-dev (build 13255, commit fb7c8e979)
  built with GNU 16.2.1 for Linux x86_64
  ```
- Binary mtime 18:23:24; `libmtmd.so.1.1.1` mtime 18:23:18. Worktree HEAD `fb7c8e9798f487e7e971331c1638ecfc018df886`.
- Worktree is dirty (A1): `ggml/src/ggml-cuda/fattn-tile.cu`, `fattn-tile.cuh`, `fattn.cu`,
  `template-instances/generate_cu_files.py`, `tests/test-backend-ops.cpp` + 6 untracked
  `fattn-tile-instance-q8_0-q8_0-*.cu`. `fattn.cu`/`generate_cu_files.py` are older than the build (17:53);
  `fattn-tile.cu` and `test-backend-ops.cpp` were modified at **18:49:4x–18:49:5x**, i.e. **after** the
  18:23 build, so those edits cannot be in this binary. Per the briefing the A1 change is sparse-FA only and
  off by default; the vision path below uses f16 KV (no quantized-KV FA tiles).

## Invocation (all arms)

Executed inside the container:

```
distrobox enter steambox -- env LD_LIBRARY_PATH=/opt/rocm/lib PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
  systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 \
  env LD_LIBRARY_PATH=/opt/rocm/lib PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
      GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 \
  bash -lc 'cd <worktree> && exec timeout --signal=TERM --kill-after=30 600 ./build/bin/llama-mtmd-cli \
      -m /var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
      -mm /var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-mmproj-BF16.gguf \
      -p '\''Describe this image in detail.'\'' -n 8 -c 8192 --device ROCm0 -fa on -ngl 999 \
      -lm mmap -lzm on -ot per_layer_token_embd=CPU -lv 4 <arm flags>'
```

Env arms: `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`, container `steambox`, guard `MemoryMax=27G` /
`MemorySwapMax=0`, cwd = the fork-dual worktree. Prompt text `Describe this image in detail.`, `-n 8`,
`-c 8192`, `--device ROCm0`, `-fa on`, `-ngl 999`, `-lm mmap`, `-lzm on`,
`-ot per_layer_token_embd=CPU`.

**`-lv 4` is a logging-only addition by me.** At the default level (`-lv 3`, first run kept as
`mm-a-default-noverbose-probe`) the loader/offload lines and the `llama_perf_context_print` block were
suppressed; the brief requires them. No compute flag differs. All canonical rows use `-lv 4`.

Images: `img1024.png` = PNG 1024×1024 8-bit RGB; `img1024x256.png` = 1024×256; `img512.png` = 512×512 (unused).

## Rows

`n_ubatch` is the value the binary printed (`llama_context: n_ubatch = N`). With `-ub 4096` and default
`-b 2048` the effective ubatch is **2048**, not 4096.

| tag | arm flags beyond base | printed n_ubatch | vision dev | exit | wall s | start → post-check |
|---|---|---|---|---|---|---|
| `mm-a-default` | `-ub 512 --image img1024.png` | 512 | ROCm0 | 0 | 24.46 | 18:43:49 → 18:44:14 |
| `mm-b-ub4096` | `-ub 4096 --image img1024.png` | 2048 | ROCm0 (fails at mmproj load) | 134 | 20.59 | 18:44:32 → 18:44:53 |
| `mm-c-max256` | `-ub 4096 --image-max-tokens 256 --image img1024.png` | 2048 | ROCm0 (fails at mmproj load) | 134 | 19.78 | 18:45:23 → 18:45:43 |
| `mm-d-max1024` | `-ub 4096 --image-max-tokens 1024 --image img1024.png` | 2048 | ROCm0 (fails at mmproj load) | 134 | 15.42 | 18:45:46 → 18:46:02 |
| `mm-e-cpu` | `-ub 4096 --no-mmproj-offload --image img1024.png` | 2048 | CPU | 0 | 29.30 | 18:46:05 → 18:46:34 |
| `mm-f-tall` | `-ub 4096 --image img1024x256.png` | 2048 | ROCm0 (fails at mmproj load) | 134 | 17.67 | 18:46:42 → 18:46:59 |
| `mm-g-text` | `-ub 4096 (no --image)` | 2048 | ROCm0 (fails at mmproj load) | 134 | 19.03 | 18:47:17 → 18:47:36 |
| `trace-a (exe)` | `-ub 512 --image img1024.png under rocprofv3` | 512 | ROCm0 | 0 | 23.61 | 18:48:43 → 18:49:07 |
| `trace-b-arm2` | `-ub 4096 --image img1024.png under rocprofv3` | 2048 | ROCm0 (fails at mmproj load) | 134 | 18.85 | 18:48:20 → 18:48:38 |
| `mm-g-text-aux-ub512` | `**AUX** -ub 512, no --image, prompt on stdin` | 512 | ROCm0 | 0 | 27.07 | 18:52:44 → 18:53:11 |
| `mm-a-default-noverbose-probe` | `**PROBE** -ub 512 --image img1024.png, no -lv 4` | 512 | ROCm0 | 0 | 27.96 | 18:40:46 → 18:41:14 |

`sclk` (pp_dpm_sclk active line) and `power1_average` sampled at start / immediately after exit:

| tag | sclk before | sclk after | power before (µW) | power after (µW) |
|---|---|---|---|---|
| `mm-a-default` | 1:820Mhz | 1:1978Mhz | 6931000 | 24885000 |
| `mm-b-ub4096` | 1:812Mhz | 1:1084Mhz | 7663000 | 27150000 |
| `mm-c-max256` | 1:804Mhz | 1:1178Mhz | 7737000 | 27000000 |
| `mm-d-max1024` | 1:839Mhz | 1:1262Mhz | 13222000 | 27469000 |
| `mm-e-cpu` | 1:830Mhz | 1:1766Mhz | 9685000 | 22683000 |
| `mm-f-tall` | 1:823Mhz | 1:1235Mhz | 7844000 | 26448000 |
| `mm-g-text` | 1:816Mhz | 1:913Mhz | 6738000 | 26764000 |
| `trace-a (exe)` | 1:815Mhz | 1:1944Mhz | 8397000 | 44939000 |
| `mm-g-text-aux-ub512` | 1:813Mhz | 1:1691Mhz | 7011000 | 29771000 |
| `mm-a-default-noverbose-probe` | 1:817Mhz | 1:1996Mhz | 7542000 | 24527000 |

### Printed timings (single run per row, no sd)

| tag | image tokens | mmproj encode ms | image-embd decode ms | prompt eval | eval | load ms | total ms (perf) |
|---|---|---|---|---|---|---|---|
| `mm-a-default` | 1024 | 2050 | 1441 | 4971.73 ms / 1040 tok = 4.78 ms/tok, 209.18 t/s | 342.84 ms / 7 runs = 48.98 ms/tok, 20.42 t/s | 15930.70 | 6403.11 / 1047 tok |
| `mm-b-ub4096` | — | — | — | — | — | — | aborted (OOM) |
| `mm-c-max256` | — | — | — | — | — | — | aborted (OOM) |
| `mm-d-max1024` | — | — | — | — | — | — | aborted (OOM) |
| `mm-e-cpu` | 1024 | 6617 | 245 | 10198.46 ms / 1040 tok = 9.81 ms/tok, 101.98 t/s | 345.91 ms / 7 runs = 49.42 ms/tok, 20.24 t/s | 15816.82 | 11072.11 / 1047 tok |
| `mm-f-tall` | — | — | — | — | — | — | aborted (OOM) |
| `mm-g-text` | — | — | — | — | — | — | aborted (OOM) |
| `trace-a (exe)` | 1024 | 2297 | 1635 | 5453.59 ms / 1040 tok = 5.24 ms/tok, 190.70 t/s | 351.52 ms / 7 runs = 50.22 ms/tok, 19.91 t/s | 14732.90 | 6415.76 / 1047 tok |
| `mm-g-text-aux-ub512` | none | — | — | 368.61 ms / 14 tok = 26.33 ms/tok, 37.98 t/s | 353.27 ms / 7 runs = 50.47 ms/tok, 19.82 t/s | 23628.82 | 1368.57 / 21 tok |
| `mm-a-default-noverbose-probe` | not printed | 2092 | not printed | not printed | not printed | not printed | not printed |

Arms report `n 8` but `eval` counts **7 runs** (the last sampled token is not decoded by the loop).
No standard deviation exists: every arm was run once as briefed.

## Per-arm evidence (verbatim excerpts)

### mm-a-default (`-ub 512 --image img1024.png`, exit 0)

Device / buffer / offload lines (verbatim, ANSI stripped):
```
0.00.821.390 I common_params_fit_impl: projected to use 19428 MiB of device memory vs. 22741 MiB of free device memory
0.00.821.397 I common_params_fit_impl: will leave 3312 >= 1024 MiB of free device memory, no changes needed
0.10.481.973 I load_tensors: offloading output layer to GPU
0.10.481.978 I load_tensors: offloading 40 repeating layers to GPU
0.10.481.979 I load_tensors: offloaded 42/42 layers to GPU
0.10.481.991 I load_tensors:   CPU_Mapped model buffer size =   333.44 MiB
0.10.481.993 I load_tensors:        ROCm0 model buffer size = 18655.56 MiB
0.10.481.993 I load_tensors:   CPU_Mapped model buffer size = 20752.42 MiB
0.16.395.583 I llama_context: n_batch               = 2048
0.16.395.584 I llama_context: n_ubatch              = 512
0.16.444.932 I llama_kv_cache:      ROCm0 KV buffer size =   160.00 MiB
0.16.450.989 I llama_memory_recurrent:      ROCm0 RS buffer size =    63.09 MiB
0.16.455.365 I llama_kv_cache:      ROCm0 KV buffer size =    40.00 MiB
0.16.572.736 I sched_reserve:      ROCm0 compute buffer size =   509.95 MiB
0.17.854.975 I mtmd_backends: using ROCm0 backend
0.17.863.783 I get_dummy_batch: warmup with image size = 1472 x 1472
0.17.879.142 I reserve_compute_meta: graph splits = 1, nodes = 823
0.17.879.203 I warmup: flash attention is enabled
0.17.879.222 I mtmd_context:      ROCm0 compute buffer size =   248.10 MiB
0.17.879.223 I mtmd_context:        CPU compute buffer size =    24.93 MiB
```

Warnings (verbatim; **no** `cap image_max_tokens` line was printed in any arm — the non-causal cap block
did not fire for this model):
```
0.16.465.163 W resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
0.16.465.167 W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
0.17.236.063 W load_hparams: Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks
0.17.236.070 W load_hparams: if you encounter problems with accuracy, try adding --image-min-tokens 1024
0.17.236.070 W load_hparams: more info: https://github.com/ggml-org/llama.cpp/issues/16842
0.17.236.088 W load_hparams: image max tokens is capped to 2116 by default, the model supports up to 4096
0.17.236.088 W load_hparams: use --image-max-tokens to raise it, this needs more memory
```

Projector / tensor-type lines (verbatim; no per-tensor `type = ...` lines are printed at `-lv 4`, so the
tensor types are not in the log):
```
0.17.236.072 I load_hparams: projector:          qwen3vl_merger
0.17.236.072 I load_hparams: n_embd:             1152
0.17.236.074 I load_hparams: n_head:             16
0.17.236.075 I load_hparams: n_ff:               4304
0.17.236.076 I load_hparams: n_layer:            27
0.17.236.076 I load_hparams: ffn_op:             gelu
0.17.236.077 I load_hparams: projection_dim:     2048
0.17.236.079 I load_hparams: image_size:         768
0.17.236.080 I load_hparams: patch_size:         16
0.17.236.082 I load_hparams: n_merge:            2
0.17.236.084 I load_hparams: image_min_pixels:   8192
0.17.236.086 I load_hparams: image_max_pixels:   2166784
0.17.236.101 I load_hparams: model size:         860.98 MiB
```

Image handling + timings (verbatim):
```
0.17.934.827 I encoding mtmd batch, n_chunks = 1 (done = 1, total = 3)
0.19.985.054 I mtmd batch encoding done in 2050 ms
0.19.985.093 I decoding image batch 1/1, n_tokens_batch = 1024
0.21.425.835 I image decoded (batch 1/1) in 1441 ms
0.23.212.942 I llama_perf_context_print:        load time =   15930.70 ms
0.23.212.946 I llama_perf_context_print: prompt eval time =    4971.73 ms /  1040 tokens (    4.78 ms per token,   209.18 tokens per second)
0.23.212.947 I llama_perf_context_print:        eval time =     342.84 ms /     7 runs   (   48.98 ms per token,    20.42 tokens per second)
0.23.212.948 I llama_perf_context_print:       total time =    6403.11 ms /  1047 tokens
```

So at `-ub 512` the image still yields **1024** tokens; the 512 ubatch does not cap it and no cap warning is emitted.

### mm-b-ub4096 (`-ub 4096 --image img1024.png`, exit 134 = SIGABRT)

Effective ubatch and fit (verbatim):
```
0.00.719.620 I common_memory_breakdown_print: | memory breakdown [MiB]    | total    free     self   model   context   compute    unaccounted |
0.00.787.224 I common_params_fit_impl: projected to use 20957 MiB of device memory vs. 22741 MiB of free device memory
0.00.787.230 I common_params_fit_impl: will leave 1783 >= 1024 MiB of free device memory, no changes needed
0.18.271.132 I llama_context: n_batch               = 2048
0.18.271.132 I llama_context: n_ubatch              = 2048
0.18.595.863 I sched_reserve:      ROCm0 compute buffer size =  2038.96 MiB
0.18.595.868 I sched_reserve:  ROCm_Host compute buffer size =    88.63 MiB
```
Failure (verbatim):
```
0.19.114.219 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 860.98 MiB on device 0: cudaMalloc failed: out of memory
0.19.114.229 E ggml_backend_buft_alloc_buffer_n_default: failed to allocate ROCm0 buffer of size 902804096
/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/ggml/src/ggml-backend.cpp:329: GGML_ASSERT(buffer) failed
```
The abort stack is `mtmd_model_loader::load_tensors` ← `mtmd_model_load` ← `mtmd_context` ← `mtmd_init_from_file`
← `mtmd_cli_context::mtmd_cli_context` ← `main`, i.e. it dies allocating the 860.98 MiB mmproj weights, before any image work.
The same 3-line OOM block appears in `mm-c-max256`, `mm-d-max1024`, `mm-f-tall`, `mm-g-text` and `trace-b-arm2`.

### mm-c-max256 / mm-d-max1024

`--image-max-tokens` was accepted before the abort (verbatim hparams lines):
```
mm-c: 0.18.369.877 I load_hparams: image_max_pixels:   262144 (custom value)
mm-d: 0.13.958.912 I load_hparams: image_max_pixels:   1048576 (custom value)
```
Same OOM as `mm-b-ub4096` (860.98 MiB mmproj allocation). No image was encoded.

### mm-e-cpu (`-ub 4096 --no-mmproj-offload --image img1024.png`, exit 0)

```
0.17.142.505 I mtmd_backends: using CPU backend
0.17.162.642 I mtmd_context:        CPU compute buffer size =   248.10 MiB
0.17.224.998 I encoding mtmd batch, n_chunks = 1 (done = 1, total = 3)
0.23.842.137 I mtmd batch encoding done in 6617 ms
0.23.842.188 I decoding image batch 1/1, n_tokens_batch = 1024
0.24.086.356 I image decoded (batch 1/1) in 245 ms
0.27.729.506 I llama_perf_context_print:        load time =   15816.82 ms
0.27.729.516 I llama_perf_context_print: prompt eval time =   10198.46 ms /  1040 tokens (    9.81 ms per token,   101.98 tokens per second)
0.27.729.518 I llama_perf_context_print:        eval time =     345.91 ms /     7 runs   (   49.42 ms per token,    20.24 tokens per second)
0.27.729.519 I llama_perf_context_print:       total time =   11072.11 ms /  1047 tokens
```
`n_ubatch = 2048` here too; mmproj weights live on CPU, so the GPU allocation that killed arms b/c/d/f/g does not happen.

### mm-f-tall (`-ub 4096 --image img1024x256.png`, exit 134)

Same OOM before any image work; `image_max_pixels: 2166784` (model default).

### mm-g-text (`-ub 4096`, no `--image`, exit 134)

Single-turn mode in this CLI is `!params.prompt.empty() && !params.image.empty()`; with no image the CLI
would enter chat mode, but it never gets there: the mmproj is loaded regardless and hits the same 860.98 MiB
OOM. Verbatim tail is identical to `mm-b-ub4096`.

### mm-g-text-aux-ub512 (**AUX**, not one of the 7 briefed arms)

Because the briefed `mm-g-text` cannot load at `-ub 4096`, I ran one clearly-labelled auxiliary at `-ub 512`
(the only runnable ubatch) with **no `--image`**, chat mode, stdin:
```
Describe this image in detail.
/quit
```
Everything else (model, mmproj, main-model flags) identical; the `-p` value is ignored in chat mode, so the
same sentence arrives on stdin as the user message. This is a mechanism difference from the single-turn arms
and must be read as such.
```
0.25.078.920 I mtmd_backends: using ROCm0 backend
 Running in chat mode, available commands:
0.25.852.203 I llama_perf_context_print:        load time =   23628.82 ms
0.25.852.209 I llama_perf_context_print: prompt eval time =     368.61 ms /    14 tokens (   26.33 ms per token,    37.98 tokens per second)
0.25.852.211 I llama_perf_context_print:        eval time =     353.27 ms /     7 runs   (   50.47 ms per token,    19.82 tokens per second)
0.25.852.211 I llama_perf_context_print:       total time =    1368.57 ms /    21 tokens
```

### mm-a-default-noverbose-probe (**PROBE**, superseded by `mm-a-default`)

First attempt at `-lv 3`: loader/offload lines and the perf block were not printed. It did encode
(`mtmd batch encoding done in 2092 ms`) and exited 0. Kept for the record; not used as a row.

## Trace — vision pass

The brief names `mm-b-ub4096` as the trace arm. That arm OOMs at mmproj load (above), and `trace-b-arm2`
reproduces the same abort under `rocprofv3` (exit 134). The only arm that executes the GPU vision path is
`mm-a-default` (`-ub 512`), so the trace below uses `mm-a-default`'s exact flags. The vision encoder runs
before/independently of the main-model ubatch, and the image still produced 1024 tokens (same as arm a).

```
rocprofv3 --kernel-trace -f csv -o /tmp/opencode/vision/trace-a -- \
  ./build/bin/llama-mtmd-cli -m …Qwen4-…-00001-of-00002.gguf -mm …mmproj-BF16.gguf \
  -p 'Describe this image in detail.' -n 8 -c 8192 --device ROCm0 -fa on -ngl 999 \
  -lm mmap -lzm on -ot per_layer_token_embd=CPU -lv 4 -ub 512 --image /tmp/opencode/vision/img1024.png
```

Files: `/tmp/opencode/vision/trace-a_kernel_trace.csv` (11.8 MB, 30,906 dispatches, scratch) and
`trace-a_agent_info.csv`; trace log `.../logs/trace-a.log`. The CSV stays in scratch, not in the repo.

Window identification (trace clock, t0 = first dispatch):
- Log: `encoding mtmd batch` at process 0.17.934 s, `mtmd batch encoding done in 2297 ms`, image-embd
  decode at 0.19.985→0.21.6 s. Under rocprof the encode measured 2297 ms (vs 2050 ms untraced).
- In the trace the contiguous dense-GEMM/attention burst runs **9,979.0 ms → 11,941.5 ms**
  (1,961.9 ms wall span, 729 dispatches, 18 distinct kernels). The burst starts with the only
  `im2col_kernel<__half,false>` of the pass and ends before the main model's first prefill matmul.
- Boundary to the main model: at **11,961 ms** `__amd_rocclr_copyBuffer` ×3, then `k_bin_bcast<op_repeat>`
  11,962.418, `rms_norm_f32` 11,962.900, `quantize_mmq_q8_1` 11,971.637, and the first
  `mul_mat_q<(ggml_type)8, 128, true, (ggml_prec)30, …>` at **12,011.006 ms** (quantized prefill).
  Nothing quantized (`mul_mat_q` / `mul_mat_vec_q` / `quantize_mmq`) appears inside the vision window.
- The dummy warmup pass (`warmup with image size = 1472 x 1472`, `graph splits = 1, nodes = 823`) runs
  immediately before and is excluded; its kernels sit at 8.79–9.70 s in the trace.

### Vision window — per kernel (729 dispatches, GPU-busy 1,957.78 ms, span 1,961.92 ms)

| calls | total ms | share | kernel |
|---|---|---|---|
| 27 | 780.26 | 39.9% | `flash_attn_ext_f16<72, 72, 64, 1, false, false, false, (ggml_type)1, (ggml_type)1>(…, type_K=f16, type_V=f16)` |
| 81 | 320.33 | 16.4% | `Cijk_Alik_Bljk_BBS_BH_MT128x128x32_MI16x16x16x1_…_GLVWA8_GLVWB8_…_SU32_SUM0_SUS256_…_WGM8 (rocBLAS/Tensile)` |
| 167 | 204.59 | 10.4% | `k_bin_bcast<&(op_add(float, float)), float, float, float, float const*>` |
| 54 | 156.17 | 8.0% | `rope_vision<true, false, float>` |
| 27 | 156.05 | 8.0% | `Cijk_Alik_Bljk_BBS_BH_MT128x128x32_MI16x16x16x1_…_GLVWA4_GLVWB4_…_SU32_SUM0_SUS256_…_WGM4 (rocBLAS/Tensile)` |
| 110 | 77.61 | 4.0% | `convert_unary_cont_vec4<__hip_bfloat16, float>` |
| 28 | 77.16 | 3.9% | `unary_op_kernel<&(op_gelu(float)), float>` |
| 54 | 66.48 | 3.4% | `cpy_scalar<&(cpy_1_scalar<float, __half>)>` |
| 110 | 55.80 | 2.9% | `convert_unary_cont_vec4<float, __hip_bfloat16>` |
| 55 | 29.86 | 1.5% | `norm_f32<256, true, true>` |
| 4 | 12.77 | 0.7% | `cpy_scalar<&(cpy_1_scalar<float, float>)>` |
| 2 | 12.33 | 0.6% | `Cijk_Alik_Bljk_BBS_BH_MT128x128x32_MI16x16x16x1_…_GLVWA8_GLVWB8_…_SU0_SUM0_SUS0_…_WGM8 (rocBLAS/Tensile)` |
| 2 | 4.11 | 0.2% | `Cijk_Alik_Bljk_HB_MT128x128x32_MI16x16x16x1_…_SU32_SUM0_SUS256_…_WGM8 (rocBLAS/Tensile)` |
| 3 | 1.56 | 0.1% | `__amd_rocclr_copyBuffer` |
| 1 | 1.47 | 0.1% | `upscale_f32_bilinear(float const*, float*, int, int, int, int, int, int, int, int, int, int, float, float, float, float, float)` |
| 2 | 0.63 | 0.0% | `void convert_unary_cont_vec4<__half, float>(void const*, float*, long)` |
| 1 | 0.51 | 0.0% | `void im2col_kernel<__half, false>(float const*, __half*, long, long, long, long, long, long, long, long, long, long, long, long, long, int, int, int, int, int, int)` |
| 1 | 0.07 | 0.0% | `void convert_unary_cont_vec4<float, __half>(void const*, __half*, long)` |

Grouped (same numbers, raw addition):

| group | calls | total ms | share of 1,957.78 ms |
|---|---|---|---|
| flash_attn_ext_f16 (dense f16 FA) | 27 | 780.26 | 39.9% |
| rocBLAS GEMM (Cijk_…BBS_BH, 3 variants) | 112 | 488.71 | 25.0% |
| k_bin_bcast op_add | 167 | 204.59 | 10.5% |
| rope_vision | 54 | 156.17 | 8.0% |
| convert bf16↔f32 | 220 | 133.41 | 6.8% |
| unary gelu | 28 | 77.16 | 3.9% |
| cpy_scalar f32↔f16 | 58 | 79.25 | 4.0% |
| norm_f32 | 55 | 29.86 | 1.5% |
| rocBLAS GEMM (Cijk_…HB) | 2 | 4.11 | 0.2% |
| rocclr copyBuffer | 3 | 1.56 | 0.1% |
| upscale_f32_bilinear | 1 | 1.47 | 0.1% |
| convert f16→f32 / f32→f16 | 3 | 0.70 | 0.0% |
| im2col_kernel<__half,false> | 1 | 0.51 | 0.0% |

Kernel-type answer, raw: the encoder issues **no `mul_mat_q`, no `mul_mat_vec_q`, no `quantize_mmq`**.
Its matmuls are dense rocBLAS/Tensile GEMMs (`Cijk_Alik_Bljk_BBS_BH_MT128x128x32_…` and 2 calls of
`Cijk_Alik_Bljk_HB_MT128x128x32_…`), i.e. f16/bf16 dense GEMM, not MMQ. Its attention kernel is
`flash_attn_ext_f16<72, 72, 64, 1, false, false, false, (ggml_type)1, (ggml_type)1>` = f16 K/V dense FA,
called once per layer (27 calls, largest single component at 39.9%). All per-kernel arithmetic is on the
CSV timestamps; no counters, no roofline, no verdict.

## Log paths

- Per-arm raw logs (scratch): `/tmp/opencode/vision/logs/<TAG>.log` for every TAG in the table, plus
  `trace-a.log`, `trace-b-arm2.log`, `mm-a-default-noverbose-probe.log`.
- In-repo consolidated log (all of the above, ANSI stripped, verbatim otherwise):
  `bench/results/mmproj-probe-2026-12-15.log`.
- Runner scripts (scratch): `/tmp/opencode/vision/arm.sh`, `/tmp/opencode/vision/trace.sh`.
