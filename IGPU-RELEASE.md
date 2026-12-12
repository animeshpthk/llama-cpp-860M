# igpu release branch

One binary, both backends, gfx1152.

| commit | what | scope |
|---|---|---|
| `cc9c971d3` | vulkan: dequant+transpose for Q5_1/Q5_0/Q4_1/IQ4_NL KV | PR #34371 |
| `401b7c766` | vulkan: single `dequant_transpose.comp`, ±65504 clamp | PR #34371 |
| `fd6a602ae` | vulkan: sparse prefill in the GQA layout | local, issue #33836 |
| `40206e60d` | hip: dsv4 hc post, one thread per (i0, token) | local |
| `0b5fbd913` | hip: no GDN prologue fusion for multi-token launches | local |

Base: upstream `a48159cd9`.

```bash
# both backends in one binary
llama-bench --list-devices        # Vulkan0, ROCm0
llama-bench ... --device Vulkan0
llama-bench ... --device ROCm0
```

Reproduce the build:

```bash
cmake -S . -B build-igpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_VULKAN=ON -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-igpu -j16
```

CI: `.github/workflows/build-igpu.yml` builds and packages both backends but
cannot run them (no gfx1152 on the runner). Build is a gate; performance and
quality are gated on the host. Full spec: `bench/docs/RELEASE-igpu.md` on `main`.

Runtime rules that still apply: `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` on HIP, one
GPU owner, no rocprofv3 trace deeper than 16K.
