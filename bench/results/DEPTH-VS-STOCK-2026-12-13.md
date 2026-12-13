# Depth curve vs stock upstream: ours is ~3x flatter

`pp2048`, Qwen4 35B-A3B IQ4_XS, q8_0 KV, `-fa on`, `-r 3`, same box, same day.

| build | 16K | 64K | 16K -> 64K | 64K vs stock |
|---|---:|---:|---:|---:|
| stock upstream (`llama.cpp HEAD-65c9b15`, brew, Vulkan) | 234.9 | **153.0** | **-34.9 %** | - |
| our release, HIP (`igpu-20261213`, sparse FA, no chunk GDN) | 267.9 | 241.2 | -10.0 % | +57.6 % |
| our release, Vulkan (sparse-prefill gate) | 272.0 | 241.8 | -11.1 % | +58.0 % |
| our HIP + chunked GDN (this session) | **280.8** | **250.8** | -10.7 % | **+63.9 %** |

The stock build is the Homebrew `llama.cpp` formula on this host
(`Cellar/llama.cpp/HEAD-65c9b15`), i.e. a Vulkan-only build with no local
patches, run with `-lm mmap -lzm on -ot per_layer_token_embd=CPU --device Vulkan0`.
Its 16K number is also 13.7 % behind our *patched Vulkan* at the same shape.

## What the difference is

The depth-scaling term in stock Vulkan is dense masked flash attention over the
whole cache. Our tree carries `sparse-prefill.patch` (host-side gate that lets
Vulkan's sparse prefill path run, issue #33836) and, on HIP, PR #32741's sparse
tile kernel. That is the ~35 % -> ~10 % difference; nothing else in the series
touches Vulkan attention at depth (`vulkan-fa-kv-dequant-transpose` only matters
for q5_1/q5_0/q4_1/iq4_nl KV, not the q8_0 used here).

So the remaining ~10 % is the *residual* after the structural fix, not the
structural problem: selection kernels (indexer 3.4 pp + top-k 2.8 pp) plus ~3 pp
unattributed.

## Caveat

The stock build is also three days behind our base (`HEAD-65c9b15` vs
`5fc99e8f5`), so a small part of its 16K deficit is upstream drift rather than
the patches. The 64K gap is far too large for that: -34.9 % vs -10.7 % is a
curve-shape difference, which is what the sparse gate changes.
