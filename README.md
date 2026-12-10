# llama-cpp-860M

A **benchmark-first** llama.cpp fork for RDNA3.5 integrated GPUs, developed on an
AMD Radeon 860M (gfx1152, Krackan Point): 8 CUs / 4 WGPs, wave32-native, UMA,
22.35 GiB GTT shared with the host, no bf16, no fp4.

This is not a distribution. It is a patch staging ground plus a reproducible
measurement harness, and everything here is either measured or marked unmeasured.

- Upstream base: **`f7c9e791e`** (`master` tracks upstream; night-2 numbers were measured at `3a4d30417`)
- Model used for every number: Qwen4-35B-A3B (IQ4_XS, hybrid GDN + QSA attention)

## What is actually carried

On `f7c9e791e`, seven patches apply cleanly:

| patch | what it does |
|---|---|
| `sparse-prefill` | selects the GQA layout for large prompt batches when a sparse-mask hint is present, so each token gathers only its own finite-mask KV positions (unlocks the upstream `flash_attn_sparse_compact` row-list path) |
| `p30738` | q4_0 KV: fused dequant+transpose into an F16 scratch, so FA runs the F16 kernel instead of the slow direct-quant path |
| `p33976`, `p34015` | PLE hot-row cache, deferred PLE gather |
| `p34092` | RMS_NORM_MUL_ROPE write-over |
| `p34011` | command-buffer reuse |
| `p32585` | SWA round-robin split-K |

Three previously carried patches are **merged upstream** and no longer applied:
`#33651` (cm1 MMQ magic bias on RDNA3+RADV), `#33710` (qwen4exp hc_post fuse),
`#33170` (topk_moe). `#33288` no longer applies after the rebase and was neutral.

## Measured

Vulkan, balanced profile, q8_0 KV unless noted:

| arm | 64K depth | 128K depth |
|---|---:|---:|
| prefill, sparse on (q8_0) | 236.6 | 200.2 |
| prefill, sparse off (q8_0) | 210.5 | 165.0 |
| decode (q8_0) | 18.9 | — |

KV type at 64K with sparse on (keeper + transpose): q8_0 236.6, q4_0 238.3,
iq4_nl 238.8, q5_1 238.7, q4_1 239.7, q5_0 240.2 — all within ~1.5%. At this
depth the KV type is free; pick by quality/size (`iq4_nl` is q4_0-sized with
better quality).

Quality is gated with **`llama-perplexity --kl-divergence`** (full vocab,
`-c 512 --chunks 4`). Control and full-vs-base are **identical**: Mean KLD
-0.000000, max 4.3e-5, top-p 100.000%, PPL 1.992636. Re-batching (ub 128 vs
512) alone gives Mean KLD 0.011436, max 0.465, top-p 97.549%, so the build is
at the tool's control floor, ~10,000x below the noise. The custom KLD harness is archived in `bench/archive/kld-custom/`;
`bench/kld_upstream.sh` is the only KLD runner.

## Branches

| branch | contents |
|---|---|
| `master` | pristine upstream at the pinned base — never modified |
| `main` | **default**: pinned base + this harness, patches and docs |
| `igpu/core` | pinned base + the two patches that carry the numbers (sparse, p30738) |
| `igpu/full` | pinned base + all seven |

## Layout

```
bench/          harness: prefill_ab, decode_bench, kld_upstream, archive/
bench/results/  raw jsonl + summaries; source of truth for every number
patches/        patch series + manifest.tsv (roles: core/neutral/merged/rejected)
docs/           HANDOVER, FORK-PLAN, PR-SCAN
```

## Build

```bash
cmake -S . -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-vk -j16
```

## Measurement rules

- prefill is `prompt_n/prompt_ms`, **not TTFT**; same-batch comparisons only,
  thermal drift is ±2-3%;
- decode at 64K reproduces to ~1.5%, at 4K it does not;
- quality: `bench/kld_upstream.sh` (upstream KLD); below the control floor
  a change is not measurable. Long-context behaviour needs NIAH, not a number;
- never quote a divergence without its noise floor.

## Fork relationship

This is a **public fork** of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
Upstream is tracked as a git remote, and the tree is rebased onto a pinned master
SHA (`f7c9e791e`) rather than tracking master continuously: llama.cpp lands
several commits a day, and a benchmark record is only meaningful against a fixed
base. Patch branches are kept separate from upstream history so they can be
rebased or dropped without rewriting `main`.

General llama.cpp documentation lives upstream.
