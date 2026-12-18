# llama-cpp-860M

A benchmark-first llama.cpp fork for RDNA3.5 integrated GPUs, developed on an
AMD Radeon 860M (gfx1152, Krackan Point): 8 CUs / 4 WGPs, wave32-native, UMA,
22.35 GiB GTT shared with the host.

This is not a distribution. It is a patch staging ground plus a reproducible
measurement harness. `main` holds the harness, the docs and the patch series;
the llama.cpp source lives in worktrees, and the release is the `igpu` branch
built from upstream master plus `patches/series`. Current state: `bench/HANDOFF.md`.
Next work and priorities: `CHECKLIST.md`. Method: `bench/docs/METHOD.md`.
History: `bench/docs/HISTORY.md`. Numbers: `BENCHMARKS.md`.

## Headline numbers

Overnight rebased 9-patch matrix, upstream base `98c03e148c`, same host, q8_0
KV, `-fa on`, dual-backend binaries, 2026-12-17 (`ovn-20261216-{qwen,gemma}`,
`-r 5`, clocks maxed 2986-3000 MHz; full tables/flags/dates in
[BENCHMARKS.md](BENCHMARKS.md)). That published 9-patch matrix is the
`igpu-20261217` tag; its HIP arms used the then-shipped gates
(`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1 LLAMA_IDX_K_RAW=1`).
Patch 8 (`hip-fa-sparse-quant-kv`) was rejected on 2026-12-18, and
`sparse-prefill` was superseded by merged upstream `#34421`; both are dropped
from the current 7-patch series, so the next release uses
`GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` and needs a refreshed matrix.

### Qwen4-35B-A3B UD-IQ4_XS

| depth | `pp2048` ours HIP / upstream | delta | ours Vulkan / upstream | delta |
|---:|---:|---:|---:|---:|
| 0 | 405.8 / 352.6 | **+15.1 %** | 343.7 / 348.5 | −1.4 % |
| 16K | 307.9 / 270.4 | **+13.9 %** | 265.9 / 263.3 | +1.0 % |
| 32K | 288.6 / 214.1 | **+34.8 %** | 248.6 / 248.2 | +0.1 % |
| 64K | 269.0 / 152.1 | **+76.9 %** | 232.4 / 232.0 | +0.2 % |
| 128K | 249.1 / 97.8 | **+154.7 %** | 213.0 / 212.3 | +0.3 % |

| depth | `tg128` ours HIP / upstream | delta | ours Vulkan / upstream | delta |
|---:|---:|---:|---:|---:|
| 0 | 23.74 / 21.35 | +11.2 % | 23.09 / 23.15 | −0.3 % |
| 16K | 23.21 / 19.72 | +17.7 % | 22.40 / 22.23 | +0.8 % |
| 32K | 22.83 / 18.16 | +25.7 % | 21.23 / 21.35 | −0.6 % |
| 64K | 21.99 / 15.60 | +41.0 % | 19.77 / 19.98 | −1.1 % |
| 128K | 20.41 / 12.42 | +64.3 % | 17.48 / 17.71 | −1.3 % |

### Gemma-4 E4B QAT Q4_K_XL

| depth | `pp2048` ours HIP / upstream | delta | ours Vulkan / upstream | delta |
|---:|---:|---:|---:|---:|
| 0 | 941.7 / 942.5 | −0.1 % | 1021.8 / 1020.4 | +0.1 % |
| 16K | 574.1 / 575.8 | −0.3 % | 674.6 / 674.1 | +0.1 % |
| 32K | 419.4 / 418.8 | +0.1 % | 509.1 / 509.4 | −0.1 % |
| 64K | 273.4 / 273.5 | −0.1 % | 332.9 / 331.7 | +0.4 % |
| 128K | 161.2 / 161.3 | −0.1 % | 198.5 / 199.3 | −0.4 % |

| depth | `tg128` ours HIP / upstream | delta | ours Vulkan / upstream | delta |
|---:|---:|---:|---:|---:|
| 0 | 31.20 / 31.27 | −0.2 % | 32.78 / 32.86 | −0.2 % |
| 16K | 27.35 / 27.85 | −1.8 % | 26.04 / 26.01 | +0.1 % |
| 32K | 24.71 / 25.58 | −3.4 % | 22.18 / 22.15 | +0.1 % |
| 64K | 20.68 / 21.97 | −5.9 % | 16.94 / 16.86 | +0.5 % |
| 128K | 15.65 / 17.26 | −9.3 % | 11.52 / 11.52 | 0.0 % |

| other | value |
|---|---:|
| Qwen KLD ours vs upstream HIP / Vulkan | −0.000009 / 0.000001 mean, top-p 100 % |
| Gemma KLD ours vs upstream HIP / Vulkan | −0.000000 / 0.000000 mean, top-p 100 % |
| Gemma serving single-stream (`np=1`) ours / upstream | 28.74 / 28.87 t/s summary decode |
| Gemma serving 4-stream distinct (`np=4 kvu0`) ours / upstream | 83.58 / 83.51 t/s summary decode |
| Gemma serving 4-stream shared (`np=4 kvu0`) ours / upstream | 82.50 / 82.75 t/s summary decode |

Gemma prefill is at parity on both backends; its HIP decode gap at depth is on
the gated ours arm (Vulkan flat), and same-binary gate-off/on attribution at
64K/128K was +0.5 %/−0.5 % (not the shipped env gates); it is **q8_0-KV only**
(f16 KV parity) — carried q8_0 attention-path follow-up.
Full quality, Gemma ctx1536 KLD and `kvu` serving rows are in
[BENCHMARKS.md](BENCHMARKS.md).

Depth curves (95 % CI error bars; SVG source `bench/docs/plots/`):

![Qwen4 prefill pp2048 by depth](bench/docs/plots/ovn-20261216-qwen4-depth-pp2048-v1.svg)

![Qwen4 decode tg128 by depth](bench/docs/plots/ovn-20261216-qwen4-depth-tg128-v1.svg)

![Gemma-4 E4B prefill pp2048 by depth](bench/docs/plots/ovn-20261216-gemma4-depth-pp2048-v1.svg)

![Gemma-4 E4B decode tg128 by depth](bench/docs/plots/ovn-20261216-gemma4-depth-tg128-v1.svg)

## Branch model

| branch | role |
|---|---|
| `master` | read-only mirror of `ggml-org/llama.cpp`; never commit |
| `main` | harness, docs, benchmark record and `patches/`; no llama.cpp source |
| `igpu` | release payload: upstream master + `patches/series` + its CI workflow; tagged `igpu-YYYYMMDD` |
| per-PR branch | one branch per patch or upstream PR, based on the pinned master |
| experiment | throwaway tuning branch or worktree; deleted on reject |

`igpu` is rebuilt by `bench/igpu_update.sh` from upstream `master` plus the
series, so anything that needs a stable base pins a **tag**, never the branch.
Source worktrees live under `$BENCH_SRC` (from `.env`, default `$BENCH_ROOT/src`)
and are separate from `main`.

## Current payload

`patches/series` (applied in order by `bench/igpu_update.sh`):

1. `hip-iter6-dsv4-hc-post.patch` — one thread per (i0, token)
2. `hip-iter7-gdn-nofuse.patch` — no GDN prologue fusion for multi-token
   non-replay HIP launches
3. `hip-sparse-tile-rdna.patch` — PR #32741, sparse tile FA on RDNA2/3/4
4. `hip-gdn-chunk-rdna35.patch` — chunked GDN prefill for RDNA3.5 (op 3.3x,
   +4.8 % at 16K, +4.0 % at 64K)
5. `hip-fa-decode-tile-rdna35.patch` — quantized decode takes the sparse tile at
   GQA 8 on RDNA3.5 (depth-scaling)
6. `hip-mmvq-fq-rdna35.patch` — fused activation quantize in the matvec
   (decode +9.9 / +10.6 / +8.0 %)
7. `get-rows-raw-idx-k.patch` — generic `GGML_OP_GET_ROWS_RAW` + QSA pooled
   indexer K gather (decode **+6.4–7.8 % @64K**, +2.2 % mean @16K; PPL identical,
   KLD at control floor)

The Vulkan dequant+transpose fast path merged upstream (`51071835c`, see
`bench/docs/UPSTREAMED.md`), the Vulkan sparse-prefill patch (issue #33836) was
superseded by merged upstream `#34421` (Vulkan `ggml_internal_top_k_rows`), and
patch 8 of the `igpu-20261217` tag (`hip-fa-sparse-quant-kv`) was rejected on
2026-12-18. None of them are carried in the current series.

## Build

The harness does not contain the source. Point `SRC` at a llama.cpp worktree:

```bash
SRC="$BENCH_SRC/llama-igpu" BUILD="$BENCH_SRC/llama-igpu/build" bench/build_igpu.sh
```

or configure by hand:

```bash
cmake -S <worktree> -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_HIP=ON -DGGML_NATIVE=ON \
  -DAMDGPU_TARGETS=gfx1152 -DGPU_TARGETS=gfx1152 -DLLAMA_CURL=OFF
```

HIP needs the `steambox` distrobox (ROCm 10.2). Release: `bench/igpu_update.sh
--push`. Checklist: `bench/tools/igpu_release.py`.

Run every model load under
`systemd-run --user --scope -p MemoryMax=27G -p MemorySwapMax=0` and pass
`-lm mmap -lzm on -ot per_layer_token_embd=CPU`; without lazy mode the PLE
loads resident and OOMs the session.

## Measurement rules

- Prefill is the `llama-bench` prompt rate, not TTFT. Same-batch comparisons
  only; thermal drift is ±2-3%.
- Quality: upstream `llama-perplexity --kl-divergence` against a same-binary
  control. A sparse path must be **forced** for the KLD, otherwise the gate
  compares dense to dense (`bench/docs/METHOD.md`).
- Any FA patch gets a decode number as well; prefill alone hides half the story.
- Every accepted change updates `BENCHMARKS.md` and the table above, dated, with
  the tag and base. Stale numbers are a bug.
- Every patch needs a manifest entry (`pr:<n>`/`issue:<n>` or `no-pr` plus a
  one-line justification in the note column); the full story goes to
  `bench/docs/HISTORY.md` (`AGENTS.md` rule 5).
- Do not commit model files, binaries, or PR/issue drafts.

## Upstream relationship

This is a public fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
Upstream is tracked as a git remote; `master` is a 1:1 mirror. The payload is
rebuilt from a pinned master SHA, not tracked continuously: llama.cpp lands
several commits a day, and a benchmark record is only meaningful against a fixed
base. Patches are designed to replay onto current master with `git am --3way`
(checked daily by `.github/workflows/igpu-rebase-check.yml`), not to await
upstream review. General llama.cpp documentation lives upstream.
