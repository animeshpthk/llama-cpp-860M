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

Qwen4-35B-A3B UD-IQ4_XS, q8_0 KV, `-fa on`, one dual-backend binary per build,
upstream base `330962f16d`, same host, same day (2026-12-15). Full tables,
flags and dates in [BENCHMARKS.md](BENCHMARKS.md).

| `pp2048` | ours | upstream master | delta |
|---|---:|---:|---:|
| 16K HIP | **298.4** | 269.2 | +10.9 % |
| 64K HIP | **267.1** | 153.1 | **+74.5 %** |
| 128K HIP | **236.6** | 96.1 | **+146.3 %** |
| 64K Vulkan | **254.6** | 188.7 | **+34.9 %** |
| 128K Vulkan | **226.8** | 154.6 | **+46.7 %** |

| other | value |
|---|---:|
| decode `tg128` 16K, Vulkan / HIP (shipped gates) | 21.14 / **22.65** t/s |
| decode `tg128` 64K, Vulkan / HIP (shipped gates) | 19.62 / **20.49** t/s |
| decode `tg128` 128K, Vulkan / HIP (shipped gates) | 17.40 / **17.96** t/s |
| decode `tg128` 16K / 64K, HIP + A1b (baseline `bb24a6211`, 2026-12-15) | **22.96 / 21.85** t/s |
| KLD vs upstream master, HIP / Vulkan | −0.000009 / −0.000000, top-p 100 % |
| `FLASH_ATTN_EXT` ops, HIP | 4546/4546 |

The A1b row is the shipped gates + `LLAMA_IDX_K_RAW=1` (5 order-reversed
rounds at 16K, 3 at 64K; mean +2.24 % / +6.85 %, production tip `4245fa2a5`,
evidence `bench/results/TUNING-EVIDENCE-iter16.md`); the matrix above is
`cfg1215r5` before A1b.

Depth curves (same matrix; 95 % CI error bars; SVG source `bench/docs/plots/`):

![prefill pp2048 by depth](bench/docs/plots/cfg1215r5-depth-pp2048-v3.svg)

![decode tg128 by depth](bench/docs/plots/cfg1215r5-depth-tg128-v3.svg)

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

1. `sparse-prefill.patch` — Vulkan sparse prefill in the GQA layout (host gate,
   issue #33836)
2. `hip-iter6-dsv4-hc-post.patch` — one thread per (i0, token)
3. `hip-iter7-gdn-nofuse.patch` — no GDN prologue fusion for multi-token
   non-replay HIP launches
4. `hip-sparse-tile-rdna.patch` — PR #32741, sparse tile FA on RDNA2/3/4
5. `hip-gdn-chunk-rdna35.patch` — chunked GDN prefill for RDNA3.5 (op 3.3x,
   +4.8 % at 16K, +4.0 % at 64K)
6. `hip-fa-decode-tile-rdna35.patch` — quantized decode takes the sparse tile at
   GQA 8 on RDNA3.5 (depth-scaling)
7. `hip-mmvq-fq-rdna35.patch` — fused activation quantize in the matvec
   (decode +9.9 / +10.6 / +8.0 %)
8. `hip-fa-sparse-quant-kv.patch` — q8_0 K/V read in the sparse tile on
   RDNA3.5 (decode +1.9–2.5 % @8K, +1.1–1.4 % @16K, +1.2–1.4 % @64K)
9. `get-rows-raw-idx-k.patch` — generic `GGML_OP_GET_ROWS_RAW` + QSA pooled
   indexer K gather (decode **+6.4–7.8 % @64K**, +2.2 % mean @16K; PPL identical,
   KLD at control floor)

The Vulkan dequant+transpose fast path merged upstream (`51071835c`, see
`bench/docs/UPSTREAMED.md`) and is no longer carried.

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
