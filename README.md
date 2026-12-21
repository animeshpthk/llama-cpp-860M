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

**Prior published tag `igpu-20261217`** — overnight rebased 9-patch matrix,
upstream base `98c03e148c`, same host, q8_0 KV, `-fa on`, dual-backend binaries,
2026-12-17 (`ovn-20261216-{qwen,gemma}`, `-r 5`, clocks maxed 2986-3000 MHz;
full tables/flags/dates in [BENCHMARKS.md](BENCHMARKS.md)). That published
9-patch matrix is the `igpu-20261217` tag; its HIP arms used the then-shipped
gates (`GGML_CUDA_MMVQ_FQ=2 GGML_CUDA_FA_SPARSE_QUANT_KV=1
LLAMA_IDX_K_RAW=1`). Patch 8 (`hip-fa-sparse-quant-kv`) was rejected on
2026-12-18, and `sparse-prefill` was superseded by merged upstream `#34421`;
both were dropped from the then-current 6-patch series. The **corrected**
q8_0 sparse-tile patch was accepted locally on 2026-12-21 as series entry 7
(`hip-fa-sparse-quant-kv.patch`, gate `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, default
off) on baseline `d830ee1d3`, and iter36 added series entry 8
(`dflash2-fullblock-adaptive-verify.patch`, default-off DFlash2 full-block
geometry + adaptive verify prefix) on 2026-12-22; neither is
**pushed/tagged**, baseline build13526 remains the 6-patch build until the
next rebuild (which must include both patches, 8 total), and a refreshed suite
is required for the next release. The reduced re-gate and patch 8 evidence are
summarized below.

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

### Accepted patch 7 (iter35 reduced re-gate, 2026-12-21 — not yet release-tagged)

Series entry 7 (`hip-fa-sparse-quant-kv.patch`, ours, gate
`GGML_CUDA_FA_SPARSE_QUANT_KV=1` default off) reads q8_0 K/V directly in the
RDNA3.5 sparse decode tile via a separate appended TU, removing 20
`dequantize_block_q8_0_f16` calls/token; it passed dense-isolation proof
(28/28 dense gfx1152 device objects identical, baseline `.hip_fatbin` exact
prefix) and was accepted under the owner Path-2 deterministic work-removal
amendment plus reduced re-gate. Final candidate `libggml-hip.so.1.3.0` sha
`148c6cb...` on base `d830ee1d3`. Not shipped/tagged; baseline build13526 and
all published tables above remain prior-tag data until the next rebuild and
refreshed suite. Evidence:
`bench/results/FA-SPARSE-QUANT-KV-ITER35-2026-12-21.md`.

| check | reduced re-gate result |
|---|---|
| exactness | streaming decode PPL ctx8192 `7.3911 ± 0.29910`, ctx12288 `4.7690 ± 0.14651`, identical at 4 dp both gates; null KLD mean −0.000009 / max 1e-6 / top-p 100 %; Gemma KLD mean −0.000000 / max 5.1e-5 / top-p 100 % |
| work removal (trace16) | gate0 243,277 kernels / 5,218.8 ms vs gate1 240,717 / 5,088.2 ms; conversion 2,560 calls / 140.6 ms → absent; q8 sparse tile 1,280 calls, 61.5 µs mean, LDS 13,312, VGPR 144 vs gate0 F16 tile 71.4 µs |
| correctness | full `FLASH_ATTN_EXT --test` 4721/4721 both gates; targeted `n_kv_max=2051` 6/6 both; invalid-env probes clean |
| wall-clock | Qwen 64K **+2.33 %** paired mean (21.18/21.33 vs 21.68/21.82 t/s); Qwen 16K −1.45 % mean (unresolved; no speed claim); Gemma 16K same-binary −0.11 % neutral; Gemma 64K baseline guard spot +0.35 % mean |
| caveats | no OOM; no memory/capacity claim; full dense 128K/64K same-binary/F16/prefill/8K/GTT cells waived under reduced matrix on dense-proof (see result doc) |

### Accepted patch 8 (iter36, 2026-12-22 — not yet release-tagged)

Series entry 8 (`dflash2-fullblock-adaptive-verify.patch`, ours, host/common,
gates `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`,
both default off) keeps DFlash2's trained full-block draft geometry from
`dflash.block_size` metadata and truncates only the returned verify prefix
using the iter34 acceptance-EMA policy constants unchanged. Accepted locally on
base `d830ee1d3` under Path 2 (stackable micro-win): deep d64K paired two-block
mean **+3.157 %** (5.92235 → 6.10929 t/s; directions +2.745 % / +3.572 %),
`draft_n` 306→194, drafted/round 13.909→8.08–8.44, greedy digests identical,
graph reallocs 0/0, GTT p90 equal. Not shipped/tagged; baseline build13526 and
all published tables above remain prior-tag data until the next rebuild and
refreshed suite (must include patches 7 and 8). Evidence:
`bench/results/DFLASH2-FULLBLOCK-ITER36-2026-12-22.md`.

| check | iter36 result |
|---|---|
| deep d64K decode (paired two blocks) | off 5.92235 → on 6.10929 t/s **+3.157 %**; block 1 +2.505 % (dirs +0.600/+4.410), block 2 +3.804 % (dirs +4.890/+2.733); both combined directions positive |
| less work | `draft_n` 306→194, drafted/round 13.909→8.08–8.44, ~34 % fewer target verify rows; full draft geometry compute unchanged; accepted 40→38/39, rounds 22→23/24 |
| d16K screens | fixed full-block `n_max 5/7`: **+15.3 %/+14.3 %** decode, accepted **41 vs 40**; adaptive **+3.68 %**, drafted/round 13.909→8.522, accepted 40 both |
| guards | shallow summary value +0.33 %, JSONL −0.30 % (within 0.5 %); deep `prompt_ms` −0.047 %; graph reallocs 0/0; GTT p90 equal/no peak growth; owner waived Stage 2c d16K prompt_ms +0.674 % as noise (option 2) before deep |
| quality | Muse greedy digests identical off==on and baseline `2e2f13fc...` at shallow/d16K/d64K; Gemma KLD mean −0.000000 / max 0.000038 / top-p 100 % / PPL 2409.272613; E4B PPL 45.9449 both |
| limits | Path 1 (+5 %) not met; no d128K/384K fills; patches 7+8 not yet measured together in a rebuilt binary (next release suite) |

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
3. `hip-gdn-chunk-rdna35.patch` — chunked GDN prefill for RDNA3.5 (op 3.3x,
   +4.8 % at 16K, +4.0 % at 64K)
4. `hip-fa-decode-tile-rdna35.patch` — quantized decode takes the sparse tile at
   GQA 8 on RDNA3.5 (depth-scaling; extends upstream PR #32741)
5. `hip-mmvq-fq-rdna35.patch` — fused activation quantize in the matvec
   (decode +9.9 / +10.6 / +8.0 %)
6. `get-rows-raw-idx-k.patch` — generic `GGML_OP_GET_ROWS_RAW` + QSA pooled
   indexer K gather (decode **+6.4–7.8 % @64K**, +2.2 % mean @16K; PPL identical,
   KLD at control floor)
7. `hip-fa-sparse-quant-kv.patch` — direct q8_0 K/V read in the RDNA3.5 sparse
   tile (gate `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, default off; iter35 accepted
   2026-12-21, pending next rebuild/tag; bit-exact PPL, 20 conversion
   calls/token removed, Qwen 64K **+2.33 %** mean, 16K unresolved, FA
   4721/4721 both gates)
8. `dflash2-fullblock-adaptive-verify.patch` — DFlash2 full-block draft
   geometry + adaptive verify-prefix truncation (gates
   `LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK=1` + `LLAMA_ARG_SPEC_DRAFT_ADAPTIVE=1`,
   default off; iter36 accepted 2026-12-22, pending next rebuild/tag; deep d64K
   paired two blocks **+3.157 %** decode mean, `draft_n` 306→194, greedy
   digests identical, KLD/E4B PPL at control floor)

Merged upstream and no longer carried: the Vulkan dequant+transpose fast path
(`51071835c`), the Vulkan sparse-prefill patch (superseded by `#34421`), and
**PR #32741** (`9eb67f8fe`, sparse tile FA on RDNA2/3/4) as of the 2026-12-19
rebase to upstream `075e6c75d9`. The old `igpu-20261217` tag's patch 8
(`hip-fa-sparse-quant-kv`, the rejected iter22 version) was rejected on
2026-12-18; the corrected sparse-only version is series entry 7 above and
iter36's DFlash2 host/common patch is series entry 8, both pending the next
rebuild/tag (8 patches total). None of the merged/superseded patches are
carried in the current series.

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
