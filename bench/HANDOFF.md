# HANDOFF — current state

Updated **2026-12-15 16:50**. A1b accepted and recorded; no benchmark/build job
running. After a compaction read this, then `CHECKLIST.md` (open work). Owners:
`BENCHMARKS.md` numbers, `bench/docs/STACK.md` patches,
`bench/docs/UPSTREAMED.md` merged PRs, `bench/docs/METHOD.md` protocol and
traps, `bench/docs/TUNING-ROLES.md` loop contract (incl. the model-assignment
note), `bench/docs/HISTORY.md` record, `bench/README.md` harness usage.

## Compaction block — 2026-12-15 16:50 IST

- **A1b / iter16 COMPLETE — accepted and shipped in the series.** Plan/verdict/
  evidence: `results/TUNING-{PLAN,VERDICT,EVIDENCE}-iter16.md`; patch
  `patches/get-rows-raw-idx-k.patch` (3 commits, 16 files +397/−5,
  `patches/series` entry 9), manifest `core` `no-pr` row; `LLAMA_IDX_K_RAW=1`
  added to `bench/suite.json` `ours-hip` env (code default 0, off path
  identical); series apply-check `BASE=330962f16d SKIP_BUILD=1
  bench/igpu_update.sh` rc=0 (9 patches, 19 commits). No `--push`/tag/igpu
  rebuild done.
- **A1b result:** HIP decode shipped-gate pairing 64K **+6.4–7.8 %** over 3
  rounds, 16K **mean +2.24 %** over 5 rounds (median +1.77 %, weaker pairing
  below 2 % -> accepted under plan exception: KLD control floor −0.000009 /
  top-p 100 %, PPL ub1 4.7690 identical, trace chain 1.434→0.558 ms/token,
  prefill +0.97/+1.16 %, smaller pooled activation; not a serving-capacity
  claim); 8K no regression (7 rounds median +0.69 %); F16/Vulkan fallback
  flat; Vulkan probe logs not supported/disabled. Op: raw gather 21.22 µs
  (74.1 GB/s), q8_0 indexer 13.82 vs F32 27.84 µs. Test-only `89504443d`
  deduped perf registrations; production commits `699cb10cf` + `4245fa2a5`.
- **Git/state:** harness `main` clean/pushed after the A1b docs commit;
  measured worktree `llama-fork-dual` branch `iter16-a1b` at `89504443d`
  (clean; production `4245fa2a5`; dual build 10:12 + test target 15:32),
  baseline `bb24a6211`; `llama-upstream-dual` clean `330962f16d`; scratch
  `../igpu-build` removed. No bench/build jobs running.
- **Docs/charts (earlier 2026-12-15, `273d851b4`..`0e6554a0d`):**
  `BENCHMARKS.md`/`README.md` tables show `mean ± 95 % CI`
  (t(0.975,4)*sd/sqrt(5), n=5), suite-default decode column dropped; charts
  are **one single-panel chart per metric** with all 4 series
  (ours/upstream × HIP/Vulkan), seaborn theme, Okabe-Ito colors, CI error bars
  on curves, zero-based y-axis, at
  `bench/docs/plots/cfg1215r5-depth-{pp2048,tg128}-v2.svg` (cache-busted names).
  Renderer + uv project `bench/charts/plot_depth.py` / `pyproject.toml`; PyPI
  unreachable so rendered with `/home/fine/AI-slop/mplib/.venv/bin/python`;
  `uv sync`/lock still needed. User prefs: never call `vision_describe_image`
  (denied project+global); use native vision; charts: gates on, one chart per
  metric, good theme/colors, CI error bars, y-axis at zero.
- **Next:** CHECKLIST §6 multi-stream serving (`run.py server`; verify gemma-4
  E4B loads; suite `ours-hip` now has 3 gates), §11 NPU reference, §8
  upstreamables starting `_fq` prep; next full suite refresh measures the
  3-gate shipped config (published `cfg1215r5` is pre-A1b baseline).

## Where we are

- **Series: 9 patches**, measured baseline upstream `330962f16d` (patch files replay on current upstream/master `603610e1d6`):
  order baseline `fork-dual` at `bb24a6211` (16 commits) and measurement
  branch `iter16-a1b` at `89504443d` (A1b production `699cb10cf`+`4245fa2a5`,
  test-only perf dedupe `89504443d`; both trees clean). Patch files: the
  9-patch series applies cleanly on current upstream/master `603610e1d6`
  (19 commits, `igpu rebase check` replay passes after refreshing
  `hip-gdn-chunk-rdna35.patch` + `hip-fa-sparse-quant-kv.patch` context for
  upstream common.cuh split #34725 and new FA tests). Backups: `fork-dual-old`
  (`fb7c8e979`), `fork-dual-p9` (`6f7fab1cc`). The Vulkan dequant+transpose
  patch merged upstream (`51071835c`, `UPSTREAMED.md`) and is gone from the
  series; dense tile-quant (`fe1563f36`) is upstream, so **patch 9
  `hip-fa-sparse-quant-kv` is sparse-only** (5 files, +169/−18). **A1b
  (`get-rows-raw-idx-k.patch`) is entry 9 in `patches/series`/row 10 in
  `STACK.md`**: generic `GGML_OP_GET_ROWS_RAW` + QSA pooled K gather,
  `LLAMA_IDX_K_RAW=1` shipped via `suite.json` (default 0).
  - `hip-sparse-tile-rdna` conflicted with upstream #34513 (moved
    `flash_attn_combine_results` to `fattn.cu`): 4 of 9 commits re-applied at
    the new home; same 27 hunks, +335/−224.
  - `hip-mmvq-fq` gained 2 includes for the header split (+932/−1).
  - Build: rc=0, `FLASH_ATTN_EXT` **4546/4546** both gate arms, `CONCAT`
    **253/253**, sparse q8_0 launch fires with the conversion gone.
- **iter15 closed 2026-12-15 — prefill is at `-ub 512`** (`results/
  TUNING-EVIDENCE-iter15.md`, `TUNING-PLAN-iter15.md`,
  `TUNING-PLAN-iter15-step3.md`):
  - Step 1 op-level: cap `J=16` for routed MoE IQ4_XS ncols ≤ 32 =
    **2.588× / 2.385×** at ncols 32, ncols 16/64 null; wide 256t/I=128 row
    1.06× dropped. Traces: J=32/248-VGPR replaced by J=16/176-VGPR, grid Y
    2048→3072.
  - Step 2 e2e: rejected. `-ub 1024` gate 1 was **+5.45 % f / −8.56 % r** at
    16K and +5.28 % / +1.30 % at 64K vs `-ub 512` (fails the both-orders
    ≥2 % gate; gate-0 ub1024 also order-unstable). Nothing beat `-ub 512`
    reliably; patch reverted.
  - Step 3 coalesced IQ4_XS loader: **1.78× slower** at op pre-gate (3.58 vs
    2.01 ms; trace per-call 3.89 → 6.24 ms). The runtime branch also raised
    gate-0 VGPR 176 → 232 (control op 1670 → 2014 µs). Math was exact (1561/
    1561 both gates, PPL 7.1085 identical) — performance failed. Reverted. No
    model-file repack (b)/(c) per plan.
- **Harness §7 done** (`53a356d6d`, `897f5f389`): `run.py server` (`-np`,
  `--kvu`, `--cache-reuse`, concurrent `/completion`, aggregate/per-stream
  metrics + jsonl), `bench/mmproj.py` (vision entry under `run.py`'s
  `package_busy()` guard), `run.py p` now fails loudly when the model has no
  indexer (no header-only `.txt`/summary), `-r` defaults confirmed (b=3,
  suite=5), `suite.json` has 128K decode; fixed `cmd_suite` missing `args.ub`.
- **Bench refresh `cfg1215r5` DONE 2026-12-15 02:50–05:36** (+ shipped-gate
  decode arm 05:39–05:56), both builds at `330962f16d`, `-r 5`, all four
  dual-backend builds, prefill 0/16K/64K/128K, decode 8K/16K/64K/128K, 8 KLD
  pairs (`BENCHMARKS.md` holds the numbers/commands):
  - `pp2048` HIP vs upstream: 391.1/350.9 (+11.5 %), 298.4/269.2 (+10.9 %),
    267.1/153.1 (+74.5 %), 236.6/96.1 (+146.3 %) at 0/16K/64K/128K; Vulkan
    356.4/281.7/254.6/226.8 vs upstream 360.2/278.5/188.7/154.6.
  - Decode `tg128` shipped gates (`GGML_CUDA_MMVQ_FQ=2
    GGML_CUDA_FA_SPARSE_QUANT_KV=1`, ours HIP): **23.12 / 22.65 / 20.49 /
    17.96 t/s** at 8K/16K/64K/128K vs upstream HIP 20.72/19.78/15.62/12.39;
    ours Vulkan 21.99/21.14/19.62/17.40 vs upstream VK 22.05/21.13/19.58/16.96.
  - KLD vs upstream at control floor both backends (−0.000009 HIP, −0.000000
    VK, top-p 100 %); HIP-vs-Vulkan 0.023563 / 93.039 % identical in ours and
    upstream (a backend difference — see `METHOD.md` cross-backend note).
- **Zest / XDNA NPU**: closed to a reference doc
  (`results/NPU-ZEST-REFERENCE-2026-12-15.md`), CHECKLIST §11; not integrated,
  queued after overnight. Owner: cross-backend KLD drift is unavoidable (even
  Vulkan vs HIP has it); a new backend is judged cross-backend, not on the
  0.000000 same-binary gate.
- **Upstreamability plan (`results/UPSTREAMABILITY-PLAN-2026-12-15.md`);**
  overnight order complete. Top of plan: prepare `_fq` first, A1 after #32741,
  GDN chunk third; do-not-push list covers the external-author patches.

## Next move — after A1b (2026-12-15)

- **A1b closed; CHECKLIST §1 item removed.** Evidence
  `results/TUNING-EVIDENCE-iter16.md`; patch `get-rows-raw-idx-k.patch`;
  accepted with 64K +6.4–7.8 %, 16K mean +2.24 % (plan exception, trace
  +2.3 % kernel rate), 8K no regression, prefill +1 %, KLD/PPL exact, Vulkan
  fallback clean. Optional Vulkan stage 2 (raw shader) is not started and
  needs its own op pre-gate.
- **Queued:** §6 multi-stream serving (`run.py server` exists; verify gemma-4
  E4B loads; suite `ours-hip` now has 3 gates `_fq=2`,
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, `LLAMA_IDX_K_RAW=1`), §11 NPU reference,
  §8 upstreamables starting `_fq` prep (A1b/GET_ROWS_RAW upstream note added).
- **Bench refresh:** published `cfg1215r5` is the pre-A1b baseline; the next
  `run.py suite` refresh measures the 3-gate shipped config and should update
  `BENCHMARKS.md`, headline `README.md` and the `bench/charts` SVGs (use fresh
  cache-busted filenames or hard-refresh).

## Trees

| tree | role |
|---|---|
| `llama-swap/bench/direct/src/llama-fork-dual` | **the measured build** — branch `iter16-a1b` at `89504443d` on `bb24a6211` (production A1b `4245fa2a5` + test-only perf dedupe; clean; dual build 2026-12-15 10:12, test-backend-ops rebuilt 15:32; `bb24a6211` is the baseline commit) |
| `llama-swap/bench/direct/src/llama-upstream-dual` | stock reference — clean detached `330962f16d`, `libggml-hip.so` `c60d5840…a67808e` (2026-12-14 23:31) |
| `llama-swap/bench/direct/src/llama-strix` | `halo-box/strix-llama.cpp` — source of `_fq` and chunked GDN |

## Traps worth carrying into a fresh context

- A trace's per-token numbers must come from decode-only bins: summing a whole
  `tg` trace includes the depth-fill prefill and inflates per-token costs ~20×.
- `ppl --ub 1` is **not** exempt from the full-vocab logits buffer: `n_ctx >
  n_batch` reserves `n_ctx/2 × n_vocab × 4` (6.1 GiB at 12,288). 12K is the
  practical ceiling.
- The engram/PLE is lazy mmap (`TENSOR_READ_LAZY`), not resident RAM; `-ot …=CPU`
  is ignored for it.
- A gate that is "off by default" still compiles: check `test-backend-ops` at
  both gate values. A runtime `if (gate)` branch in a hot kernel can change
  codegen even when off — iter15 step 3 raised gate-0 VGPR 176→232; verify
  gate-off in the trace VGPR/Scratch, prefer `if constexpr`/separate
  instantiation.
- `run.py suite` runs with each build's `env` from `suite.json`; `suite.json`
  now puts the three decode gates (`GGML_CUDA_MMVQ_FQ=2`,
  `GGML_CUDA_FA_SPARSE_QUANT_KV=1`, `LLAMA_IDX_K_RAW=1`) on `ours-hip` so
  future suite refreshes measure the gates-on shipped config. The published
  `cfg1215r5` HIP decode rows are the earlier two-gate shipped arm
  `cfg1215r5-ship-tg128-*`.
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a
  defect.
