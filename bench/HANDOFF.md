# HANDOFF — current state

Updated **2026-12-15 19:20**. Task 1 root cause fixed and all 10 llama-swap
profiles smoke 200 on HIP; Task 0 closed null; A1b accepted, replay CI green,
charts linear/zero-origin, docs audit applied; no benchmark/build job running. After a compaction read this, then `CHECKLIST.md` (open work). Owners:
`BENCHMARKS.md` numbers, `bench/docs/STACK.md` patches,
`bench/docs/UPSTREAMED.md` merged PRs, `bench/docs/METHOD.md` protocol and
traps, `bench/docs/TUNING-ROLES.md` loop contract (incl. the model-assignment
note), `bench/docs/HISTORY.md` record, `bench/README.md` harness usage.

## Compaction block — 2026-12-15 19:20 IST

- **A1b / iter16 COMPLETE — accepted and shipped in the series.** Plan/verdict/
  evidence: `bench/results/TUNING-{PLAN,VERDICT,EVIDENCE}-iter16.md`; patch
  `patches/get-rows-raw-idx-k.patch` (3 commits, 16 files +397/−5,
  `patches/series` entry 9), manifest `core` `no-pr` row; `LLAMA_IDX_K_RAW=1`
  added to `bench/suite.json` `ours-hip` env (code default 0, off path
  identical; `bench/suite.cfg1215r5.json` archives the published two-gate plan).
  Series replay verified on upstream/master `603610e1d6` in a fresh no-local
  clone (9 patches, 19 commits); `igpu rebase check` run `49530802303` green.
  No `--push`/tag/igpu rebuild done.
- **A1b result:** HIP decode shipped-gate pairing 64K **+6.4–7.8 %** over 3
  rounds, 16K **mean +2.24 %** over 5 rounds (median +1.77 %, weaker pairing
  below 2 % -> accepted under plan exception: KLD control floor −0.000009 /
  top-p 100 %, PPL ub1 4.7690 identical, trace chain 1.434→0.558 ms/token,
  prefill +0.97/+1.16 %, smaller pooled activation; not a serving-capacity
  claim); 8K no regression (7 rounds median +0.69 %); F16/Vulkan fallback
  flat; Vulkan probe logs not supported/disabled. Op: raw gather 21.22 µs
  (74.1 GB/s), q8_0 indexer 13.82 vs F32 27.84 µs. Test-only `89504443d`
  deduped perf registrations; production commits `699cb10cf` + `4245fa2a5`.
- **Git/state:** harness `main` clean/pushed at `375fbb4a9` before this
  handoff commit (A1b `526f1ea9f`, replay-context fix `92b8860c6`, chart v3
  `7e5cefa91`, docs audit `375fbb4a9`); measured worktree `llama-fork-dual`
  branch `iter16-a1b` at `89504443d` (clean; production `4245fa2a5`; dual
  build 10:12 + test target 15:32), baseline `bb24a6211`;
  `llama-upstream-dual` clean `330962f16d`; scratch `../igpu-build` removed.
  No bench/build/jobs running. `igpu rebase check` is green on `92b8860c6`
  (9 patches, 19 commits replay on upstream/master `603610e1d6`); latest
  `sync-master` on `375fbb4a9` is green.
- **Docs/charts:** `BENCHMARKS.md`/`README.md` tables show `mean ± 95 % CI`
  (t(0.975,4)*sd/sqrt(5), n=5), suite-default decode column dropped. Charts are
  single-panel per metric with 4 series, CI error bars, **both axes at 0 and
  linear depth axis**, at `bench/docs/plots/cfg1215r5-depth-{pp2048,tg128}-v3.svg`.
  Style/prefs are owned by `AGENTS.md` conventions + `bench/charts/README.md`;
  renderer `bench/charts/plot_depth.py` (`--suffix`), offline fallback documented
  in that README (PyPI unreachable here; `uv.lock` pending). Next suite decode
  ticks are 0/16K/64K/128K (8K dropped) to align with prefill.
- **Docs audit 2026-12-15 (`375fbb4a9`):** `.github/workflows/build-igpu.yml`
  restored to main and `igpu_update.sh` fails loudly if missing; stale
  TUNING-ROLES/skills/hardware/HIP/method/host docs refreshed;
  `tuning-loop`/`pr-gate` skills renamed (no Vulkan-only `vk-` prefix);
  guard/profile/27G/KLD-cap/paths unified; `suite.cfg1215r5.json` snapshot
  added; tracked `peak_ops*` binaries removed; `uv.lock` still pending (PyPI
  unreachable, documented in `bench/charts/README.md`).
- **Task 0 library knobs CLOSED null/inert** (`TUNING-EVIDENCE-iter17.md`):
  `ROCBLAS_USE_HIPBLASLT=1` −0.03 % paired and no env literal in rocBLAS 5.8;
  `GPU_MAX_HW_QUEUES=1` −0.39 %, `=8` +0.85 % (only one direction ≥1 %, above
  max 4) -> keep default 4; `GGML_CUDA_FORCE_CUBLAS` compile-time only (env
  inert, no build). No suite/config change.
- **Task 1 llama-swap HIP FIXED 2026-12-15:** root cause was config env
  `TEMP=<sampling temp>` colliding with standard temp-dir `TEMP` seen by
  ROCm/libstdc++; HIP failed with `hipMemsetAsync`/`hipStreamCreateWithFlags`
  OOM. Config keys renamed `TEMP` -> `SAMPLING_TEMP`, wrapper passes
  `--temp` then `unset TEMP`; also added missing `LLAMA_IDX_K_RAW=1`, fixed
  health curl `-fsS`, set all 10 profiles `DEVICE=ROCm0`, removed stale bundle
  `libmtmd.so.1` and added `libmtmd` to `rocm_closure.py` DENY. Smoke: all 10
  profiles text 200 (plus reload), image requests through llama-swap on HIP
  work (QwenVisionShort answered "pattern"; GemmaE4B image prompt reached
  image path). Evidence `bench/results/LLAMA-SWAP-HIP-2026-12-15.md`.
- **Next (CHECKLIST current tasks, in order):** 1 remaining: long-context
  near-200K prompt/decode smoke and `--fit` smoke/testing + root-cause
  analysis; 2 multimodal optimizations (D=72 tile attention, bf16-native
  encoder, image-token prefill). Everything else is in the lower-priority
  backlog (§6/§7/§8/§10/§5; §11 misc with vLLM/SGLang, video/audio and NPU).
  Run approved measurement matrices through the **tester subagent** only; never
  call `vision_describe_image` (native vision via `read` instead).

## Where we are

- **Series: 9 patches**, measured baseline upstream `330962f16d` (patch files replay on current upstream/master `603610e1d6`):
  order baseline `fork-dual` at `bb24a6211` (16 commits) and measurement
  branch `iter16-a1b` at `89504443d` (A1b production `699cb10cf`+`4245fa2a5`,
  test-only perf dedupe `89504443d`; both trees clean). Patch files: the
  9-patch series applies cleanly on current upstream/master `603610e1d6`
  (19 commits; replay verified in a fresh no-local clone after refreshing
  patches 5–9 context for upstream common.cuh split #34725, new FA tests and
  cumulative test-file shifts). Backups: `fork-dual-old`
  (`fb7c8e979`), `fork-dual-p9` (`6f7fab1cc`). The Vulkan dequant+transpose
  patch merged upstream (`51071835c`, `UPSTREAMED.md`) and is gone from the
  series; dense tile-quant (`fe1563f36`) is upstream, so **entry 8
  `hip-fa-sparse-quant-kv` is sparse-only** (5 files, +169/−17). **Entry 9
  (`get-rows-raw-idx-k.patch`)**: generic `GGML_OP_GET_ROWS_RAW` + QSA pooled K gather,
  `LLAMA_IDX_K_RAW=1` shipped via `suite.json` (default 0).
  - `hip-sparse-tile-rdna` conflicted with upstream #34513 (moved
    `flash_attn_combine_results` to `fattn.cu`): 4 of 9 commits re-applied at
    the new home; same 27 hunks, +335/−224.
  - `hip-mmvq-fq` gained 2 includes for the header split (+932/−1).
  - Build: rc=0, `FLASH_ATTN_EXT` **4546/4546** both gate arms, `CONCAT`
    **253/253**, sparse q8_0 launch fires with the conversion gone.
- **iter15 closed 2026-12-15 — prefill is at `-ub 512`** (`bench/results/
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
  (`bench/results/NPU-ZEST-REFERENCE-2026-12-15.md`), CHECKLIST §11; not integrated,
  queued after overnight. Owner: cross-backend KLD drift is unavoidable (even
  Vulkan vs HIP has it); a new backend is judged cross-backend, not on the
  0.000000 same-binary gate.
- **Upstreamability plan (`bench/results/UPSTREAMABILITY-PLAN-2026-12-15.md`);**
  overnight order complete. Top of plan: prepare `_fq` first, A1 after #32741,
  GDN chunk third; do-not-push list covers the external-author patches.

## Next move — after A1b (2026-12-15)

- **A1b closed; CHECKLIST §1 item removed.** Evidence
  `bench/results/TUNING-EVIDENCE-iter16.md`; patch `get-rows-raw-idx-k.patch`;
  accepted with 64K +6.4–7.8 %, 16K mean +2.24 % (plan exception, trace
  +2.3 % kernel rate), 8K no regression, prefill +1 %, KLD/PPL exact, Vulkan
  fallback clean. Optional Vulkan stage 2 (raw shader) is not started and
  needs its own op pre-gate.
- **Current tasks (priority order):** (0 closed null, iter17) check library
  tuning knobs; (1) get fork-dual build working with llama-swap — root-cause
  HIP OOM crashes across Qwen/Gemma profiles, smoke all models/profiles,
  multimodality works in HIP, long context works on HIP (200K+ load/fit/run),
  and `--fit` smoke/testing + root-cause analysis; (2) multimodal optimizations
  (D=72 tile attention, bf16-native encoder, image-token prefill). Everything
  else is lower-priority backlog; §11 misc holds vLLM/SGLang, video/audio and
  NPU. Remember: the approved matrix is run by the `tester` subagent alone;
  `tuning-loop`/`pr-gate` are the current skill names; never call
  `vision_describe_image`.
- **Bench refresh:** published `cfg1215r5` is the pre-A1b baseline; the next
  `run.py suite` refresh measures the 3-gate shipped config and should update
  `BENCHMARKS.md`, headline `README.md` and the `bench/charts` SVGs (use fresh
  cache-busted filenames or hard-refresh).

## Trees

| tree | role |
|---|---|
| `$BENCH_SRC/llama-fork-dual` | **the measured build** — branch `iter16-a1b` at `89504443d` on `bb24a6211` (production A1b `4245fa2a5` + test-only perf dedupe; clean; dual build 2026-12-15 10:12, test-backend-ops rebuilt 15:32; `bb24a6211` is the baseline commit) |
| `$BENCH_SRC/llama-upstream-dual` | stock reference — clean detached `330962f16d`, `libggml-hip.so` `c60d5840…a67808e` (2026-12-14 23:31) |
| `$BENCH_SRC/llama-strix` | `halo-box/strix-llama.cpp` — source of `_fq` and chunked GDN |

## Traps worth carrying into a fresh context

- A trace's per-token numbers must come from decode-only bins: summing a whole
  `tg` trace includes the depth-fill prefill and inflates per-token costs ~20×.
- `ppl --ub 1` is **not** exempt from the full-vocab logits buffer: `n_ctx >
  n_batch` reserves `n_ctx × n_vocab × 4` (11.4 GiB at 12,288; only the last
  half of the rows is written, ~5.7 GiB). 12K is the practical ceiling; 16K
  OOMs.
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
  future suite refreshes measure the gates-on shipped config; decode depths
  are now 0/16K/64K/128K (8K dropped to align with prefill ticks). The
  published `cfg1215r5` HIP decode rows are the earlier two-gate shipped arm
  `cfg1215r5-ship-tg128-*` (8K row; archived plan `bench/suite.cfg1215r5.json`).
- Free models (`opencode/*-free`, `openrouter` free, Copilot `auto`) are for
  mechanical work only — never a measurement, never a review that must find a
  defect.
