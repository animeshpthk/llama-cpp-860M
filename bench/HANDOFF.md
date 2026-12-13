# HANDOFF — current state

Updated **2026-12-13**. Entry point after a context compaction. Read this, then
`bench/docs/METHOD.md` (stable method), `bench/docs/TUNING-ROLES.md`
(loop contract), and `bench/docs/HISTORY.md` (append-only history).

## Compaction state (2026-12-13, late)

**Start here. `CHECKLIST.md` is a scratchpad of open work** (delete items when
done; durable facts live here, in HISTORY, BENCHMARKS or AGENTS). Section 0 is
the current priority: finish the stable benchmark setup before anything else.

*Harness (checklist 0a-0c)*: **one entry point**, `bench/run.py` (PEP 723 +
`uv run`, stdlib only). Subcommands `b abs` / `b pair` (A B B A) / `p` (trace,
refuses > 16384) / `op` (test-backend-ops perf) / `k` (KLD vs same-binary
control) / `bundle` (self-contained ROCm runtime). Fixed flags, in-run clock
sampling, one `summary.tsv` row per run in `results/runs/<TAG>/`, and a refusal
to start while another benchmark runs. `--host` runs a host build (stock
reference) without the container. The five bash runners it replaced are gone;
`run.py bundle` is **written but not validated** (must print `ROCm0` under
`env -i`). 50 one-off drivers moved to `bench/archive/scripts/` (README there);
only 10 `.sh` remain in `bench/` (build, gates, quality/evidence drivers).

*Policy (AGENTS.md)*: Python over bash; **no throwaway bench scripts** - a new
measurement becomes a `run.py` subcommand or a named script with a header
docstring (what/when/why + usage), and every published number names the script
and args that produced it. `BENCHMARKS.md` has a "How these were measured"
section for this.

*Stock reference (0b)*: upstream `llama.cpp 1.1.1` (build 12977, 1579b0254;
Vulkan0 + CPU, no HIP) measured with `run.py b abs --host`. This is the first run
to do on the repaired harness; old `HEAD-65c9b15` stock numbers are superseded.
Headline comparisons are `igpu` ROCm0 vs Vulkan0 vs that build, `pp2048`.

*Shipped*: `igpu-20261213` (`dc63455b8` = upstream `5fc99e8f5` + 5 patches + CI);
series is **6 patches** with `hip-gdn-chunk-rdna35.patch`, shipping in the next
tag. GDN chunked prefill: op 3925 -> 1176 us (3.3x), pp2048 16K 267.9 -> 280.8
(+4.8 %), 64K 241.2 -> 250.8 (+4.0 %), KLD at floor (mean -9e-6, max 1e-6,
top-p 100 %). Env `GGML_GDN_CHUNK=0`.

*Settled, do not re-run*: `GDNC_SCAN_WAVES` (8 interleaved 16K runs, 2 per value:
W=1 272.4, W=4 278.2, W=6 272.5, W=8 273.9, within-value spread up to 5 % -> no
wave effect resolvable at e2e; ship 4 on the op-level 1.4x, no spills at 4/6/8;
identical occupancy for all values, so "W=4 does not ramp the clock" is dead).
Depth loss 8-9 %, saturating by 48K; stock Vulkan loses 34.9 % -> we are 64 %
faster at 64K.

*Decode (next)*: strix is +17 % (18.70 vs 15.95 t/s at 16K). It is fusion and
launch-count reduction, not a faster kernel
(`bench/results/STRIX-OPS-2026-12-13.md`): grouped single-column matvecs sharing
one activation read, gate+up+SiLU+expert reduction in one launch, `_fq` halving
the type-8 launch count (14,210 vs our 28,420).

*Release*: `igpu-20261213` (`dc63455b8` = upstream `5fc99e8f5` + 5 patches; the
series is now 6 with `hip-gdn-chunk-rdna35`, which ships in the next tag) is
tagged, CI green, `src/llama-igpu` built at it. Numbers in `BENCHMARKS.md`.
Re-run `bench/check_igpu_release.sh` + `bench/igpu_update.sh --push` only on the
next upstream move.

Facts that are easy to re-derive wrongly:

- `main` is harness-only (orphan, 188 files); llama.cpp source lives in
  worktrees; old history at `archive/main-src`. `build_igpu.sh` requires `SRC`.
- `pp2048` is the headline shape. `pp512` over-reports the amortized rate and
  made HIP look 2 % faster than Vulkan at 64K when it is 8.4 % slower.
- Dual-vs-single is only resolvable to ~3 % here; use order-reversed pairs.
- Our tree already has the compact QSA selection (`build_qsa_sel` -> row list);
  the full mask is only the fallback. Do not port strix's selection.
- Strix prefill is slower at every depth (their `qsa_decode_partial` alone costs
  5 s at 16K); their flat curve never overtakes us. Do not adopt their tree.
- Per-call times from a single rocprofv3 trace **drift ~1.8x between trace
  runs**; never attribute kernel cost from one windowed trace. Bucket by ubatch
  instead (the fill grows the cache monotonically, so one trace yields 36
  depths with no cross-run drift).
- Below `n_kv ~ 9.5K` the graph runs the dense masked `flash_attn_ext_f16`;
  above it the sparse `flash_attn_tile` of #32741, which is flat at 38-40 ms/call.
  The sparse path is only cheaper from ~9.5K up.

- **PR #34371 is updated and waiting on review/CI.** Do not push or comment
  again unless the reviewer asks.
- **Policy change (2026-12-12): rebase-first, not upstream-first.** Upstream
  acceptance is no longer a gate. The gate is that `patches/series` replays onto
  current `upstream/master` with `git am --3way` weekly (checked daily by
  `.github/workflows/igpu-rebase-check.yml`). Patches are therefore designed as
  new files + one small env-gated hook, default off. Fork-only features are
  allowed under the same KLD/test gates. See `bench/docs/RELEASE-igpu.md`.
- **iter9 CLOSED (2026-12-13): sparse attention ships as PR #32741.**
  Verdict `results/TUNING-VERDICT-iter9.md`. Path: the working-set sweep killed
  the capacity hypothesis (marginal FA cost flat 4K..64K), the roofline capped a
  pipeline at 1.24x, then the real finding: Qwen4 attention is selected-key, and
  HIP compiled the sparse path out on RDNA (no MFMA). Vulkan already exploited it
  (+30 % at 64K in our own A/B). Arm matrix at 64K pp512, q8_0, same base:
  dense 152.4; our MMA enablement 231.3 (+52 %, but 8K PPL shifted and **decode
  halved to 7.4 t/s**); PR #33992 kv_rows 228.8; **PR #32741 sparse tile
  225.7-249.4 (+48..64 %), exact numerics, decode unchanged**. Final pp2048
  numbers: 64K dense 147.0 -> sparse 221.5 (+50.7 %); Vulkan 173.0 -> 241.8. #32741 is now
  `patches/hip-sparse-tile-rdna.patch` (9 commits, `pr:32741`) and the local MMA
  path is dropped from the series (kept in `src/llama-hip-fa` as an experiment).
  Re-measured under sparse, **iter6/7 are worth +8.8 %** (225.7 -> 245.6 at a
  fixed base), not the +0.8 % their dense-era e2e suggested: keep them. Base
  drift costs 3.4 % (current master + series = 237.3); the delta includes
  `#33585`, a q8_0 signedness fix, so the base is not pinned.
  Method fixes recorded: force the sparse gate for KLD (`..._RATIO=0
  ..._MIN_KV=0`), always measure decode, rank by absolute ms not old percentages.
- **Prior-art rule (2026-12-13)**: before implementing, search upstream open
  PRs/issues and `halo-box/strix-llama.cpp`, and test an open PR as an arm
  instead of writing our own. `AGENTS.md` rule 8, `docs/TUNING-ROLES.md`
  section "Prior art first". iter9 is the motivation: our sparse-MMA path got
  231 t/s, PR #32741 got 245 and was exact.
- **Subagent loop policy**: fan-out planning (2-3 planners, different mandates,
  shared evidence pack) then one master planner; single implementer/reviewer;
  one GPU owner (tester only). See `bench/docs/TUNING-ROLES.md` §Subagent
  execution. Fan-out is for **open target ranking**, not for a mechanism a
  profile has already narrowed.
- **iter8 closed with no shippable FA change**: config is LDS-bounded
  (`nbatch_fa=64` = 64 KiB max), the tile kernel is 2.4x slower (1.39 vs
  3.33 TF), and the sparse tile body is `#ifndef GCN → NO_DEVICE_CODE`, so
  sparse on RDNA is a port, not a gate. Evidence:
  `results/TUNING-EVIDENCE-iter8.md`.
- **igpu release: `igpu-20261213`** (`dc63455b8` = upstream `5fc99e8f5` + 5
  patches + the CI commit), dual Vulkan+HIP, checklist PASS at the new default
  shape **pp2048**: 16K HIP 274.2 / Vulkan 272.0; 64K HIP 221.5 / Vulkan 241.8
  (dense same tree 147.0 / 173.0, so sparse gives HIP +50.7 %). 8K PPL identical
  per backend, FA ops 6157/6157 (VK) and 4533/4533 (HIP), decode 16K 15.95 t/s
  unchanged. Dual-vs-single is inside the 3 % noise floor (order-reversed pairs;
  see `docs/RELEASE-igpu.md` item 2). Numbers live in `BENCHMARKS.md`.
- **Shape change (2026-12-13): `pp2048` is the default**, not `pp512`. pp512
  spreads the fixed per-prefill cost over a quarter of the tokens, over-reports
  the amortized rate, and at 64K it made HIP look 2 % *faster* than Vulkan when
  at pp2048 it is 8.4 % slower. All live scripts, the release checklist and the
  docs use pp2048; KLD stays at `-c 512` (memory cap, not a speed shape).
- **`main` is harness-only (2026-12-13)**: orphan branch, 188 files, old history
  at `archive/main-src`. Source lives in worktrees; `build_igpu.sh` requires
  `SRC`. The five source-dependent night scripts are still there and expect a
  checkout; they are archival.
- **strix-llama.cpp transfer tested** (`results/STRIX-TRANSFER-2026-12-13.md`):
  their tree retuned for gfx1152 is -18 % prefill 16K, -2 % prefill 64K, but
  **+17 % decode** (18.70 vs 15.95 t/s). Do not adopt the tree; bisect their
  decode work (MoE decode fusion, grouped matvecs, fused GDN decode chain,
  Qwen4 fixed-grid short-row matvec) as the next iteration.
- **Issue #17726 is filed** (rocBLAS/hipBLASLt gfx1152 f32 GEMM). Do not
  duplicate; it is upstream, not Arch.
- Runtime: **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`**, no rocprofv3 deeper than
  **16K** (a 64K trace hard-crashed the host), **16K PPL is unsafe** (OOM), stock
  config only, one GPU owner.
- **Context policy (2026-12-12, user decision):** prototype at 8K/16K; 64K and
  128K runs are **allowed when the question needs depth**, no per-run approval.
  The hard safety limits above still apply (no >16K trace, no 16K PPL, bounded
  runs, one GPU owner).
- Worktrees kept: `src/llama-kvfast` (PR, `kv/fastpath` `401b7c766`),
  `src/llama-latest` (stock upstream `a48159cd9`, for A/B), `src/llama-hip`
  (base), `src/llama-hip-iter7`, `src/llama-hip-tune` (iter6), `src/llama-igpu`
  (release), `src/llama-sparse`, `src/llama-tune4`, `src/llama-pr-base`.
  Removed the temporary arms (`llama-pr-latest`, `llama-pr34371-base`,
  `llama-hip-iter7only`).

## Current state

- **Open PR #34371**: https://github.com/ggml-org/llama.cpp/pull/34371
  `vulkan: add dequant+transpose fast path for Q5_1/Q5_0/Q4_1/IQ4_NL KV cache`.
  Open, MERGEABLE, `BLOCKED` (REVIEW_REQUIRED), 2 commits, 2 comments, no
  reviews. **Rebased onto upstream `a48159cd9` and updated on 2026-12-12**:
  head `animeshpthk:kv/fastpath` `401b7c766` = local `kv/fastpath` (uncommitted
  work none); commit 1 is the original fast path, commit 2 folds the six
  transpose paths into `dequant_transpose.comp`, reuses the
  `dequantize4()/get_dm()` callbacks and clamps f16 stores to ±65504 (the
  reviewer's two requests). Reply posted with the six-type 64K table against
  upstream and 8K PPL: q8_0/q4_0 unchanged (174.2-174.6); q5_1 104.0→172.4,
  q5_0 102.0→175.8, q4_1 107.3→175.9, iq4_nl 103.2→175.5; refactor within 0.8%;
  PPL identical head-vs-refactor, upstream identical for q8_0/q4_0 and
  −0.21%/+0.05% for q5_0/iq4_nl. `FLASH_ATTN_EXT` 6155/6155. **CI still has
  not run** (first-time contributor gate, `action_required`), so a maintainer
  must approve workflows. Pending reviewer `ggerganov`; no competing PR on
  these shaders.
- **rocBLAS/hipBLASLt gfx1152 f32 GEMM issue filed**:
  https://github.com/ROCm/rocm-libraries/issues/17726. Both ROCm libraries
  select tiny Tensile tiles: rocBLAS `MT32x32x8` at 0.563 TF, hipBLASLt
  `MT8x8`/`MT16x16` best 0.322 TF at 4096³, while RADV f32 does 3.377 TF and
  ROCm f16 5.0 TF. Upstream `therock-10.2` SGEMM logic has one solution and
  `develop` is byte-identical; verified not an Arch packaging issue. Evidence:
  `results/ROCBLAS-CEILINGS-2026-12-12.md`, `results/ROCM-ISSUE-DRAFT.md`,
  `results/hipblaslt_f32.cpp`, environment gist linked in the issue.
- **iter7 (HIP `GATED_DELTA_NET`) accepted and landed locally** on `hip/iter7`
  (`47800484c`, on top of `c17dc2e32` which is iter6). It declines the fused GDN
  prologue for multi-token non-replay launches on HIP, so q/k RMS-norm+scale,
  the gate softplus and the beta sigmoid run once per element instead of being
  recomputed 32x per (head, token). Prefill **+2.13% @16K / +1.72% @8K**
  (bracket +1.50..+2.13 / +1.21..+1.72), decode +0.24%, KLD byte-identical to
  the control, 8K PPL 1.8425 both, tests 10/11/94/8. Group **1.29x**
  (5.07 -> 3.94 ms/call): removing 60% of the instructions bought only 26% of
  the time, so the scan is **latency-bound, not issue-bound**. The plan's
  1.5x op gate was therefore missed while every e2e gate passed; the reviewer
  accepted on the e2e + bit-exact evidence. Verdict
  `results/TUNING-VERDICT-iter7.md`; patch `results/iter7-gdn-unfuse.patch`.
  **Long context** (`results/LONGCTX-iter7.md`): +0.80% @64K, 128K inside the
  single-pass spread; iter6 is +0.84% ±0.70 at 64K (all pairings positive, sub-1%).
  Master 64K profile: FA 35.3%, MMQ 32.4%, GDN 6.54%, dsv4 post 3.26%, concat 1.80%,
  dsv4 pre 1.58%. No PR. **Trace rule: never rocprofv3 above 16K — a 64K trace
  hard-crashed the host on 2026-12-12 08:32; the runbook now refuses >16384.**
- **iter6 (HIP `DSV4_HC_POST`) closed, kept local.** Verdict
  `results/TUNING-VERDICT-iter6.md`; patch export
  `results/iter6-dsv4-hc-post.patch`. Op 1.84x/2.37x, prefill +0.82%/+1.23%,
  decode parity, KLD identical, 33/33. Runtime is `UM=0` (see HIP note).
- **Iteration 4 (FA sparse direct gather): closed and archived; instruction-bound.**
  Numerics are clean (16K PPL identical 1.3573, ctx-512 KLD bit-identical, mean
  0, max 4.6e-5, top-p 100%, FLASH_ATTN_EXT 6159/6159). The patch removes the
  f16 scratch and halves logical gather I/O (2.15 -> 1.14 GB/layer-call, 1.9x),
  but FA is 36.7-37.2 -> 40.8-41.1 ms (+10-12%) at 16K and pp512 is -2%. The
  16K diagnostic shows why: q4_0 (47% fewer bytes) is 39.1 ms, f16 (88% more
  bytes) is 37.8 ms, so bytes are not the lever; the q8_0 path pays two 16-bit
  `qs` loads + a scale per 4 elements against one 8-byte f16 load. The whole-row
  `SHMEM_STAGING` probe collapsed occupancy (~58.5 KB LDS): 74.4 ms, pp 225.6.
  Archived, not deleted: `archive/iter4-direct-gather` `fda2f760a` plus
  `iter4-direct-gather.patch`; it becomes a strong candidate again if the
  dequant instruction bottleneck is fixed. Root cause:
  `bench/results/archive/iter4/ROOT-CAUSE.md`.
- **Vulkan is frozen for now.** iter5 (dense int8 A-prefetch) is planned but
  mid-confidence, ~1.1-2.8% e2e; iter5.5 SoA gather is not started. There is no
  pending large Vulkan win: iter4 failed, and the MMQ change is small.
- **HIP is the chosen track (iter6 and iter7 landed).** On gfx1152, HIP's
  q5_K/q6_K/q8 MMQ is competitive or better; Qwen4 is +10% pp at 8K, parity at
  16K, -7% tg at 16K; Gemma4 is a Vulkan win. Per-op 16K baseline: HIP GDN 20
  vs 12 s, dsv4 15 vs 8 s, concat 5.4 vs 3.2 s. iter6 fixed dsv4 post, iter7 cut
  the GDN group 1.29x; `concat_non_cont` is the largest remaining per-op gap.
  q4_0 toy is **higher** on HIP (FFN 6.10 vs 5.30), so Gemma's q4_0 loss is the
  MoE/`MUL_MAT_ID` dispatch. These are concrete, upstreamable HIP fixes; see
  `results/logs/hip-perop/`.
- **HRX is not usable for this target.** The current HRX/AMD branch builds and
  runs TinyStories; `--list-devices` exposes HRX0 GPU only (no NPU); Gemma4
  pp128 41 vs ~300; Qwen4 IQ4_XS fails to load. Research note only.
- **Iter5 dense-int8 plan is ready** (`results/TUNING-PLAN-iter5.md`): A
  prefetch load-only, bit-exact, expected +1.1-2.8% e2e. It is a small win, not
  a reason to delay ROCm.

## Branch model

| branch | role |
|---|---|
| `master` `d3178706c4` | read-only upstream mirror; never commit; `sync-master.yml` fast-forwards |
| `main` | harness + docs + patches (harness-only orphan); no source |
| `igpu` `dc63455b8` (`igpu-20261213`) | release payload: pinned master + accepted patches/PRs; build target; tag it |
| `kv/fastpath` `c10119e4e5` | PR #34371 |
| `sparse-prefill` `c0353ffc9` | local sparse-prefill patch (no upstream PR yet) |
| `archive/iter4-direct-gather` `fda2f760a` | archived 1.9x I/O-cut gather; blocked by dequant instruction rate |
| `archive/iter4-staging-probe` `dc48e3749` | archived whole-row LDS probe; occupancy collapse |
| `hip/spike` `63dea6ee9` | HIP backend experiment base (pre-`igpu-20261212` base); no commits; build in `src/llama-hip` |

Per-PR branches base on the pinned `master`, not on `igpu`, so the upstream PR
does not contain the other patches. `igpu` cherry-picks accepted PRs only.
Worktrees: `llama-igpu`, `llama-tune4`, `llama-hip` (`hip/spike`),
`llama-kvfast`, `llama-sparse`, `llama-pr-base` (detached at `d3178706c4`).
HRX is external: `src/llama-hrx` (ROCm/llama.cpp c1af878) and
`src/llama-hrx-amd` (AMD-Ecosystem 4c6ce60), SDK `/var/home/fine/hrx-src`
(e8275) + `/var/home/fine/hrx-install`; not part of `igpu`.

## Bench stack

- Throughput: `llama-bench` pp512/tg128; `llama-server` is only a `/health`
  startup smoke. KLD/PPL: `llama-perplexity` via `kld_upstream.sh`.
- Every model load runs under `systemd-run --scope -p MemoryMax=26G
  -p MemorySwapMax=0`, with `-lm mmap -lzm on -ot per_layer_token_embd=CPU`.
- KLD cap: full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32
  bytes; on this 30 GiB host with the 19 GiB backbone the practical cap is ~4K
  (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 = 8.1 GiB borderline, 16384 = 15.2 GiB
  OOM). The sparse gate needs 12,306 KV at the default ratio, so 512/4K/8K do
  not fire it. The 16K sparse path is covered by PPL equality + sparse FA
  cases; a forced sparse KLD is `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096
  --chunks 1` on both arms.
- Models: split naming `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` +
  `-00002-of-00002.gguf`; `--ple` is gone from `config.yaml`, `models.ini`,
  `kld_upstream.sh`, and `prefill_ab.py`.

## Docs map

```
AGENTS.md                  # rules: language policy, measurements, quality gates
README.md                  # what the fork is, how to build/run
CHECKLIST.md               # scratchpad: open work in priority order (delete when done)
BENCHMARKS.md              # published numbers + how each was measured
bench/HANDOFF.md           # live state + compaction block (this file)
bench/docs/METHOD.md       # method, canonical runner, measurement traps
bench/docs/TUNING-ROLES.md # planner/implementer/reviewer/tester contract
bench/docs/RELEASE-igpu.md # rebase-first release policy and tag contract
bench/docs/HISTORY.md      # append-only history (project, plans, iterations)
bench/docs/{HARDWARE-gfx1152,ROOFLINE,PROFILING,HIP-RESOURCES}.md
bench/run.py               # THE measurement entry point (b/p/op/k/bundle)
bench/tools/trace_bins.py  # ubatch binning for traces
bench/results/*.md         # per-iteration evidence (one file per question)
bench/archive/scripts|results  # retired one-off drivers and superseded docs
patches/series|manifest.tsv    # the release payload, in order
```

`main` also carries the release workflow; `igpu` is the built branch and the
tags are the contract (`docs/RELEASE-igpu.md`).

## Host

Radeon 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue Fedora 45,
kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0 engram
(39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512 global layers).
