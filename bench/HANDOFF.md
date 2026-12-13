# HANDOFF — current state

Updated **2026-12-13**. Entry point after a context compaction. Read this, then
`bench/docs/METHOD.md` (stable method), `bench/docs/TUNING-ROLES.md`
(loop contract), and `bench/docs/HISTORY.md` (append-only history).

## Compaction state (2026-12-13, late)

**Start here. `CHECKLIST.md` is a scratchpad of open work** (delete items when
done; durable facts live here, in HISTORY, BENCHMARKS or AGENTS). Section 0 is
the current priority: finish the stable benchmark setup before anything else.

*Harness: DONE 2026-12-13.* `bench/run.py` is the only entry point and it now
runs real benchmarks: `bundle` prints `ROCm0` under `env -i`; HIP runs go through
the bundle with no container (bundle == container to 0.4 %); `op`/`k` reproduce
the GDN port (3991 vs 1290 us, KLD mean -9e-6, top-p 100 %). Stock and igpu rows
are in `BENCHMARKS.md` with their commands. Three bugs it found and fixed: the
bundle was copying `libggml-hip.so` and shadowing the freshly built backend
(env gates looked inert), `op` parsed the first case row instead of the
`--case` match, and `b abs` lost its `bin` argument. Remaining: 0c (port
`kld_upstream.sh` / `check_igpu_release.sh` when next touched).

Binaries: release `src/llama-igpu/build/bin` (HIP+Vulkan, at `igpu-20261213`),
GDN worktree `src/llama-gdn/build/bin` (HIP only), stock
`/home/linuxbrew/.linuxbrew/bin/llama-bench` (1.1.1, Vulkan) with `--host`.
Gotchas: `run.py` refuses to start while another bench runs (one GPU owner);
traces refuse depth > 16384; a run's clock is sampled in-run (post-run sampling
reads the idle clock); `results/runs/<TAG>/summary.tsv` is the index.

*Reference arm*: upstream `llama.cpp` master, dual-backend, built the same day as
ours; the Homebrew 1.1.1 build is retired because a fixed old release is not a
useful reference when master moves. The full matrix (both builds, both backends,
0/16K/64K/128K, plus KLD) is `run.py suite --plan bench/suite.json`. Headline
comparisons are ours ROCm0 vs ours Vulkan0 vs upstream master, `pp2048`.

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
  (release), `src/llama-sparse`, `src/llama-tune4`, `src/llama-pr-base`,
  `src/llama-fork-dual` + `src/llama-upstream-dual` (suite arms, same base),
  `src/llama-strix` (halo-box/strix-llama.cpp branch `gfx1152-retune`, `02958fb`:
  their tree with the gfx1152 guards and 512/nthreads LDS; kept as prior art for
  decode, not a suite arm).
  Removed the temporary arms (`llama-pr-latest`, `llama-pr34371-base`,
  `llama-hip-iter7only`).

## Current state

**Series** (`patches/series`, applied in order by `bench/igpu_update.sh`): 6
patches - Vulkan dequant+transpose (#34371), Vulkan sparse-prefill gate, HIP
iter6 (dsv4 hc post), HIP iter7 (GDN no-fuse), HIP sparse tile FA (#32741), HIP
chunked GDN prefill (RDNA3.5). Last tag `igpu-20261213` (`dc63455b8` = upstream
`5fc99e8f5` + the first 5 + CI); the GDN port ships in the next tag.

**GDN chunked prefill** (newest): op 3925 -> 1176 us, pp2048 16K 267.9 -> 280.8
(+4.8 %), 64K 241.2 -> 250.8 (+4.0 %), KLD at floor. Env `GGML_GDN_CHUNK=0`.
Evidence `bench/results/GDN-CHUNK-PORT-2026-12-13.md`.

**Open PR #34371** (`vulkan-fa-kv-dequant-transpose`): open, mergeable, no
conflicts. Reviewed and APPROVED by jeffbolznv, who is a **contributor** - the
ruleset wants 2 approvals from write-access maintainers, so it is still
`REVIEW_REQUIRED`. `ggerganov` is the requested reviewer and every CI workflow is
`action_required` (first-time-contributor gate) until a maintainer approves the
run. Do not push or comment unless asked.

**Numbers to trust** (`BENCHMARKS.md`, suite `cfg1214r5`, `-r 5`, `gpu-first`
profile, base `d6affb538`): ours vs upstream master at `pp2048` is +12.6 % / +8.8
% / +71.5 % / +137 % on HIP at 0/16K/64K/128K, and +1.0 / +1.9 / +32.6 / +46.9 %
on Vulkan; depth loss 16K->64K is 10.1 % (HIP) and 11.5 % (Vulkan) against
upstream's 43 % / 44 %. KLD vs upstream is at the control floor on both backends
(HIP -9e-6 max 1e-6, Vulkan -0 max 5.5e-5, top-p 100 %). Decode: ours == upstream
(HIP 15.4 -> 8.6 t/s from 16K to 64K, Vulkan 20.9 -> 19.2), so the HIP decode
deficit is a backend defect, not a patch (checklist section 1).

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

- Everything goes through `bench/run.py` (see METHOD.md): `b abs`/`b pair` for
  llama-bench (`pp2048` headline, `tg128` for decode), `p` for traces (<= 16K),
  `op` for a single kernel, `k` for perplexity + KLD. No ad-hoc commands.
- Every run: `systemd-run --scope -p MemoryMax=27G -p MemorySwapMax=0`,
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`, `-fa on -lm mmap -lzm on
  -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0`.
- KLD cap: full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32 bytes;
  practical cap ~4K here (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 borderline,
  16384 OOM). The sparse gate needs ~12.3K KV, so 512/4K/8K do not fire it; a
  forced sparse KLD is `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096 --chunks 1`
  on both arms.
- Models: split naming `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`; `--ple` is
  gone from `kld_upstream.sh` and `prefill_ab.py`.

## Docs map

```
AGENTS.md                  # rules: language policy, measurements, quality gates
README.md                  # what the fork is, how to build/run
CHECKLIST.md               # scratchpad: open work in priority order (delete when done)
BENCHMARKS.md              # published numbers + how each was measured
bench/HANDOFF.md           # live state + compaction block (this file)
bench/README.md            # harness usage: run.py commands, runtime modes, outputs
bench/docs/METHOD.md       # measurement protocol, shapes, KLD cap, traps
bench/docs/TUNING-ROLES.md # planner/implementer/reviewer/tester contract
bench/docs/RELEASE-igpu.md # rebase-first release policy and tag contract
bench/docs/HISTORY.md      # append-only history (project, plans, iterations)
bench/docs/{HARDWARE-gfx1152,ROOFLINE,PROFILING,HIP-RESOURCES}.md
bench/run.py               # THE measurement entry point (b/p/op/k/bundle)
bench/tools/trace_bins.py  # ubatch binning for traces
bench/results/*.md         # per-iteration evidence (one file per question)
patches/series|manifest.tsv    # the release payload, in order
```

`main` also carries the release workflow; `igpu` is the built branch and the
tags are the contract (`docs/RELEASE-igpu.md`).

## Host

Radeon 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue Fedora 45,
kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0 engram
(39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512 global layers).
