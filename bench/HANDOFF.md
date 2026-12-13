# HANDOFF — current state

Updated **2026-12-13**. Entry point after a context compaction. Read this, then
`bench/docs/METHOD.md` (stable method), `bench/docs/TUNING-ROLES.md`
(loop contract), and `bench/docs/HISTORY.md` (append-only history).

## Compaction state (2026-12-13)

**Start here.** iter9 is closed and shipped. The indexer prefill experiment is
closed: near-roof and worth ~1 % e2e -> prefill stops here, decode is next.

*Next work order (user decision 2026-12-13)*:
1. fusion as a technique everywhere (prefill + decode, every opportunity),
   KLD-gated; map in `bench/results/FUSION-INVENTORY-2026-12-13.md`
   (23 % of prefill is non-matmul small kernels; ranked rules 1-5);
2. then decode tuning (strix +17 %, fusion/launch map in `STRIX-OPS`);
3. then extract the upstreamable pieces as one branch per change
   (`pr/<name>`, evidence in the commit) so a PR is a rebase + one test run.

*Prefill (CLOSED 2026-12-13)* — evidence
`bench/results/PREFILL-INDEXER-ROOF-2026-12-13.md`.
- Roof: hparams are head_count 4, key_length 128, top_k 2048, kpool 4 on 11 of
  41 layers. One call = 512 x n_pool x 4 x 128 x 2; at 16K that is 2.15 GFLOP in
  2.16 ms = 994 GF/s = **40-46 % of the measured 2.45 TF f32 peak**, ~2/3 of its
  own instruction-mix ceiling (61.5 %). Near the roof.
- Step 2 was still built and measured: 32-token tile + `half2` queries +
  `__builtin_amdgcn_fdot2` (`v_dual_dot2acc_f32_f16` on gfx11) = 1.66 ms vs the
  replica's 3.18 (53 % of peak), 1.3x against the real kernel. e2e at 16K: no
  resolvable change (264.8 / 251.0 vs 266.6 / 266.6). Source reverted; harness
  kept in `bench/tools/ixbench`.
- Why: the indexer is 1.1 % of the 16K prompt and **4.4 % of 64K**; even an
  infinitely fast kernel is worth 4.4 % there. Selection total (indexer + top-k)
  is 8 % of 64K and ~51 % of the 12 % depth loss.
- **Depth loss re-measured 2026-12-13**: it is ~8-9 %, not 12 % (16K 269.3 ->
  64K 243.1 t/s, saturating by 48K; a warm 16K repeat is 1.9 % slower than a cold
  one, so the box drifts). Selection is 63 % of it, ~3 pp unexplained. Against
  stock upstream the curve is the whole story: stock Vulkan loses 34.9 %
  (234.9 -> 153.0) where we lose 10 % - evidence
  `bench/results/DEPTH-VS-STOCK-2026-12-13.md`.
- **GDN chunked prefill is IN SERIES 2026-12-13** as `hip-gdn-chunk-rdna35.patch`
  (6th patch): op 3925 -> 1176 us (3.3x), pp2048 16K 267.9 -> 280.8 (+4.8 %),
  64K 241.2 -> 250.8 (+4.0 %), KLD at floor (mean -9e-6, top-p 100 %). Env
  `GGML_GDN_CHUNK=0`. Evidence `bench/results/GDN-CHUNK-PORT-2026-12-13.md`.
  Its e2e is a level shift, not a curve fix (GDN share falls 11.0 -> 9.0 % with
  depth).

*Prefill, open lever: GDN (2026-12-13)* — strix's gated-delta-net prefill is
**2.3x faster at our shape** (op level, `test-backend-ops perf -o
GATED_DELTA_NET -p "head_count=32,head_size=128"`: 512 tokens 3.92 ms vs 1.71,
1024 tokens 9.74 vs 3.35). GDN is 8.2 % of our prefill and depth-flat, so that is
~4.6 pp of prefill at 16K **and** 64K. It is their own chunked prep+scan (CL=32,
WMMA fp16, DPP warp reduce, conv folded in, gated RDNA3_5 / S_v 128 / non-KDA /
>= 256 tokens), not upstream: upstream's chunked MMA kernel is in our tree and
engages at n_tokens >= 2048, but measures 4.07 ms per 512 tokens vs 3.81 for our
recurrent kernel, and -ub 2048 costs 15 % e2e on its own. Detail in
`bench/results/GDN-GAP-2026-12-13.md`. Cheapest first probe: the DPP warp reduce
(~15 lines, bit-identical), then the chunk port under the KLD gate.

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

Canonical copies live on `main`: `AGENTS.md`, `README.md`,
`bench/HANDOFF.md`, `bench/docs/{METHOD,TUNING-ROLES,HISTORY}.md`,
`bench/results/README.md`. The direct suite symlinks these paths, so there is
one editable copy.

```
AGENTS.md                # non-negotiable suite rules
README.md                # what the fork is, build/run
HANDOFF.md               # this file: current state and next
docs/METHOD.md           # method, KLD cap, harness, references
docs/HARDWARE-gfx1152.md # per-SKU hardware dossier, official vs measured
docs/ROOFLINE.md         # measured peaks, protocol, deficit ranking
docs/PROFILING.md        # perf logger, amdgpu_top, Vulkan counters, umr/RGP
docs/HIP-RESOURCES.md   # HIP/gfx1152 data, build env, external docs
docs/TUNING-ROLES.md     # planner/implementer/reviewer/tester contract
docs/HISTORY.md          # append-only history (project, plans, iterations)
results/                 # per-iteration evidence and raw logs
results/drafts/          # PR/issue drafts; do not commit to the fork
results/archive/         # older iteration artifacts
```

`main` also carries `.github/workflows/igpu-release.yml`: scheduled + manual;
it rebases `igpu` onto `master`, builds Vulkan, pushes `igpu`, publishes an
`igpu-<sha>` prerelease, and opens an issue on a conflict/build failure. Enable
Actions in the fork; the upstream self-hosted jobs do not run.

The harness scripts/results are still a snapshot under `bench/` on `main`; the
direct tree is the working harness. A physical worktree move is deferred until
after the current probe because the scripts hardcode `ROOT`.

## Next

1. **Bottleneck analysis is done and reconciled:
   `results/BOTTLENECK-ANALYSIS-2026-12-12.md` (§14) +
   `results/RECONCILE-2026-12-12.md`. Pick iter8 from it.** Ranking (share of wall
   16K/64K, expected e2e): (1) **FA long-KV efficiency**, 20.5%/49.7%, **22.4% of
   decode** (top decode kernel, 12.68 ms/token), +2.1..4.1%/+5.0..9.9%, med-low
   confidence, high risk (256 VGPR + spills; iter4's FA attempts regressed);
   (2) **`concat_non_cont`** 2.0%/1.2%, +1.1..1.4%, **high** confidence, 1 day,
   bit-exact; (3) **q8_0 `m=260 k=8192`** 4.0%/2.2%, +1.0..1.4%, med.
   `dsv4_hc_pre` is at 1.11x Vulkan parity (~10% left) and is **dropped**; the
   host/PLE gap (H1) is **demoted**: 1.1% steady state, backend-independent
   (VK 110 ms vs HIP 115 ms), boundary-only on the sync-bracketed pass, no PLE
   transfer. MoE, dense GEMMs, iter4 FA gather and iter7 LDS are closed with
   measured reasons.
   **Trace rule:** no rocprofv3 deeper than 16K on this host (a 64K trace
   hard-crashed the machine on 2026-12-12 08:32); the runbook is capped and
   refuses >16384 (`b5a3a07911`). 64K/128K are e2e-only, bounded, `UM=0`.
   Remaining safe probe for rank #7 (f16 KV sparse): one **16K f16 trace** plus
   a **64K f16 e2e with no profiler**, then `r16`/`r64`; do not run the old 64K
   trace.
2. **iter7 is landed locally; iter6 is closed and also kept local. No PRs for
   either** (user chose iter7 over a PR for iter6). Evidence:
   `results/TUNING-VERDICT-iter7.md`, `results/iter7-gdn-unfuse.patch`,
   `results/TUNING-VERDICT-iter6.md`, `results/iter6-dsv4-hc-post.patch`.
   Worktrees `src/llama-hip-iter7` (`hip/iter7`, working tree clean) and
   `src/llama-hip-tune` (`hip/iter6`, uncommitted). If a PR is wanted later the
   diffs are ready; CUDA is CI-only. Do not rebuild either number without
   `UM=0`.
3. Vulkan iter5 (dense int8 A-prefetch) is queued as a ~1% prefill win; implement
   only if ROCm stalls or as a small safe follow-up. iter5.5 SoA FA is queued
   behind it; E0 is the first gate.
4. **#34371 is updated and awaiting review/CI** (rebased onto `a48159cd9`,
   2 commits, reply posted 2026-12-12). No further push or comment until the
   reviewer or a maintainer responds.
5. `main` has the `igpu-release` workflow (rebase, Vulkan build, release,
   failure issue); enable Actions and run it once manually to seed the release.
6. Keep the forced 4K sparse KLD for sparse changes; a 16K full-vocab KLD is
   not feasible on this host.
7. Keep using the target repo's `skills/code-review/SKILL.md` on the committed
   tip before any PR.

## Measurement build-out (before iter5 implementation)

- `bench/tools/peak_ops.cpp`: f32/f16 GEMM, q8_0/q5_K/q6_K MMQ, DRAM stream,
  FA. Settles the open int8 question (12.3 vs 6.144 TOPS) and refreshes the
  measured peaks with date/driver/clocks.
- `bench/tools/vk_pipeline_stats.cpp`: VGPR/SGPR/LDS/spills/occupancy from
  `VK_KHR_pipeline_executable_properties`, keyed to shader/spec constants.
- `bench/tools/vk_counters.cpp`: enumerate `VK_KHR_performance_query`; enable
  around one dispatch if the counters are useful.
- `peak_ops` is built and measured (2026-12-11): f32 3.23–3.61, f16 4.26–4.34,
  q8_0 4.89–5.47 TF, DRAM add 102.3 GB/s at ~2.9 GHz. Vendor peaks: FP32 6.14,
  FP16 12.29, INT8 12.29, INT4 24.58 (TechPowerUp). Balanced vs performance
  within 2%; keep stock balanced.
- `VK_KHR_performance_query` + pipeline properties are the profiling path.
  debugfs is not feasible here, so umr/RGP are out.
- Update `HARDWARE-gfx1152.md`/`ROOFLINE.md` with measured values and have the
  user spot-check the official citations.

## HIP spike (2026-12-11) — depth and phase change the ranking

ROCm 10.2 stack (`hipconfig --version` reports HIP 7.17.0; clang 24) in the Arch `steambox` distrobox sees gfx1152;
hipBLAS/hipBLASLt work. Built `hip/spike` from `igpu` `63dea6ee9` with the
documented HIP args.

**Runtime correction (2026-12-11): use `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`.**
Unified memory was wrong for Qwen4 on this APU. Serialized arms:
`UM=0` 16K = 16.6 GiB RSS (0.4 anon / 15.6 file), 20.8 GB GTT, 267 t/s;
Vulkan 16K = 19.8 GiB, 20.6 GB, 262 t/s; `UM=0` 64K = 19.1 GiB, 21.5 GB,
153.9 t/s; `UM=1` 64K = 28.2 GiB (21.7 anon), 0.32 GB GTT, 145.3 t/s. With
`UM=0`, HIP uses GTT like Vulkan, `amdgpu_top` shows it, 64K is 5.9% faster,
and 128K fits in the 24.0 GB GTT. An earlier "cudaMalloc failed" was an
overlapping run, not a GTT limit. All iter6 numbers below were collected with
`UM=1` and must be re-validated with `UM=0`.

All HIP runs were bounded by `timeout` because of the ROCm GTT spin bug; Qwen
at 8K and 16K completed cleanly.

Toy ops, HIP vs Vulkan (burn + one case, ~2.8–3.0 GHz):

| op | HIP | Vulkan |
|---|---:|---:|
| f32 4096³ | **0.484** | 3.232 |
| f16 4096³ | 4.703 | 4.261 |
| q8_0 4096³ | 5.471 | 5.386 |
| q5_K 4096³ | 4.714 | 3.778 |
| q6_K 4096³ | 4.455 | 4.133 |
| q8_0 FFN | 5.324 | 4.845 |
| q5_K FFN | 4.756 | 3.668 |
| q4_0 4096³ | 5.860 | 5.683 |
| q4_0 FFN | **6.098** | 5.302 |
| DRAM add | 93.9 GB/s | 102.3 GB/s |

**Case-separated, profiled, -r 3:**

| run | Vulkan | HIP | winner |
|---|---:|---:|---|
| Gemma pp16384 @ d0 | **347.82 ± 0.68** | 230.30 ± 0.31 | Vulkan +51% |
| Qwen pp16384 @ d0 | 287.98 ± 0.82 | **287.46 ± 0.40** | parity |
| Gemma tg512 @ d0 | **29.34 ± 0.10** | 29.29 ± 0.54 | parity |
| Qwen tg512 @ d0 | 21.33 ± 0.20 | **24.13 ± 0.47** | HIP +13% |
| Qwen tg512 @ d16384 | **20.06 ± 0.13** | 18.69 ± 0.11 | Vulkan +7.3% |

At 8K (`pp2048 + tg128 @ d8192`) Qwen HIP was +10% pp; at 16K it is parity.
Gemma is the opposite: Vulkan +54% at 8K and +51% at 16K. The d0/pp128 ranking
(Qwen HIP -32%) was short-batch/engram overhead, not representative.

Per-op, pp16K (full logs in `results/logs/hip-perop/`):

- Gemma: Vulkan total 185 s vs HIP 283 s. HIP's `mul_mat_q<q4_0,32>` is 135 s
  vs Vulkan's `MUL_MAT_ID q4_0` 66 s, and HIP FA is 80 s vs Vulkan 53 s. Vulkan
  wins both the q4_0 MoE and FA at 16K.
- Qwen: Vulkan 212 s vs HIP 214 s. HIP wins the MMQ paths (IQ4_XS 33 vs 40 s,
  q5_K 22 vs 26 s, q4_K 20 vs 23 s, q8_0 ~26 s vs ~27 s), but loses
  `gated_delta_net` (20 vs 12 s), `dsv4` (15 vs 8 s), `concat` (5.4 vs 3.2 s)
  and is level on FA (26 vs 27 s). That offsets the MMQ gain at 16K.
- tg512: both are matvec-dominated. Gemma is parity (q4_0 `mul_mat_vec_q` 43 s
  vs Vulkan 40 s). Qwen HIP wins q8/q6 matvec but loses q5_K; net +13%.

The q4_0 toy is **higher** on HIP (FFN 6.10 vs 5.30, square 5.86 vs 5.68), so
Gemma's q4_0 loss is the MoE/`MUL_MAT_ID` dispatch, not the q4_0 ceiling. That
is a concrete, upstreamable HIP fix.

Qwen decode does not survive depth: HIP is +13% at d0 but -7% at d16384; the
depth penalty is -22.5% (HIP) vs -6.0% (Vulkan). Vulkan wins 16K decode.

Conclusion: no switch. Qwen4 is parity at 16K prefill, Vulkan wins 16K decode,
Gemma is a Vulkan prefill win, and HIP's MMQ advantage is offset by
GDN/dsv4/concat and the MoE/ID path. No 64K/128K run.

HRX is not applicable: `docs/build.md` targets TinyStories-15M and supports
only MUL_MAT q4_0 x f32, SET_ROWS/CPY/DUP/CONT/FILL; it is not a Qwen/Gemma
path and has no NPU device selection. Dropped.

## HRX spike (2026-12-11) — experimental, not usable for the target

The old `docs/build.md` HRX section is stale. The current general backend is the
AMD-Ecosystem `llama.cpp` branch `hrx-integration` (4c6ce60, June 2026) against
`ROCm/hrx` `e8275fbb` (June 2026); it has kernels for q4_K/q5_K/q6_K/q8_0,
FA decode/prefill, GDN, MoE and SwiGLU. Built the HRX SDK and `llama-bench` for
gfx1152; `--list-devices` shows only `HRX0` (GPU). No NPU device is exposed:
the HRX runtime has XDNA/NPU support, but the llama backend enumerates
`hrx_gpu_device_count` only.

Results on HRX0:
- TinyStories-15M q4_0 (backend validation): pp128 6702 t/s, tg32 508 t/s.
- Gemma4 QAT Q4_K_XL: pp128 **41.3** t/s, tg32 **13.9** t/s (Vulkan/HIP are
  ~300 pp / ~25 tg). The HRX path is experimental and far from competitive.
- Qwen4 IQ4_XS + CPU engram: **failed to load** ("failed to load model");
  IQ4_XS/split/engram is not supported by this backend path.

HRX is not a switch candidate. It also needs an exact llama-branch/HRX-SDK
pairing; the ROCm/llama.cpp CI pin and the HRX source do not agree on the API
(`constant_count`, stream flags, `hrx_gpu_shutdown`), and the docs are behind.
No PR; keep it as a research note only.

## iter5.5 (queued after iter5): Vulkan SoA gather

Revisit the q8_0 sparse gather with a **structure-of-arrays row layout**, not a
change to `block_q8_0` (34 B: f16 scale + 32 int8, 8.5 bpw). A 256-element row is
still 272 B as `f16 d[8]` + `int8 qs[256]`, but `qs` is 16 B aligned and one
16 B load covers 16 elements. This attacks the actual instruction bottleneck
without changing the file format.

Three tests, in order:

1. **E0 timing diagnostic (throwaway):** replace `dequantize4` with a plain load
   (garbage math) and measure at 16K. If FA falls to the f16 floor (~37.8 ms),
   dequant instruction cost is the target; if it stays ~41 ms, the layout
   rewrite will not pay.
2. **E1 SoA scratch (upstreamable):** convert the q8 KV cache to an SoA q8
   scratch once per layer/ubatch (same 272 B/row, half the bytes of the f16
   scratch), then gather with 16 B/lane loads and dequantize 16 elements/lane.
   Same dequant formula and f32 accumulation; KLD gate unchanged.
3. **E2 global KV SoA layout (fork-only, `igpu`):** store the KV cache directly
   in the SoA layout, removing the conversion pass. This is a homegrown
   performance patch for the `igpu` release, not an upstream proposal: it
   changes the KV representation seen by other ops. Still generic across models,
   still KLD-gated, documented and reversible.

Rules: 16K first; no 64K/128K until a clear 16K win and explicit approval. Keep
E1 on a PR-shaped branch; keep E2 off upstream branches and only merge it into
`igpu` with a manifest entry and task tag after evidence. iter4 stays archived and
untouched.

## Host

Radeon 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue Fedora 45,
kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0 engram
(39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512 global layers).
