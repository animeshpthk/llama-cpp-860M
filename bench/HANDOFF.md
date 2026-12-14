# HANDOFF — current state

Updated **2026-12-14**. Entry point after a context compaction. Read this, then
`bench/docs/METHOD.md` (stable method), `bench/docs/TUNING-ROLES.md`
(loop contract), and `bench/docs/HISTORY.md` (append-only history).

## Compaction state (2026-12-14, final)

**Start here.** `CHECKLIST.md` is the scratchpad. **§2a (GDN chunk-prefill
fusion) was attempted and rejected on performance**, and **§2c stage A
(producer-side q8_1, #34122) was measured and reverted: Qwen4 has no eligible
graph edge**. §2c for Qwen4 is stage B only (`dsv4_hc_pre`, ~1.1-1.4 % ceiling,
head-of-chain risk); the next candidate to plan is **§2b (norm + scalar
folding)**, re-ranked after iter10. §3 decode tuning is open but no longer
urgent. Work runs through the project-local loop agents in `.opencode/agents`
(planner -> implementer -> reviewer -> tester), not improvised: the tester is
the only GPU owner.

*Bench standard*: the `gpu-first` TuneD profile - 65 W package ceiling, CPU boost
capped at 3.5 GHz - mapped onto PPD `balanced`; `bench/host/` holds the profile
and install/revert. +9-15 % prefill over `balanced`. Every published row is
`-r 5` (the median of 3 sits in the clock ramp), and `suite` alternates the arm
order per depth block so drift cancels.

*Harness*: `bench/run.py` is the only measurement entry point - `b abs|pair`,
`suite --plan`, `p`, `op`, `k`, `ppl`, `logits`, `bundle`. HIP runs use the
bundle runtime with no container (bundle == container to 0.4 %). Release gates
are Python: `tools/kld_gate.py`, `tools/igpu_release.py`; remaining shell:
`build_igpu.sh`, `igpu_update.sh`, `sync_upstream.sh`.

*Project setup* (2026-12-14): the session is rooted here, with `.opencode/`:
`opencode.json` (push/PR commands ask), skills `llama-bench-workflow`,
`vk-tuning-loop`, `vk-pr-gate` (project-local; the global copies were deleted),
and agents `planner` / `implementer` / `reviewer` / `tester` (planner and
reviewer read-only, tester owns the GPU). `planner` is smoke-tested.

*Published matrix* (`cfg1214r5`, base `d6affb538`): ours = `src/llama-fork-dual`
(series head `fb7c8e979`, **8 patches**; prefill/VK rows were measured on the
7-patch head `14c8f565c` and are unchanged by the 8th, HIP decode re-measured),
reference = `src/llama-upstream-dual` (no patches), both dual-backend, same day.

| `pp2048` | ours HIP | upstream HIP | ours VK | upstream VK |
|---|---:|---:|---:|---:|
| 0 | 401.1 | 356.0 | 360.9 | 357.3 |
| 16K | 295.7 | 271.9 | 281.0 | 275.8 |
| 64K | 265.7 | 154.9 | 248.8 | 187.6 |
| 128K | 234.3 | 98.8 | 226.1 | 153.9 |

KLD vs upstream is at the control floor on both backends (HIP -9e-6 max 1e-6,
Vulkan -0 max 5.5e-5, top-p 100 %); the 0.0236 HIP-vs-Vulkan and ~0.030 q8->q4
rows are identical in the unpatched build. Tables in `BENCHMARKS.md`.

*Decode: +10 % from `_fq`* (8th patch, `fb7c8e979`). The per-matvec q8_1
activation quantization was a separate launch (453/token); it now happens inside
the matvec block in LDS. `tg128` **22.49 / 22.28 / 20.20** at 8K/16K/64K against
20.38 / 20.12 / 18.68 before (+9.9 / +10.6 / +8.0 %, three order-reversed
rounds), which puts HIP ahead of Vulkan (21.28 / 20.92 / 19.18) at every depth.
`quantize_q8_1` 57 946 -> 20 595 launches, kernels/token 2204 -> 1912, bit-exact
(`ppl --ub 1` = 6.3359 both arms), prefill unchanged. Gate
`GGML_CUDA_MMVQ_FQ=2`; ported from strix, with the integer block sum and HIP's
DPP order fixed. Evidence `results/TUNING-PLAN-iter12.md`.

*Decode, earlier fix* (7th patch). HIP decode collapsed with depth because a q8_0 KV
cache kept the **dense vector** FA kernel: the sparse tile is gated off for
quantized K/V below GQA 12 (#32741, tuned on gfx1100/gfx1201) and this model is
GQA 8. The trace showed `flash_attn_ext_vec` at 767/1492 us/call at 8K/16K,
linear in KV, while f16 KV switched to `flash_attn_tile` at 68.5 us. Lowering
the threshold for RDNA3.5 at `n_kv >= 8192` gives `tg128` **20.33 / 20.03 /
18.32 t/s** at 8K/16K/64K (control 18.22 / 15.78 / 8.58), against Vulkan's
21.28 / 20.92 / 19.18. Prefill unchanged; 12K decode-shaped PPL 4.7780 ->
4.7672. Env `GGML_CUDA_FA_TILE_DECODE` is the A/B. Evidence
`results/DECODE-FA-GATE-2026-12-13.md`.

*2a rejected* (2026-12-14). Folding the GDN conv + SiLU + q/k L2 norm + gate/beta
into `gdn_chunk_prep_kernel` is numerically transparent (chunk-vs-sequential
0.0119 mean KLD, fused-vs-chunk 0.0117, fused-vs-sequential 0.0086 at ctx 512 /
chunks 1 / ub 512) but slower: **pp2048 16K -1.6 %** (two orders), **64K +0.6 %**.
Cause: the fused conv has no LDS staging and re-reads `x` from global once per
tap (4x bytes) on the prep kernel's critical path. Prior art checked late:
upstream #33868 already folds the prologue into the sequential kernel, excludes
the chunk path, and matches `rms_norm_f32`'s sum order; strix has the chunk
version via an override map plus the output norm. Evidence and the next attempt's
shape: `results/GDN-CHUNK-FUSION-2026-12-14.md`. The work was reverted; the
worktree is clean at `14c8f565c`.

*§2c stage A rejected* (2026-12-14). Ported upstream #34122 (norm·w writes the
q8_1 rows for the MMVQ matmuls, gate `GGML_CUDA_CONVERT_SCRATCH`, 7 files,
+333/−19, applies cleanly). Measured on Qwen4: `tg128` 8K −0.2 %, 64K −0.8 %,
16K null-check −0.2 %, `ppl --ub 1` identical to 4 dp. The trace showed the
emitter **never launches**: hyper-connection and PLE norms merge `n_embd × hc`
into one row (matcher needs equal `ne0`, 2048 vs 8192: n_embd=2048, hc=4) and the GDN gated norm
has a `SIGMOID` between norm and mul, so adjacency fails; kernel counts are
identical and `quantize_q8_1` is 58 509 in both arms. Re-screened on the
qualifying topologies: `gemma4` and `qwen35moe` do launch it (2281 / 2029 calls)
and cut MMVQ quantize launches per token 236→90 / 311→120, with `tg128@8K`
+2.7/+1.1 % and +6.1/+0.7 % over two order-reversed rounds. Not carried: a no-op
on the published model costs rebase burden; #34122 is tracked upstream. Evidence
`results/Q8-PROD-QUANT-2026-12-14.md`.

*KLD shape per path*. Standard gate `-c 512 --chunks 4`. A path gated on
`n_tokens >= 256` is invisible to it (`-b/-c` packs 4 sequences of 128): use
`--chunks 1 --ub 512` and compare against the chunk path's own ~0.012, not zero.
Decode-only changes: `bench/run.py ppl --ub 1 --ctx 12288`. Keep perplexity at
`-ub 512`.

*Shipped tag*: `igpu-20261213` (`dc63455b8` = upstream `5fc99e8f5` + 5 patches +
CI) predates the GDN and decode-tile patches; the series is 7 and ships in the
next tag. Its rows were measured under `balanced` with `-r 3`, history only.

*Gotchas*: perplexity stays at `-ub 512` - the 20.7 GiB per-layer embedding is
an anonymous CPU buffer and `-ub 2048` with the packed 4-sequence batch caused a
global OOM on 2026-12-14 (sway killed; the amdgpu errors were consequences, not
a GPU hang). `run0` cannot exec a script under `/var/home` (rc=203) - use an
absolute path with `sh -c`, or install the TuneD profile in
`/etc/tuned/profiles/`; tuned-ppd caches `ppd.conf` at start. `run.py` refuses to
start while another bench runs. Traces are capped at 16384. A bundle must not
contain `libggml*` (LD_LIBRARY_PATH beats RPATH).

Facts that are easy to re-derive wrongly:

- `main` is harness-only (orphan, 188 files); llama.cpp source lives in
  worktrees; old history at `archive/main-src`. `build_igpu.sh` requires `SRC`.
- `pp2048` is the headline shape; `pp512` over-reports the amortized rate.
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
  above it the sparse `flash_attn_tile` of #32741, flat at 38-40 ms/call. That is
  a prefill statement: for decode, sparsity is ruled out (upstream HIP without
  the patch collapses identically).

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
  patches + the CI commit), dual Vulkan+HIP, checklist PASS under the old
  `balanced` config with `-r 3`: 16K HIP 274.2 / Vulkan 272.0; 64K HIP 221.5 /
  Vulkan 241.8 (dense same tree 147.0 / 173.0). Those rows are history: the
  current matrix is `BENCHMARKS.md` under `gpu-first`/`-r 5`, where HIP is faster
  than Vulkan at every depth.
- **Shape (2026-12-13): `pp2048` is the default**, not `pp512`. All live
  scripts, the suite and the docs use pp2048; KLD stays at `-c 512` (memory cap,
  not a speed shape). HIP leads Vulkan on prefill at every depth in the current
  build (+3.6..+6.8 %); do not reuse the older "Vulkan ahead at 64K" reading,
  which came from pp512 and from the pre-profile tag.
- **`main` is harness-only (2026-12-13)**: orphan branch, 188 files, old history
  at `archive/main-src`. Source lives in worktrees; `build_igpu.sh` requires
  `SRC`. The five source-dependent night scripts are still there and expect a
  checkout; they are archival.
- **strix-llama.cpp transfer tested** (`results/STRIX-TRANSFER-2026-12-13.md`):
  retuned for gfx1152 it is -18 % prefill 16K, -2 % prefill 64K, but +17 %
  decode (18.70 vs 15.95 at the time). Do not adopt the tree. It is kept as
  branch `gfx1152-retune` (`02958fb`), worktree `src/llama-strix`; mine its
  decode commits by area (checklist 3e).
- **Issue #17726 is filed** (rocBLAS/hipBLASLt gfx1152 f32 GEMM). Do not
  duplicate; it is upstream, not Arch.
- Runtime: **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`**, no rocprofv3 deeper than
  **16K** (a 64K trace hard-crashed the host), **16K PPL is unsafe** (OOM),
  `gpu-first` profile for every published row, one GPU owner.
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
(HIP -9e-6 max 1e-6, Vulkan -0 max 5.5e-5, top-p 100 %). Decode: HIP 20.3 / 20.0 /
18.3 t/s at 8K/16K/64K against Vulkan 21.3 / 20.9 / 19.2 (7th patch; the old
15.4 -> 8.6 collapse was the q8_0 dense-vec fallback). Upstream HIP still
collapses, so the fix is ours.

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

- Everything goes through `bench/run.py` (see `bench/README.md`): `b abs|pair`
  for one number, `suite --plan bench/suite.json` for the full matrix (0/16K/
  64K/128K prefill, 8K/16K/64K decode, KLD pairs), `p` for traces (<= 16K), `op`
  for a single kernel, `k`/`logits` for perplexity + KLD. No ad-hoc commands.
- Every run: `systemd-run --scope -p MemoryMax=27G -p MemorySwapMax=0`,
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0`, `-fa on -lm mmap -lzm on
  -ot per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -r 5`, under the `gpu-first`
  profile.
- KLD cap: full-vocab `--save-all-logits` holds `n_ctx * n_vocab * 4` f32 bytes;
  practical cap ~4K here (512 = 0.47 GiB, 4096 = 4.1 GiB, 8192 borderline,
  16384 OOM). The sparse gate needs ~12.3K KV, so 512/4K/8K do not fire it; a
  forced sparse KLD is `GGML_VK_FA_SPARSE_PREFILL_RATIO=1 --ctx 4096 --chunks 1`
  on both arms.
- Models: split naming `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`; `--ple` is
  gone from `tools/kld_gate.py` and `prefill_ab.py`.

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
bench/run.py               # THE measurement entry point (b/suite/p/op/k/logits/bundle)
bench/suite.json           # the full-bench definition (builds, depths, KLD pairs)
bench/host/                # TuneD gpu-first profile + install/revert
bench/tools/               # trace_bins, kld_gate, igpu_release, gpu_first, dram_counters
bench/results/*.md         # per-iteration evidence (one file per question)
patches/series|manifest.tsv    # the release payload, in order
```

`main` also carries the release workflow; `igpu` is the built branch and the
tags are the contract (`docs/RELEASE-igpu.md`).

## Host

Radeon 860M gfx1152, 8 CU, UMA 22.35 GiB GTT, 30 GiB RAM, secureblue Fedora 45,
kernel 7.3.6, RADV Mesa 26.2.8. Qwen4 IQ4_XS 19.11 GiB + Q8_0 engram
(39.36 GiB combined); Gemma4 QAT 13.27 GiB (Q4_0 tensors, hd=512 global layers).
