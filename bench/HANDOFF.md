# HANDOFF — current state

Updated **2026-12-18 20:15 IST**.

## Live state

- **Repo:** `main` pushed through `a403e303e` (this handoff cleanup adds one
  commit on top). Local `upstream/master` tracking is stale; fetched actual
  upstream master is `c000059b`. Untracked planner artifacts:
  `bench/results/TUNING-PLAN-iter24.md` (active) and stale
  `bench/results/TUNING-PLAN-iter23.md` (q4, ignore unless revisiting q4).
- **Current baseline build:** `build-igpu/bin` from
  `/var/home/fine/gitclones/igpu-build` HEAD `98ab422e0` (`c000059b` + 7-patch
  series + CI workflow; 17 series commits). Build rc 0 after fixing
  `tests/test-backend-ops/common.h` `GGML_OP_COUNT == 102` for `GET_ROWS_RAW`
  in `patches/get-rows-raw-idx-k.patch` (`8a1de0227`); all 7 patches replay
  cleanly on `c000059b`; `check_docs.py` OK.
  - `llama-bench` SHA256 `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`
  - `llama-perplexity` SHA256 `bc31b67360463d20db328bcd175ff583028112870f245f4b281aa0b4ca361f94`
  - `test-backend-ops` SHA256 `084c43906e1aefdbc5a25063dd9a9a1b4ff91aac762a5ec594516409fcc42b86`
  - In-container `--list-devices` shows ROCm0 + Vulkan0; host runs use the ROCm
    bundle/container.
- **Baseline verification:** KLD same-binary control at floor (mean
  `-0.000000`, max `0.000051`, top-p 100 %); `FLASH_ATTN_EXT --test`
  **4715/4715 passed**. The single 64K Gemma HIP q8_0 decode pair was noisy:
  baseline `22.03/21.19` vs upstream `98c03e148c` `20.80/21.34`, paired
  `-5.58 %/+0.71 %`, mean `-2.44 %` (sclk 2896/3000); 128K skipped by owner.
  Raw under `$BENCH_ROOT/results/runs/base-rebuild-*`.
- **ISA/objdump diagnostics:** `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  (commit `a403e303e`). Gemma D512 Q8_0 tile: VGPR 167, 0 spills, 59,392 B
  LDS, 0 WMMA, scalar `v_dot2_f32_f16` + `v_pk_fma_f16`; F16 sibling has same
  dot/FMA/LDS counts and ~17 % fewer static instructions. Gemma SWA and Qwen
  dense D256 WMMA 64-column kernels hit VGPR 256 with heavy spills
  (246/273 spills; 676/812 B private segment). Q4_0/IQ4_XS MMQ, sparse tile,
  indexer and GDN are spill-free or minor. ISA references: section numbers
  only, no verbatim text; local text extraction under `$BENCH_ROOT/docs/`
  stays out of the repo.
- **Checklist:** source `bench/checklist.json` -> generated `CHECKLIST.md`.
  Active: `gemma-d512-tile` (urgent), `q4-mulmat-ubatch` (high). New relevant
  backlog: `wmma-d256-spill-probe` (medium), `isa-kernel-audit` (baseline pass
  done), `isa-cache-policy-probe` (low), plus `current-base-rebuild` demoted to
  low-priority parity spot-check.
- **Next move:** proceed with the **iter24 loop** from
  `bench/results/TUNING-PLAN-iter24.md` (D=512 tile config/occupancy Stage-0
  probe): fresh `llama-iter24-probe` worktree from `98ab422e0` (or
  `2eb1e45ce`), implement Stage-0b test-only config variants/cases, reviewer,
  then tester ops only. Skip 128K/full matrix for now per owner; no production
  patch unless decisive op clears >=1.08× and exact KLD/tests pass. D256 WMMA
  spill probe is the next secondary candidate; q4 remains high but shallow-only.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still physically contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline tables remain that 9-patch record until the
  next release (`next-igpu-release`).
- **Host/protocol:** `gpu-first` TuneD, `platform_profile=performance`, no GPU
  or build jobs; `steambox` up. Use gated `checklist_*`/`commit` tools; raw
  `gh`/`git commit` are blocked; only the `tester` subagent touches the GPU via
  `bench/run.py`; no build/CPU-heavy work during measurements; never mention
  upstream PR/issue numbers in commit messages (docs only).

## Compaction block — 2026-12-18 20:15 IST — iter24 baseline ready

- **Baseline/build:** 7-patch series on `c000059b`; fixed test op-count
  assertion in `get-rows-raw-idx-k.patch` (`8a1de0227`); `igpu-build` HEAD
  `98ab422e0`; `build-igpu` rebuilt rc 0; SHAs/evidence above. `current-base-rebuild`
  closed to low-priority parity spot-check (64K pair noisy, 128K skipped).
- **Diagnostics:** `RDNA35-ISA-ROOFLINE-2026-12-18.md` (`a403e303e`) adds
  D512 clean/no-spill/no-WMMA baseline, D256 WMMA spill finding
  (`wmma-d256-spill-probe`), Q4_0/IQ4_XS/sparse/indexer/GDN clean baseline.
  Smaller-ncols D256 WMMA variants still spill (202/149 etc); not a drop-in fix.
- **Plan/next:** `TUNING-PLAN-iter24.md` ready; implement Stage-0b test-only
  probe (`GGML_CUDA_FA_TILE_512_CFG=0..3`, unique D512 GQA4 q8_0/F16 op cases,
  target >=1.08× decisive op), review, tester ops; then decide production
  candidate vs re-rank. No probe worktree or production patch yet.
- **Provenance:** commits `8a1de0227` (patch fix), `18b3bfe40` + `a403e303e`
  (checklist/ISA docs); main pushed through `a403e303e`; handoff compaction
  commit on top. Raw baseline evidence under
  `$BENCH_ROOT/results/runs/base-rebuild-*`; logs under `/tmp/opencode/base-rebuild/`.

## Trees

| tree | role |
|---|---|
| `/var/home/fine/gitclones/igpu-build` -> `build-igpu/bin` | current baseline source/build: upstream `c000059b` + 7 patches + CI workflow, branch `igpu-next` HEAD `98ab422e0`; dual Vulkan+HIP gfx1152 |
| `$BENCH_SRC/llama-upstream-dual` | stock reference: clean detached `98c03e148c`, dual build 2026-12-16 |
| `$BENCH_SRC/llama-fork-dual` | prior `tools/kld-stream` worktree at `fca76e14b`; not the new baseline |
| `$BENCH_SRC/llama-igpu` | old release worktree at `igpu-20261217` (`3bbb570ad9`, 9 patches); do not use for new measurements |
| `$BENCH_SRC/llama-strix` | `halo-box/strix-llama.cpp` reference |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-perplexity` | PR #34900 branch `pr/perplexity-stream` at `ef35ec7d8`; open, no comments/actions without owner approval |
| `/var/home/fine/llama-swap/pr-worktrees/llama-pr-mmvq-fq` | `_fq` fork branch `pr/mmvq-fq-rdna35` at `7d1bce3b3`; paused while PR #34900 is open |

## Traps worth carrying into a fresh context

- Never export sampling `TEMP` to llama-swap env (collides with standard temp
  dir; HIP OOM on model load). Use `SAMPLING_TEMP`.
- Never use `--fit` on ROCm here (serving passes `-ot`/`tensor_buft_overrides`);
  size `-c` explicitly and read sysfs `mem_info_gtt_used` for headroom.
- `--fit` without `-ot`/`-c` is not representative; `hipMemGetInfo` is optimistic
  vs sysfs under load (`LLAMA-SWAP-FIT-2026-12-15.md`). Check GTT at 0.1 s
  samples; teardown frees lazily.
- `ppl --ub 1` on stock/upstream builds is not exempt from full-vocab logits
  reservation (16K OOM); streaming perplexity branch `tools/kld-stream`
  (`fca76e14b`) lifts the cap with identical PPL/logits at ub64.
- Perplexity width cap: keep perplexity at `-ub 512` (engram/PLE lazy mmap),
  no `-ub 2048` on 4-sequence batch (global OOM).
- A trace's per-token numbers must come from decode-only bins, not whole `tg`
  trace including depth fill.
- Default-off runtime `if (gate)` branches can change hot-kernel codegen even
  when off; check VGPR/scratch/codegen on both gates; prefer compile-time
  selection.
- `_fq` + `LLAMA_IDX_K_RAW=1` are the current shipped HIP suite env (old
  published `cfg1215r5`/`igpu-20261217` record had the since-dropped
  sparse-quant gate; do not reuse it as gate-on evidence).
- Free chat models are for mechanical work only, never measurements or
  defect-finding reviews.
- `bench/run.py` is the only measurement entry point; the `tester` subagent is
  the only GPU owner; no build/CPU-heavy jobs during an arm. Use section
  numbers only for ISA references and no verbatim text in history/docs.
