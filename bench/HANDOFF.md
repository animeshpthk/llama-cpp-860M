# HANDOFF — current state

Updated **2026-12-18 21:54 IST**.

## Live state

- **Repo:** `main` pushed through `2f173be31`; iter25 plan/checklist docs
  committed on top. Local `upstream/master` tracking is stale; fetched actual
  upstream master is `c000059b`. Untracked planner artifact: stale
  `bench/results/TUNING-PLAN-iter23.md` (q4, ignore unless revisiting q4).
- **Current baseline build:** `build-igpu/bin` from
  `/var/home/fine/gitclones/igpu-build` HEAD `98ab422e0` (`c000059b` + 7-patch
  series + CI workflow; 17 series commits; `check_docs.py` OK).
  - `llama-bench` SHA256 `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`
  - `llama-perplexity` SHA256 `bc31b67360463d20db328bcd175ff583028112870f245f4b281aa0b4ca361f94`
  - `test-backend-ops` SHA256 `084c43906e1aefdbc5a25063dd9a9a1b4ff91aac762a5ec594516409fcc42b86`
  - In-container `--list-devices` shows ROCm0 + Vulkan0; host runs use the ROCm
    bundle/container.
- **Baseline verification:** KLD same-binary control at floor (mean
  `-0.000000`, max `0.000051`, top-p 100 %); `FLASH_ATTN_EXT --test`
  **4715/4715 passed**. Single 64K Gemma HIP q8_0 decode pair noisy
  (`-2.44 %` mean, orders `-5.58 %/+0.71 %`, sclk 2896/3000); 128K skipped by
  owner. Raw under `$BENCH_ROOT/results/runs/base-rebuild-*`.
- **iter24 closed — D=512 tile config probe rejected:** test-only Stage-0b
  probe (`GGML_CUDA_FA_TILE_512_CFG=0..3` for Q8_0/Q8_0 D=512 ncols=32) built
  rc 0 from `98ab422e0`; reviewer accepted diff (`TUNING-VERDICT-iter24.md`);
  targeted correctness `FLASH_ATTN_EXT --test --case kv=512,nb=8` **4/4 passed**
  cfg0–3. Decisive op (`kv=33280,nb=512`, order-reversed means, us/run):
  cfg0 **169,036.59** (control matches iter21 170,669.67 within 1 %); cfg1
  **188,407.59** (0.897×, +11.46 % slower); cfg2 **1,042,250** (6.17× slower);
  cfg3 **1,065,140** (6.30× slower). Static: cfg0 167 VGPR/0 spills/59,392 B
  LDS; cfg1 222/0/46,080 B; cfg2/cfg3 256/448 spills/1,768 B private/41,984 B.
  No variant reaches ≥1.08×; config sensitivity falsified (cfg1 still 2
  blocks/WGP by LDS and halves `nbatch_fa`; `nbatch_K=32` spills). F16 HIP
  173,693; Vulkan q8_0 172,088 (HIP cfg0 1.8 % faster); Vulkan F16 143,811
  (1.21× faster than HIP F16). **No production patch, no KLD/e2e; worktree and
  branch deleted; raw runs `$BENCH_ROOT/results/runs/s0-*` retained; evidence
  `bench/results/TUNING-EVIDENCE-iter24.md`.**
- **ISA/objdump diagnostics:** `bench/results/RDNA35-ISA-ROOFLINE-2026-12-18.md`
  (commit `a403e303e`). Gemma D512 Q8_0 tile: VGPR 167, 0 spills, 59,392 B
  LDS, 0 WMMA, scalar `v_dot2_f32_f16` + `v_pk_fma_f16`; F16 sibling same
  dot/FMA/LDS counts, ~17 % fewer static instructions. Gemma SWA and Qwen dense
  D256 WMMA 64-column kernels hit VGPR 256 with heavy spills (246/273 spills;
  676/812 B private). Q4_0/IQ4_XS MMQ, sparse tile, indexer and GDN are
  spill-free or minor. ISA references: section numbers only, no verbatim text;
  local text extraction under `$BENCH_ROOT/docs/` stays out of the repo.
- **Checklist:** source `bench/checklist.json` -> generated `CHECKLIST.md`.
  Active: `gemma-d512-tile` (urgent; iter24 notes updated), `q4-mulmat-ubatch`
  (high, shallow-only). Relevant backlog: `wmma-d256-spill-probe` (medium,
  D256 WMMA spills), `isa-kernel-audit` (baseline + probe metadata done),
  `isa-cache-policy-probe` (low), `current-base-rebuild` (low parity
  spot-check).
- **iter25 plan — coalesced Q8_0 tile loader:** `bench/results/TUNING-PLAN-iter25.md`
  selects a warp-coalesced 32-bit Q8_0/Q8_0 half2 tile loader behind
  `GGML_CUDA_FA_TILE_Q8_COALESCED` (default off; exact magic-bias conversion,
  same LDS/layout/math). Stage-0 op gate ≥1.07× both directions, then KLD and
  e2e. Quick `-np` scaling pp8192@d0, one rep, baseline: aggregate prompt t/s
  np1 824.3 / np2 827.4 (+0.4 %) / np4 846.9 (+2.7 %, sclk ramp), prompt_n
  ~6663/stream — flat, so single stream already saturates issue/occupancy
  (2 blocks/WGP = 4 warps/SIMD).
- **Next move:** implement/review/test iter25 coalesced loader. Do not retry
  iter21 WMMA or iter24 configs; ncols=16 is a separate owner-approved arm only
  if iter25 fails.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still physically contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline tables remain that 9-patch record until the
  next release (`next-igpu-release`).
- **Host/protocol:** `gpu-first` TuneD, `platform_profile=performance`, no GPU
  or build jobs; `steambox` up. Use gated `checklist_*`/`commit` tools; raw
  `gh`/`git commit` are blocked; only the `tester` subagent touches the GPU via
  `bench/run.py`; no build/CPU-heavy work during measurements; never mention
  upstream PR/issue numbers in commit messages (docs only).

## Compaction block — 2026-12-18 21:54 IST — iter25 coalesced loader approved; /compact hook removed

- **OpenCode hook removed:** `d2c1b66e5` / `0c3427822` added a TUI `/compact`
  override, but the 21:26 manual compaction ran the built-in path directly with
  no prep prompt, doc/checklist update, or commit. Cleanup removes the plugin
  files/config, restores `cli.json` plugins to empty, and drops the checklist
  item; no hook remains.
- **iter25 start:** coalesced Q8_0 D=512 tile loader plan committed; np scaling
  pp8192@d0 flat (824/827/847 prompt t/s for np1/2/4, one rep) supports
  per-block instruction target; implement/review/test next.
- **Artifacts:** `TUNING-PLAN-iter24.md` (committed `b4b3bd75b`),
  `TUNING-VERDICT-iter24.md` (reviewer accept, conditional corrected filters),
  `TUNING-EVIDENCE-iter24.md` (raw op/test tables + static metadata + reject).
  No probe worktree/branch remains. Stale untracked `TUNING-PLAN-iter23.md`.
- **Key data:** cfg0 169.04 ms baseline control (matches iter21 170.67);
  cfg1 188.41 ms = 1.115× slower; cfg2 1042.25 ms = 6.17× slower; cfg3
  1065.14 ms = 6.30× slower; targeted 4/4 all. Config sensitivity falsified:
  cfg1 45 KiB LDS still 2 blocks/WGP, cfg2/3 448 spills/1.8 KiB private; cfg3
  occupancy hint ineffective. HIP q8_0 op already 1.8 % faster than Vulkan
  q8_0 (172.09 ms); Vulkan F16 143.81 ms.
- **Next:** implement/review/test iter25 coalesced Q8_0 loader (plan
  `TUNING-PLAN-iter25.md`; Stage-0 op gate ≥1.07×, KLD/e2e after); np scaling
  pp8192@d0 was flat 824/827/847 prompt t/s (np1/2/4). No KLD/e2e/release
  matrix for rejected iter24. `check_docs.py` OK; `current-base-rebuild` stays
  low-priority parity spot-check; suite env remains
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`.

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
- Never use `--fit` on ROCm here (serving passes `-ot`/tensor_buft_overrides`);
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
- `run.py op --case` is a regex for test-backend-ops params and a literal
  substring filter for row selection; use full contiguous vars fields for
  perf, and remember `perf` cases are not in `make_test_cases_eval()` (`--test`
  needs the eval sibling `kv=512,nb=8`).
