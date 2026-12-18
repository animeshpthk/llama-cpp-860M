# HANDOFF — current state

Updated **2026-12-19 00:37 IST**.

## Live state

- **Repo:** `main` pushed through `e68766cb0`; Phase-1 multi-model audit docs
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
  Active: `q4-mulmat-ubatch` (high, shallow-only). `gemma-d512-tile` is parked
  low: iter20 SWA bounds sub-bar, iter21 WMMA rejected, iter24 config rejected,
  iter25 coalesced loader rejected. Candidate next area:
  `gemma-serving-uncached` / multi-instance serving or other models; backlog:
  `wmma-d256-spill-probe` (medium), `isa-kernel-audit`, `isa-cache-policy-probe`.
- **iter25 REJECTED at Stage-0:** coalesced Q8_0/Q8_0 D=512 tile loader
  behind `GGML_CUDA_FA_TILE_Q8_COALESCED` (reviewer accepted probe only,
  `TUNING-VERDICT-iter25.md`; correctness full `FLASH_ATTN_EXT --test`
  **4717/4717 both gates**, targeted D512 2/2 both; gate0 167 VGPR/0 spills/
  59,392 B LDS/12,999 instr exact baseline; gate1 179 VGPR/0 spills/59,392 B
  LDS/12,974 instr). Stage-0 decisive op `kv=33280,nb=512`, us/run
  order-reversed: gate0 **170,610.00** / gate1 **173,707.50** (0.9822×, 1.82 %
  slower); gate1 **173,209.17** / gate0 **169,387.67** (0.9779×, 2.26 %
  slower); F16 control also drifted ~2.2 % (not flat to 1 %). Fails ≥1.07×
  gate; **no KLD/PPL/e2e, no production patch; worktree/branch deleted;
  raw runs `iter25-stage0-*`/`iter25-tier1-*` retained; evidence
  `bench/results/TUNING-EVIDENCE-iter25.md`.**
- **Phase 1 multi-model static ISA audit done:** `bench/results/MODEL-ISA-AUDIT-2026-12-19.md`
  (172 objects, 162 device, 10,340 kernels / 7,595 non-stub; scan/results under
  `/tmp/opencode/model-isa-audit/`). Top static leads: Nanbeige recommended
  q8_0/q5_1 has no compiled native FA template → whole-cache F16 dequant +
  `flash_attn_ext_vec<128,1,F16,F16>`; D128 GQA6 prefill WMMA `<128,128,32,2>`
  spills 70 VGPR/18 SGPR; Q6_K/Q8_0 MMQ clean. Groot dense D256 GQA8 prefill
  `<256,256,8,8>` 273 VGPR/10 SGPR spills + BF16 KV whole-cache conversion;
  GDN/SSM/MoE clean. Gemma4-26B actual weights Q4_0/F32 (not Q4_K); SWA D256
  GQA2 `<256,256,32,2>` 270/10 spills; global D512 GQA8 tile
  `<512,512,4,8,Q8_0>` 168 VGPR/0 spills/59,392 LDS/13,033 instr. Inkling actual
  tensors Q8_0/NVFP4/BF16/F32 (no Q4_K); indexed bias+GQA3 forces tile
  `<128,128,8,1,bias>` 65 spills F16 / 23 Q8_0 KV; decode vec clean;
  shortconv/rel_bias/depth_mix/loop_ctrl/situ spill-free but scalar/control-heavy.
  No GPU run yet.
- **Next move:** add `run.py --ctk/--ctv` mixed-KV plumbing, then Phase-2
  tester traces per model (per-model config/recommended KV; Nanbeige q8_0/q5_1
  plus q8_0/q8_0 baseline) at d0/16K to confirm runtime shares before any
  Stage-0/iteration. Multi-instance serving remains the alternate path; q4
  shallow probe stays available; do not retry iter21/24/25 routes.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still physically contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline tables remain that 9-patch record until the
  next release (`next-igpu-release`).
- **Host/protocol:** `gpu-first` TuneD, `platform_profile=performance`, no GPU
  or build jobs; `steambox` up. Use gated `checklist_*`/`commit` tools; raw
  `gh`/`git commit` are blocked; only the `tester` subagent touches the GPU via
  `bench/run.py`; no build/CPU-heavy work during measurements; never mention
  upstream PR/issue numbers in commit messages (docs only).

## Compaction block — 2026-12-19 00:37 IST — Phase-1 multi-model ISA audit done; Gemma deep tile parked

- **Phase 1 done:** `MODEL-ISA-AUDIT-2026-12-19.md` (static only): Groot D256
  GQA8 `<256,256,8,8>` 273/10 spills + BF16 KV conversion; Nanbeige q8_0/q5_1
  lacks native FA template → F16 dequant+vec, D128 GQA6 prefill spills 70/18;
  Gemma4-26B Q4_0 weights, SWA `<256,256,32,2>` 270/10 spills, global D512
  GQA8 tile 168 VGPR/0 spills; Inkling tilespills 65/23 (F16/Q8_0) indexed bias
  GQA3, actual NVFP4/Q8_0 experts. Next: run.py --ctk/--ctv then Phase-2 traces.
- **iter25 rejected:** correctness passed (full 4717/4717 both gates; targeted
  D512 2/2 both), gate0 static metadata exact baseline (167 VGPR/0 spills/
  12,999 instr), gate1 179 VGPR/0 spills/12,974 instr. Stage-0 Q8_0 op gate1
  **1.8–2.3 % slower** (173.71/173.21 ms vs 170.61/169.39 ms; F16 control
  drifted ~2.2 %), far below ≥1.07×. No KLD/e2e/production patch; worktree/
  branch deleted, raw runs retained. Evidence
  `bench/results/TUNING-EVIDENCE-iter25.md`; reviewer probe accept
  `TUNING-VERDICT-iter25.md` (`0d294c973`). D512 routes exhausted: iter20
  sub-bar, iter21 WMMA rejected, iter24 config rejected, iter25 loader rejected;
  `gemma-d512-tile` parked low.
- **Artifacts:** `TUNING-PLAN-iter24.md` (committed `b4b3bd75b`),
  `TUNING-VERDICT-iter24.md`, `TUNING-EVIDENCE-iter24.md`;
  `TUNING-PLAN-iter25.md`, `TUNING-VERDICT-iter25.md`,
  `TUNING-EVIDENCE-iter25.md`; stale untracked `TUNING-PLAN-iter23.md`.
- **Next:** add `run.py --ctk/--ctv` and run Phase-2 per-model traces (Groot
  bf16 KV, Gemma/Qwen config KV, Nanbeige q8_0/q5_1 + q8_0/q8_0 baseline,
  Inkling chosen KV) at d0/16K; then rank runtime-share × fixability and pick a
  Stage-0 candidate. Multi-instance serving remains alternate. Suite env
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; `check_docs.py` OK.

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
