# HANDOFF — current state

Updated **2026-12-19 11:35 IST**.

## Live state

- **Repo:** `main` pushed through `6566a051c` (iter26 floor-selection contract);
  reviewer verdict/plan erratum committed on top. Local `upstream/master` tracking is stale; fetched
  actual upstream master is `c000059b`. Untracked planner artifact: stale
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
- **Phase 2/3 runtime audit done:** nine `run.py p` traces + Nanbeige ub sweep
  in `MODEL-ISA-AUDIT-2026-12-19.md` / `$BENCH_ROOT/results/runs/phase2-*` /
  `phase3-nanbeige-ub*`. Runtime leads: Nanbeige D128 GQA6 attention 51.2%
  d16k (70/18 spills, `<128,128,32,2>`; spill-free/lower-spill variants exist)
  and Q6_K dequant+Cijk 62.9% d0 / ~40% d16k (ub512; threshold `ne11<=256` in
  `mmq.cu:502`; ub256/128 slower 377/312 vs 406/393 t/s, so direct forced-MMQ
  at ub512 is the probe). Inkling indexed-bias attention `<128,128,64,1,true>`
  10.9% d0 /30.2% d16k (90 spills/224 B/33.6k instr; 32/16-col variants exist)
  and NVFP4 MoE MMQ 51.9% d0 /44.0% d16k (0 spills, 2180 instr, 96 v_perm;
  harder generic target). Groot D256 GQA8 attention 20.7% whole d16k
  (273/10 spills; BF16 conversion falsified 0.07/0.46%); Groot Q6K path ~10%.
  Gemma26B d0 flash 15.8% / d16k 52.3% (global D512 closed route, SWA spill
  ~7-9%), lower priority.
- **iter26 plan approved:** `bench/results/TUNING-PLAN-iter26.md` — generic
  host-only RDNA3.5 env gate `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3` (default
  off; 1/2 select existing compiled `<128,128,16,2>` / `<128,128,8,2>` MMA,
  3 dense tile fallback; no new kernels/config rows/model constants;
  off-path codegen identical). Stage-0 decisive op `kv=33280,nb=512` D128 GQA6
  q8_0 ≥1.08× both directions; Tier-3 numeric gate is the measured upstream
  full-vocab re-batching floor (mean KLD ≤0.0114, top-p ≥97.5 %, PPL relative
  drift ≤1.06 % with no systematic sign, full stats reported; strict control
  floor only for gate-off determinism). Next: iter26 implementer → reviewer →
  tester Stage-0; Q6_K forced-MMQ probe is the independent fallback. Reviewer
  verdict (2026-12-19) is **accept** after rework: production diff conforms
  (host-only gate, target codegen 0 diffs, normalized static proof), eligible
  nb=32 targeted fixture 2/2 gates 0/1/2/3 and full FLASH_ATTN_EXT --test
  4717/4717 all gates. Next: tester Stage-0 Tier-2 interleaved single-op
  timing arms 0,1,2,3,3,2,1,0 for q8_0 and F16 control on probe binary
  test-backend-ops SHA 53cecd30...; stop gate >=1.08x both directions. Mixed-KV harness `run.py --ctk/--ctv`
  and `--no-bins` committed `3e325e339`.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still physically contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline tables remain that 9-patch record until the
  next release (`next-igpu-release`).
- **Host/protocol:** `gpu-first` TuneD, `platform_profile=performance`, no GPU
  or build jobs; `steambox` up. Use gated `checklist_*`/`commit` tools; raw
  `gh`/`git commit` are blocked; only the `tester` subagent touches the GPU via
  `bench/run.py`; no build/CPU-heavy work during measurements; never mention
  upstream PR/issue numbers in commit messages (docs only).

## Compaction block — 2026-12-19 10:20 IST — iter26 Nanbeige D128 attention probe approved (re-batching-floor gate); Phase-2/3 audit done

- **iter26 plan approved:** `TUNING-PLAN-iter26.md` env-gated host-only
  RDNA3.5 dispatch probe `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3` over compiled
  `<128,128,16,2>`/`<128,128,8,2>` MMA and dense tile fallback; default off /
  identical codegen; Tier-3 numeric gate at measured re-batching floor (mean
  KLD ≤0.0114, top-p ≥97.5 %, PPL drift ≤1.06 %; strict control floor only for
  gate-off determinism); Stage-0 ≥1.08×. Implementer → tester Stage-0 next;
  Q6_K forced-MMQ fallback.
- **Phase 1 done:** `MODEL-ISA-AUDIT-2026-12-19.md` (static only): Groot D256
  GQA8 `<256,256,8,8>` 273/10 spills; Nanbeige q8_0/q5_1 lacks native FA
  template → F16 dequant+vec, D128 GQA6 prefill spills 70/18; Gemma4-26B Q4_0
  weights, SWA `<256,256,32,2>` 270/10 spills, global D512 GQA8 tile 168
  VGPR/0 spills; Inkling indexed-bias attention spills, actual NVFP4/Q8_0
  experts.
- **Phase 2/3 done:** traces show Nanbeige attention 51.2% d16k + Q6K
  dequant+Cijk 62.9% d0/~40% d16k; ub512 fastest (406/393 vs 377/372 ub256,
  312/310 ub128). Inkling actual prefill attention `<128,128,64,1,true>` 90
  spills/224 B/30.2% d16k, NVFP4 MMQ 51.9% d0/44.0% d16k; Groot D256 20.7%
  d16k, BF16 conversion negligible; Gemma26B global D512 closed, SWA spill
  small. Candidate 1/2 Nanbeige D128 spill or Q6K forced-MMQ probe; 3 Inkling
  attention spill/NVFP4; 4 Groot D256; 5 Gemma26B. Harness `--ctk/--ctv`/
  `--no-bins` committed `3e325e339`; raw runs `phase2-*`/`phase3-*`.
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
- **Next:** iter26 implementer → reviewer → tester Stage-0 on Nanbeige D128
  attention (`GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3`); fallback Q6_K forced-MMQ
  threshold at ub512; Inkling attention spill/NVFP4 after; Groot D256
  secondary; Gemma26B global D512 closed; multi-instance serving alternate.
  Suite env `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`; `check_docs.py` OK.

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
