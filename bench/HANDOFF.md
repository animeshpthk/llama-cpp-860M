# HANDOFF — current state

Updated **2026-12-19 14:05 IST**.

## Live state

- **Repo:** `main` pushed through `4f9d71256` (iter27 plan); iter27
  rejection/cleanup commit on top. Local `upstream/master` tracking is stale;
  actual upstream master is `c000059b`. Untracked stale
  `bench/results/TUNING-PLAN-iter23.md` (ignore unless revisiting q4).
- **Current baseline build:** `build-igpu/bin` from
  `/var/home/fine/gitclones/igpu-build` HEAD `98ab422e0` (`c000059b` + 7-patch
  series + CI workflow; 17 series commits; `check_docs.py` OK).
  - `llama-bench` SHA256 `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`
  - `llama-perplexity` SHA256 `bc31b67360463d20db328bcd175ff583028112870f245f4b281aa0b4ca361f94`
  - `test-backend-ops` SHA256 `084c43906e1aefdbc5a25063dd9a9a1b4ff91aac762a5ec594516409fcc42b86`
  - In-container `--list-devices` shows ROCm0 + Vulkan0; host runs use the ROCm
    bundle/container.
- **Baseline verification:** KLD same-binary control at floor (mean `-0.000000`,
  max `0.000051`, top-p 100 %); `FLASH_ATTN_EXT --test` **4715/4715 passed**.
  Single 64K Gemma HIP q8_0 decode pair noisy (`-2.44 %` mean, orders
  `-5.58 %/+0.71 %`, sclk 2896/3000); 128K skipped by owner. Raw under
  `$BENCH_ROOT/results/runs/base-rebuild-*`.
- **Multi-model ISA audit COMPLETE (Phase 1–3):**
  `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` (172 objects, 162 device,
  10,340 kernels / 7,595 non-stub; scan `/tmp/opencode/model-isa-audit/`).
  Nine Phase-2 `run.py p` traces + Nanbeige ub sweep under
  `$BENCH_ROOT/results/runs/phase2-*`, `phase3-nanbeige-ub*`. Outcome is now
  atomic checklist items; broad `multi-model-isa-audit` item retired. Iter26
  and iter27 candidates both rejected at Stage-0; header/outcomes updated.
- **Checklist (source `bench/checklist.json` -> generated `CHECKLIST.md`),
  atomized 2026-12-19:**
  - **Active (only):** `native-q5-1-fa-vec` (high) — owner keeps trained
    q8_0/q5_1 KV (~1GiB less at64K, more slots); next task: native q8_0-q5_1
    FlashAttention vec pair/build plan, no model constants.
  - **Backlog high:** `nanbeige-gqa6-decode-attn` (next after native pair;
    GQA6 q8 decode attention 49.4% of 16K, ~4x traffic floor),
    `groot-bf16-kv-decode-trace`, `inkling-attn-indexed-spill`,
    `inkling-nvfp4-moe`.
  - **Backlog medium:** `wmma-d256-spill-probe` (Groot D256 GQA8 / Qwen dense /
    Gemma SWA), `q4-mulmat-ubatch`, `gate-on-kld-table`, `next-igpu-release`,
    `isa-kernel-audit`.
  - **Backlog low:** `gemma4-draft-cost-benefit`, `gemma-serving-uncached`,
    `isa-cache-policy-probe`, `engram-page-faults`, `shallow-nonmatmul-overhead`,
    `video-audio-mmproj`.
  - **Parked/blocked:** `gemma-d512-tile` (closed), `gemma-swa-mask-bounds`,
    upstream follow-ups (`fq-parked`, `a1-flash-attn`, `a1b-get-rows-raw`,
    `gdn-chunk-upstream`, `dsv4-hc-post`, `gdn-nofuse`, `decode-tile-followup`),
    `dense-requant-blocked`, `bf16-native-encoder`, `npu-offload-xdna`,
    `vllm-sglang`.
- **Nanbeige decode KV diagnostic COMPLETE (2026-12-19):**
  `bench/results/NANBEIGE-DECODE-KV-2026-12-19.md`. Baseline `b abs` tg128
  q8_0/q8_0: d0 **15.21**, d16K **7.39**, d64K **1.75** t/s; q8_0/q5_1:
  15.04 / **1.68** / **0.38** t/s (4.39x/4.6x slower at depth); f16/f16 d0
  15.44 / d16K 4.09 t/s. Trace decode-only:
  - d0 q8q8 63.80 ms/tok: Q6_K matvec 50.89ms (79.8%) = 94.8 GB/s over
    loop-active 4.823GB; Q8_0 matvec 10.45ms = 94.4 GB/s over 0.987GB; total
    active ~5.81GB/tok (22 physical blocks looped x2; file 3.72GB) at ~91GB/s
    vs 102GB/s DRAM roof — **d0 at memory roof, no matvec headroom**; E4B 31
    t/s not apples-to-apples (Q4 active bytes/PLE offload).
  - d16K q8q8 129.38ms/tok: matvec 63.35ms (~92GB/s roof) + native
    `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` **63.92ms (49.4%)**, ~4x its
    1.57GB single-read KV floor -> GQA6 reread/kernel lever (sparse-tile cutoff
    GQA>=8); potential ~12 t/s 16K / ~8 t/s 64K.
  - d16K q8q5 568.56ms/tok: whole-cache fallback conversion 93.45ms (q5_1
    68.94 + q8_0 24.51) + F16/F16 vec 410.57ms (72.2%) -> unusable; immediate
    mitigation switch production KV to q8_0/q8_0 (GTT +0.14GiB 16K/+0.9GiB
    64K). F16/F16 uses slow `flash_attn_tile` 181ms => 4.09 t/s.
  - Raw runs `$BENCH_ROOT/results/runs/diag-nanbeige-*`; scratch
    `/tmp/opencode/diag-tester/`. Checklist: removed closed
    `nanbeige-q5-1-kv-decode`; active `nanbeige-gqa6-decode-attn`, added
    `native-q5-1-fa-vec`.
- **iter27 Nanbeige Q6_K forced-MMQ probe at ub512 — REJECTED at Stage-0:**
  reviewer accepted the probe diff (`TUNING-VERDICT-iter27.md`); host-only env
  gate `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0/1` over existing
  `mul_mat_q<Q6_K,128>` + `quantize_mmq_q8_1`; Tier-0 ancestry all true, 172
  objects, 10,340/10,340 device kernel metadata identical, target Q6_K J128
  unchanged (211 VGPR/0 spills/16 WMMA). Tier-1 correctness passed: Q6_K
  gate/up and down eval 1/1 each, `MUL_MAT_ID` Q6_K 12/12 each, Q8_0 eval 1/1
  each, gates 0/1. Tier-2 `MUL_MAT` interleaved `0,1,1,0,0,1,1,0`:
  - Q6_K up (10752x512x3072): gate0 10008.96 us, gate1 9084.92 us,
    **1.1017x faster** (paired 1.1021x, CI 1.0482–1.1560) — meets.
  - Q6_K down (3072x512x10752): gate0 8258.45 us, gate1 9358.77 us,
    **0.8824x (13.3 % slower)**; all 4 adjacent pairs <1.0, paired 0.8836x,
    CI 0.8093–0.9579 — fails.
  - Q8_0 down control drift +0.37 % (stable); Q8_0 up had r1-g0 outlier
    9353.45 us vs 6005–6312 others (all-sample drift -12.35 %, block2 +0.03 %).
  - Stop gate (both Q6_K >=1.08x + Q8_0 drift <=1 %) failed at Tier 2; no
    KLD/PPL/e2e/trace/patch. Evidence `bench/results/TUNING-EVIDENCE-iter27.md`;
    worktree `llama-iter27`/branch `iter27-q6k-mmq-ub512` deleted; diff archive
    `/tmp/opencode/iter27.diff`; raw runs `i27-*` retained; tester scratch
    `/tmp/opencode/iter27-tester/`.
- **iter26 D128 GQA6 attention width probe — REJECTED at Stage-0:** host-only
  env gate `GGML_CUDA_FA_RDNA35_D128_CFG=0/1/2/3` over compiled
  `<128,128,16,2>`/`<128,128,8,2>` MMA and dense tile. Reviewer accepted probe
  diff (`TUNING-VERDICT-iter26.md`); correctness full 4717/4717 gates 0–3,
  eligible GQA6 `nb=32` targeted 2/2, off-path target codegen 0 diffs.
  Stage-0 D128 GQA6 `kv=33280,nb=512` q8_0 interleaved 0,1,2,3,3,2,1,0 ×2:
  gate1 **1.249× slower**, gate2 **2.243×**, gate3 **1.872×**, F16 control
  consistent; gate0 drift 1.26%/0.90%. Stop gate ≥1.08× failed; no KLD/e2e/
  patch. Evidence `bench/results/TUNING-EVIDENCE-iter26.md` (commit
  `1e55546f3`); worktree `llama-iter26`/branch `iter26-fa-d128-width` deleted;
  raw runs `iter26-*` retained; raw tester evidence
  `/tmp/opencode/iter26-stage0-raw.txt`.
- **Runtime profile / model targets (from audit):**
  - Nanbeige: pure dense 44 logical layers D128 GQA6 Q48/KV8, Q6_K weights;
    recommended KV K=q8_0/V=q5_1. d0 Q6_K path = `Cijk` 62.9% + Q6_K dequant
    10.7% + convert 3.8% = **77.4%**; d16k whole trace flash 51.2% (106.108 s),
    Q6_K path 34.3+5.8+2.1 = **42.2%**, timed-at-depth Q6_K share ~33%.
    Q6_K forced-MMQ closed by iter27 (up 1.10x, down 0.88x slower); baseline
    `ne11<=256` stays. No native `q5_1` FA template -> whole-cache F16
    conversion; decode measured material (16.4% conversion + slow F16 vec
    attention, 4.4x/4.6x slower at 16K/64K); decode diagnostic complete.
  - Inkling: 20 layers NVFP4 experts (128 used 8) = 51.9% d0 / 44.0% d16k
    `mul_mat_q<(ggml_type)40,32>` (0 spills, 104 VGPR, 2,180 instr, 96 v_perm,
    6 WMMA; fused E2M1→int8 LUT + int8 WMMA, ~1.76 TF effective in trace).
    Indexed-bias D128 attention actual prefill kernel
    `flash_attn_ext_f16<128,128,64,1,false,true,...>` = 90 spills/224 B/33.6k
    instr, 10.9% d0/30.2% timed d16k; compiled 32/16-col variants 29/4 spills.
    NVFP4 dequant-to-F16/hipBLAS ruled out on memory/traffic (~40.8 GB F16 >
    22.35 GiB GTT; hundreds GB per pp2048).
  - Groot: D256 GQA8 dense attention `<256,256,8,8>` 273/10 spills = 20.7% of
    whole d16k trace; BF16 prefill conversion negligible (0.07%/0.46%), decode
    conversion untraced (`groot-bf16-kv-decode-trace`). Groot Q6_K (~10%) stays
    baseline after iter27 reject.
  - Gemma4-26B: global D512 tile dominates deep (52.3% timed d16k; closed
    route); SWA D256 `<256,256,32,2>` 270/10 spills ~8.7% d0, ~7.4% whole
    d16k; Q4_0 MMQ clean. Lower priority.
- **Attention strategy (2026-12-19 discussion + decode diagnostic):**
  short-context ceiling is mostly matmul (attention d0 shares 3.7–15.8%);
  long-context floor is attention + decode KV fallback. Nanbeige d0 decode is
  at the active-weight memory roof (~5.81GB/tok looped weights, 91GB/s) — not
  a kernel lever; its floor lever is the GQA6 q8_0 decode attention vec kernel
  (49.4% of 16K time, ~4x traffic floor). Next active Stage-0 candidate is
  `nanbeige-gqa6-decode-attn`; Inkling indexed-bias D128 spill remains high
  prefill candidate; Groot BF16 decode trace still high backlog.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still physically contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline tables remain that 9-patch record until the
  next release (`next-igpu-release`).
- **Upstream:** PR #34900 (`animeshpthk:pr/perplexity-stream` at `ef35ec7d8`)
  open awaiting review; no comments/actions/pushes without owner approval.
- **Host/protocol:** `gpu-first` TuneD, `platform_profile=performance`, no GPU
  or build/CPU-heavy jobs during measurements; `steambox` up. Use gated
  `checklist_*`/`commit` tools; raw `gh`/`git commit` are blocked; only the
  `tester` subagent touches the GPU via `bench/run.py`; never mention upstream
  PR/issue numbers in commit messages (docs only).

## Compaction block — 2026-12-19 14:05 IST — decode diagnostic done; next GQA6 q8 decode attention

- **Current truth:** baseline `98ab422e0`; iter26/iter27 rejected and cleaned;
  Nanbeige decode KV diagnostic complete
  (`bench/results/NANBEIGE-DECODE-KV-2026-12-19.md`); checklist has only
  `nanbeige-gqa6-decode-attn` active; multi-model audit complete.
- **Key measured truth (do not relitigate):**
  - Nanbeige has 22 physical blocks looped x2 => active decode weight traffic
    ~5.81GB/token despite 3.72GB file. d0 q8q8 15.21 t/s = 63.80ms/tok;
    Q6_K matvec 50.89ms = 94.8GB/s and Q8_0 matvec 10.45ms = 94.4GB/s, both at
    measured roofs (94/102GB/s); attention 1.27ms (2%). **d0 is at the memory
    roof; no matvec/rounding/kernel retune can lift it materially.** E4B 31 t/s
    is not comparable (Q4 active bytes/PLE CPU offload).
  - q8_0/q8_0 at 16K: 7.39 t/s, 129.38ms/tok = matvec 63.35ms (~roof) +
    `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` **63.92ms (49.4%)**; KV single-read
    is only 1.57GB/token (~17ms at 94GB/s) => ~4x above traffic floor, likely
    GQA6 reread across query heads (sparse-tile cutoff GQA>=8; Nanbeige GQA6).
    64K 1.75 t/s. Potential floor recovery ~12 t/s 16K / ~8 t/s 64K.
  - q8_0/q5_1 at 16K: 568.56ms/tok (1.68 t/s): F16 fallback conversion
    93.45ms (q5_1 68.94 + q8_0 24.51) + F16/F16 vec attention 410.57ms (72.2%)
    = 4.39x slower; 64K 0.38 vs 1.75 t/s (4.6x). Immediate mitigation: switch
    production KV to q8_0/q8_0 (+0.14GiB GTT 16K / +0.9GiB 64K). Native q5_1
    FA pair is medium backlog (`native-q5-1-fa-vec`), only ~17% KV bytes gain.
  - F16/F16 d16K 4.09 t/s (flash_attn_tile 181ms/tok) — not a solution.
- **Owner constraint update (2026-12-19): keep trained q8_0/q5_1 KV.** Mixed
  KV saves ~1GiB at64K allowing more slots and matches training; do not default
  to q8_0/q8_0. Nanbeige lacks vision (route vision to Gemma/Qwen); its
  published suite is far stronger than ≤4B/9B peers, so it is worth keeping
  for text/agentic workloads.
- **Next task (iter28 candidate): `native-q5-1-fa-vec` (active/high).**
  Planner should write `bench/results/TUNING-PLAN-iter28.md`:
  - Prior art first (upstream PRs/issues, strix, merged history, verify
    ancestry in baseline worktree) for native q8_0-q5_1 FlashAttention vec
    support on RDNA3.5/ROCm. Baseline source has generic
    `FATTN_VEC_CASES_ALL_D(Q8_0,Q5_1)` code but `GGML_CUDA_FA_QUANTS` default
    excludes `q8_0-q5_1` (`q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`),
    so `ggml_cuda_get_fattn_vec_case(128,Q8_0,Q5_1)==nullptr` and decode falls
    back to whole-cache F16 conversion + F16/F16 vec (568.56ms/tok at16K vs
    129.38ms native q8_0/q8_0).
  - One generic mechanism/build option: enable/instantiate native q8_0-q5_1
    vec pair (plus assess `q5_1-q5_1`/other variants only if generic and small);
    no model/layer/shape constants. Decide default-off build/env vs default
    quant-list inclusion and upstreamability/binary-build cost; off path
    unchanged. No new kernel logic unless prior art requires.
  - Tier-0 build/static: canonical dual build; compiled
    `flash_attn_ext_vec<128,1,Q8_0,Q5_1>` metadata/spills/instruction budget;
    off-path codegen/symbol contract.
  - Tier-1 correctness: full `FLASH_ATTN_EXT --test`, targeted q8_0/q5_1
    shapes including all head sizes compiled; numeric floor explicitly
    classified (native q5_1 vec vs dequant-to-F16 vec: exact same q5_1 values
    vs different kernel/rounding path; follow AGENTS rule 1 and floor table).
  - Tier-2 Stage-0: FLASH_ATTN_EXT D128 GQA6 Q=1 gqa6 q8_0/q5_1 KV
    kv=16384/65536 vs baseline F16 fallback; stop bar pre-registered; expect
    conversion+F16 vec disappears (toward q8_0/q8_0's 6.39x lower attention time
    at16K). Include q5_1 prefill check unchanged.
  - If pass: fixed KV q8_0/q5_1 KLD/PPL shapes, decode guard, e2e tg128
    d0/16K/64K/128K with trace mechanism (conversion kernels absent; vec
    Q8_0/Q5_1 present; expected 16K ~7.4 t/s/64K ~1.7 t/s while retaining
    mixed-KV memory savings), then GQA6 sharing probe (`nanbeige-gqa6-decode-attn`)
    can lift both pairs toward ~12/8 t/s.
  - Do not bundle GQA6 sharing or Groot/Inkling into iter28; prefill unchanged.
- **After iter28 (ranked):** Groot BF16 decode trace
  (`groot-bf16-kv-decode-trace`, high); Inkling indexed-bias D128 attention
  spill (`inkling-attn-indexed-spill`, high); Inkling NVFP4 MoE
  (`inkling-nvfp4-moe`, high); then D256 spills, Q4_0 etc.
- **Artifacts:** `NANBEIGE-DECODE-KV-2026-12-19.md`; raw `diag-nanbeige-*`;
  scratch `/tmp/opencode/diag-tester/`; `TUNING-PLAN/VERDICT/EVIDENCE-iter27`
  and iter26; `MODEL-ISA-AUDIT-2026-12-19.md`; raw `phase2-*`, `i27-*`,
  `/tmp/opencode/iter27.diff`. `run.py` supports `--ctk/--ctv`;
  `trace_bins.py --no-bins` and `--marker k_bin_bcast --decode --steps 128`.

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
