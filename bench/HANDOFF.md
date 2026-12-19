# HANDOFF — current state

Updated **2026-12-19 13:15 IST**.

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
  - **Active (only):** `nanbeige-q5-1-kv-decode` (high) — next task: decode
    trace of q8_0/q5_1 whole-cache F16 fallback at 16K/64K vs q8_0/q8_0.
  - **Backlog high:** `groot-bf16-kv-decode-trace` (new; decode conversion
    share), `inkling-attn-indexed-spill`, `inkling-nvfp4-moe`.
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
    conversion; prefill only 0.3% d0/1.2% d16k, **decode untraced**
    (O(depth) per token risk).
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
- **Attention strategy (2026-12-19 discussion):** short-context ceiling is
  mostly matmul (attention d0 shares 3.7–15.8%); long-context floor is
  attention + decode KV fallback. Nanbeige prefill attention has no obvious
  lever left (width/spill route falsified; ~66% practical FP16 roof). Next
  attention Stage-0 candidate is Inkling indexed-bias D128 spill; long-context
  floor diagnostics: trace decode KV fallback for Nanbeige q8_0/q5_1 and Groot
  BF16.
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

## Compaction block — 2026-12-19 13:15 IST — iter27 rejected; next task decode KV fallback trace

- **Current truth:** baseline `98ab422e0`; iter26 and iter27 both rejected at
  Stage-0 and cleaned; checklist atomized with only `nanbeige-q5-1-kv-decode`
  active; multi-model audit complete and outcome split into atomic items.
- **Next task: long-context decode-floor diagnostic (Nanbeige active, Groot
  high backlog).** Cheap traces only, via tester `bench/run.py p` on baseline
  `build-igpu/bin`, no new build/patch first:
  - **Nanbeige (`nanbeige-q5-1-kv-decode`, active):** trace decode `tg128`
    (not prefill) at 16K and 64K with mixed K=q8_0/V=q5_1 versus K=q8_0/V=q8_0
    control (fixed model/ngl/threads/FA/mmap/lazy flags), through `run.py p`
    with `--no-bins` if appropriate; inspect `summary.tsv` and per-kernel CSV
    for whole-cache F16 fallback share, `flash_attn_ext_f16<128,128,32,2>`
    count/time, sclk and GTT. Prefill fallback was only 0.3% d0/1.2% d16k;
    decode may be O(depth) per token per layer. Only if material, planner
    prior-art for native q5_1 vec/tile/MMA support or avoiding whole-cache
    conversion (exact Stage-0, fixed KV gates).
  - **Groot (`groot-bf16-kv-decode-trace`, high backlog):** trace decode
    `tg128` at 16K/64K with BF16 KV vs native KV control (q8_0) on baseline;
    prefill conversion was 0.07%/0.46%, decode untraced. Only if material,
    prior-art plan; do not assume a fix.
- **After decode diagnostics (ranked):**
  1. Inkling indexed-bias D128 attention spill — generic dispatch Stage-0
     (`inkling-attn-indexed-spill`, high; 90 spills/224 B/30.2% d16k; compiled
     `<128,128,32,1>` 29 spills / `<128,128,16,1>` 4 spills).
  2. Inkling NVFP4 MoE MMQ software-unpack prior-art/Stage-0
     (`inkling-nvfp4-moe`, high; no separate dequant; exact MUL_MAT_ID shape;
     do not assume large win).
  3. Groot/Qwen/Gemma SWA D256 WMMA spill mechanism (`wmma-d256-spill-probe`).
  4. Ceiling matmul items: `q4-mulmat-ubatch` (Gemma Q4_0), Gemma SWA D256
     attention; serving/ISA/upstream backlog.
- **Artifacts:** `TUNING-PLAN-iter27.md`, `TUNING-VERDICT-iter27.md`,
  `TUNING-EVIDENCE-iter27.md`; `TUNING-PLAN-iter26.md`,
  `TUNING-VERDICT-iter26.md`, `TUNING-EVIDENCE-iter26.md`;
  `MODEL-ISA-AUDIT-2026-12-19.md`; raw `phase2-*`, `iter26-*`, `i27-*`;
  `/tmp/opencode/iter27.diff`, `/tmp/opencode/iter27-tester/`.
  `run.py` supports `--ctk/--ctv` and `trace_bins.py --no-bins`.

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
