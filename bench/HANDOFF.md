# HANDOFF — current state

Updated **2026-12-19 12:55 IST**.

## Live state

- **Repo:** `main` pushed through `8eff77342` (checklist atomized / audit outcome
  recorded); compaction-prep HANDOFF commit on top. Local `upstream/master`
  tracking is stale; actual upstream master is `c000059b`. Untracked stale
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
  atomic checklist items; broad `multi-model-isa-audit` item retired.
- **Checklist (source `bench/checklist.json` -> generated `CHECKLIST.md`),
  atomized 2026-12-19:**
  - **Active (only):** `nanbeige-q6k-mmq-ub512` (high) — next task.
  - **Backlog high:** `inkling-attn-indexed-spill`, `inkling-nvfp4-moe`.
  - **Backlog medium:** `wmma-d256-spill-probe` (Groot D256 GQA8 / Qwen dense /
    Gemma SWA), `q4-mulmat-ubatch`, `gate-on-kld-table`, `next-igpu-release`,
    `isa-kernel-audit`.
  - **Backlog low:** `nanbeige-q5-1-kv-decode` (long-context decode floor
    suspect; consider promoting), `gemma4-draft-cost-benefit`,
    `gemma-serving-uncached`, `isa-cache-policy-probe`, `engram-page-faults`,
    `shallow-nonmatmul-overhead`, `video-audio-mmproj`.
  - **Parked/blocked:** `gemma-d512-tile` (closed), `gemma-swa-mask-bounds`,
    upstream follow-ups (`fq-parked`, `a1-flash-attn`, `a1b-get-rows-raw`,
    `gdn-chunk-upstream`, `dsv4-hc-post`, `gdn-nofuse`, `decode-tile-followup`),
    `dense-requant-blocked`, `bf16-native-encoder`, `npu-offload-xdna`,
    `vllm-sglang`.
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
    `ggml_cuda_should_use_mmq` Q6_K RDNA3.5 threshold `ne11<=256`
    (`mmq.cu:502`); ub512 takes dequant+hipBLAS; Q6_K MMQ static 211 VGPR/0
    spills; ub256/128 e2e slower (377.5/372.2 and 312.2/309.8 vs 406.6/393.4
    t/s). No native `q5_1` FA template -> whole-cache F16 conversion; prefill
    only 0.3% d0/1.2% d16k, **decode untraced** (O(depth) per token risk).
  - Inkling: 20 layers NVFP4 experts (128 used 8) = 51.9% d0 / 44.0% d16k
    `mul_mat_q<(ggml_type)40,32>` (0 spills, 104 VGPR, 2,180 instr, 96 v_perm,
    6 WMMA; fused E2M1→int8 LUT + int8 WMMA, ~1.76 TF effective in trace).
    Indexed-bias D128 attention actual prefill kernel
    `flash_attn_ext_f16<128,128,64,1,false,true,...>` = 90 spills/224 B/33.6k
    instr, 10.9% d0/30.2% timed d16k; compiled 32/16-col variants 29/4 spills.
    NVFP4 dequant-to-F16/hipBLAS ruled out on memory/traffic (~40.8 GB F16 >
    22.35 GiB GTT; hundreds GB per pp2048).
  - Groot: D256 GQA8 dense attention `<256,256,8,8>` 273/10 spills = 20.7% of
    whole d16k trace; BF16 conversion prefill negligible (0.07%/0.46%), decode
    conversion untraced risk. Groot Q6_K path ~10%; rides Q6_K probe.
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

## Compaction block — 2026-12-19 12:55 IST — iter27 plan done; implement Q6_K forced-MMQ

- **Current truth:** baseline `98ab422e0`; iter26 rejected/cleaned; checklist
  atomized with only `nanbeige-q6k-mmq-ub512` active; multi-model audit complete
  and outcome split into atomic items. **iter27 plan complete**:
  `bench/results/TUNING-PLAN-iter27.md` (committed).
- **Active task (iter27): implement and test Nanbeige Q6_K forced-MMQ probe.**
  Plan contract:
  - One mechanism: host-only default-off RDNA3.5 env gate
    `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE=0/1` in `ggml/src/ggml-cuda/mmq.cu`
    `ggml_cuda_should_use_mmq()`; dense `n_experts == 0` Q6_K only, extends
    RDNA3.5 `ne11 <= 256` threshold to true at ub512; no new kernels/templates,
    no model constants, `MUL_MAT_ID`/MoE unchanged, earlier guards/fallbacks
    preserved, off-path zero device codegen/symbol diffs.
  - Prior art checked: upstream #18666/#18537/#32224/#28195 + strix `bb030af`;
    no dense Q6_K forced-MMQ-at-ub512 implementation; Tier 0 must run ancestry
    checks in `98ab422e0` worktree and verify compiled `mul_mat_q<Q6_K,128>` /
    `quantize_mmq_q8_1` and `J=128` selection.
  - Stage-0: canonical `run.py op` `MUL_MAT` Q6_K gate/up
    `m=10752,n=512,k=3072` and down `m=3072,n=512,k=10752`, Q8_0 siblings as
    control, interleaved `0,1,1,0,0,1,1,0`; require **both Q6_K >=1.08× faster**
    (both directions or paired mean with CI <0.5× effect), Q8_0 drift <=1%;
    otherwise stop, no KLD/e2e/patch.
  - Numeric gate: Q6_K dequant-to-F16 + `Cijk` (F16 activations) vs MMQ
    (int8×scales + q8_1 activations) is a **different activation-precision/
    compute path**, not re-association -> required floor is the **same-binary
    control floor** (mean KLD ~0, max <=~4.3e-5, top-p 100%, identical PPL),
    **not** the 0.0114/2.5% re-batching floor. Run gate0-vs-gate0 null and
    gate0-vs-gate1 at `-c512 --chunks4 --ub512` and `-c4096 --chunks1 --ub512`
    with fixed `q8_0/q5_1` KV, shipped env fixed; decode PPL guard
    (`--ctx 12288 --ub 1`). Any drift above control is a hard numeric reject.
  - If Stage-0 + numeric pass: e2e pp2048 d0/16K/64K/128K order-reversed
    same-binary (`-r 5`), accept paired mean >=+2% d0/16K and >=-1% 64K/128K;
    tg128 guard >=-1%; Groot pp2048 generic guard if shared-env shipping;
    `--no-bins` mechanism trace at 16K; remove Stage-0 fixtures for production;
    patch at series 8 + manifest/STACK/HISTORY/BENCHMARKS/README per plan.
  - Worktree: fresh `$BENCH_SRC/llama-iter27`
    (`/var/home/fine/llama-swap/bench/direct/src/llama-iter27`, branch
    `iter27-q6k-mmq-ub512`) from `98ab422e0`; never touch `igpu-build` or
    `build-igpu/bin`. Next step: launch implementer per plan; then reviewer,
    then tester (Tier 1-2 first). Do not bundle NVFP4/attention.
- **After iter27 (ranked):**
  1. Long-context floor diagnostics: decode traces Nanbeige q8_0/q5_1
     (`nanbeige-q5-1-kv-decode`, currently low -> likely promote) and Groot
     BF16 decode conversion; native template/no-whole-cache-conversion if real.
  2. Inkling indexed-bias D128 attention spill — generic dispatch Stage-0
     (`inkling-attn-indexed-spill`, high; 90 spills/224 B/30.2% d16k; compiled
     `<128,128,32,1>` 29 spills / `<128,128,16,1>` 4 spills).
  3. Inkling NVFP4 MoE MMQ software-unpack prior-art/Stage-0
     (`inkling-nvfp4-moe`, high; no separate dequant; exact MUL_MAT_ID shape;
     do not assume large win).
  4. Groot/Qwen/Gemma SWA D256 WMMA spill mechanism (`wmma-d256-spill-probe`).
  5. Ceiling matmul items: `q4-mulmat-ubatch` (Gemma Q4_0), Gemma SWA D256
     attention; serving/ISA/upstream backlog.
- **Artifacts:** `TUNING-PLAN-iter27.md`; `TUNING-PLAN-iter26.md`,
  `TUNING-VERDICT-iter26.md`, `TUNING-EVIDENCE-iter26.md`;
  `MODEL-ISA-AUDIT-2026-12-19.md`; `TUNING-PLAN/VERDICT/EVIDENCE-iter25.md`
  etc.; raw `phase2-*`, `iter26-*`. `run.py` supports `--ctk/--ctv` and
  `trace_bins.py --no-bins`.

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
