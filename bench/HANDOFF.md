# HANDOFF — current state

Updated **2026-12-19 18:50 IST** for compaction.

## Live state

- **Repo:** `main` pushed through `69e287b1f` (iter28 reject/catalogue shift);
  this compaction refresh is on top. Local `upstream/master` tracking is stale;
  actual upstream master is `c000059b`. Untracked stale
  `bench/results/TUNING-PLAN-iter23.md` (ignore unless revisiting q4).
- **Current baseline source/build:** source worktree
  `/var/home/fine/gitclones/igpu-build` HEAD `98ab422e0` (upstream `c000059b`
  + 7-patch series + CI workflow; branch `igpu-next`; `check_docs.py` OK).
  Built binaries live in this repo at
  `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` (CMake cache home
  points at `igpu-build`; `/var/home/fine/gitclones/igpu-build/build-igpu`
  does **not** exist):
  - `llama-bench` SHA256 `cd6ea43bcc64f67642e71fa072603285e8219a2fd6dc13d0c400009d07eb4924`
  - `llama-perplexity` SHA256 `bc31b67360463d20db328bcd175ff583028112870f245f4b281aa0b4ca361f94`
  - `test-backend-ops` SHA256 `084c43906e1aefdbc5a25063dd9a9a1b4ff91aac762a5ec594516409fcc42b86`
- **Baseline verification:** KLD same-binary control at floor (mean `-0.000000`,
  max `0.000051`, top-p 100 %); `FLASH_ATTN_EXT --test` **4715/4715 passed**.
  Single 64K Gemma HIP q8_0 decode pair noisy (`-2.44 %` mean, orders
  `-5.58 %/+0.71 %`, sclk 2896/3000); 128K skipped by owner. Raw under
  `$BENCH_ROOT/results/runs/base-rebuild-*`.
- **No GPU job or code-tuning iteration is active.** No probe worktree has been
  left behind (iter26/27/28 worktrees/branches deleted; raw runs retained).
- **Multi-model ISA audit COMPLETE (Phase 1–3):**
  `bench/results/MODEL-ISA-AUDIT-2026-12-19.md` (172 objects, 162 device,
  10,340 kernels / 7,595 non-stub; scan `/tmp/opencode/model-isa-audit/`).
  Phase-2/3 traces under `$BENCH_ROOT/results/runs/phase2-*`,
  `phase3-nanbeige-ub*`.

## Model-catalogue direction (owner, 2026-12-19)

The owner is moving away from Nanbeige and Groot (likely deleted) and building
a llama-swap-routed catalogue:

- **Master candidate — Muse Glimmer 1.5** (`muse-glimmer-15-bringup`, high
  backlog; **no GGUF present under `/models`**): ~29.6B dense including 1.8B
  vision encoder, 52 layers `[L,L,L,G]`, SWA window 2048, GQA32/2, gated
  attention, 1M context, text+image+video input; AA Index **34** (vs Qwen4 25 /
  Inkling 20), strong agentic/search/vision/video, 66.2K output tokens/task
  (vs Qwen4 205.1K / Inkling 151.8K). Baseline `c000059b` already has
  `LLM_ARCH_MUSE_GLIMMER` (`src/models/muse-glimmer.cpp`,
  `conversion/muse_glimmer.py`). SWA local layers keep only ~`n_swa` cache
  cells; 13 global layers full. Expected Q4 weights ~16–18GB + mmproj
  ~2–4GB; single-stream dense decode estimated ~4–5 t/s, prefill ~60–80 t/s.
  1M context likely exceeds 22.35 GiB GTT with Q8 KV/vision; verify 128–512K.
- **Parallel swarm — Gemma4-26B-A4B QAT Q4_K_XL** (~14 GiB, ~4B active MoE;
  strong worker scores MMLU Pro 82.6 / AIME 88.3 / GPQA 82.3; 25 SWA+5 global
  layers -> small KV). Batched subagents via llama-server continuous batching
  (np4–8); no co-residency with Glimmer/Qwen4 — **llama-swap must time-slice**:
  Glimmer plans/reviews -> swap to Gemma for a parallel fan-out -> swap back.
  Swarm width not yet measured on this box.
- **Fast generalist — Qwen4-35B-A3B IQ4_XS** (~19.1 GiB, 3B active): already
  measured 23.7→20.4 t/s decode at d0→128K and 405.8→249.1 t/s prefill
  (q8_0/q8_0, published baseline rows). Used for quick chats, long-context
  throughput, or one highly competent subagent when a single specialist is
  needed. Cannot co-reside with Glimmer/Gemma.
- **Cascade-3 30B-A3B** (`cascade-3-gguf-watch`, waiting-external): **no GGUF
  yet** (owner 2026-12-19). 52 layers = 23 Mamba + 23 MoE (128 experts, 6+1
  shared, 3B active) + 6 attention; 1M context; Q4 expected ~16–18GB, tiny
  KV/state; baseline has `LLM_ARCH_NEMOTRON_H_MOE`/52-layer handling and
  `conversion/nemotron.py`. Strong SWE/NL2Repo/CyberGym but likely not as good
  overall as Qwen4; may be faster. Only bounded bring-up if official GGUF ships;
  no pre-investment.
- **Mistral 5 Nano Preview 95B-A7B**: ~47–51 GB MXFP4 > 22.35 GiB GTT and
  30 GiB host RAM; active 6.7B ≈3.5GB/token streamed from NVMe gives <1–2 t/s
  best case; mmap/readahead/prefetch cannot overcome working set; drop.
- **Inkling-2-Mini** (16.4 GiB) squeezed by Glimmer/Gemma/Qwen; can prune if
  not serving a distinct niche.
- **Nanbeige/Groot:** likely deleted; `native-q5-1-fa-vec` and
  `groot-bf16-kv-decode-trace` are parked low. Do not spend further Nanbeige
  attention/q5_1 or Groot trace effort unless either model is retained.

## Open checklist (source `bench/checklist.json` -> `CHECKLIST.md`)

- **Waiting external:** `streaming-perplexity-pr` (PR #34900 open, no
  comments/actions/pushes without owner approval), `cascade-3-gguf-watch`.
- **Backlog high:** `muse-glimmer-15-bringup`, `inkling-attn-indexed-spill`,
  `inkling-nvfp4-moe`.
- **Backlog medium:** `wmma-d256-spill-probe` (Groot/Qwen dense/Gemma SWA),
  `q4-mulmat-ubatch`, `gate-on-kld-table`, `next-igpu-release`,
  `isa-kernel-audit`.
- **Low:** `gemma4-draft-cost-benefit`, `gemma-serving-uncached`,
  `isa-cache-policy-probe`, `engram-page-faults`, `shallow-nonmatmul-overhead`,
  `video-audio-mmproj`.
- **Parked/blocked:** `native-q5-1-fa-vec`, `groot-bf16-kv-decode-trace`,
  `gemma-d512-tile`, `gemma-swa-mask-bounds`, upstream follow-ups (`fq-parked`,
  `a1-flash-attn`, `a1b-get-rows-raw`, `gdn-chunk-upstream`, `dsv4-hc-post`,
  `gdn-nofuse`, `decode-tile-followup`), `dense-requant-blocked`,
  `bf16-native-encoder`, `npu-offload-xdna`, `vllm-sglang`.

## Key measured truth (do not relitigate)

- **Nanbeige decode diagnostic** (`NANBEIGE-DECODE-KV-2026-12-19.md`): 22
  physical blocks looped ×2 => ~5.81GB active weights/token despite 3.72GB file;
  d0 q8_0/q8_0 15.21 t/s = 63.80 ms/tok, Q6_K matvec 50.89ms=94.8GB/s and
  Q8_0 matvec 10.45ms=94.4GB/s (at 94/102GB/s roofs) -> **d0 is memory-roof
  bound, no matvec headroom**. q8_0/q8_0 tg128: d16K 7.39 t/s (matvec 63.35ms
  at roof + native vec attention 63.92ms=49.4%, ~4x its 1.57GB single-read KV
  floor); d64K 1.75 t/s. q8_0/q5_1 falls back to whole-cache F16 conversion
  (93.45ms/tok) + slow F16 vec attention (410.57ms/tok) = 568.56ms/tok at16K;
  16K 1.68 t/s, 64K 0.38 t/s (4.4–4.6x slower). F16/F16 uses slow tile
  (4.09 t/s d16K).
- **iter28 grouped-vec decode attention probe — REJECTED at Tier 4**
  (`TUNING-EVIDENCE-iter28.md`, `TUNING-VERDICT-iter28.md`): default-off
  `GGML_CUDA_FA_GQA_VEC` + new `flash_attn_ext_vec_gqa<128,1,Q8_0,Q8_0,...>`
  (125 VGPR/56 SGPR, 0 spills/private, 23,808 B LDS, 3,214 instr, occupancy5;
  173rd object). Tier1 4720/4720 both gates; Tier2 Stage-0 passed via test-only
  `iter28_tag=1..5`: 16K **1.1557×**, 64K **1.7774×**, GQA4/GQA8/F16 controls
  ≤1% drift. Tier3 KLD passed exact control floor (dec4096 mean0/max0.000059
  byte-identical to null; prefill mean0; 12K PPL 43.2350 identical). Tier4
  d16K e2e paired **−1.16%** (7.30→7.21 t/s both directions negative); real
  decode trace new symbol attention **+5.39% slower** (67.14→70.76ms/tok),
  matvec unchanged, total kernel +3.28%. Stopped before d64K/d128K/prefill
  guard; no patch; worktree/branch deleted; diff `/tmp/opencode/iter28.diff`;
  raw runs `i28-*` and scratch `/tmp/opencode/iter28-tester/`.
  **Lesson: Stage-0 synthetic op pass is not sufficient for decode attention;
  real-model trace/e2e can reverse it.**
- **iter26/iter27 rejected at Stage-0:** Nanbeige D128 attention narrowed-vec
  widths/tile all 1.25–2.24× slower (`TUNING-EVIDENCE-iter26.md`); blanket
  Q6_K forced-MMQ at ub512 won gate/up 1.10× but lost down 0.88×
  (`TUNING-EVIDENCE-iter27.md`). Do not reopen without a new mechanism.
- **Attention/benchmark framing:** short-context ceiling is mostly matmul or
  decode weight bandwidth; long-context floor is attention + decode KV
  fallback. Nanbeige prefill attention has no obvious lever left (~66% FP16
  roof). Qwen4 long-context published numbers are strong (decode 23.74/23.21/
  22.83/21.99/20.41 t/s at d0/16K/32K/64K/128K; prefill 405.8/307.9/288.6/
  269.0/249.1 t/s).
- **Published Nanbeige quality** is high for its size (suite avg 50.67 vs
  ≤4B peers 20–39, Qwen3.5 9B 30.72, MiniCPM5 15B-A2.5B 39.19; Gemma E4B much
  lower) but architecture costs (looped dense x2, Q6_K) and lack of vision make
  it poor for the current catalogue.
- **Release:** published tag/ref `igpu-20261217` (`3bbb570ad9`, 9 patches)
  still contains rejected patch 8 and superseded sparse-prefill;
  `BENCHMARKS.md`/README headline rows remain that 9-patch record until
  `next-igpu-release` + owner-approved release work.

## Compaction block — next moves for a fresh context

1. **No active code tuning iteration.** Do not resume Nanbeige work; iterate28
   is closed and worktree removed. Do not startup PR #34900 work without owner.
2. **Model-catalogue bring-up is the next actionable track.** When the actual
   Muse Glimmer 1.5 GGUF + mmproj is present (currently absent; owner must
   supply/point to path), run bounded baseline measurements via the `tester`
   only and `bench/run.py`:
   - check file/quant/mmproj sizes and GTT base/peak at d0,16K,64K,128K;
     verify practical context ceiling; do not assume 1M fits;
   - `run.py b abs` pp2048 + tg128 at d0/16K/64K/128K (q8_0/q8_0 or chosen KV)
     with `gpu-first`; expect ~5 t/s decode / ~60–80 t/s prefill (dense30B),
     confirm before setting catalogue policy;
   - Gemma4-26B-A4B server `np1/np4/np8` scaling + GTT to size swarm width;
     remember time-sliced llama-swap (Glimmer/Gemma/Qwen4 cannot co-reside).
   - Catalogue deletion of Nanbeige/Groot model/config entries only after
     owner confirms; raw evidence/docs already retained.
3. **Cascade-3** only after official GGUF appears; bounded bring-up
   (`nemotron_h_moe` support) then decide vs Qwen4; no pre-work.
4. **Mistral5 Nano** streaming/mmap: do not pursue on this 22.35GiB GTT /
   30GiB RAM host; NVMe working set ~50GB and active ~3.6GB/token is an
   order too large.
5. **Release/upstream:** `next-igpu-release` remains open but stale
   `igpu-20261217`; PR #34900 open no mutations. All docs updates via
   `check_docs.py` and gated `commit`; no upstream PR/issue numbers in commit
   messages.
6. **Artifacts:** `bench/results/` key docs `NANBEIGE-DECODE-KV-2026-12-19.md`,
   `MODEL-ISA-AUDIT-2026-12-19.md`, `TUNING-PLAN/VERDICT/EVIDENCE-iter{26,27,28}`,
   `RDNA35-ISA-ROOFLINE-2026-12-18.md`, `ROOFLINE.md`; raw runs under
   `$BENCH_ROOT/results/runs/{phase2-*,phase3-*,iter26-*,diag-nanbeige-*,i27-*,i28-*}`.
   Tester scratch archives `/tmp/opencode/{diag-tester,iter26-tester,iter27-tester,iter28-tester}`
   and diffs `/tmp/opencode/iter2{6,7,8}.diff`.

## Trees

| tree | role |
|---|---|
| `/var/home/fine/gitclones/igpu-build` -> build in `/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` | current baseline source/build: upstream `c000059b` + 7 patches + CI workflow, branch `igpu-next` HEAD `98ab422e0`; dual Vulkan+HIP gfx1152 |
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
  trace including depth fill. For non-indexer decode use
  `trace_bins.py --marker k_bin_bcast --decode --steps 128` and the last 128
  complete intervals; `--no-bins` alone includes fill.
- Default-off runtime `if (gate)` branches can change hot-kernel codegen even
  when off; check VGPR/scratch/codegen on both gates; prefer compile-time
  selection. Off-path existing device object metadata/disassembly must be
  compared with controlled path remap; path/no_device_code string differences
  are not codegen.
- `_fq` + `LLAMA_IDX_K_RAW=1` are the current shipped HIP suite env (old
  published `cfg1215r5`/`igpu-20261217` record had the since-dropped sparse-quant
  gate; do not reuse it as gate-on evidence).
- Free chat models are for mechanical work only, never measurements or
  defect-finding reviews.
- `bench/run.py` is the only measurement entry point; `tester` subagent is the
  only GPU owner; no build/CPU-heavy jobs during an arm. Use section numbers
  only for ISA references and no verbatim text in history/docs.
- `run.py op --case` passes the same string as a regex to `test-backend-ops -p`
  and as a literal substring to row selection; brackets/dots in shape fields
  can make that impossible. For perf-test selection add/use a bracket-free
  unique printed tag (iter28 used removable `iter28_tag=1..5`) and verify one
  row before timing. `run.py op` perf cases need an eval sibling for `--test`.
- **Stage-0 single-op microbench is not sufficient for attention decode
  kernels:** iter28 passed 1.16×/1.78× on synthetic `FLASH_ATTN_EXT` yet was
  +5.39% slower in the actual model decode trace and −1.16% e2e. Always run
  same-binary real-model trace/tg128 e2e before accepting, and stop on trace
  regression.
- Tier-4 loop-free traps already relevant: `run.py p` refuses depth >16384
  without `--allow-deep-trace` (64K trace previously crashed host; do not pass
  casually); `run.py k/ppl` do not record sclk, sample sysfs separately;
  `run.py k` with `--ub 1` exercises decode `Q=1`; `run.py server` GTT life
  cycle needs `--gtt-trace`.
