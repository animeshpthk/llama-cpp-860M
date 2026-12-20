# Info sweep — strix/upstream Muse-Qwen-Gemma optimizations and profiling gaps (2026-12-20)

Status: **read-only reconnaissance; no GPU run, no source change, no external
comments/posts/PRs.** The purpose was to find high-value targets after iter31
left the active checklist empty, and to check whether our profiling method
has blind spots. Sources checked:
- Upstream `ggml-org/llama.cpp` fetched from baseline `075e6c75d9` to
  `cd2112da8` (+22 commits, Dec 19–20); PR/issue search for gemma/gemma4,
  qwen/qwen3/qwen4, muse/glimmer, dflash, RDNA3.5/gfx1151/gfx1152, HIP.
- `halo-box/strix-llama.cpp` fetched from `87a536be` (Dec 12) to `0d74e79f`
  (Dec 16, 960 commits); README carry-list and individual commits inspected.
- Local evidence: `DECODE-BUDGET-2026-12-14.md`,
  `TUNING-EVIDENCE-iter14-step0.md`, `IGPU-REBASE-2026-12-17.md`,
  `MUSE-DFLASH-PIPELINE-2026-12-20.md`, `MUSE-ISA-2026-12-19.md`,
  `MODEL-ISA-AUDIT-2026-12-19.md`, `GEMMA4-PREFILL-PROFILE-2026-12-16.md`,
  `GEMMA4-Q4_0-MMQ-UB-2026-12-17.md`, `CAPACITY-ROLES-2026-12-19.md`.

## Top high-value findings

### 1. Qwen4 RDNA3.5 decode: fixed-grid Q8_0 short-row matvec + small-weight L2 prefetch (strix, measured +7.9%)

Strix PR/merge `1bbb0aa4922d82c71935de2a2cae79b6260adc85` (PR #347,
2026-12-05) combines two commits that are **not in our baseline**:
- `e59e505d24e3bfcf8bf6cd0cd88f1191a600af63` — side-stream prefetch of small
  decode weights into the last-level cache while the main stream runs small
  ops between large expert reads. Enabled by
  `ggml_backend_cuda_set_weight_prefetch` for `LLM_ARCH_QWEN4EXP` on RDNA3.5,
  when no matmul has >4 columns; read-only; joins main stream at graph chunk
  cuts. Commit reports **Qwen4-35B-A3B gfx1151 `tg128` 50.4 → 54.4 t/s
  (+7.9 %)**.
- `cf73b18e20226980e4643611041e5a988249e690` + review
  `2058da6f7492807d33052ebd7abef369729aa820` — fixed-grid RDNA3.5 Q8_0 matvec
  for many short rows (single-column Q8_0, K<=512, >=4096 rows; the qwen4exp
  hyper-connection projection 8192×256). Four blocks/CU loop over rows,
  quantize activation once, prefetch next weights; same per-row loads/dot/
  reduction as `mul_mat_vec_q_fq<Q8_0>`, bit-identical (`MUL_MAT_EXACT_BATCH`
  cases).
- `28caec6484b312a96eb876beacdb34c52dc05b87` hardens prefetch alignment/stride/
  graph-cut/batch guards.

Why it matters here: Qwen4 is the technical specialist; its HIP decode is
still MMVQ-dominated (old 16K trace: 82.5 % MMVQ time, 2204 kernels/token;
quantize launch path since cut by our `_fq` patch but no grouped/fixed-grid
scheduling yet). Our baseline contains strix `mul_mat_vec_q_fq` port but
**not** these prefetch/fixed-grid pieces. Exactness is clean by construction
(reads only / same row math), standard KLD/PPL control still required.
Caveat: strix measured on Qwen4-35B-A3B Q4_K_XL-class build; our shipped
Qwen4 is UD-IQ4_XS. Architecture and 8192×256 hyper-connection shape match;
must A/B on our quant and depths 0/16K/64K + prefill guard.

### 2. Qwen4 PLE host path is a real profiling blind spot and a likely high target

Our baseline `src/models/qwen4exp.cpp` (`llm_graph_input_qwen4exp_ple`) hashes
PLE n-grams on the host, calls `llama_prefetch_rows(ple, idx, n)` synchronously
(which on Linux issues per-row `madvise(MADV_WILLNEED)`), and executes the PLE
`ggml_get_rows` on CPU because `QwenChat` sets `-ot
per_layer_token_embd=CPU` with `-lm mmap -lzm on`. The table is **20.27 GiB
Q8_0** (`[128, 160003584]`, see `DECODE-BUDGET-2026-12-14.md`).

Strix has a whole host-PLE optimization series we never ported:
- async ring worker gathers rows one ubatch ahead (`LLAMA_PLE_ASYNC`,
  `prefetch_begin`/`prefetch_end`; source comments report **100–130 ms per
  2048-token ubatch warm, 550+ ms cold** with GPU idle);
- multithreaded host gather (up to 32 threads) with per-phase page-read queue;
- `LLAMA_PLE_ADVISE=2` adaptive sample with `mincore()` skips per-row madvise
  when table is warm (`fd9dde00`); `LLAMA_PLE_STATS` counters;
- `LLAMA_PLE_HOST_THREADS` tuning.

Independent upstream PR **#33976** (open, `qwen4exp: cache hot PLE rows in RAM
and upload dequantized embeddings`, https://github.com/ggml-org/llama.cpp/pull/33976)
reports on Windows RTX 4070 Qwen4 Q3_K_XL lazy PLE: prompt **13.2→17.4 t/s**,
generation **20.5→23.5 t/s (+14.6 %)**, identical 64-token greedy output,
with a 4-way 36 MiB hot-row cache + direct F32 upload and
`LLAMA_QWEN4_PLE_CACHE=0` fallback.

**Our profiling has not measured this host cost.** GPU kernel traces cannot
see CPU PLE gather/prefetch/graph-split or H2D copies: `DECODE-BUDGET` §engram
already notes no kernel name contains `per_layer`/`ple`/`engram`, and the
earlier 1.9 ms/token attribution was corrected to QSA indexer kernels. A
direct host-side measurement is missing before deciding which mechanism to
port.

### 3. Muse adaptive draft length: direct prior art exists in strix (already queued)

Strix already implements `--spec-draft-adaptive` (`common/speculative.cpp`
`adaptive_n_draft`, `common/arg.cpp`): per-sequence acceptance EMA with
censoring/probe-up on full accept, applied to DFlash/DSpark/MTP; README says
it sizes each draft from measured acceptance and speeds up MTP and DFlash.
Upstream feature request #34109 is the same policy family. Our iter30 deep
d64K corpus acceptance was **39/321 = 12.15 %** (mean 2.70) with steady draft
block **10.9 %** of generation and target verify 87.2 %; shallow chat
acceptance is ~43.5 % and must not regress. This is now a concrete high-value
long-context port/validation item (`muse-adaptive-draft-length`), not just a
policy idea.

## Other relevant strix/upstream findings (medium/watch)

- **Strix generic decode fusions** (Qwen3-Coder-30B-A3B gfx1151 measurements;
  not yet verified on Qwen4/Gemma graph op patterns): fused router+top-k
  (`f58716c3`, 13.69→13.49 ms/token), FFN norm folded into router
  (`49dee505`), grouped Q/K/V + in-kernel activation quant
  (`2f2b6012`, 1026→858 kernels/token, 68.1→70.3 t/s), attention norm folded
  into grouped matvec (`49a847a3`), Q/K norm+RoPE pair (`527295ae`,
  `b366804f`), residual ADD fused into MoE weighted reduction (`aa3db0dd`),
  K-quant decode matvec in-kernel quant (`3e9ca9a8`, 702→581 kernels/token;
  `f32e9f43` caps long-K rows >2048 back to separate quantize). Q/K/V grouping
  and router/MoE fusions could stack on top of Qwen4 decode prefetch; scope at
  one mechanism per iteration after checking Qwen4 graph eligibility.
- **Strix UMA input ring** (`f7ed913a`, `f6cf19d0`, merge `cced2473`): fork
  carries `n_copies_uma` scheduler ring and trusts driver integrated flag;
  our upstream base has `pipeline_parallel` ring only for `n_devices()>1` and
  HIP forces `integrated=false`, so this needs a larger port; strix cites 357
  per-input stream-sync copies per 4-token verify step on Qwen3.8-Flash-Next.
  Potential cross-model speculative/verify target but not a small port.
- **Strix G2/G6 routed MoE WMMA kernels** (`1b268381`, `99b9c8f5`,
  `6f4171b4`, `749e6f41`): target K=768 Qwen3-Coder-30B shaped experts
  (Q4_K/Q6_K); our active Gemma26B/Qwen4 expert geometries and types differ
  (Qwen4 IQ4_XS; Gemma Q4_0). Not a direct port; only check compact
  `MUL_MAT_ID` shapes if a Qwen4 prefill trace shows MoE tile inefficiency.
- **Strix `--spec-prefill`**: approximate prompt token dropping/skipping; not
  exact under current AGENTS policy; do not adopt without explicit owner
  quality-trade decision.
- **Gemma D256 WMMA config tuning — upstream PR #31746** (open draft):
  retunes D256 MMA for RDNA3/3.5 (`ncols2` 2/4, K/V block 64→32, barriers),
  reports gfx1100 op geomean **0.755×/0.836×/0.783×** (faster) for GQA2/4/6 and
  fixes 558 spills → 0, but changes accumulation order and reports nonzero KLD
  vs master (Gemma3 ~0.00229). Under our same-binary control-floor policy it
  is not adoptable as-is; needs exactness analysis/bit-exact variant before a
  GPU run. Add as prior art to `wmma-d256-spill-probe`, not high.
- **Gemma SWA decode q8_0 vec:** our Phase-2 trace shows Gemma26B SWA D256
  flash is 15.8 % d0 / ~7.4 % d16k whole trace, but E4B/26B decode SWA share
  and q8_0 vs F16 vec comparison remain unmeasured (`MODEL-ISA-AUDIT` §Gemma
  candidate 3). Upstream #30792 is asymmetric F16-K/Q8_0-V tile support, not
  our q8_0/q8_0 SWA path. Profile before any code; likely medium.
- **Gemma deep D512 full attention** remains the dominant deep prefill term
  (52.3 % timed d16K in 26B trace; E4B profile 73.8 % at 128K), already closed
  for config/WMMA/tile route; no new upstream/strix lever found. Deep Gemma
  prefill was also +23 % faster on Vulkan than HIP in the 12/17 matrix, but
  Vulkan is not the active config and needs fresh paired confirmation.
- **Upstream #35226** (`eb5ae1050`, merged Dec 20) fixes DFlash feature device
  check for tensor-split multi-GPU; not our single-device path (our iter30
  log showed `DFlash target features via device buffer`). No action.
- **Upstream #35055** (`7e9975545`, merged Dec 20) mtmd embedding transfer to
  `llama_batch_ext` is a broad vision/API refactor, no measured perf claim;
  watch on next rebase, not a speed target.
- **Upstream #34997** RDNA3.5 4-warp few-row MMVQ: Qwen4 Q8_0 decode
  41.08→41.63 t/s (+1.3 %), Qwen3/Llama unchanged; below high bar and Q8_0
  only; not our IQ4_XS MoE path. Watch.
- **Upstream #35041** GQA6→8 padding at ≥32K: relevant to Qwen3.8/Nanbeige
  GQA6 (removed), not Muse GQA16/Gemma/Qwen4; skip.
- **Upstream #34629** maskless non-GQA MMA FA: already covered by prior
  iter26 style; our active models GQA; skip.
- **Upstream #33411** mmq-few CDNA port / #34997 etc: mostly other RDNA/CUDA
  shapes, no direct active-model high win.
- **New upstream commits Dec 19–20** beyond baseline are OpenCL/Vulkan/Metal/
  CUDA upcast/mtmd/DFlash-device-check changes; none targets our HIP active
  models except #35226 (multi-device) and #35055 (vision refactor).

## Profiling-method gaps to address

1. **Host-side / non-kernel time is invisible in `run.py p` traces.** Kernel
   sums miss CPU PLE gather/prefetch/graph-split, H2D input copies, and
   scheduler gaps; `DECODE-BUDGET` shows a wall–kernel gap and Qwen4 PLE has no
   named kernel. This masks exactly the mechanism behind findings 1–2. Use
   host-side timers/`perf`/`rocprofv3 --sys-trace` or a temporary default-off
   probe with phase timers; reconcile wall vs kernel sum and scheduler splits
   (`GGML_SCHED_DEBUG=2`).
2. **Server async brackets:** iter30 showed raw `srv_prompt_feat_ms` absorbed
   pending target prefill; do not attribute host/fusion cost from raw brackets.
   Use source-timestamp reconciliation and request-level wall plus slot/sampler
   timing.
3. **Short-op clock control:** `run.py op` summary `.sclk` is empty; iter31
   showed variable 600–2465 MHz across short ~1–2 s ops requiring external
   sysfs polling. Add in-band sampling/longer repeats for high-bar op probes
   (or use full-model paired A/B with clocks).
4. **Serving workloads:** current Gemma 4×128K decode is warm-cache; uncached
   concurrent prefill, slot restore, image/video and host sampler/checkpoint
   costs are not in `llama-bench`. Pending `llamaswap-timeslice-smoke` /
   `muse-image-384k-smoke` / `qwen-config-smoke` cover capacity smoke, not
   performance; profile real server requests before optimizing host/server
   paths.
5. **Vulkan visibility/backend:** Gemma deep prefill VK > HIP in the Dec 17
   matrix (dated), while HIP is our active path for Qwen/Muse; `GGML_VK_PERF_LOGGER`
   exists but per-op timing is coarser than HIP rocprof. Keep as comparison
   check, not primary gap.

## Recommended next high targets

1. **`qwen4-decode-smallweight-prefetch`** (high): port strix
   `e59e505d`/`28caec64` side-stream small-weight prefetch for Qwen4 decode;
   measured +7.9 % `tg128` on gfx1151 Qwen4-35B-A3B; validate on our IQ4_XS
   with paired 0/16K/64K decode + prefill/KLD guards.
2. **`qwen4-ple-host-profile`** (high): instrument/measure host-side PLE
   gather, prefetch/madvise, CPU get_rows, upload and graph splits on current
   Qwen4 config; then evaluate upstream #33976 hot-row cache/direct-F32 upload
   and/or strix async PLE ring (`LLAMA_PLE_ADVISE`, worker prefetch). This is
   the highest-value missed profiling target and could lift both prefill and
   decode.
3. **`muse-adaptive-draft-length`** (promote high): port/validate strix
   `--spec-draft-adaptive` EMA controller for Muse DFlash2; deep low
   acceptance makes draft work a real long-context target; hold shallow
   acceptance/speed and exact greedy/KLD gates.
4. Then medium: `qwen4-shortrow-q8-matvec` (fixed-grid Q8_0 short row, bit
   exact), strix grouped decode/MoE fusion eligibility sweep, Gemma SWA decode
   q8_0 vec profile, D256 WMMA PR #31746 exactness check, pending serving
   smokes.

No GPU process or source probe was started by this sweep.
