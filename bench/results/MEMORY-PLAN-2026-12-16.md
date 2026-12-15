# MEMORY-PLAN 2026-12-16 — CHECKLIST §5 memory / capacity

Status: plan only. No code, no build, no GPU. Target tree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual` (branch
`tools/kld-stream` at `fca76e14b`, baseline `iter16-a1b` `89504443d`; build/bin
at tip), stock `../llama-upstream-dual` `330962f16d`, strix `../llama-strix`.
Model Qwen4-35B-A3B UD-IQ4_XS, q8_0 KV, Radeon 860M gfx1152, 24,000,000,000 B
sysfs GTT total, `gpu-first`, `MemoryMax=27G` guard. Baseline evidence numbers
used below are from `MMPROJ-PROBE-2026-12-14.md` (8K log),
`LLAMA-SWAP-LONGCTX-2026-12-15.md` (long-context totals) and
`LLAMA-SWAP-FIT-2026-12-15.md`; no full 128K decomposition exists yet.

## Target

**Execute measure-first; two patch candidates and one fallback.**

Why this is the largest remaining capacity target (numbers, not opinion):

- QwenChat 128K control (`-c 131072 -ub 512`, q8_0 KV, `--cache-ram 1024`,
  `-ot per_layer_token_embd=CPU`): peak GTT **21,415.02 MiB**, headroom
  **1,473.16 MiB**; QwenAgentLong `-c 225280`: headroom **174.31 MiB** at
  111 MB desktop baseline and **3.70 MiB** at a 366 MB baseline. Any ≥100 MiB
  returned to the idle pool is a context/slot or multimodal-load margin.
- Known resident items (8K `-lv 4` probe, `MMPROJ-PROBE-2026-12-14.md:130-144`):
  ROCm0 model **18,655.56 MiB**, CPU_Mapped model **20,752.42 MiB** (lazy
  file-backed engram mmap, not GTT), KV **160.00 + 40.00 MiB**, recurrent RS
  **63.09 MiB**, main compute buffer **509.95 MiB**, mmproj ROCm0 compute
  **248.10 MiB** + CPU **24.93 MiB**, mmproj weights **860.98 MiB**.
- Full F16 QSA fallback mask on HIP is `[n_kv, n_tokens] × 2 B`:
  **128.0 MiB = 134.2 MB** at 128K `-ub 512` (16.0 MiB at 16K, 64.0 MiB at
  64K), allocated as a normal graph tensor per QSA layer. Whether the peak
  holds one reused buffer or several is the exact measurement D1/D2 answers;
  do not assume either (A1 retraction).
- Legacy HIP pool holds up to 256 freed buffers with no timer/clear until
  context destruction or allocation-failure flush; its retained bytes are
  unmeasured.

Ranked first candidates (separate diagnostics from patch candidates):

| rank | item | kind | expected flag-size saving | rule-11 / gate status |
|---:|---|---|---|---|
| 0 | **D1/D2 128K breakdown + D4 pool retention** | diagnostic, no patch | n/a (decides mask resident/reused and unaccounted pool MiB) | n/a |
| 1 | **mmproj compute buffer release/re-reserve** | patch candidate A | **248.10 MiB ROCm0** idle (+24.93 MiB CPU, not GTT) | ≥100 MiB and bit-exact yes; literal “strictly removes work” is **not** met (next encode re-reserves) → pre-registered capacity exception/owner confirmation; no hot-path regression |
| 2 | **HIP kv_rows on RDNA3/4: adopt PR #33992 + existing QSA row lists** | patch candidate B | **~105.5 MiB** mask + ~4.0 MiB compacted-index pool scratch at 128K (row-list mask 18.0 + list 4.5 = 22.5 MiB vs 128 MiB); **<100 MiB at 64K** (~41.5+4), +6.5 MiB worse at 16K | **not** bit-exact (kernel/sum order); does not meet rule 11 as written; adopt open PR as arm, normal KLD + speed/quality gate |
| 3 | **fuse QSA mask→sparse indices (avoid full mask allocation)** | patch candidate C, fallback | **128.0 MiB** mask + ~4.0 MiB KV_max at 128K; ~64+4 at 64K; ~16+4 at 16K | could meet rule 11 (bit-exact if indices/order identical, removes mask write + mask→index compaction, ≥100 MiB at 128K); highest code/rebase risk |

The pool-retention item is a diagnostic now; if the default-vs-`POOL_DEBUG` GTT
contrast shows ≥100 MiB retained idle, it becomes a follow-up patch decision
only after this plan's evidence.

## Prior art

Checked 2026-12-16 via GitHub (planner shell was denied; pages/diffs fetched
directly), the worktree source, and `halo-box/strix-llama.cpp` README/commits.
`#<n>` is used in this document only, never in commit messages.

| # | source | mechanism / measured | decision for us |
|---|---|---|---|
| 1 | **PR #33992** open, pepijndevos, commit `4fa283ed4b45988f403b0d5b5045a012b41f27de`: https://github.com/ggml-org/llama.cpp/pull/33992 (2 files, +81/−55: `fattn-mma-f16.cuh`, `fattn.cu`) | Adds compile-time `use_kv_rows` to MMA `flash_attn_ext_f16`, enables `kv_rows` on `amd_wmma_available`/RDNA3/4 head ≤256, keeps dense path VGPR-identical; adds softcap guard. Author measured gfx1102 dense prefill 0 % regression; gfx1201 R9700 multi-seq FA 26.3→7.8 ms/ub; comment (gfx1201, Qwen4-35B-A3B UD-Q4_K_XL, 192K unified q8_0 + mmproj, MTP): prefill 11.5K **−14.9 %**, 47.9K **+16.7 %**, 97K **+36.1 %**, 146.7K **+54.7 %**; decode 100→94 t/s at 11.5K, 71.7→87.1 at 97K, 47.5→83.5 at 146.7K; peak VRAM **−760 MiB**. | **Adopt as an arm; do not write a competing implementation.** Our base already contains merged #33007 (`qsa_top_k_rows`, `sel_rows`, `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS`) and #32520; #33992 is the missing HIP dispatch/kernel half. Cherry-pick as arm, add default-off local env gate, verify conflicts and dense path. |
| 2 | **PR #33007** merged `d521ac5`, Dec 10: https://github.com/ggml-org/llama.cpp/pull/33007 (and #32520 merged Dec 1; #29510 merged) | QSA selection through K/V row lists: `ggml_internal_top_k_rows` CPU/CUDA, grouped prompt lists (`n_group=8`) / decode lists (`n_group=1`), probed with `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS`. Notes Qwen4 PPL shift is ordinary summation-order sensitivity; **HIP keeps mask path because `kv_rows` attention is NVIDIA-only**; measured RTX PRO 6000 FA 1330→855 ms at 65K. | Already in base. Its `sel_group`/`qsa_top_k_rows` path becomes active on HIP only when #33992 makes the probe pass. KLD gate is still our strict control-floor gate. |
| 3 | **Issue #32181** open: https://github.com/ggml-org/llama.cpp/issues/32181 ; **PR #31746** draft: https://github.com/ggml-org/llama.cpp/pull/31746 | Unified-cache QSA slowdown; #31746 comment confirms “No kernel outside NVIDIA turing-MMA reads the rows form (`ggml_cuda_get_best_fattn_kernel` returns NONE on every AMD arch)” and on APU scheduler silently places rows attention on CPU (~3× decode loss, gfx1151 measured 25 splits / 11.0 vs 32.5 t/s). | Confirms our source read at `fattn.cu:1024-1027`: the probe fails because no AMD kernel, not because a shape is wrong. #31746 is a different D=256 tile tuning; not our target. |
| 4 | **PR #32731** closed Dec 1: https://github.com/ggml-org/llama.cpp/pull/32731 | Fuses `TOP_K_MASK → FLASH_ATTN_EXT` on CUDA, builds sorted sparse indices from inputs, passes per-query mask through `KV_rows_ptr`; 1.00–2.24× decode subgraph at 64K–128K; author closed after #33007 author said #33007 is the similar idea to take forward. | Prior art for fuse-mask→indices alternative C; **do not port closed CUDA fusion as-is**; if C is needed, prefer bit-exact row-list/index input on our sparse tile path with tests, or wait for upstream. |
| 5 | **PR #28320** draft: https://github.com/ggml-org/llama.cpp/pull/28320 | `llama_sched_release(ctx)` frees scheduler/gallocr buffers and sets re-reserve; server borrows idle compute buffers for GPU mmproj weights; V100 Qwen3.8-27B prompt eval 20–22 s (CPU encode) → 3.6–3.8 s; released 2401 MiB FA scratch + 632 MiB activations; `mtmd_init_from_file` 1.5 s. | Pattern for release/re-reserve (`ggml_gallocr` buffer free + reserve) to adapt to `mtmd_backends`; not a competing PR and not our exact feature (it releases llama context, not mtmd compute buffer). |
| 6 | **PR #28346** draft: https://github.com/ggml-org/llama.cpp/pull/28346 ; issue #23422: https://github.com/ggml-org/llama.cpp/pull/23422 | #28346 swaps mmproj/draft weights and only lazily allocates the audio compute buffer; #23422 shows `--fit` does not model the mmproj compute buffer and gallocr reserve can fail under pressure. | Confirms no upstream merged release path for the mtmd compute buffer; no exact implementation to port. |
| 7 | `halo-box/strix-llama.cpp` README/commits + issue/PR search (checked 2026-12-16) | Carry-list covers HIP MMQ/MMVQ, GDN, MoE fusion, WMMA D256 prefill, Vulkan RDNA3.5; no RDNA3/4 `kv_rows` FA or mtmd compute-buffer release item found; UMA input-ring scheduler delta is unrelated. | No adoptable implementation; #33992 remains the prior art for B. |
| 8 | Merged history / local source | `GGML_HIP_NO_VMM` is ON by default (`ggml/CMakeLists.txt:219`, `ggml-hip/CMakeLists.txt:100-101`, `common.cuh:284-286`); pool legacy at `ggml-cuda.cu:533-664`, debug pool at `:831-856`, env at `:191`. Upstream issues #26738 (pool flush/graph UAF) and #32105 (VMM HIP hang) are driver/pool context; no adoptable idle-clear patch. | Pool retention is diagnostic first; no kernel patch in this plan. |

## Change

### Diagnostic deliverables (no kernel/source patch)

- **D0 — small generic harness addition.** Add a reusable `GttSampler` in
  `bench/run.py` (stdlib thread, 0.1 s default, reads
  `/sys/class/drm/card0/device/mem_info_gtt_used` and total; timestamped
  samples), `--gtt-trace` on `run.py b` and `run.py server` (write
  `gtt-trace-<shape>.json`, record peak/plateau in the summary note) and
  `--hold-s N` on `server` (sleep N s after health for the post-load plateau,
  and again before shutdown for the post-request idle plateau). Import
  `GttSampler` into `bench/mmproj.py` and add `--gtt-trace` there (0.1 s
  samples; the post-encode window is the ~1.4 s image-embedding decode, so no
  hold option is needed for the CLI). This is one named harness feature, not
  a throwaway script; lint with `uvx ruff`. Sysfs is ground truth; never use
  `hipMemGetInfo` for headroom.
- **D1 — 128K load-only decomposition.** Through `run.py server` at
  `--ctx 131072 --np 1 --pp 2048 --tg 16 --reps 1` (defaults are the profile
  flags: `-fa on`, `-ngl 999`, `-t 7`, `-lm mmap`, `-lzm on`,
  `-ot per_layer_token_embd=CPU`, `-ctk/-ctv q8_0`, `--device ROCm0`). Server
  logs at INFO give model buffer(s), KV buffers, RS buffer and
  `sched_reserve ROCm0 compute buffer size`; GTT trace gives baseline,
  post-load plateau, request peak and post-request idle plateau. Record the
  desktop baseline (subtract it) and the exact binary sha.
- **D2 — full 128K prompt fill.** One `run.py server --ctx 131072 --np 1
  --pp 125500 --tg 8 --reps 1 --gtt-trace --hold-s 10` run (≈8–10 min; expected
  ~455 s prefill at 276 t/s plus load). Gives the peak GTT and whether the
  full-cache mask/f16 scratch is live at 128K; log prompt_n and peak time.
  Schedule only at the start of the 09:30 block, never near a block end.
- **D3 — mmproj peak/plateau.** `bench/mmproj.py` with fixed image
  `img1024.png`, `--dev ROCm0 --ctx 8192 --n 8 --ub 512`, `--gtt-trace`,
  `--warmup-images 1` for hot second-image timing and the post-encode window.
  Arms: default and `--env GGML_CUDA_POOL_DEBUG=1`; parse
  `mtmd_context: ROCm0 compute buffer size` (248.10 MiB) and CPU (24.93 MiB).
- **D4 — HIP pool retention.** Same D1/D2/D3 shapes with
  `--env GGML_CUDA_POOL_DEBUG=1` vs default. `GGML_CUDA_POOL_DEBUG=1` is a
  pool implementation switch (exact-size allocations, free on release), not a
  logger; the GTT plateau/peak delta between the paired arms isolates legacy
  `ggml_cuda_pool_leg` retention (up to 256 cached buffers). Compare sysfs GTT
  against the server-logged buffers (model+KV+RS+compute) to split pool
  retention from allocator look-ahead/desktop.

### Patch candidate A — mmproj compute buffer release/re-reserve

- **Files:** `tools/mtmd/mtmd-subcontext.h` (`mtmd_backends::release_compute()`),
  `tools/mtmd/mtmd-subcontext.cpp` (release after synchronized encode/readback;
  set `last_graph_sig = 0`; reconstruct/reserve via existing
  `alloc_graph` → `ggml_backend_sched_reserve`),
  `ggml/include/ggml-alloc.h` + `ggml/src/ggml-alloc.c` (add
  `ggml_gallocr_free_buffers()` freeing each `galloc->buffers[i]` once,
  setting NULL, keeping tallocrs/hash/node plans so `reserve_n` reallocates),
  `ggml/include/ggml-backend.h` + `ggml/src/ggml-backend.cpp` (add
  `ggml_backend_sched_free_compute_buffers(sched)` calling it after synchronize;
  optional; or recreate the scheduler in `mtmd_backends` using stored
  device/max_nodes/callbacks). Call site at the end of
  `mtmd_subcontext::encode` after `ggml_backend_tensor_get` output copy
  (`mtmd-subcontext.cpp:1055-1114`, output readback ~`:3128-3152`).
- **Gate / default-off:** `MTMD_RELEASE_COMPUTE=1` enables release after each
  encode; unset/0 keeps today's graph, buffer lifetime and timings exactly.
  No model/layer/shape constants; applies to any mtmd modality using the
  shared scheduler.
- **Correctness/bit-exactness:** graph, weights, arithmetic and output copy are
  unchanged; only the scheduler's compute buffer is freed after the graph is
  synchronized and read back. On next encode `alloc_graph` re-reserves from the
  same graph; required proof is byte-identical `MTMD_DEBUG_EMBEDDINGS` output and
  exact greedy tokens off vs on. Text path is untouched (KLD control floor).
- **Cost/risk:** next image pays re-reserve (graph reserve + device allocation);
  measure hot `--warmup-images 1` encode and `total_ms`; do not release inside
  nested multi-stage encodes if it multiplies overhead (release only at
  top-level public encode if reviewer finds nested calls; Qwen3VL is one
  encode).

### Patch candidate B — adopt PR #33992 (HIP kv_rows on RDNA3/4)

- **Prior-art decision:** test `4fa283ed4b45988f403b0d5b5045a012b41f27de` as an
  arm; do not implement a homegrown HIP kv_rows. Local default-off gate
  `GGML_HIP_KV_ROWS=1` (if accepted locally, add the default-off env check in
  `fattn.cu`'s `rdna_ok` branch so unset = today's exact behavior); for the
  un-gated PR measurement use `LLAMA_KV_ROWS_DISABLE=1` as the off arm and
  leave it **unset** on the on arm. **Trap:** `llama-context.cpp:410-418`
  tests the pointer with `!getenv("LLAMA_KV_ROWS_DISABLE")`, so `=0` still
  disables kv_rows; never use `=0` for the on arm (unset, or the local
  `GGML_HIP_KV_ROWS=1` gate).
- **Files:** PR's `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_get_best_fattn_kernel`
  kv_rows branch: allow `amd_wmma_available && Q->ne[0] <= 256`;
  `llama-context.cpp` gate if local default-off added) and
  `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (`use_kv_rows` template, `KV_indirection`,
  `GGML_CUDA_ASSUME(indices)`, dispatch helper, softcap guard). Our tree
  already has `src/models/qwen4exp.cpp:843-848,946-977,1116-1136` row-list
  building and `fattn.cu:1024-1040` NVIDIA-only block; current HIP failures
  are exactly this block (log in iter13/TUNING-EVIDENCE-iter13.md:231-233).
- **Mechanism after adoption:** probe passes → `fused_kv_rows=true` →
  `sel_group`=8 prompt / 1 decode → `qsa_top_k_rows` produces I32 row list
  (`n_res = n_group*PAD(n_sel,256)` = 18,432 prompt, n_sel=2,051 from Qwen4
  kpool 4) and F16 row-list mask `[n_res, n_tokens]` instead of full
  `[n_kv, n_tokens]` `ggml_top_k_mask`; flash attention takes MMA kv_rows path
  and `flash_attn_mask_to_sparse_indices`/`KV_max` compaction is skipped.
- **Off-path identity:** `GGML_HIP_KV_ROWS=0`/unset keeps the NVIDIA-only
  condition and mask path exactly; reviewer checks dense/non-kv_rows kernel
  instantiation is unchanged (`use_kv_rows=false` `NO_DEVICE_CODE` outside
  `AMD_WMMA_AVAILABLE`, per PR).

### Patch candidate C — fuse mask→sparse indices (fallback only)

- If B fails on quality/speed, the bit-exact capacity alternative is to make
  the QSA selection emit the sorted sparse index list directly (new internal
  op or extension of `ggml_internal_top_k_rows`) and let the HIP sparse tile
  consume precomputed indices instead of materializing the full F16 mask and
  compacting it (`fattn.cu:309-355`, `fattn-common.cuh:822-835`). Files:
  `src/models/qwen4exp.cpp`, `ggml/src/ggml.c`/internal ops, `ggml-cuda/top-k-mask.cu`
  or new internal op, `ggml-cuda/fattn-common.cuh`, `fattn.cu`, tests. Gate
  `GGML_HIP_QSA_INDICES=1` default off. Requires exact index order equivalence
  (ascending cell order) and `n_kv_max` padding to keep tile arithmetic
  bit-identical; do not attempt until D1/D2 confirms mask residency and B
  is rejected. Prior art #32731 was closed and not adopted; keep it as design
  reference only.

### Worktrees, branches and loop roles

- All source work in `$BENCH_SRC/llama-fork-dual` on branches based on
  `fca76e14b` (keeps the tool-only streaming log-softmax commit; production diff
  judged separately from `89504443d`):
  `iter19-mem-mmproj-release` (A), `iter19-mem-pr33992-kvrows` (B),
  `iter19-mem-mask-indices` (C only if re-ranked). Never commit on `main`;
  no builds while a measurement runs.
- Harness D0: named branch/commit in the bench repo (`bench/run.py`,
  `bench/mmproj.py`), linted `uvx ruff check bench && uvx ruff format bench`;
  prior harness commits are on `main` — implementer/reviewer decide branch vs
  main per repo convention, tester runs only committed tip.
- **Implementer** (default model required for HIP kernel work): build canonical
  dual-backend (`bench/build_igpu.sh`, report exact commands and rc), run
  correctness `bench/run.py op ... --test --dev ROCm0`, produce diff + binary
  path; no GPU benchmarking, no interpretation. **Reviewer** fresh context
  read-only: check plan match, generic (no Qwen4 shapes), off-path identity,
  KLD/numerical risk, tests; write `bench/results/MEMORY-VERDICT-iter19-*.md`
  (or TUNING-VERDICT-iter19-*). **Tester** sole GPU owner: run exactly the
  approved matrix through `bench/run.py`/`bench/mmproj.py`, verify `gpu-first`
  and empty `pgrep`, never `BENCH_ALLOW_BUSY`, return raw commands/logs/summary/
  GTT JSON; no analysis/verdict. Planner interprets and updates docs only
  after accept. No upstream PRs/issues/comments/pushes this iteration.

## Expected gain

Arithmetic from source and existing profile (all GTT MiB unless noted):

- **A mmproj release:** idle post-encode ROCm0 compute buffer **248.10 MiB**
  freed (plus **24.93 MiB** CPU host, not GTT). At 128K QwenChat headroom
  1,473.16 MiB this is ~16.8 % of headroom; it also removes the 248.10 MiB
  warmup allocation failure observed under llama-swap (`LLAMA-SWAP-HIP-2026-12-15.md:82`).
  Speed cost is only the next encode's reserve/allocation; measure hot encode
  and total rather than projecting.
- **B PR #33992 + row lists:** at 128K/ub512, full mask
  `131072×512×2 = 134,217,728 B = 128.0 MiB`; row-list path has
  `n_res=8×PAD(2051,256)=18,432`, F16 `sel` `18,432×512×2 = 18.0 MiB` and I32
  `sel_rows` `18,432×64×4 = 4.5 MiB` ⇒ **22.5 MiB** (saving **105.5 MiB** if
  one buffer is reused across QSA layers; multiply by live-layer count only if
  D1/D2 shows otherwise). Also replaces the sparse tile's `KV_max` pool
  allocation ~`2051×512×4 = 4.0 MiB` + compaction kernel (`mask_to_sparse_indices`
  2.2–3.1 ms/ub in PP2048-0-16K-PROFILE), so ~**109.5 MiB** potential at 128K.
  At 64K saving is **~41.5 + 4 MiB** (below rule-11 100 MB); at 16K row mask
  is **6.5 MiB larger** than the 16 MiB full mask (so do not claim capacity
  there; prefill speed may also regress; PR comments show −14.9 % at 11.5K,
  +16.7 % at 47.9K, +36 % at 97K, +55 % at 146.7K on gfx1201 — only our
  measurement counts). Also avoids the full mask write/scan (`top_k_mask`
  + compaction) and reads K/V through MMA `kv_rows`.
- **C fuse mask→indices:** removes **128.0 MiB** mask and **~4.0 MiB**
  `KV_max` allocation at 128K; removes mask write + compaction work; speed
  effect expected small (~0.13–0.18 %/ub from 2.2–3.1 ms/ub of 1,720 ms), so
  capacity/rule-11 is the claim, not speed.
- **D4 pool:** unknown until measured; report exact delta default vs
  `POOL_DEBUG=1` (and cannot be assumed ≤ or ≥ sampler noise; use 0.1 s
  sampling and plateau medians).

## Test matrix

All commands via `bench/run.py`/`bench/mmproj.py`; tester only; verify
`tuned-adm active` = `gpu-first`, `/sys/firmware/acpi_profile` = `performance`,
no llama/rocprof process, never set `BENCH_ALLOW_BUSY`. Pin `-r 5` for e2e
bars, `-ub 512` (never PPL `-ub 2048`), q8_0 KV, `ROCm0`; record binary sha,
sclk, logs, GTT JSON.

### Diagnostics (D0–D4; do first)

```bash
# D0 code first: GttSampler + --gtt-trace in run.py/mmproj.py, --hold-s on server; ruff
# D1 load-only 128K decomposition + D4 pool contrast
bench/run.py server mem128-load-base "$BIN/llama-server" --np 1 --ctx 131072 \
  --pp 2048 --tg 16 --reps 1 --gtt-trace --hold-s 10
bench/run.py server mem128-load-pool "$BIN/llama-server" --np 1 --ctx 131072 \
  --pp 2048 --tg 16 --reps 1 --env GGML_CUDA_POOL_DEBUG=1 --gtt-trace --hold-s 10
# D2 full 128K fill (schedule at start of 09:30 block, ~8-10 min)
bench/run.py server mem128-fill "$BIN/llama-server" --np 1 --ctx 131072 \
  --pp 125500 --tg 8 --reps 1 --gtt-trace --hold-s 10
# D3 mmproj peak/plateau + pool contrast (img1024 fixed asset)
uv run bench/mmproj.py mem-mm-base "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 1 --warmup-images 1 \
  --gtt-trace
uv run bench/mmproj.py mem-mm-pool "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 1 --warmup-images 1 \
  --gtt-trace --env GGML_CUDA_POOL_DEBUG=1
```

Time blocks: **early block (now→~06:25 IST)** — land D0 harness, run D1
(load-only, ~20–40 s each) and D3 (~30–60 s each); do not start D2 if less
than ~12 min remains. **09:30–11:25** — D2 full 128K fill plus pool contrast
if needed (~10–20 min total), then implementer build/test arm A or B after GPU
is idle; tester runs short A/B matrix only if time allows with ≥20 min margin.
**15:30+** — complete arm A (mmproj A/B) or arm B (#33992 paired e2e/KLD)
with full order-reversed rounds; no long run near block end.

### Patch A (mmproj release; after D3 + implementer/reviewer)

Same binary `BIN=$BENCH_SRC/llama-fork-dual/build/bin`, env gate
`MTMD_RELEASE_COMPUTE=0` vs `=1`, fixed images `img1024.png`,
`img1024x256.png`, `img512.png`, `tools/mtmd/test-1.jpeg` (outside git, record
sha256), `--warmup-images 0` cold and `=1` hot, `--reps 3` process reps,
order-reversed off/on/on/off across 3 rounds:

```bash
uv run bench/mmproj.py memA-r1-off "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 3 --warmup-images 1 \
  --gtt-trace --env MTMD_RELEASE_COMPUTE=0 -- --temp 0 --seed 42
uv run bench/mmproj.py memA-r1-on  "$BIN/llama-mtmd-cli" --image "$IMG1024" \
  --dev ROCm0 --ctx 8192 --n 8 --ub 512 --reps 3 --warmup-images 1 \
  --gtt-trace --env MTMD_RELEASE_COMPUTE=1 -- --temp 0 --seed 42
# R2 reversed (on then off), R3 off then on; cold reps=3 separate processes
# Greedy/embeddings equality: -n 64 --temp 0 --seed 42, MTMD_DEBUG_EMBEDDINGS=<path> off/on
# text control: bench/run.py k memA-kld "$BIN/llama-perplexity" "$BIN/llama-perplexity" --env-base MTMD_RELEASE_COMPUTE=0 --env-test MTMD_RELEASE_COMPUTE=1
```

Metrics: `image_encode_ms`, `total_ms`, GTT post-encode idle plateau (on−off),
cold/hot difference, embeddings sha and greedy token equality; report
`warmup_images`/clock per METHOD clock-ramp trap.

### Patch B (PR #33992; after implementer applies PR + local gate, reviewer)

Branch `iter19-mem-pr33992-kvrows`; build canonical; verify log
`resolve_fused_ops: Flash Attention over K/V rows enabled` (not “set to
disabled”) and no CPU backend split on layer 3; `LLAMA_KV_ROWS_DISABLE=1` is
the off control (or local env gate 0/1).

```bash
bench/run.py op memB-fa-test "$BIN/test-backend-ops" FLASH_ATTN_EXT --test --dev ROCm0
bench/run.py op memB-rows-test "$BIN/test-backend-ops" ggml_internal_top_k_rows --test --dev ROCm0
# traces <=16K only: prove mask_to_sparse_indices gone / flash_attn_ext_f16 kv_rows path
bench/run.py p memB-pp16k-off "$BIN/llama-bench" 16384 --pp 2048 --env LLAMA_KV_ROWS_DISABLE=1
bench/run.py p memB-pp16k-on  "$BIN/llama-bench" 16384 --pp 2048
# e2e same-binary env arms: b abs, 3 order-reversed rounds, prefill and decode
# separate (off=LLAMA_KV_ROWS_DISABLE=1; on=env unset, or GGML_HIP_KV_ROWS=1):
bench/run.py b abs memB-16k-off "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --reps 5 --env LLAMA_KV_ROWS_DISABLE=1
bench/run.py b abs memB-16k-on  "$BIN/llama-bench" 16384 --pp 2048 --tg 0 --reps 5
# same at 64K/128K for prefill and --pp 0 --tg 128 decode; also GTT trace after
# KLD exercising shape (streaming tool branch; full-vocab; test side env unset):
bench/run.py k memB-kld-4k "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
  --dev ROCm0 --ctx 4096 --chunks 1 --ub 512 --env-base LLAMA_KV_ROWS_DISABLE=1
# same-binary PPL decode guard (off=disable=1; on=unset):
bench/run.py ppl memB-ppl-off "$BIN/llama-perplexity" --ctx 12288 --chunks 1 --ub 1 --env LLAMA_KV_ROWS_DISABLE=1
bench/run.py ppl memB-ppl-on  "$BIN/llama-perplexity" --ctx 12288 --chunks 1 --ub 1
```

Note: `b pair` takes two binaries; for the env-gated same binary use `b abs`
with the same binary/env in three order-reversed rounds (as in iter14 arms),
not `pair`; record both env values. `-c 4096 --chunks 1 --ub 512` is
prefill/QSA-shaped (exercises sparse/row-list path; `-c 512 --chunks 4` is the
null control only). If `k` fails the control floor, record it as a numeric
reject (no retuning).

### Patch C (only if re-ranked; after D1/D2 + B reject)

Build `iter19-mem-mask-indices`; tests `FLASH_ATTN_EXT`/new internal op,
`ppl --ub 1 --ctx 12288`, `k --ctx 4096 --chunks 1 --ub 512` bit/control
floor, 128K prefill/decode paired GTT and logs; trace ≤16K shows no full-mask
allocation/write (compute buffer delta and removed `TOP_K_MASK`/compaction).

## Accept criteria

1. **Diagnostics are evidence, not a patch:** D1/D2 report every component
   (ROCm model, KV buffers, RS, sched_reserve compute, mmproj weights+compute,
   HIP pool, baseline) with logs + 0.1 s GTT JSON; components must sum to
   sysfs peak minus baseline within documented sampler/allocator residue.
   State explicitly whether the F16 mask is one reused buffer or resident
   across layers. No conclusions from `hipMemGetInfo`.
2. **Rule 11 (AGENTS §11 / TUNING-ROLES):** a capacity-only accept requires
   **bit-exact** (PPL `--ub 1` identical or memcmp/equality admitted),
   **strictly removes work** (fewer bytes/kernels or less memory), and returns
   **≥100 MB GTT/VRAM** (MiB: ≥100 MiB = 104.9 MB; report both). No patch
   inherits A1's withdrawn 0.9-slot/336 MB claim.
3. **Patch A:** bit-exact embeddings sha + greedy token equality on all fixed
   images between gate off/on; idle post-encode GTT plateau drop **≥100 MiB**
   (expected ~248.10 MiB ROCm0; CPU ~24.93 MiB separately); hot `image_encode_ms`
   and `total_ms` no regression beyond noise (pre-register: median ≤1 % slower
   in both order directions, fail at >2 %); text KLD control floor; no crash
   under `MemoryMax=27G`, `--no-mmproj-offload` behavior unchanged. Because
   release/re-reserve does **not literally** “strictly remove work”, the plan
   pre-registers a capacity exception variant: bit-exact + ≥100 MiB idle GTT
   returned + no hot-path regression; owner/reviewer must accept that reading
   before shipping; if the strict three-clause rule-11 interpretation is
   enforced, A is rejected on clause 2 even with a measured saving.
4. **Patch B (#33992):** cannot use rule 11 because kernel/summation order is
   not bit-exact. Hard gates: full `FLASH_ATTN_EXT` and row-list op tests pass
   on ROCm0; exercising full-vocab KLD (`--ctx 4096 --chunks 1 --ub 512`, both
   arms same config/env except gate) at the **same-binary control floor**
   (mean ~0.000000, max ~4.3e-5, top-p 100 %) unless an explicit owner numeric
   exception is granted (not pre-registered; #33007 documents non-zero KLD
   from summation order, so expect a reject under the strict gate if it
   exceeds floor); PPL `--ub 1 --ctx 12288` equality; speed bar if claimed:
   ≥2 % paired e2e at 64K/128K in both order directions with no 16K
   regression (or pre-registered exception listing all clauses); measured
   compute-buffer/peak reduction ≥100 MiB at 128K for a capacity claim (if
   <100 MiB, it is a speed candidate only); off path (`LLAMA_KV_ROWS_DISABLE=1`
   / gate 0) equals base logs/timings; generic gate, no model constants;
   trace shows mechanism fired.
5. **Patch C:** meets all three rule-11 clauses: bit-exact PPL/KLD at the
   exercising shape, trace/probe proves mask allocation and mask→indices work
   removed, ≥100 MiB measured at 128K; no regression at 16K/64K/128K; op tests
   pass; generic and gated default-off; otherwise reject.
6. **Pool follow-up (if any):** only if D4 shows ≥100 MiB default excess over
   `POOL_DEBUG=1` and > sampler noise; a pool-clear patch would need its own
   bit-exact + no-regression + ≥100 MiB gate, not assumed here.

## Risks and what would prove the plan wrong

- **Mask residency assumption could be wrong (A1 retraction).** If D1/D2
  compute-buffer/GTT shows the full mask is not a distinct 128 MiB peak (e.g.
  reused in a smaller buffer or mostly outside compute buffer), B's capacity
  claim and C's premise weaken or vanish. Falsifier: 128K compute buffer does
  not grow by ~128 MiB vs a mask-disabled/half-size check (or measured delta
  below 100 MiB); then re-rank, do not quote the arithmetic as evidence.
- **A hot-path cost/rule-11 wording.** Re-reserving 248 MiB every image could
  add measurable ms or fail a strict “strictly removes work” reading; if hot
  encode/total >2 % slower or embeddings differ, reject A / return to planner.
  Also measure that GTT actually drops after free (hipMalloc/free accounting,
  pool retention could keep allocator memory) — D3 `POOL_DEBUG` arm separates.
- **B quality and shallow regression.** #33007/#33992 change attention sum
  order/kernel; if KLD exceeds control floor (likely), strict project gate
  rejects B. At 16K the row-list mask is 18 MiB vs 16 MiB full and PR comment
  shows −14.9 % at 11.5K; if paired 16K prefill/decode regresses >noise, B
  fails the no-regression guard even if 64K/128K wins. If the row-list probe
  survives but `amd_wmma_available` path/codegen conflicts with our HIP
  patches, or dense off path changes, stop (implement→plan), do not rewrite
  the PR kernel.
- **C bit-exactness is hard.** Sparse tile compaction produces ascending cell
  indices; `top_k_rows` currently lists pick order (ordered per ranking, not
  cell), and a grouped union/padding may differ; if exact index/order identity
  cannot be proven with PPL/KLD equality, C is rejected as a numeric change.
  #32731 was closed as redundant to #33007; do not revive closed CUDA fusion
  blindly.
- **Traps to carry:** A1 memory claim was retracted (never use 0.9 slots /
  336 MB); `hipMemGetInfo` is ~48–221 MiB optimistic vs sysfs, use
  `mem_info_gtt_used` as ground truth; engram is lazy file-backed mmap, not
  RSS/GTT — do not add CPU_Mapped to GTT; `-ub 2048` PPL OOMs host, keep
  `-ub 512`; `run.py p` trace cap is 16K (no 64/128K trace); no long runs near
  block end; never `BENCH_ALLOW_BUSY`; mmproj cold encode is clock-ramped
  (use `--warmup-images 1`, record sclk); `--hold-s` experiments must still
  respect `MemoryMax=27G` and one GPU owner; `-fit` does not model mmproj
  compute buffer (#23422) and `--fit on` with `-ot` is a warning-only no-op —
  do not use fit output as capacity truth.
- **Measurement noise:** sysfs GTT is 1 Hz in old evidence and ±0.5 GiB in
  single runs; D0's 0.1 s trace + plateau medians and paired `POOL_DEBUG`
  contrast are required before calling a <~100 MiB difference real; state
  sampler resolution.

## Next if it fails

Return to planner with raw evidence; re-rank, do not improvise.

1. **D1/D2 says mask is not a resident ≥100 MiB peak, or pool retention is the
   big unaccounted term:** drop B/C capacity claims; if D4 finds ≥100 MiB pool
   retention, plan a separate small pool-idle-clear/validation iteration
   (bit-exact memory return, ownership/rebase checks); otherwise prioritize A
   if D3 confirms 248 MiB.
2. **A fails on hot-path cost/rule-11 wording or GTT not returning:** reject
   A; record “no release” and re-rank. Do not hide the re-reserve cost.
3. **B fails KLD control floor:** reject B as numeric; if mask capacity is
   still needed and D1/D2 confirms ≥100 MiB, plan C (bit-exact index path)
   only with a clean design/test for sorted-list equivalence; do not relax
   the KLD gate. If B passes KLD but 16K regresses, consider a measured
   generic context threshold as a separate plan (no shape/model hack), or
   drop B and go to C/next target.
4. **C fails bit-exactness or code/rebase budget:** drop it; if all memory
   patch candidates fail, the deliverable is the 128K breakdown + pool
   diagnostic (re-rank prefill task §3, serving §4 or upstreamables §8 from
   the measured residual), not a speculative kernel.
