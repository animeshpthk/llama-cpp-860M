# TUNING-PLAN — iter33

Status: **planned; GPU not run.** Active checklist item
`qwen4-decode-smallweight-prefetch` (high/ongoing). This iteration is narrowed to
**one mechanism**: a default-off, generic, read-only side-stream prefetch of
small decode weights into the last-level cache, ported/adapted from strix
`e59e505d` + `28caec64` and tested on the current Qwen4 IQ4_XS baseline. No
production source change, patch/manifest entry or published-number edit before
reviewer acceptance. The separate medium item `qwen4-shortrow-q8-matvec` is not
bundled (see Prior art); no model/layer/expert/shape hardcoding is allowed.

Baseline source worktree `/var/home/fine/gitclones/igpu-build` HEAD
`d830ee1d3` (upstream `075e6c75d9` + 6 patches) and binaries in
`/var/home/fine/gitclones/llama-cpp-860M/build-igpu/bin` (build13526) are
untouched by this plan. Canonical measurement entry point is `bench/run.py`;
the `tester` subagent is the only GPU owner.

## Target

**Qwen4-35B-A3B UD-IQ4_XS HIP/gfx1152 decode (`tg128`) at d0/d16K/d64K:
small-weight matvec reads in the decode graph segments between large expert/
weight reads.**

Why this is the largest remaining Qwen4 decode deficit (numbers, not opinion):

- Published baseline `tg128` d0/d16K/d64K = **23.74 / 23.21 / 21.99 t/s**
  (`BENCHMARKS.md`, `ovn-20261216-qwen`, `-r 5`, q8_0 KV, shipped HIP gates
  `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1`, `gpu-first`). That is
  **42.12 / 43.08 / 45.48 ms/token**; the 2 % speed bar needs only
  **0.84 / 0.86 / 0.91 ms/token** recovered.
- `DECODE-BUDGET-2026-12-14.md` (Qwen4 IQ4_XS, 16K trace): 45.0 ms/token,
  2,204 kernels; `mul_mat_vec_q`/`mul_mat_vec_f` **37.1 ms = 82.5 %** over
  ~555 launches, quantize 2.8 ms (6.1 %), attention 0.8 ms (1.7 %), GDN/norms/
  router/RoPE/copies 1.4 ms (3.2 %). The carried `_fq` patch cut launches
  2,204 → 1,912 and `quantize_q8_1` separately (`STACK.md` entry 5), leaving
  decode dominated by many small matvecs on a bandwidth roof (E2 IQ4_XS
  n=1 ~100 GB/s of 102 measured / 128 vendor; `DECODE-BUDGET` §Correction).
  The host-stage d0 capture (`HOST-STAGE-PROFILE-2026-12-20.md`) puts untraced
  decode at 47.3 ms/token (21.14 t/s r3 control), with ~7.6 ms traced host gap;
  the iter32 PLE host-advice probe was rejected at Stage-0 (no speed, −3.4 %
  untraced; `PLE-ADVISE-iter32-2026-12-20.md`). No other high Qwen4 decode
  mechanism is queued.
- Strix's prior-art mechanism states that between two large weight reads (MoE
  experts / matrices ≥4 MB) a decode graph runs small ops that leave DRAM idle
  while small matvecs wait on cold weights; a side stream reads the small
  weights of the segment into the last-level cache in parallel with the main
  stream. The kernel only reads weights, so results are unchanged. It is the
  only unprobed direct prior-art mechanism for Qwen4 decode small-weight reads.
- **Important hardware mismatch (the central uncertainty):** gfx1152 has
  **8 CUs and a 1 MiB L2, no Infinity Cache** (`bench/docs/METHOD.md`
  §Hardware), whereas gfx1151/Strix Halo has 40 CUs and a 32 MB last-level
  cache. Prefetch working sets/segments that fit the 32 MB cache may exceed
  1 MiB here and be evicted before the main stream consumes them; the extra
  side-stream reads could then compete with the 128 GB/s roof instead of
  hiding latency. Do not import strix microseconds.
- Capacity context: host 30 GiB RAM, 22.35 GiB GTT, `MemoryMax=27G`; Qwen4 is
  tight (~174–360 MiB GTT headroom in fit probes; `FIT-QWEN-2026-12-19.md`).
  d128K/384K are out of scope and must be recorded unmeasured; d64K is wrapped
  in `--gtt-trace` and stopped/reported if it OOMs or shows unexpected
  headroom loss. Qwen4 full-vocab KLD OOMs the host and stock 12K PPL OOMs
  (iter30/iter32 evidence); the quality gates are the established Gemma KLD
  control floor, E4B safe decode PPL and Qwen4 greedy server digest, plus
  exactness by construction for a read-only weight-load kernel.

### Baseline code path and line references

Baseline `d830ee1d3` = upstream `075e6c75d9` + 6 patches. The 6 carried patches
do not touch the CUDA prefetch/stream/graph orchestration; patch 6
(`get-rows-raw-idx-k`) adds 45 lines to `ggml/src/ggml-cuda/ggml-cuda.cu`
(+3 at ~1973, +41 at ~3750, +1 at ~4161), and patch 5 touches `mmvq*.cu*` only.
Baseline has **no** strix `GGML_CUDA_SIDE_STREAM`, MMB or `ovl`/side-stream
overlap infrastructure; the port is an adaptation to the upstream stream/
concurrent-event/graph-chunk machinery:

- `ggml/src/ggml-cuda/common-context.cuh`: `struct ggml_backend_cuda_context`
  at line 181; `streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]` at
  line 186; `stream(int device, int stream)` / `stream()` at lines 241/249;
  `GGML_CUDA_MAX_STREAMS 8` in `common.cuh` line 141. New prefetch fields
  (`pf_ev`, `pf_sink`, `pf_stream`/stream handle, `weight_prefetch`) belong
  here (append so existing member offsets are not disturbed).
- `ggml/src/ggml-cuda/ggml-cuda.cu`:
  - `~ggml_backend_cuda_context` around lines ~1004–1035 (existing
    `CUDA_CHECK(cudaEventDestroy(copy_event));` at line 1022) — destroy
    events/stream/free `pf_sink` with device set.
  - `ggml_cuda_graph_chunk_size()` at upstream line 2627 / baseline ~2630;
    `ggml_cuda_graph_launch_chunk()` at upstream 2636 / baseline ~2639;
    `ggml_cuda_graph_evaluate_and_capture()` at upstream 2659 / baseline
    **~2662** through ~2896. The node loop is the `if (!use_cuda_graph ||
    cuda_graph_update_required)` branch (~2699); chunk cut
    `if (use_cuda_graph && chunk_size > 0 && i >= chunk_end &&
    !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx))`
    at upstream 2769 / baseline **~2772**, with
    `cudaStreamBeginCapture` at 2771/~2774; final chunk launch at upstream
    2867 / baseline ~2870; end capture at 2866/~2869; graph replay launches at
    2885–2888. `stream_ctx.concurrent_events` is at 2665–2761 and
    `ggml_cuda_compute_forward(*cuda_ctx, node)` at 2851/~2854.
  - `ggml_backend_cuda_reg_get_proc_address` at upstream 4274 / baseline
    **~4319** (patch-6 shift +45; verify with `rg -n` in the probe tree).
    `ggml_backend_cuda_buffer_type(device)` exists at line 1459 (upstream).
- `src/llama-context.cpp`: `llama_context::llama_context` backend-init loop
  around upstream lines 536–548 (baseline ~558 after patch-6 +12); existing
  `ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")` at
  upstream 546. Add the prefetch setter query here for every backend that
  exposes it, driven by the env gate and with **no** model-arch condition.
- The carried `_fq` patch already contains a fixed-grid
  `mul_mat_vec_q8_0_fq_rows` variant in
  `patches/hip-mmvq-fq-rdna35.patch:608–656` and dispatch at lines 708–723;
  do not edit it in this iteration. It is the separate medium checklist item
  and its status should be re-validated independently.

Implementer must re-check exact symbols/line numbers in
`$BENCH_SRC/llama-iter33` and verify
`git merge-base --is-ancestor`/source absence before building; upstream raw
indices above are from `075e6c75d9`, not guesses about strix.

### Stage-0 amendment after first run (2026-12-20)

The first Stage-0 d0 trace showed no `ggml_cuda_prefetch_kernel` even though
`pf_on` was true (`weight_prefetch=1`, `concurrent_events=0`,
`internal_async_open=0`, `cc=0x1001152`, RDNA3.5=1) and setter handles were
created. Temporary direct-stderr diagnostics (`GGML_CUDA_PREFETCH_DEBUG=1`,
not shipped) showed `ggml_cuda_prefetch_build` returned an empty plan at its
batch guard:

```
[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16 nodes=5512
```

Cause: Qwen4's PLE key/value matmuls receive the PLE embedding `[ple_head_dim *
ple_n_heads, n_tokens]`; at decode `n_tokens=1` but the flattened multi-head
input has **`ggml_nrows(src1) = 16`**. The plan's "no matmul >4 columns" guard
therefore misclassified every Qwen4 decode graph as prefill and disabled the
prefetch plan. Strix's tree did not hit this (different Qwen4 graph/PLE
presence); our baseline has PLE n-grams per `qwen4exp.cpp`.

**Approved fix (plan amendment):** in `ggml_cuda_prefetch_build`, when the
graph contains one or more `MUL_MAT_ID` nodes, use their ids token count
(`src[2]->ne[1]`, the true `n_tokens` per `ggml_mul_mat_id`) as the
decode/prefill guard: return empty if **any** `MUL_MAT_ID` has
`src[2]->ne[1] > 4`. Only when the graph has **no** `MUL_MAT_ID` node fall
back to the existing `MUL_MAT` `ggml_nrows(src1) > 4` check. This stays generic
(no model/layer/shape hardcoding): `MUL_MAT_ID` ids expose token count directly;
dense graphs without routed experts keep the prior guard. Prefill with any
`MUL_MAT_ID` still returns an empty plan (`n_tokens > 4`), so the prefill guard
and no-regression intent are unchanged. Remove all temporary
`GGML_CUDA_PREFETCH_DEBUG`/`fprintf` diagnostics before rebuilding for review
and Stage-0 re-run; the final diff must contain only the production mechanism
(one plan-builder guard change on top of the originally reviewed diff).
Evidence: `bench/results/TUNING-EVIDENCE-iter33.md` Stage-0 diagnostics; raw
`iter33-diag-pf-tg8`.

## Prior art

Prior-art search run at planning time against upstream open PRs/issues, merged
history, and `halo-box/strix-llama.cpp` (gfx1151, same RDNA3.5 ISA family;
40 CU / larger RF / 32 MB cache — do not blindly port microseconds). Full
patches read for e59e505d / 28caec64 (PR #347) and cf73b18e / 2058da6f.

1. **Adopt as basis — strix small-weight side-stream L2 prefetch:**
   - [`e59e505d24e3bfcf8bf6cd0cd88f1191a600af63`](https://github.com/halo-box/strix-llama.cpp/commit/e59e505d24e3bfcf8bf6cd0cd88f1191a600af63)
     "cuda : prefetch small decode weights into the last-level cache
     (qwen4exp)": adds `ggml_cuda_prefetch_kernel` (read-only float4 sweep,
     sentinel sink), `ggml_cuda_prefetch_build` (segments between
     `MUL_MAT_ID`/weight ≥4 MB nodes; small weights <4 MB; no matmul with >4
     columns; max 16 segs; 16 blocks × 256 threads), a side stream fork/join
     at graph chunk cuts and graph end, `ggml_backend_cuda_set_weight_prefetch`
     proc hook, and enables it in `llama_context` for `LLM_ARCH_QWEN4EXP`.
     **Measured claim: Qwen4-35B-A3B gfx1151 `tg128` 50.4 → 54.4 t/s
     (+7.9 %)**, read-only/identical outputs.
   - [`28caec6484b312a96eb876beacdb34c52dc05b87`](https://github.com/halo-box/strix-llama.cpp/commit/28caec6484b312a96eb876beacdb34c52dc05b87)
     "cuda : harden the decode weight prefetch (review)": prefetch only when
     weight data is set, contiguous, 16-byte aligned and in the device's CUDA
     buffer type (skip host buffers/partial offload); real device sink
     instead of null; use all four float lanes; start segment prefetch after
     the graph chunk cut; batch guard via `ggml_nrows(src1)` for MUL_MAT and
     token count for MUL_MAT_ID; create events/sink under setter with device
     set. Also notes 64/128 B stride loads lose most of the +7.9 % gain.
   - PR/merge: [`halo-box/strix-llama.cpp#347`](https://github.com/halo-box/strix-llama.cpp/pull/347),
     merge `1bbb0aa4922d82c71935de2a2cae79b6260adc85` (PR also contains the
     separate short-row matvec below).
   - **Adopt/adaptation:** use this mechanism as the arm, with the hardening
     fixes; drop strix-only `ovl`/MMB conditions (not in baseline) and guard
     against baseline `stream_ctx.concurrent_events` / internal-async state;
     keep one dedicated non-blocking stream or prove a free stream-pool index
     (do not collide with `curr_stream_no` or concurrent-event stream
     mappings); implement default-off env gate and generic enablement instead
     of `LLM_ARCH_QWEN4EXP` hardcoding. Expected value is unproven on 1 MiB
     L2/8 CU, so Stage-0 is pre-registered to stop cheaply.
2. **Not bundled — strix fixed-grid Q8_0 short-row matvec:**
   [`cf73b18e20226980e4643611041e5a988249e690`](https://github.com/halo-box/strix-llama.cpp/commit/cf73b18e20226980e4643611041e5a988249e690)
   and review
   [`2058da6f7492807d33052ebd7abef369729aa820`](https://github.com/halo-box/strix-llama.cpp/commit/2058da6f7492807d33052ebd7abef369729aa820),
   PR #347. Single-column Q8_0 K≤512, ≥4096 rows (Qwen4 HC 8192×256),
   bit-identical to `mul_mat_vec_q_fq<Q8_0>`. Separate checklist item
   `qwen4-shortrow-q8-matvec`. Our carried `_fq` port already includes a
   `mul_mat_vec_q8_0_fq_rows` implementation (`patches/hip-mmvq-fq-rdna35.patch:608–656`,
   dispatch 708–723), so the medium item should be independently checked for
   staleness/coverage; do not fold any edit into this prefetch patch.
3. **Upstream checks (no competing arm):** GitHub PR/issue searches for
   Qwen4/GGML_CUDA decode weight prefetch, `weight_prefetch`, small decode
   weights / last-level cache found no open PR implementing this mechanism;
   source search of upstream `075e6c75d9` finds no `weight_prefetch`,
   `GGML_CUDA_SIDE_STREAM` or MMB helper (and baseline patches do not add
   them). Nearby but not substitutes: [#21067](https://github.com/ggml-org/llama.cpp/pull/21067)
   tensor-override prefetch (different host/override mechanism), open
   [#34997](https://github.com/ggml-org/llama.cpp/pull/34997) RDNA3.5 few-row
   MMVQ (Q8_0 +1.3 %, not this path), and
   [#33976](https://github.com/ggml-org/llama.cpp/pull/33976) PLE hot-row cache
   (host path; iter32 advice attribution rejected). No upstream PR to test as
   an alternate arm; strix is the direct prior art and its claim is the only
   positive measurement.

## Change

**One mechanism: default-off generic side-stream read-only L2 prefetch of small
decode weights** (`GGML_CUDA_DECODE_WEIGHT_PREFETCH`), implemented in
`ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu` and
one proc-address hook in `src/llama-context.cpp`.

### Env gate and genericity

`GGML_CUDA_DECODE_WEIGHT_PREFETCH` (parsed once; invalid value warns once and
behaves as off):

- **unset / `0` — default/off, identical to today:** no events/sink/stream
  allocation, `weight_prefetch` stays false, no prefetch plan built, no kernel
  launched; the existing `ggml_cuda_graph_evaluate_and_capture` and
  destructor behaviour is unchanged in substance (only a false bool check).
- **`1` — candidate:** enable the prefetch path in `ggml_backend_cuda_context`
  for any model/backend that exposes the proc hook. **No model-arch check**
  (`LLM_ARCH_QWEN4EXP` is removed from strix's enable condition); the
  graph-level guard (decode-only: no matmul >4 columns; RDNA3.5 CC check;
  weights buffer type/device check) makes it generic and naturally inert for
  prefill and non-target hardware.
- Vulkan and other backends never expose the proc hook; no Vulkan change.

### Mechanism and files

1. **`ggml/src/ggml-cuda/common-context.cuh`** (at `ggml_backend_cuda_context`,
   line 181): add `cudaEvent_t pf_ev[2] = {nullptr, nullptr}; float * pf_sink =
   nullptr; cudaStream_t pf_stream = nullptr; bool weight_prefetch = false;`
   (append fields; do not disturb existing member offsets). Prefer a dedicated
   non-blocking `pf_stream` over reusing `streams[device][idx]` because
   baseline already has `curr_stream_no`, simultaneous-event stream mappings and
   internal async; if implementer instead proves a free index in
   `GGML_CUDA_MAX_STREAMS=8`, document the proof. Do not touch
   `common.cuh` device-code helpers except if an unavoidable macro is needed.
2. **`ggml/src/ggml-cuda/ggml-cuda.cu`**:
   - Destructor (`~ggml_backend_cuda_context`, around upstream 1004–1035,
     existing `cudaEventDestroy(copy_event)` at 1022): with device set, destroy
     `pf_ev[0..1]`, destroy `pf_stream`, `cudaFree(pf_sink)` if non-null.
   - Before `ggml_cuda_graph_evaluate_and_capture` (near
     `ggml_cuda_graph_chunk_size` / launch_chunk, baseline ~2630–2658/2662):
     add `GGML_CUDA_PREFETCH_BIG ((size_t) 4 << 20)`,
     `GGML_CUDA_PREFETCH_MAX_SEGS 16`, `GGML_CUDA_PREFETCH_BLOCKS 16`, the
     `ggml_cuda_prefetch_args` struct, `ggml_cuda_prefetch_kernel` (read-only
     `float4` sweep over ≤16 segments; sum all four lanes; write sentinel only
     to `*sink` under an impossible condition; no output tensor involvement),
     `ggml_cuda_prefetch_weight_bytes` (only MUL_MAT/MUL_MAT_ID `src[0]` with
     `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`; else 0),
     `ggml_cuda_prefetch_readable` (data non-null, `w->buffer->buft ==
     ggml_backend_cuda_buffer_type(device)`, `ggml_is_contiguous(w)`,
     16-byte aligned data), and `ggml_cuda_prefetch_build(cgraph, device)`:
     - **decode-only batch guard:** return empty plan if any `MUL_MAT` node has
       `ggml_nrows(n->src[1]) > 4` or any `MUL_MAT_ID` node has `n->src[2]->ne[1] > 4`
       (prefill >4 columns leaves the plan empty).
     - big nodes = every `MUL_MAT_ID` or MUL_MAT weight bytes ≥4 MB; for each
       segment between consecutive big nodes (after big `b` to next big/end),
       collect unique small weights with `sizeof(float4) <= bytes < 4 MB`,
       readable by above checks, cap 16 segments per segment; record start/end
       node indices and args. Skip duplicate weight data pointers; round byte
       count down to `sizeof(float4)`.
   - In `ggml_cuda_graph_evaluate_and_capture` (upstream 2659 / baseline
     ~2662): compute
     `pf_on = cuda_ctx->weight_prefetch && stream_ctx.concurrent_events.empty() &&
     !ggml_cuda_internal_async_open(*cuda_ctx) &&
     GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)`
     (baseline has no `ovl`; forbid concurrent-event/internal-async overlap
     instead). Build plan only when `pf_on` (empty when off). Add lambdas:
     `pf_join()` records `pf_ev[1]` on `pf_stream` and makes main stream wait
     on it; `pf_step(i)` launches `pf_args` on `pf_stream` after main→side
     `pf_ev[0]` fork when `i` enters a segment, with hardened ordering:
     - call `pf_step(i)` **after** the chunk-cut block inside the node loop
       (baseline after ~2773 `#endif` / before node execution), so a cut joins
       only the previous chunk's prefetch and the new one runs inside the new
       chunk;
     - call `pf_join()` before each `ggml_cuda_graph_launch_chunk` (chunk cut
       ~2772 and final launch ~2870) and once at loop/end before capture end
       (~2869) / before the function exits; in non-capture direct execution
       this joins the last prefetch before returning. During graph capture the
       side-stream kernel and event fork/join are captured into each graph
       chunk (relaxed capture), so graph replay needs no extra host dispatch;
       verify `use_cuda_graph` capture/replay paths and `cuda_ctx->stream()`
       capture compatibility in review/add a guard if any path cannot capture.
   - `ggml_backend_cuda_set_weight_prefetch(backend, enable)` immediately
     before `ggml_backend_cuda_reg_get_proc_address` (upstream 4274/baseline
     ~4319): assert CUDA backend; when `enable && pf_sink == nullptr`, set
     device, create `pf_ev[0..1]` with `cudaEventDisableTiming`, create
     non-blocking `pf_stream` with `cudaStreamCreateWithFlags`, `cudaMalloc`
     `sizeof(float)` sink; set `ctx->weight_prefetch = enable`. Register the
     name in `ggml_backend_cuda_reg_get_proc_address` (return the function
     pointer for `"ggml_backend_cuda_set_weight_prefetch"`).
3. **`src/llama-context.cpp`**: in the `llama_context` backend-init loop
   (baseline ~558, after backends are created), parse
   `GGML_CUDA_DECODE_WEIGHT_PREFETCH` once (static/once helper like other env
   gates; invalid value logs one `LLAMA_LOG_WARN` and behaves as off), query
   `ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_weight_prefetch")`
   and call it for each backend with the env bool. No `model.arch` test; no
   Vulkan path. If no backend exposes it (e.g. Vulkan only), nothing happens.
4. **Probe/worktree contract:**
   - Create fresh worktree `$BENCH_SRC/llama-iter33` on branch
     `iter33-qwen4-decode-prefetch` from `/var/home/fine/gitclones/igpu-build`
     HEAD `d830ee1d3`; never modify `igpu-build` or `build-igpu/bin`.
   - Canonical dual build only (Vulkan + HIP inside `steambox`, per
     `README.md`/`bench/build_igpu.sh`), rc0; candidate binary path
     `$BIN=$BENCH_SRC/llama-iter33/build/bin`. Diff preserved at
     `/tmp/opencode/iter33.diff`; raw runs under
     `$BENCH_ROOT/results/runs/iter33-*`. Report binary shas and build rc.
   - Persistent memory added: only a 4-byte device sink, two event handles and
     one stream handle (no prefetched weight copies, no new tensors/compute
     buffers; prefetch is read-only). No capacity claim; monitor GTT.
   - No PR/issue comment/push, no `patches/`, `manifest.tsv`, `BENCHMARKS.md`,
     `README.md` or harness changes before acceptance; no new benchmark script.

## Expected gain

All arithmetic comes from the profiles, not from an inventory estimate:

- Published baseline Qwen4 decode is **42.12 / 43.08 / 45.48 ms/token** at
  d0/16K/64K. The 2 % speed bar requires **0.84 / 0.86 / 0.91 ms/token**.
- Strix prior on gfx1151 Qwen4-35B-A3B: 50.4 → 54.4 t/s is **19.84 → 18.38
  ms/token = 1.46 ms/token saved (+7.9 %)** on a 40-CU / 32 MB-cache part. If
  the same absolute 1.46 ms transferred here it would be ~+3.3–3.5 %, but it
  is not transferable as a projection:
  - Decode kernel budget is 82.5 % MMVQ over ~555 launches (pre-`_fq`; 1,912
    launches after `_fq`), with quantize/attention/other at 6.1/1.7/3.2 %.
    Prefetch removes no arithmetic, no launch, no expert-read bytes and no
    attention work; it only races small-weight reads into L2 ahead of the
    main stream. On a bandwidth-bound decode at ~100 GB/s achieved of 102
    measured, it can only win where small-op gaps leave DRAM idle and the
    prefetched bytes stay resident for the main kernel.
  - **1 MiB L2 vs strix 32 MB:** a segment contains several small weight
    matrices (each <4 MB; per-layer dense/HC/attention/GDN tensors can total
    several MB across up to 16 segments), so the prefetched working set can
    exceed the 1 MiB cache and be evicted before use. The side stream also
    shares the 8 CUs and 128 GB/s DRAM roof with the main stream; if it misses
    in L2 it adds read traffic and can regress. This is the reason the plan
    pre-registers a cheap Stage-0 stop.
  - Arithmetic implication: to clear the 2 % bar on d0 we must hide
    ≥0.84–0.91 ms/token, which is **~58–62 % of strix's absolute 1.46 ms
    saving** despite our 2.1× longer per-token wall. That is plausible only if
    the small-weight segment time is large and L2-resident; neither is shown
    on gfx1152 yet.
- **Confidence:** mechanism exactness is high (read-only weight loads, no
  output path; off path unchanged), but **speed transfer is low-confidence**:
  pre-Stage-0 estimate **+0 to +2 %, central ~0–1 %**, roughly **20–25 %**
  chance of clearing ≥2 %; nonzero regression risk from extra reads/stream
  traffic. Prefill expected **0 %** (builder returns empty for >4 columns;
  guard must show no regression >1 %); no capacity return is claimed (only
  4-byte sink + events; not an AGENTS rule-11 capacity patch).

## Test matrix

All runs by the `tester` subagent alone, sequential, through `bench/run.py`
only; `gpu-first` verified (`tuned-adm active`,
`/sys/firmware/acpi/platform_profile=performance`), `MemoryMax=27G`/
`MemorySwapMax=0`, no build/CPU-heavy jobs, `BENCH_ALLOW_BUSY` never set,
pre/post `pgrep` empty, raw runs under `$BENCH_ROOT/results/runs/iter33-*`.
Record binary sha, `summary.tsv`, logs, sclk, and GTT trace. Fixed Qwen4 flags
from `run.py`: `-fa on -ngl 999 -lm mmap -lzm on -ot per_layer_token_embd=CPU
-ctk q8_0 -ctv q8_0`, `GGML_CUDA_MMVQ_FQ=2 LLAMA_IDX_K_RAW=1` on all arms;
prefetch gate `GGML_CUDA_DECODE_WEIGHT_PREFETCH=0` (control) vs `=1`
(candidate). `$BIN=$BENCH_SRC/llama-iter33/build/bin`; default
`BENCH_MODEL` = Qwen4-35B-A3B UD-IQ4_XS part 1.

### Stage-0 — cheap build/path/ablation screen (pre-registered; before full matrix)

1. **Build/static proof (implementer/reviewer, no GPU speed):** canonical dual
   build rc0; `$BIN/test-backend-ops` built; report `/tmp/opencode/iter33.diff`,
   shas, changed files. Verify off path (`=0`/unset) creates no events/stream/
   sink, no plan and no prefetch kernel launch; verify existing kernel
   metadata/`.text` unchanged except the new prefetch kernel (if feasible,
   compare old TUs/functions; common-context field additions and host
   orchestration are expected, no existing device kernel body change); verify
   no `LLM_ARCH_*`/shape/expert hardcoding and no baked model constants.
2. **d0 decode trace path check** (`run.py p`, ≤16K cap, d0):
   ```bash
   bench/run.py p iter33-s0-trace-tg-d0-off "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
   bench/run.py p iter33-s0-trace-tg-d0-on "$BIN/llama-bench" 0 --tg 128 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   ```
   Record kernel names/counts per decode bin; require the `on` trace to show
   `ggml_cuda_prefetch_kernel` launches in the decode window (count >0), no
   trap/error/rc failure, and no evidence of main-stream serialization; traced
   throughput is never e2e evidence. If the prefetch kernel is absent (plan
   empty/no launch), that is a path/implementation failure: **stop** and report,
   do not run Tier 1.
3. **Quick untraced same-binary `tg128@d0` order-reversed block** (`r3`
   exploratory, `--gtt-trace`; A=off, B=on, B=on, A=off in one session):
   ```bash
   bench/run.py b abs iter33-s0-tg128-off-r1 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
   bench/run.py b abs iter33-s0-tg128-on-r1  "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   bench/run.py b abs iter33-s0-tg128-on-r2  "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   bench/run.py b abs iter33-s0-tg128-off-r2 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 3 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
   ```
   Record sclk and GTT peak/tail/base; compare paired directions (off→on and
   on→off), not just pooled means.

**Pre-registered Stage-0 stop/continue rules:**

- **Continue to Tier-0 gates + Tier-1** only if: (a) the `on` trace shows the
  prefetch kernel executing without rc/trap/precondition failures; (b) the
  quick paired d0 decode combined ratio is **≥ +1.0 %** with **no direction
  worse than −1.0 %**; and (c) GTT shows no OOM and no unexplained peak growth
  (control ±16 MiB threshold; report both, a persistent >16 MiB growth or OOM
  stops the arm and goes back to implementer/planner). If combined ratio is
  **+0.5 % to +1.0 %** with both directions ≥0, run one extra `A,B,B,A` block
  and continue only if the combined two-block mean is ≥ +1.0 %.
- **Stop with no production patch** and skip the full d16K/d64K/prefill matrix
  if the prefetch kernel is absent/serialized, or combined quick ratio is
  **≤ +0.5 %**, or either direction regresses **>1 %**, or GTT/OOM/precondition
  fails. Record the result as falsified/unsupported on gfx1152 8 CU/1 MiB L2;
  do not silently retune segment thresholds/block count inside this iteration.

### Tier 0 — exactness and controls (only after Stage-0 continue)

1. **Gemma 26B Q4_K_XL same-binary KLD control** (shared path/control floor;
   prefill shape >4 columns so plan is empty — this is control-floor
   non-regression plus generic off/on identity; gated on the direct Qwen4/E4B
   decode-path checks below):
   ```bash
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/Gemma4-26B-A4B-QAT-Q4_K_XL.gguf \
   bench/run.py k iter33-t0-gemma-kld "$BIN/llama-perplexity" "$BIN/llama-perplexity" \
     --ctx 512 --chunks 4 --ub 512 --kv q8_0 --dev ROCm0 \
     --env-base GGML_CUDA_MMVQ_FQ=2 --env-base LLAMA_IDX_K_RAW=1 --env-base GGML_CUDA_DECODE_WEIGHT_PREFETCH=0 \
     --env-test GGML_CUDA_MMVQ_FQ=2 --env-test LLAMA_IDX_K_RAW=1 --env-test GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   ```
   Require mean KLD **0.000000**, max **≤4.3e-5**, 99.9 % at floor, top-p
   **100 %**, PPL identical (established 2409.2726 class).
2. **E4B safe decode-path PPL** (ctx4096 ub1 chunks1, avoids stock 12K OOM;
   n_tokens=1 decode graph; same binary arms):
   ```bash
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
   bench/run.py ppl iter33-t0-e4b-off "$BIN/llama-perplexity" \
     --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
   BENCH_MODEL=/var/home/fine/gitclones/llama.cpp/models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
   bench/run.py ppl iter33-t0-e4b-on "$BIN/llama-perplexity" \
     --ctx 4096 --ub 1 --chunks 1 --kv q8_0 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   ```
   Require identical printed PPL (45.9449 ± 3.84970 class) and rc0.
3. **Qwen4 greedy server identity** (`pp512` prefill + `tg64` decode, exact
   lazy-PLE Qwen4 path; direct path that exercises Qwen4 decode prefetch):
   ```bash
   bench/run.py server iter33-t0-qwen-greedy-off "$BIN/llama-server" \
     --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
   bench/run.py server iter33-t0-qwen-greedy-on "$BIN/llama-server" \
     --np 1 --ctx 4096 --pp 512 --tg 64 --reps 1 --dev ROCm0 --gtt-trace \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   ```
   Require identical `content_sha256`, `content_len`, `predicted_n=64`, and
   `tokens_sha256` when emitted (prior baseline class `04eca123...`, len340,
   tokens `4f53cda1...`), rc0, no OOM, GTT peak within control ±16 MiB.
4. **Invalid env:** short untraced run with
   `GGML_CUDA_DECODE_WEIGHT_PREFETCH=abc`; require rc0, one warning line in
   log, behaves as off, no crash:
   ```bash
   bench/run.py b abs iter33-t0-invalid-pf "$BIN/llama-bench" 0 --pp 0 --tg 8 --reps 1 --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=abc
   ```
5. **`test-backend-ops` applicability:** the prefetch lives in the llama graph
   and changes no op dispatch/kernel math; no `test-backend-ops` case enters
   that path. If the reviewer wants a regression smoke, run `MUL_MAT --test`
   with gates off/on and require pass counts equal to baseline (it does not
   exercise prefetch, so it is a guard only):
   ```bash
   bench/run.py op iter33-t0-mulmat-test "$BIN/test-backend-ops" MUL_MAT --test --dev ROCm0 \
     --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
   ```

### Tier 1 — same-binary interleaved e2e matrix (only after Stage-0 + Tier-0 pass)

All cells `run.py b abs`, `-r 5` (reportable rows; Stage-0 r3 is explicitly
exploratory only), same-session order-reversed block **`A=0, B=1, B=1, A=0`**
per cell (`r1` off→on, `r2` on→off), `--gtt-trace` on every cell, fixed env
above. If the two paired directions differ by >1 % or spread >1 %, run one
extra `A,B,B,A` block and report all; never keep only a favorable block. The
same binary with `GGML_CUDA_DECODE_WEIGHT_PREFETCH=0` is the control; published
baseline rows are context only, not paired evidence.

- **Prefill no-regression guard `pp2048` at d0, d16384, d65536** (headline
  shape; `--pp 2048 --tg 0`; builder batch guard should leave prefetch inert):
  ```bash
  bench/run.py b abs iter33-t1-pp-d0-off-r1 "$BIN/llama-bench" 0 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
  bench/run.py b abs iter33-t1-pp-d0-on-r1 "$BIN/llama-bench" 0 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
  bench/run.py b abs iter33-t1-pp-d0-on-r2 "$BIN/llama-bench" 0 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
  bench/run.py b abs iter33-t1-pp-d0-off-r2 "$BIN/llama-bench" 0 --pp 2048 --tg 0 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
  ```
  Repeat the same pattern with depth `16384` and `65536` and tags
  `iter33-t1-pp-d16k-*` / `iter33-t1-pp-d64k-*`.
- **Decode headline `tg128` at d0, d16384, d65536** (`--pp 0 --tg 128`; the
  primary accept metric):
  ```bash
  bench/run.py b abs iter33-t1-tg-d0-off-r1 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
  bench/run.py b abs iter33-t1-tg-d0-on-r1 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
  bench/run.py b abs iter33-t1-tg-d0-on-r2 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
  bench/run.py b abs iter33-t1-tg-d0-off-r2 "$BIN/llama-bench" 0 --pp 0 --tg 128 --reps 5 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
  ```
  Repeat for `16384` and `65536` with tags `iter33-t1-tg-d16k-*` /
  `iter33-t1-tg-d64k-*`.
- **Server continuous guard d0** (order-reversed blocks, same request/flags;
  guard only, not a substitute for `tg128`):
  ```bash
  bench/run.py server iter33-t1-srv-d0-off-r1 "$BIN/llama-server" \
    --np 1 --ctx 4096 --pp 512 --tg 64 --reps 3 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=0
  bench/run.py server iter33-t1-srv-d0-on-r1 "$BIN/llama-server" \
    --np 1 --ctx 4096 --pp 512 --tg 64 --reps 3 --dev ROCm0 --gtt-trace \
    --env GGML_CUDA_MMVQ_FQ=2 --env LLAMA_IDX_K_RAW=1 --env GGML_CUDA_DECODE_WEIGHT_PREFETCH=1
  # repeat on=1 then off=0 for r2 (order-reversed)
  ```
  Require identical `content_sha256`/`content_len`/predicted tokens and no
  >1 % decode regression; report GTT peak/tail.
- **Depth/capacity caveat:** d128K and d384K are **not measured** in this
  iteration and are out of scope (state unmeasured; do not project). d64K cells
  are the deepest measured; if a cell OOMs or headroom collapses unexpectedly,
  stop that cell and report the precondition failure, do not silently replace
  it. No traced long fills.

### Tier 2 — conditional attribution (no new driver)

If Tier-1 is positive but the mechanism is still ambiguous, the existing
`run.py p` d0 decode trace (kernel counts/time) is the only additional capture;
do not add a throwaway benchmark script or extend traces past 16K. Already-used
`GGML_CUDA_GRAPH_CHUNK_SIZE`/env controls remain off; do not change thresholds
or segment rules after seeing results.

## Accept criteria

1. **Primary speed bar:** at least one headline decode cell (`tg128` at d0,
   d16K, or d64K) shows **≥ +2.0 % e2e** for
   `GGML_CUDA_DECODE_WEIGHT_PREFETCH=1` vs `=0` in the same-session
   order-reversed paired mean, with **no measured cell regression >1 %** across
   `pp2048` d0/d16K/d64K, `tg128` d0/d16K/d64K, or the d0 server guard. Both
   paired directions must be directionally consistent; if one direction is
   <0 and the other >+2 %, run the extra `A,B,B,A` block; do not accept a
   single-block sign-flip. Headline is `pp2048` prefill at depth / `tg128`
   decode; do not substitute `pp512`.
2. **No below-bar exception is available for this mechanism:** TUNING-ROLES
   §What counts as an accept permits below-bar acceptance only for a patch
   that is bit-exact, **strictly removes work** (fewer kernels/bytes/memory),
   and **frees capacity that something else needs**. This prefetch is exact by
   construction (read-only weight loads) but **adds read traffic and a tiny
   allocation**; it removes no work and returns no ≥100 MB capacity. Therefore
   if the ≥2 % speed bar is not met, reject the patch even though it is exact;
   do not manufacture a capacity or removed-work claim.
3. **Quality/numerics:** Tier-0 Gemma KLD at the same-binary control floor
   (mean `0.000000`, max `≤4.3e-5`, 99.9 % floor, top-p 100 %, PPL identical),
   E4B PPL identical (`45.9449` class), Qwen4 greedy `content_sha256`/
   `content_len`/`predicted_n`/token digests identical, invalid env warns once
   and behaves off, optional `MUL_MAT --test` pass counts equal to baseline if
   run. No Qwen4 full-vocab KLD claim (host OOM precondition documented); no
   quality-improvement claim. Read-only prefetch kernel must not write any
   tensor or input; sentinel sink is its only write.
4. **Generic/off-path contract:** no model/layer/expert/shape hardcoding; env
   unset/`0` path identical in behaviour to today with no events/stream/sink
   allocation and no plan/kernel launch (reviewer + static proof); gate applies
   generically to any backend exposing the proc hook, not only Qwen4; Vulkan
   untouched; canonical dual build rc0; no patches/manifest/BENCHMARKS/README
   changes before acceptance; no PR/comment/push; all raw evidence under
   `$BENCH_ROOT/results/runs/iter33-*`, binary/build-igpu untouched; diff at
   `/tmp/opencode/iter33.diff`.
5. **Measurement validity:** `gpu-first` verified, `MemoryMax=27G`, busy guard
   idle, no builds/CPU-heavy jobs during runs, order-reversed interleaved pairs,
   sclk recorded (and checked for low-clock/traced rejects), traced throughput
   never quoted as e2e, `-r 5` for reportable rows, GTT peak/tail on cells,
   d0/16K/64K minimum cells attempted; any skipped/OOM cell reported as
   unmeasured, and d128K/384K explicitly unmeasured.

## Risks and what would prove the plan wrong

- **L2 capacity/bandwidth mismatch (largest):** gfx1152 has 1 MiB L2 and no
  Infinity Cache vs strix 32 MB; prefetched small-weight segments may be
  evicted before use, and the side stream's duplicate reads compete with a
  decode already at the ~100 GB/s roof. If Stage-0 trace shows prefetch
  executing but quick paired d0 is flat/negative, or Tier 1 shows no ≥2 % cell
  or any >1 % regression, the hypothesis is falsified for this part; stop/no
  ship rather than retuning.
- **CUDA graph capture/stream ordering:** side-stream fork/join across chunk
  cuts, event reuse, and capture/replay (`use_cuda_graph` replay bypasses the
  node loop) are correctness-critical. The implementer/reviewer must verify
  that captured chunks include the prefetch nodes with the hardened ordering
  (start after cut, join before each `ggml_cuda_graph_launch_chunk` and at
  graph end), that non-graph execution joins, and that concurrent-event/
  internal-async overlap is excluded. A trap, capture failure, or prefetch
  kernel absent in the `on` trace is a stop/fix, not a benchmark result.
- **Baseline divergence/scope creep:** strix's diff is on a tree with MMB/ovl
  side-stream helpers absent here; do not port those, do not resurrect
  `LLM_ARCH_QWEN4EXP` hardcoding, and do not fold `qwen4-shortrow-q8-matvec`
  edits into this patch (note our `_fq` patch already contains a
  `mul_mat_vec_q8_0_fq_rows` region; verify that item separately).
- **Buffer safety/ownership:** filter weights only (`GGML_BACKEND_BUFFER_USAGE_WEIGHTS`),
  device buffer type matching the context device, contiguous, data non-null,
  16-byte aligned, skip host/partial-offload buffers, dedupe pointers, read
  only `floor(bytes/16)` float4s; keep `pf_sink` a real allocated device float;
  create/destroy handles with device set. Violating any of these can read
  unowned memory or crash capture, not merely slow down.
- **Memory/headroom:** Qwen4 is tight (~174–360 MiB GTT; d64K caution). The
  patch adds only a 4-byte sink + events/stream, no weight copies; `--gtt-trace`
  on every paired cell guards for OOM/unexpected peak growth. A persistent
  growth >16 MiB or OOM stops the arm; no capacity return is claimed.
- **Thermal/trace bias:** tracing perturbs timing; d64K fills heat the box.
  Reconciled by Stage-0 untraced quick pairs, r5 same-session order-reversed
  pairs, recorded sclk, and treating traced throughput as diagnostic only.
  Abort/redo confounded runs rather than patching results; no builds beside
  measurements.
- **What would prove the plan wrong:** the prefetch plan is empty/no kernel
  launches on Qwen4 decode; quick paired d0 is ≤+0.5 % or regresses >1 %;
  trace shows main-stream serialization; Tier 1 fails ≥2 % on all decode cells
  or regresses any cell >1 %; quality/digest gates fail; or the measured result
  is explained by extra read traffic/latency rather than hidden small-weight
  latency. Then no production patch is carried and published docs remain
  unchanged.

## Next if it fails

1. **Stop/no-ship:** delete probe worktree/branch (`$BENCH_SRC/llama-iter33`,
   `iter33-qwen4-decode-prefetch`) and candidate binaries/build copies after
   preserving `/tmp/opencode/iter33.diff` and raw runs
   `$BENCH_ROOT/results/runs/iter33-*`; leave baseline `d830ee1d3` and
   `build-igpu/bin` untouched; record the falsified/unsupported 1 MiB-L2/8-CU
   transfer in the result/evidence doc; no patches/manifest/BENCHMARKS/README
   changes.
2. **Re-rank (do not improvise):** next queued high target is
   **`muse-adaptive-draft-length`** (strix `--spec-draft-adaptive`, upstream
   issue #34109; deep iter30 acceptance 39/321=12.15 %, shallow ~43.5 % must
   not regress). Then medium **`qwen4-shortrow-q8-matvec`** (separate from this
   arm; verify whether the existing `mul_mat_vec_q8_0_fq_rows` in carried
   patch 5 already covers it) and **`gdn-chunk-fusion-v2`** (override-map + LDS
   staged x/output norm; prior graph-gather attempt −1.6 % @16K/+0.6 % @64K;
   target ~1–3 % prefill / 0 % decode with KLD `--chunks1 --ub512` and pp2048
   ≥2 % gate).
3. **If Stage-0 shows a small positive but under-bar result:** stop and report
   it as evidence for a separate plan; do not silently tune prefetch block
   count/segment threshold or bundle another strix mechanism. Reopen only with a
   new measured rationale.
