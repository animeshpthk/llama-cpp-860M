# TUNING-VERDICT — iter33

Verdict: **accept**

Reviewed plan `bench/results/TUNING-PLAN-iter33.md`, diff `/tmp/opencode/iter33.diff`
(sha256 `4b5e42ec...`, worktree `$BENCH_SRC/llama-iter33`, branch
`iter33-qwen4-decode-prefetch` from `d830ee1d3`), build log
`/tmp/opencode/iter33-build.log`, object comparison `/tmp/opencode/iter33-objcmp.txt`,
and binary shas `/tmp/opencode/iter33-shas.txt`.

## Summary

The diff implements exactly the approved single mechanism: a default-off,
generic, read-only side-stream prefetch of small decode weights in
`ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`, and
one proc-address hook in `src/llama-context.cpp` (+183/−0, no Vulkan or other
files). The env gate (`GGML_CUDA_DECODE_WEIGHT_PREFETCH`), the off path, the
graph chunk-cut fork/join ordering, capture/replay path, read-only kernel
filters, and the test matrix all match the plan. Static proof shows only
expected build/path relocation differences in device objects and no existing
kernel metadata/symbol/body changes. I found no blocking or should-fix defects.
Non-blocking notes and the tester's Stage-0 obligations are below.

## Plan conformance and genericity

- **Scope:** exactly the three plan-named files, no `patches/`, manifest,
  `BENCHMARKS.md`, `README.md` or harness edits; Vulkan untouched
  (`iter33.diff`, `iter33-shas.txt`).
- **Off path (`unset`/`0`):** `weight_prefetch` stays `false`; the setter only
  assigns the bool and allocates nothing (`ggml-cuda.cu:4459-4470`); `pf_on` is
  false so the plan is empty, `pf_step` is never called, `pf_join` is a no-op,
  and the destructor cleanup block is skipped (`ggml-cuda.cu:1026-1042`). No
  events/stream/sink allocation, plan build or kernel launch.
- **Genericity:** no `LLM_ARCH_*`, model/layer/expert/shape hardcoding; only
  generic constants (`>4` decode-column guard, 4 MiB big-node threshold, 16
  segments, 16×256 kernel grid) and device gates (`GGML_CUDA_CC_IS_RDNA3_5`).
  The `llama-context.cpp` hook is queried per backend and enabled only through
  a proc address that only the CUDA registry exposes; no model-arch condition,
  no Vulkan path.
- **Env parse:** once via a function-local static in `llama-context.cpp:178-192`;
  invalid values emit one `LLAMA_LOG_WARN` and return false. Called only in the
  `!hparams.vocab_only` backend-init loop (`llama-context.cpp:578`), which is
  the only place CUDA backends exist.

## Correctness notes (no blocking defect)

- **Plan build is null-safe:** `ggml_cuda_prefetch_weight_bytes` excludes
  `src[0] == nullptr`; `ggml_cuda_prefetch_build` short-circuits on
  `bytes < sizeof(float4)` before dereferencing `w`, and
  `ggml_cuda_prefetch_readable` checks non-null/contiguous/16-byte
  alignment/buffer type before `seen.insert(w->data)` (`ggml-cuda.cu:2706-2767`).
  Deduplication is per segment, capped at 16 segments, byte count rounds down
  to `sizeof(float4)`, and only `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` tensors in
  the device's CUDA buffer type are included.
- **Decode guard is correct for the target:** `ggml_nrows(src[1]) > 4` for
  `MUL_MAT` and `src[2]->ne[1] > 4` for `MUL_MAT_ID` (ids ne[1] is the token
  count per `ggml.c:3549`). Qwen4's HFN/HC matmul has `nt = n_tokens` rows
  (1 at decode, >4 at prefill), and the MTP `eh_proj` reshape has
  `hc*n_tokens = 4*1 = 4` (not >4) at decode; prefill returns an empty plan as
  intended.
- **Read-only kernel:** `ggml_cuda_prefetch_kernel` only reads
  `args.n[s] = floor(bytes/16)` `float4`s from weights already validated as
  device-readable, contiguous, 16-byte-aligned and in bounds; the only write is
  `*sink = acc` under an exact floating-point sentinel condition, to the real
  4-byte `cudaMalloc` sink (`ggml-cuda.cu:2692-2704`). No output tensor is
  touched.
- **Graph fork/join ordering:** `pf_step(i)` is placed after the chunk-cut
  `#endif` and before node execution (`ggml-cuda.cu:2907-2916`); `pf_join()` is
  called once before the chunk-cut `ggml_cuda_graph_launch_chunk`
  (`ggml-cuda.cu:2908`), once after the node loop before the final
  `ggml_cuda_graph_launch_chunk`/capture end (`ggml-cuda.cu:3005`, final launch
  at `3010`), and in direct execution before return. Thus a cut joins only the
  previous chunk's prefetch; the next segment forks into the new capture.
  `pf_r`/`pf_open` are per-call locals inside the evaluation block, so the
  replay path (`use_cuda_graph && !cuda_graph_update_required`) neither reads
  stale state nor needs host dispatch; the captured graph chunks carry the
  fork/join and kernel.
- **Guards:** `pf_on` excludes non-empty `stream_ctx.concurrent_events`, open
  internal async and non-RDNA3.5 devices (`ggml-cuda.cu:2875-2877`); the setter
  and destructor set the device around event/stream/sink creation/destruction
  (`ggml-cuda.cu:1026-1042`, `4459-4468`); event creation uses
  `cudaEventDisableTiming`, stream uses `cudaStreamNonBlocking`. Destructor
  cleanup is gated on any handle being non-null and clears fields.
- **Off-path static proof:** 174/174 objects common; 164/164 device metadata
  unchanged, 164/164 device symbols equal, 164/164 outer `.text` equal; 0
  added/removed kernel metadata entries; 0 non-path disassembly diffs; the 82
  raw device `.text` diffs are PC-relative/immediate-only plus `no_device_code`
  path-string length differences (`iter33-objcmp.txt`). Diff adds no code to
  existing kernel bodies.
- **Build:** canonical dual HIP+Vulkan build reached `[665/665]`/packaging and
  lists gfx1152 ROCm0 and Vulkan device; candidate/baseline binary shas
  recorded in `iter33-shas.txt` (baseline `build-igpu/bin` hashes unchanged in
  the record).

## Findings by severity

### Blocking
None.

### Should-fix
None.

### Low / non-blocking notes
1. **Stage-0 stop/continue rule has a small undefined cell (plan text only; no
   diff change required).** `TUNING-PLAN-iter33.md:380-392`: if the quick paired
   combined ratio is in `(+0.5 %, +1.0 %)` with one direction negative but not
   worse than `-1.0 %`, the rule does not say continue, run the extra block, or
   stop. Conservative reading is stop/no-ship; tester should treat that cell as
   stop (or ask planner) rather than improvise. No code fix needed.
2. **HIP capture event-reuse is a residual risk already covered by the
   pre-registered Stage-0 stop.** Within one chunk capture `pf_ev[0]` can be
   re-recorded for each segment and `pf_ev[1]` is reused across chunk captures
   (`ggml-cuda.cu:2885-2896`). The pattern matches existing baseline capture
   event usage, but HIP relaxed capture with a dedicated `pf_stream` is first
   proven on GPU here. Stage-0 already requires `ggml_cuda_prefetch_kernel`
   count > 0 with rc0/no trap and no serialization; a capture/event error is a
   stop/fix per plan, not a benchmark result.
3. **Raw object SHA differences are relocation/path noise, not off-path
   behavior change.** `iter33-objcmp.txt` reports `raw_object_sha_equal=0/174`
   and raw device `.text` diffs in 82/164 objects, but normalized disassembly
   shows only `pc-relative/immediate-only` and `no_device_code` path-string
   length changes, with 0 non-path diffs. Worth keeping that distinction in the
   evidence note.
4. **Gemma KLD is control-floor only for the changed path; decode-path quality
   is carried by E4B PPL and Qwen greedy digest.** This is explicitly stated in
   the plan (`TUNING-PLAN-iter33.md:396-399, 409-434`) and is acceptable for a
   read-only weight-load kernel, but the evidence doc should not describe the
   Gemma KLD run as exercising prefetch (prefill returns an empty plan).

## Test matrix / accept criteria

- **Project-rule compliant:** primary bar is `>= +2.0 %` e2e on at least one
  headline `tg128` cell at d0/16K/64K with no cell regression `>1 %` across
  prefill, decode and server guard, both directions consistent,
  order-reversed interleaved arms, same-binary control
  (`TUNING-PLAN-iter33.md:452-460, 517-557`). The plan explicitly rules out a
  below-bar exception because prefetch is exact by construction but adds read
  traffic and does not remove work or return >=100 MB capacity
  (`TUNING-PLAN-iter33.md:528-535`) — correct per `TUNING-ROLES.md` §What counts
  as an accept.
- **Commands are compatible with `bench/run.py`:** `b abs`
  (`--pp/--tg/--reps/--dev/--env/--gtt-trace`), `p`, `k`
  (`--env-base/--env-test/--ctx/--chunks/--ub/--kv/--dev`), `ppl`, `server`,
  and `op --test` all exist with the used flags (`bench/run.py:3687-3985`,
  `cmd_op`: `--test` supported).
- **Quality gates adequate:** Gemma KLD same-binary control floor, E4B
  `--ub 1 --chunks 1` decode-path PPL, Qwen4 greedy server digest, invalid-env
  single-warning test, optional `MUL_MAT --test`; no Qwen4 full-vocab KLD claim
  (host OOM documented), no quality-improvement claim.
- **Stage-0 trace + quick paired screen:** trace must show
  `ggml_cuda_prefetch_kernel` in the decode window and no serialization; quick
  `A,B,B,A` d0 screen with pre-registered stop/continue rules and
  `--gtt-trace` capacity/OOM check. Depth caveat (d64K deepest, d128K/384K
  unmeasured) is explicit.

## Next target

`muse-adaptive-draft-length` (next queued high in `bench/HANDOFF.md` /
`bench/checklist.json`), then the medium `qwen4-shortrow-q8-matvec` and
`gdn-chunk-fusion-v2`; appropriate and matches the plan's "Next if it fails"
(`TUNING-PLAN-iter33.md:604-625`).

## Required fixes

None. On accept, the tester may proceed to Stage-0 in the plan order, applying
the conservative stop interpretation for note 1 and treating any HIP
capture/event failure or missing prefetch kernel in the trace as the
pre-registered stop condition.
