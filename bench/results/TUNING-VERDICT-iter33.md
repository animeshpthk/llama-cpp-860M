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

# Verdict addendum — iter33 Stage-0 guard amendment (re-review, 2026-12-20)

Verdict: **still accept**

Reviewed amended diff `/tmp/opencode/iter33.diff` (sha256
`2614ba57e8c57ae0c974d203f632d0869f4a2702455cb219a6eaff01106a1e2a`, +194/0,
3 files), worktree `$BENCH_SRC/llama-iter33` (branch
`iter33-qwen4-decode-prefetch`, uncommitted 3 files), plan amendment
`bench/results/TUNING-PLAN-iter33.md:116-150`, Stage-0 diagnostics
`bench/results/TUNING-EVIDENCE-iter33.md:116-152`, post-amendment build
`/tmp/opencode/iter33-build-fix.log`, `/tmp/opencode/iter33-shas.txt`,
`/tmp/opencode/iter33-objcmp.txt`, `/tmp/opencode/iter33-guard-check.txt`.

## What changed since the original accept

Only `ggml_cuda_prefetch_build` in `ggml/src/ggml-cuda/ggml-cuda.cu:2728-2747`
(+11 lines, host-side, no device code): a pre-scan sets `has_mul_mat_id` if any
node is `GGML_OP_MUL_MAT_ID`; the guard loop then uses
`MUL_MAT_ID && (src[2] == nullptr || src[2]->ne[1] > 4)` when one exists, and
falls back to `MUL_MAT && src[1] != nullptr && ggml_nrows(src[1]) > 4` only when
none exists. Everything else in the diff is byte-for-byte the accepted content
(`common-context.cuh:302-306`, `ggml-cuda.cu` kernel/plan/args at 2681-2726,
fork/join ordering at 2886-2927/3015-3016, setter/proc hook at 4467+,
`src/llama-context.cpp:177-192,575-587`). The only post-debug cleanup was in
`ggml-cuda.cu`; `libllama.so` sha `71211c35...` is unchanged across the debug
and final builds, confirming `llama-context.cpp` and the hook/off path were not
touched by the amendment.

## Guard amendment verification

- **Matches the approved plan:** `TUNING-PLAN-iter33.md:136-148` specifies
  `MUL_MAT_ID` `src[2]->ne[1] > 4` (or null `src[2]`) when any `MUL_MAT_ID`
  exists, and the per-`MUL_MAT` `ggml_nrows(src[1]) > 4` fallback only when no
  `MUL_MAT_ID` exists; implementation is exactly that, in that order, returning
  the empty plan on the first violating node.
- **`ids->ne[1]` is the token count:** `ggml.c:3504-3506` documents
  `ids -> [n_expert_used, n_tokens]` and `ggml.c:3548-3549` asserts ids is 2-D
  and `ids->ne[1] == b->ne[2]`, so `ne[1]` (= `ggml_nrows(ids)`) is the true
  token count per `ggml_mul_mat_id`. Decode `ne[1]=1` passes; prefill
  `ne[1]>4` returns empty.
- **Generic, no hardcoding:** no model/layer/expert/shape constants; the gate is
  a graph-shape property (`MUL_MAT_ID` presence/token count), not an arch check.
  The null-`src[2]` branch is conservative (returns empty) and is defensive only
  because `ggml_mul_mat_id_ext` asserts ids non-null.
- **Case matrix (`iter33-guard-check.txt`):** decode-MoE with PLE
  `MUL_MAT nrows=16` + `MUL_MAT_ID tokens=1` → non-empty; prefill-MoE tokens=8
  → empty; boundary 4 → non-empty, 5 → empty; dense decode rows=1 → non-empty;
  dense prefill rows=8 → empty; null ids → empty (7/7 pass; host-side mirror of
  the exact logic, not compiled code — Stage-0 trace is the compiled-path proof).
- **Off/`0` path unchanged:** guard runs only when `pf_on` is true
  (`ggml-cuda.cu:2886-2889`); `weight_prefetch=false` still skips plan build and
  all event/stream/sink creation, `pf_join` is a no-op, destructor block is
  skipped. No new allocation, no kernel-body change (`iter33-objcmp.txt`: 0
  metadata/symbol diffs, 0 non-path disasm diffs, outer `.text` 164/164 equal
  for device objects).
- **Debug diagnostics removed:** zero matches for `iter33`, `iter33-pf`,
  `GGML_CUDA_PREFETCH_DEBUG` in `ggml/src/ggml-cuda/` and `src/`; `iter33-shas.txt`
  "debug absence" = 0. Final candidate `libggml-hip.so.1.3.0` sha
  `860d2463...` differs from the debug-instrumented `427631ee...`; build log
  shows only the incremental `ggml-cuda.cu.o` rebuild and relink through
  `[131/132]`/packaging `build 13526`, rc logged clean, and baseline
  `build-igpu/bin` hashes unchanged in `iter33-shas.txt:30-35`. `iter33.diff`
  sha matches the one recorded (`2614ba57...`).

## New-defect check (none found)

- **Mixed dense+MoE graph with dense `MUL_MAT` rows>4 and `MUL_MAT_ID` tokens≤4:**
  not a real prefill case — `MUL_MAT_ID`'s `ids->ne[1]` is the batch token count
  for the whole graph, so a ≤4-token MoE graph is decode-sized and the dense
  `nrows>4` is the flattened-heads pattern the amendment intentionally allows.
  No safety impact: prefetch is read-only and the plan builder stays bounds-
  /alignment-checked.
- **`src[2]` access on non-`MUL_MAT_ID` nodes:** only dereferenced inside the
  `n->op == GGML_OP_MUL_MAT_ID && ...` branch; non-`MUL_MAT_ID` nodes never
  touch `src[2]`. `src[1] != nullptr` is checked before `ggml_nrows` in the
  dense fallback.
- **Plan/evidence consistency:** the interim evidence's debug lines
  (`[iter33-pf] build guard=MUL_MAT node=node_498 op=MUL_MAT nrows=16
  nodes=5512`, `pf_on=1 plan_empty=1`) are consistent with the amendment's
  diagnosis. Evidence still describes the *pre-amendment stopped* Stage-0 run;
  it must be updated after the tester re-runs Stage-0 (see below).

## Updated low notes (non-blocking)

1. **Supersede the old decode-guard bullet.** The original verdict's statement
   that Qwen4's decode `MUL_MAT` rows are 1/4 is wrong for PLE (observed 16);
   treat the amended guard as authoritative. Line references in the original
   verdict for `ggml-cuda.cu` after ~line 2678 are shifted +11 in the current
   diff (guard 2728-2747, `pf_on` 2886-2889, `pf_step` 2900-2911, cut
   `pf_join` 2919, end `pf_join` 3016, setter ~4467-4478).
2. **Dense fallback is still conservative (pre-existing, not a regression):**
   a dense (no-`MUL_MAT_ID`) graph with flattened-head `MUL_MAT` rows>4 at decode
   still returns an empty plan. Acceptable; not changed by this amendment.
3. **Stage-0 must re-run on the amended non-debug binary.** Tester should
   re-run Stage-0 step 1 (`off`/`on` d0 trace) recording the new
   `libggml-hip.so.1.3.0` sha `860d2463...`, require
   `ggml_cuda_prefetch_kernel` count >0 in the `on` trace with rc0/no trap/no
   serialization, confirm `strings libggml-hip.so.1.3.0` has no `iter33-pf`/
   `GGML_CUDA_PREFETCH_DEBUG`, then Stage-0 step 2 and (on continue) Tier 0/1
   exactly as the plan specifies. Optional extra confidence: confirm the
   `pp2048`/prefill arm's plan stays empty (trace shows no prefetch kernel) —
   the pre-registered `pp2048` no-regression guard remains the required check.
4. **Evidence doc update:** replace "Stage-0 stopped" with the re-run outcome
   and note the debug-binary hashes belong to the diagnostic run only, not the
   candidate under test.

## Required fixes

None. The amended diff is accepted; proceed to Stage-0 re-run on the rebuilt
candidate per the plan's pre-registered order and stop rules.
