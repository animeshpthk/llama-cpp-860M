# MEMORY-VERDICT-A 2026-12-16 — Patch candidate A (mmproj compute release)

**Verdict: accept** (ready for tester; no blocking code defects found)

**Post-measure owner decision (2026-12-16): rejected/dropped.** Owner declined
the capacity exception: the release does not drop peak allocation and image
loading is slightly slower. Branch deleted; worktree restored to
`tools/kld-stream` (`fca76e14b`); see `MEMORY-EVIDENCE-2026-12-16.md`.

Scope reviewed: worktree `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, branch `iter19-mem-mmproj-release`, commit `c78c33b48` on `fca76e14b` (baseline `89504443d`), 7 files +80/−4, plus plan `bench/results/MEMORY-PLAN-2026-12-16.md` §"Patch candidate A" and implementation note `bench/results/MEMORY-IMPLEMENT-A-2026-12-16.md`. Read-only review: no GPU, no build, no edits.

## Plan conformance

- **Gate/default-off** — `tools/mtmd/mtmd-subcontext.cpp:71-72`: `MTMD_RELEASE_COMPUTE` read once in `mtmd_backends` constructor; unset or `0` ⇒ `release_compute_enabled == false`. `mtmd_backends::release_compute()` (`mtmd-subcontext.cpp:170-178`) returns immediately when disabled; `last_graph_sig` untouched. Off path does not free or re-reserve anything (`mtmd.cpp:2850-2877, 4881-4893` call a no-op), lifetime/timing unchanged except a 2-iteration NULL-pointer check in `ggml_gallocr_alloc_graph` (`ggml-alloc.c:1074-1079`).
- **Release point** — only after the three public encode wrappers return success (`res == 0`), inside the existing `compute_mutex`: `mtmd_encode_chunk` (`mtmd.cpp:2850-2863`), `mtmd_encode` (`mtmd.cpp:2865-2877`), `mtmd_batch_encode` (`mtmd.cpp:4881-4893`). Output copy to host vectors (`mtmd-subcontext.cpp:3119-3165`, debug dump `:3535-3555`, audio code readbacks `:3172-...`) and `ggml_backend_sched_graph_compute()` synchronization happen before return; `ggml_backend_sched_free_compute_buffers()` also synchronizes before freeing (`ggml-backend.cpp:2702-2707`).
- **No nested/tile release** — canvas tile loop (`mtmd.cpp:2650-2666`) and multi-stage audio/ref encodes (`mtmd.cpp:2679-2833`, `mtmd-subcontext.cpp:1083-1096`) live inside `mtmd_subcontext::encode`, which does not release. No public wrapper calls another public wrapper. Release happens once per top-level call.
- **Deviation** — release at public wrappers rather than end of `mtmd_subcontext::encode` is the plan's explicitly allowed nested-call resolution (plan lines 136-138). `mtmd.cpp` is a 7th file beyond the plan's list; documented in the implement note.
- **Generic** — no model/layer/shape constants; pgrep finds `MTMD_RELEASE_COMPUTE` only in `mtmd-subcontext.{h,cpp}`. No kernel/arithmetic changes. Commit message (`COMMIT_EDITMSG`) has no upstream `#<n>` or `@user`. Build reported rc=0 for the five binaries.

## Correctness review

- `ggml_gallocr_free_buffers` (`ggml-alloc.c:536-557`): frees each distinct `vbuffer *` once (duplicate ids from shared `buf_tallocs` skipped by pointer compare), then NULLs all entries. `ggml_vbuffer_free(NULL)` is safe (`ggml-alloc.c:400-408`). Zero-buffer/empty-chunk case safe. `buf_tallocs`, `bufts`, `hash_set/hash_values`, `node_allocs`, `leaf_allocs` retained; `ggml_gallocr_free` still dedupes `buf_tallocs` and skips NULL buffers — no leak/double-free.
- Re-reserve after free: `ggml_gallocr_reserve_n_impl` resets tallocrs (`:862-864`) and replans the graph (`:867`), sees `buffers[i] == NULL` ⇒ `realloc = true` (`:934`), allocates fresh vbuffers; shared-buft ids copy the just-allocated pointer (`:924-931`). `node_allocs`/`leaf_allocs` rewritten for the new graph; `last_graph_sig = 0` guarantees the next `mtmd_backends::alloc_graph()` (`mtmd-subcontext.cpp:148-159`) calls `ggml_backend_sched_reserve()` before `alloc_graph`, so no stale node buffer ids are used. Repeated encode/release cycles are structurally supported.
- `ggml_gallocr_alloc_graph` guard (`ggml-alloc.c:1071-1080`): NULL buffer forces realloc; single-buffer auto-reserves, multi-buffer declines safely (`return false`) so the scheduler's reserve fallback (`ggml-backend.cpp:2186-2223`) runs instead of dereferencing NULL. Existing callers unaffected (off path buffers non-NULL).
- Scheduler state after `ggml_backend_sched_free_compute_buffers` (`ggml-backend.cpp:2702-2707`): synchronizes, frees galloc buffers, sets `is_alloc = false`; `get_buffer_size`/`get_mem_compute` return 0 for NULL buffers (`ggml-alloc.c:1131-1133`) — acceptable per plan. `mtmd_subcontext::encode` calls `ggml_backend_sched_reset()` at `:1118` before `alloc_graph`, and `mtmd_audio_log_mel` does its own reserve (`mtmd-subcontext.cpp:729-740`), so the next reserve/alloc rebuilds plans and hash/copies correctly. Cached HIP/CUDA graphs re-check node data pointers/graph uid (`ggml-cuda.cu:2406-2452`), so reallocated buffers cannot launch a stale captured graph.
- `mtmd_backends` object (and `audio_preproc->mel_config.sched` pointer) stays valid because option (a) keeps the scheduler; only buffers are freed. No dangling scheduler pointer.
- `no_alloc`/empty-buffer and single-buffer (`--no-mmproj-offload`, CPU-only) paths handled safely; `ggml_vbuffer_free(NULL)` and the new guard cover them.
- API exports: `GGML_API` on `ggml_gallocr_free_buffers` (`ggml-alloc.h:74-75`) and `ggml_backend_sched_free_compute_buffers` (`ggml-backend.h:387-388`); definitions match header linkage; includes present (`mtmd-subcontext.cpp:17` `<cstdlib>`, `ggml-backend.cpp:13` `ggml-alloc.h`). No UB/type/alignment issues.

## Findings (none blocking)

### Medium / tester-matrix gaps (measurement contract)

1. **Missing `--no-mmproj-offload` arm in the Patch A matrix.** Plan accept criteria #3 requires "`--no-mmproj-offload` behavior unchanged". On CPU-only the scheduler has `n_buffers == 1` (`mtmd-subcontext.cpp:96-108`), exercising the single-buffer branch of the new `ggml_gallocr_alloc_graph` guard. Add gate-off vs gate-on smoke/equality run (`--no-mmproj-offload --temp 0 --seed 42`).
2. **`MTMD_DEBUG_EMBEDDINGS` dump is per `mtmd_subcontext::encode` call** (`mtmd-subcontext.cpp:3535-3555`): for canvas-tiled/multi-entry images the file is overwritten by the last tile/entry. Use a path value, verify `image_batches` from the log, and treat deterministic greedy tokens (`--temp 0 --seed 42 -n 64`) as the authoritative full-output equality gate; use a single-batch shape for embeddings sha if canvas tiling occurs.
3. **GTT idle post-encode plateau.** `GttSampler.summary()` `tail_median` is over the last 3.0 s (`bench/run.py:219-230`), and `mmproj.py` has no hold; `llama-mtmd-cli` exits shortly after decode, so tail median mixes post-encode with process-exit-to-baseline samples. Read the 0.1 s samples in `gtt-trace-*.json` between encode completion and process exit for the plateau delta (or use a hold/shaped probe), not only `gtt_tail`.
4. **Plan KLD command omits `--dev ROCm0`.** Add `--dev ROCm0`; note text KLD is a same-binary null for `MTMD_RELEASE_COMPUTE` (llama-perplexity never constructs `mtmd_backends`), while the path-specific numeric gate is embeddings sha + greedy equality.
5. **Capacity exception still needs owner confirmation.** Plan #3 pre-registers the capacity variant (bit-exact + ≥100 MiB idle GTT return + hot encode/total no regression, fail >2 %); Patch A re-reserves, so review must accept that reading if measured saving and hot-path bars hold; otherwise reject.

### Low

6. `ggml_backend_sched_free_compute_buffers` leaves `sched->is_reset == false`, stale hash/copy entries, and old graph tensors with dangling `data`/`buffer` pointers; current mtmd callers reset before next encode, but the public API comment should warn that next use must reserve/reset. Not reachable through Patch A paths.
7. Audio generation/streaming public APIs call `sctx->encode` directly and never call `release_compute`; gate=1 is a no-op there (documented limitation); vision and audio-input encode are covered.
8. No unit test for `ggml_gallocr_free_buffers` / repeated reserve/alloc; optional follow-up alloc test.

## Release-to-test decision

**Accept for tester.** Matrix must add the `--no-mmproj-offload` off/on arm, use greedy equality as authority, read GTT JSON plateau between encode completion and exit, add `--dev ROCm0` to KLD, and measure hot encode/total regression + ≥100 MiB idle drop.
