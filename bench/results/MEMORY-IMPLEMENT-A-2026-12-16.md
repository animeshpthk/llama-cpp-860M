# MEMORY-IMPLEMENT-A 2026-12-16 — Patch candidate A (mmproj compute release)

Status: implemented, built (compile/build only; no GPU run). Target tree
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`, branch
`iter19-mem-mmproj-release` based on `fca76e14b`, commit
`c78c33b48` ("mtmd: add env-gated compute buffer release after encode").
Worktree clean after commit.

## Mechanism

Chose option (a): small ggml-alloc/backend APIs + mtmd gate, keeping the
existing `mtmd_backends::sched` object and all stored pointers (notably
`audio_preproc->mel_config.sched`) valid.

- `ggml_gallocr_free_buffers(galloc)` frees each `galloc->buffers[i]` vbuffer
  once (duplicate buffer ids sharing a `vbuffer` are skipped) and sets the
  entries NULL, keeping `buf_tallocs`/hash/node/leaf plans so the next
  `ggml_gallocr_reserve_n` reallocates. `ggml_gallocr_alloc_graph` now also
  treats a NULL buffer entry as needing realloc, so a forgotten reserve cannot
  dereference a freed buffer (multi-buffer returns false as before, letting the
  scheduler reserve fallback run).
- `ggml_backend_sched_free_compute_buffers(sched)` calls
  `ggml_backend_sched_synchronize(sched)`, then
  `ggml_gallocr_free_buffers(sched->galloc)`, then clears `sched->is_alloc`.
- `mtmd_backends` reads `MTMD_RELEASE_COMPUTE` once in its constructor
  (`atoi` non-zero enables; unset/0 off). `mtmd_backends::release_compute()`
  returns immediately when disabled, otherwise frees the scheduler compute
  buffers and sets `last_graph_sig = 0` so the next `alloc_graph` calls
  `ggml_backend_sched_reserve` and reallocates.
- Release happens only at the three public encode wrappers after success
  (`res == 0`), inside the existing `compute_mutex`, after output embeddings
  have been copied out by `ggml_backend_tensor_get`:
  - `mtmd_encode`
  - `mtmd_encode_chunk`
  - `mtmd_batch_encode`
  No release in `mtmd_subcontext::encode`, so the canvas tile loop in
  `mtmd_encode_impl` and internal multi-stage/ref encodes pay one reserve per
  public call, not per tile/stage.

## Files changed

- `ggml/include/ggml-alloc.h`
- `ggml/include/ggml-backend.h`
- `ggml/src/ggml-alloc.c`
- `ggml/src/ggml-backend.cpp`
- `tools/mtmd/mtmd-subcontext.h`
- `tools/mtmd/mtmd-subcontext.cpp`
- `tools/mtmd/mtmd.cpp`

Diff stat: 7 files changed, 80 insertions(+), 4 deletions(-).

## Exact line locations (post-commit)

- Gate read once: `tools/mtmd/mtmd-subcontext.cpp:71-72` in
  `mtmd_backends::mtmd_backends`.
- Gate field/method declarations: `tools/mtmd/mtmd-subcontext.h:56-57,70-71`.
- Release dispatch: `tools/mtmd/mtmd-subcontext.cpp:170-179`
  (`mtmd_backends::release_compute`).
- Public call sites: `tools/mtmd/mtmd.cpp:2853-2863` (`mtmd_encode_chunk`),
  `tools/mtmd/mtmd.cpp:2865-2875` (`mtmd_encode`), `tools/mtmd/mtmd.cpp:4881-4891`
  (`mtmd_batch_encode`).
- ggml APIs: `ggml/include/ggml-alloc.h:74-75`,
  `ggml/src/ggml-alloc.c:536-557`, `ggml/src/ggml-alloc.c:1071-1080`;
  `ggml/include/ggml-backend.h:387-388`,
  `ggml/src/ggml-backend.cpp:2702-2708`.

## Nested / non-releasing encode paths audited

- `mtmd_encode_impl` canvas loop (`mtmd.cpp:2650-2665`): calls `encode_batch`
  per tile; release is only in public `mtmd_encode` after the loop.
- `mtmd_encode_chunk_impl`: image path delegates to `mtmd_encode_impl`; audio
  paths call `mtmd_audio_batch_encode`, `cbx_ref_encode`, `voxcpm2_ref_encode`,
  `mtmd_fish_s2_ref_encode`, `mtmd_qwen3tts_ref_encode` (some make multiple
  `ctx->ctx_*->encode` calls); release only once in public
  `mtmd_encode_chunk` after success.
- `mtmd_batch_encode_impl` calls `mtmd_encode_chunk_impl`; release only once in
  public `mtmd_batch_encode`.
- `mtmd_subcontext::encode` internal recursive calls (`encode_kokoro`,
  `encode_gen_wav_pieces`, vocoder stage, etc.) are intentionally not
  release points.
- Audio gen/streaming public APIs (`mtmd_gen_audio_process`,
  `mtmd_audio_stream` paths, etc.) call `sctx->encode` directly and were not
  changed; they are outside the three named encode entry points and can be
  multi-stage per frame. If capacity after audio gen matters, releasing at
  those top-level entry points would need a separate decision.

## Build

Command (inside steambox):

```bash
distrobox enter steambox -- bash -lc 'cd /var/home/fine/llama-swap/bench/direct/src/llama-fork-dual && ninja -C build llama-bench llama-perplexity llama-server llama-mtmd-cli test-backend-ops'
```

rc=0. Binary mtimes (built tip):
- `build/bin/llama-bench` 2026-12-16 04:33:27 +0530
- `build/bin/llama-perplexity` 2026-12-16 04:33:27 +0530
- `build/bin/llama-server` 2026-12-16 04:33:27 +0530
- `build/bin/llama-mtmd-cli` 2026-12-16 04:33:27 +0530
- `build/bin/test-backend-ops` 2026-12-16 04:34:01 +0530

No GPU benchmarks, KLD, or timings run (tester owns GPU).

## Deviations / risks

- Implemented option (a) rather than recreating the scheduler, to keep the
  scheduler pointer stored in `audio_preproc->mel_config.sched` valid.
- Release is after success only (`res == 0`); a failed encode leaves any
  allocated compute buffers in place (matches "after success").
- `ggml_gallocr_alloc_graph` gained a NULL-buffer realloc check as a safety
  guard; off path is identical because buffers are non-NULL.
- With gate on, each top-level encode pays one `ggml_backend_sched_reserve`
  (and any subsequent `mtmd_audio_log_mel` call re-reserves its graph); this is
  the intended re-reserve cost to measure in the tester matrix.
- `get_mem_compute()`/logged compute buffer size reports 0 after a release
  until the next reserve; context-init log line is unaffected.
