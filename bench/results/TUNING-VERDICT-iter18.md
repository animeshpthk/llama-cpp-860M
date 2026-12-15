# TUNING-VERDICT iter18 — BF16-native mmproj vision graph (re-review)

**Verdict: accept** (previous should-fix findings resolved; production diff is
ready for the approved tester GPU matrix. Remaining items are minor / non-blocking
notes.)

No code or GPU work was touched. Reviewed baseline `89504443d`, production
`0e20ba4dd` + revise `784d22660`, test-only `e1bf075c3`; source inspection in
`/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`.

## Reviewed state

- Test-only split remains clean: `MTMD_DEBUG_TOKENS` exists only in
  `tools/mtmd/mtmd-cli.cpp:225,233-235`; production files do not reference it.
- Off path (`MTMD_BF16_GRAPH` unset/`0`) is unchanged: the gate in
  `tools/mtmd/mtmd-graph.cpp:120-136` is entirely inside
  `if (mtmd_bf16_graph_requested())`; no `ggml_set_compute_type`, no preflight,
  no new probe work, old `build_attn` ordering unchanged. `mtmd_tensor_get_f32`
  (`mtmd-subcontext.cpp:27-37`) preserves F32 output contract for both paths.
- Build/tests reported by implementer: canonical dual-backend build rc=0;
  `NORM` 108/108, `NORM_MUL_ADD` 102/102, `MUL_MAT --case type_dst=bf16` 22/22,
  `FLASH_ATTN_EXT` 4546/4546, `test-mtmd-impl` 30 tests/895 assertions,
  `test-mtmd-c-api` OK; smoke with `MTMD_BF16_GRAPH=1` uses BF16 graph on ROCm0,
  graph nodes 877 (baseline 823; +54 = two extra casts per layer × 27), no
  fallback, encode completes.

## Previous findings resolution

1. **Vision-only gate — resolved.**
   - `mtmd-graph.cpp:121` adds `const bool vision = model.modality == MTMD_MODALITY_VISION;`
     and `mtmd-graph.cpp:127` requires it in the enable condition.
   - The warning at `mtmd-graph.cpp:133-134` includes `vision=%d`.
   - `MTMD_MODALITY_VISION` is the correct field for all vision mmproj sections:
     every vision model is loaded via `res.load` with `MTMD_MODALITY_VISION`
     (`mtmd-model.cpp:4915-4917`, `load_hparams:129`), and audio/gen-audio
     sections are separate models/subcontexts (`mtmd.cpp:971-979`). Qwen4 has
     modality vision and passes the gate (smoke log
     `MTMD_BF16_GRAPH=1: using BF16 vision graph on ROCm0`).
   - `flash_attn_type == ENABLED` remains, with the non-FA softmax-F32-only
     rationale at `mtmd-graph.cpp:125-126`. Conservative and safe.

2. **Safe decline for F32-only / MoE paths — resolved for Qwen4 and the generic
   graph cases tested.**
   - MoE router/expert fields are rejected in
     `mtmd_model_has_bf16_incompatible_paths()` (`mtmd-graph.cpp:79-87`), covering
     the `ggml_top_k` F32-only hazard.
   - `mtmd_subcontext::reserve_compute_meta()` (`mtmd-subcontext.cpp:615-680`)
     preflights the built BF16 graph before `ggml_backend_sched_reserve()`
     (`:652`): every node is checked with
     `ggml_backend_supports_op(backends.backend, node)` (`:631`) and every
     `MUL_MAT`/`MUL_MAT_ID` whose `src[0]` resolves to `model.buf` is required to
     be `GGML_TYPE_BF16` (`:636-641`). On failure it logs the op/type, sets
     `bf16_graph_disabled = true`, rebuilds the graph in the F32 constructor path,
     and reserves that graph. The loop terminates because `bf16_graph_disabled`
     is set before rebuilding (`:650`); subsequent graph builds in the same
     subcontext also stay F32 (`mtmd-graph.h:47`, `mtmd-graph.cpp:127`). This runs
     during warmup and also via lazy warmup in `encode()` (`mtmd-subcontext.cpp:1123-1126`);
     it is before compute.
   - `backends.backend` is the accelerator backend, not the scheduler:
     `mtmd_backends` ctor sets `backend = ggml_backend_dev_init(device)`
     (`mtmd-subcontext.cpp:107-123`), and `backends.backend == backends.backend_cpu`
     on CPU. `ggml_backend_supports_op` delegates to the backend device
     (`ggml-backend.cpp:826-829`), so the preflight checks accelerator support
     for the same device the scheduler uses. Null backend is guarded by the
     `cuda_hip` gate.
   - `mtmd_graph_weight_tensor()` (`mtmd-subcontext.cpp:39-47`) walks `view_src`
     and compares against `model.buf`, which is valid: all model weights are
     duplicated into `ctx_data` and allocated into `model.buf`
     (`mtmd-model.cpp:4699-4700`). Intentional F32 scale/norm/position/patch-embedding
     tensors are not rejected because the probe and preflight only require BF16
     for linear `MUL_MAT` weights; Qwen4 patch embeddings are F32 and pass.

3. **Weight-dtype probe completeness — resolved.**
   - `mtmd_model_has_bf16_linear_weights()` (`mtmd-graph.cpp:33-76`) now covers
     the previously missing fields (`ff_*`, `attn_gate_w`, `linear_pos_w`, conv2d
     projections, `mm_input_proj_w`, `mm_patch_merger_w`, MiniCPM-V merger/LLaVA
     block fields, `vit_merger_*`, cogvlm projections, `inp_proj_w`,
     `pre_encode_out_w`) plus the original q/k/v/o/FF/dense/deepstack/mm fields.
     All referenced fields exist and compile.
   - The preflight is the enforcement layer for any unprobed linear weight
     actually used in the built graph; the early probe plus graph check together
     satisfy the plan's generic probe condition for Qwen4.
   - Qwen4 patch embedding remains F32 and is intentionally not required by the
     probe.

4. **Stale `mmq-few.cu` comment — resolved.** `ggml/src/ggml-cuda/mmq-few.cu:1458-1459`
   now describes the WMMA few-row path and the BF16 guard at `:1687-1690`; the
   guard is correct.

5. **CPU BF16 NORM / mmq-few fallback justification — unchanged and still valid.**
   F32 paths untouched; `norm.cu:991-1067` keeps F32 branch unchanged and handles
   BF16/mixed weight+bias at `:651-697`; `fusion.cu:1174-1198` preserves F32
   predicate truth-equivalently.

6. **MUL_MAT BF16 coverage/assert audit — unchanged and still sound.**
   `supports_op` allows BF16 dst for MUL_MAT on HIP (`ggml-cuda.cu:3532`),
   MUL_MAT_ID remains excluded; dispatch declines/falls back safely as reviewed
   before.

7. **Test coverage gaps addressed.** `tests/test-backend-ops.cpp:15375` adds the
   large-n (`m=3456,n=1024,k=1152`) BF16-dst vision GEMM case;
   `tests/test-backend-ops.cpp:14577-14578` adds mixed F32/BF16 weight/bias
   NORM_MUL_ADD cases (with the existing `:14575-14576` covering the other
   combinations). `test_norm_mul_add` mixed types produce valid BF16/F32 add
   graphs and exercise `norm_bf16_cuda_dispatch`’s four weight/bias combinations.
   Filtered `MUL_MAT --case type_dst=bf16` is permitted by plan §C; tester should
   still record the exact filter command and the full `FLASH_ATTN_EXT` result in
   evidence.

## New review findings (non-blocking)

1. **Preflight trusts `ggml_backend_supports_op`; a few CUDA `supports_op` entries
   are looser than their kernels, but the reachable graph APIs assert F32 first.**
   - `ggml-cuda.cu:3986-3989` (UPSCALE/PAD_REFLECT_1D), `:3953-3956` (ACC), and
     `:4028-4033` (TRI/SOLVE_TRI) return true without checking F32 types, while
     their kernels assert F32 (`upscale.cu:263-264`, `pad_reflect_1d.cu:63-64`,
     `acc.cu:47-49`).
   - For the vision graphs, `ggml_interpolate`/`ggml_upscale` (`ggml.c:5262`),
     `ggml_acc` (`ggml.c:2239-2240`), and `ggml_pad_reflect_1d` (`ggml.c:5386`)
     already assert F32 at graph construction, so a non-F32 node cannot normally
     reach preflight for these ops. Qwen4’s position embeddings are F32 (required
     by `ggml_interpolate_impl`’s assert) and its interpolation branch works in
     smoke.
   - As a small follow-up hardening (not needed for the Qwen4 matrix), tighten
     those `supports_op` cases to require F32 input/dst, matching the kernels.

2. **Graph-build-time F32 asserts are outside the preflight’s reach (residual
   limitation for other projectors, not Qwen4).**
   - `reserve_compute_meta()` preflights after `builder->build()`
     (`mtmd-subcontext.cpp:618-619`). A vision graph builder that calls an
     F32-only graph-construction API on a tensor whose type is derived from
     `compute_type` will abort before the preflight runs. Concrete example:
     `models/mobilenetv5.cpp:329` calls `ggml_upscale()` on an intermediate
     feature that is a `mul_mat`/conv output, which is BF16 under
     `ggml_set_compute_type(BF16)`; `ggml_upscale` asserts F32 at `ggml.c:5262`.
     An eligible BF16 Gemma3nV5 checkpoint with `MTMD_BF16_GRAPH=1` could
     therefore abort instead of falling back. Qwen4 is not affected: its
     `resize_position_embeddings()` operates on the F32 `model.position_embeddings`
     tensor, and the Qwen4 smoke/encode completes.
   - Follow-up options for a later iteration: make the gate builder-capability
     aware (decline before setting BF16 compute type for projectors that call
     F32-only construction APIs on compute-type tensors), or add BF16-safe
     handling in the relevant builder/API. Do not expand iter18 scope for this.

3. **Log repetition / misleading AUTO warning (cosmetic).**
   - `mtmd_graph` logs `using BF16 vision graph` on every graph construction
     (`mtmd-graph.cpp:130-131`); the smoke log shows four INFO lines for the
     initial support-batch/warmup/encode builders. After a preflight rejection,
     `mtmd-graph.cpp:133-134` logs the `ignored (... disabled=1)` warning on
     every subsequent graph build, not only once.
   - With `flash_attn_type == AUTO`, the temporary `support_batch` builder in
     `mtmd_subcontext` ctor (`mtmd-subcontext.cpp:214`) is constructed before
     warmup sets `flash_attn_type = ENABLED` (`:252-255`), so it can print an
     `ignored (... flash_attn=0)` warning before the actual BF16 graph enables.
     Cosmetic only; no behavior impact.

4. **Weight-tensor recognition follows `view_src`, not `cont`/`transpose` op
   chains.**
   - `mtmd_graph_weight_tensor()` (`mtmd-subcontext.cpp:39-47`) catches
     views/transposes (via `view_src`) but not `ggml_cont(ggml_transpose(w))`,
     which creates a new op tensor. The one such vision use found,
     `models/siglip.cpp:37-39`, is covered by the early probe of
     `model.mm_input_proj_w`; Qwen4 uses direct `MUL_MAT` weights. Low-risk
     residual for unprobed model-specific weights; could be hardened by
     following op `src[0]` through type/reshaping ops.

5. **Early probe is slightly conservative for LFM3VL.**
   - `mtmd-graph.cpp:48` requires `layer.conv2d_spatial_w` to be BF16, while its
     consumer `ggml_conv_2d_dw_direct` (`models/lfm3vl.cpp:68-76`) has CUDA
     support only for F16/F32 weight (`ggml-cuda.cu:3945-3947`). This safely
     declines BF16 for that projector rather than miscomputing; not a Qwen4
     issue. Similarly, models using `ggml_soft_max`/`ggml_pool_2d`/`ggml_clamp`
     on BF16 activations are rejected by preflight and fall back F32, which is
     the intended safe-decline behavior.

## Measurement contract check

- Plan accept criteria remain measurable as written: `image_encode_ms` ≥2 %
  faster in both order directions across 3 order-reversed rounds (15 samples/arm),
  `total_ms` ≥2 % faster in both directions, secondary-image no-regression pairs,
  `image_tokens` identical, exact 64-token greedy equality on all four images
  (baseline-dbg vs test-on and test-off vs test-on), finite embeddings, KLD
  same-binary control at the control floor, build rc=0, op suites, and
  `test-mtmd-impl`/`test-mtmd-c-api`. No TUNING-ROLES exception is pre-registered,
  correctly, because the mechanism is not bit-exact.
- The plan’s matrix exercises the changed path: Qwen4 mmproj BF16 vision graph
  with `-fa on`, `MTMD_BF16_GRAPH=0/1` interleaved arms, the fixed image set, the
  new BF16 op tests, and text KLD control. The tester should use
  `bench/run.py`/`bench/mmproj.py` only, record binary sha/`--version`, exact
  `test-backend-ops` filters, and the full `FLASH_ATTN_EXT` suite as required by
  plan §C.

## Next target

The BF16-native vision graph remains the chosen mechanism and is now
review-accepted for the Qwen4 tester matrix. If the measured quality/speed gate
fails, follow the plan’s next-target order unchanged: upstream merged cast-order
backport (PR #34737 / `08c00f2becc8`) first, then the D=72 mask-less MMA attention
config/padding study; keep the text-prefill sparse-tile threshold as a separate
CHECKLIST §3 candidate and do not let the smaller cast-order win displace that
ranking if re-planning is needed.

**Bottom line:** previous should-fix findings 1–3 and minor finding 4 are resolved;
off-path behavior and the measurement contract are intact. Accept for the
tester’s approved GPU matrix, with the non-blocking notes above (notably the
preflight/logging cosmetics and the residual Gemma3nV5 build-time F32-assert
limitation outside the Qwen4 target).
