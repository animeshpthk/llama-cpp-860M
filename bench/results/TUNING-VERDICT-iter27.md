# TUNING-VERDICT — iter27

**Verdict: accept probe diff for Stage-0 measurement only.** No blocking or
major findings; no code changes required before Tier 1–2. Reviewer read-only;
no GPU/build run. Worktree diff was `mmq.cu` +27 lines and
`tests/test-backend-ops/gemm.cpp` +10 lines (both later discarded after the
Stage-0 reject).

## Findings

### Verified / conforming

- **Env gate semantics — `ggml/src/ggml-cuda/mmq.cu:406-427`.** Cached
  host-only `GGML_CUDA_MMQ_RDNA35_Q6K_FORCE` helper: unset/`0` off, `1` on, any
  other value warns once and stays off; matches the lazy `GGML_CUDA_MMQ_PREC`
  caching style.
- **Eligibility — `mmq.cu:533-538`.** Inside the existing
  `amd_wmma_available` → RDNA3/RDNA4_M block, after the unchanged
  `n_experts >= 64` early return and before the baseline `ne11` return; guard is
  `RDNA3_5 && n_experts == 0 && helper()`. No model/layer/shape constants;
  RDNA3.0, RDNA4_M, other quants, non-RDNA3.5, `MUL_MAT_ID`/MoE, and existing
  `FORCE_CUBLAS`/`FORCE_MMQ`/smem/arch guards are unchanged.
- **Existing kernels only.** `mul_mat_q_case<Q6_K, GGML_PREC_Q8>` and
  `quantize_mmq_q8_1` already exist. For `ncols=512`,
  `ggml_cuda_mmq_get_J_best` selects J=128 (`mmq-config-rdna3-5.cuh:153`), and
  `ggml_cuda_mmq_needs_fallback` is false for `m=10752` and `m=3072`.
- **Fixtures — `tests/test-backend-ops/gemm.cpp:1945-1947,2036-2040`.**
  Correct file (`tests/test-backend-ops.cpp` no longer exists; `--check-groups`
  requires `MUL_MAT` cases in `gemm.cpp`). Shapes are generic and correctly
  ordered; eval cases have `n=512 > 256` and enter the gate; perf cases include
  both Q6_K and Q8_0 siblings; removable Stage-0 comments present.
- **Measurement contract.** Stage-0 shapes/gate/interleaving, same-binary
  control-floor numeric gate (not re-batching floor), decode/null controls, and
  e2e bars match `AGENTS.md`/`METHOD.md`/iter26 precedent.

### Minor / non-blocking notes (recorded for tester/evidence)

1. Plan wording at `TUNING-PLAN-iter27.md:173-176` said gate 0 selects the same
   `mul_mat_q<Q6_K,128>` symbol as gate 1 at `ne11=512`. That is wrong:
   gate 0 at 512 is baseline dequant→F16 + `Cijk`; gate 1 is Q6_K MMQ +
   `quantize_mmq_q8_1`. Implementation and expected trace interpretation are
   correct.
2. Plan's illustrative `,per=[0,1,2,3],v=0` filter suffix does not match the
   baseline `test_mul_mat::vars()` output; use the actual full string or unique
   shorter prefix. Verified by implementer/tester.
3. Q8_0 siblings were added only as perf cases; Tier 1 used an existing Q8_0
   eval row (`m=32,n=509,k=2112`, `n>256`) for gate invariance. Not blocking
   because Q8_0 dispatch is untouched.
4. Env warning is lazy (only when an eligible decision is evaluated), matching
   the surrounding cached style.
5. Docs/manifest/series remain untouched, as required for Stage-0 only.
