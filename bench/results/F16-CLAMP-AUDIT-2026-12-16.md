# F16 clamp / overflow audit — carried 9-patch series (2026-12-16)

**Question.** Do the carried patches introduce f32→f16 or f16-scratch
casts/stores whose overflow or NaN behaviour needs a clamp, an overflow test,
or an explicit non-applicability note before upstreaming?

**Scope.** `patches/series` entries 1–9 on the measured tree
`llama-fork-dual` at `fca76e14b` (base `330962f16d` + 9 patches +
`tools/kld-stream`). Every patch's added/touched f16 conversion, scratch,
load/store path and shared helper is listed. This is a per-patch audit, not a
claim of repo-wide consistency; pre-existing generic paths remain as they are.
Line numbers below are in that tree unless a `patches/...` path is named.

## Result by patch

| # | patch | f16 path added / touched | overflow / NaN behaviour | overflow test |
|---:|---|---|---|---|
| 1 | `sparse-prefill` | none — host-side kernel-selection change only (`ggml-vulkan.cpp`); no shader or cast changes | not applicable; uses existing Vulkan FA path, added test uses `F16` KV | not applicable |
| 2 | `hip-iter6-dsv4-hc-post` | new fused post kernel writes `dst` with `ggml_cuda_cast<T>` (`dsv4-hc.cu:259`); dispatch supports only `F32` and `BF16` (`:465-476`), same cast semantics as the pre-patch kernel (`:203`) | no `F16` output path; `BF16` has an f32-width exponent (no ±65504 f16 range); no clamp added, none required for f16 | not applicable; 4 eval cases added including `BF16` fused and comb |
| 3 | `hip-iter7-gdn-nofuse` | none — skips a HIP fusion | not applicable | not applicable |
| 4 | `hip-sparse-tile-rdna` | no new f32→f16 store. Mask→indices rewrite reads the existing `half` mask bitwise (`fattn.cu:230-260`); quantized prefill still goes through the pre-existing `to_fp16` row conversion (`fattn-common.cuh:849-867`) | mask prediction: bit test `(h & 0x7c00) != 0x7c00` selects exactly finite half values (same set as the replaced `isfinite(__half2float(...))`), so ±Inf and NaN are masked and subnormals/finite values are kept; no narrowing conversion | not applicable (no new conversion); existing `FLASH_ATTN_EXT` suite |
| 5 | `hip-gdn-chunk-rdna35` | new FP16 WMMA scratch: `gdnc_pack4h` writes `Qh`/`Kh` (`gated-delta-net-chunk.cu:130,208`) and `Vh` (`:229`); `Pp` (`:274`), `Tp` (`:307`) and accumulator→fragment casts (`gdnc_acc_to_frag :78-87`, used `:434,448,459,468`); optional 16-bit output copy uses `gdnc_f32_to_act16` (`:524`, helpers `gated-delta-net-chunk.cuh:15-30`) | Internal casts are round-to-nearest f16 without saturation: finite magnitudes >65504 become ±Inf (then NaN in downstream math). In the model graph q/k are L2-normalised before GDN; the backend test initialises q/k with `ggml_l2_norm` and v in [-0.3, 5.0]. The chunk path is an approximate FP16-WMMA path by design (NMSE threshold 1e-6), so |x| > 65504 is outside its domain. The optional output copy helper is safe: finite values are clamped to ±65504, NaN is preserved, and the BF16 sibling is RNE without f16 range limits. **However the current integration passes `on_out16 = nullptr` (`:646`), so that helper is not exercised by the launched path today.** | no overflow test added; out-of-domain for finite f32 > f16 range, documented below |
| 6 | `hip-fa-decode-tile-rdna35` | none — host heuristic threshold only (`fattn.cu`) | not applicable | not applicable |
| 7 | `hip-mmvq-fq-rdna35` | fused activation quantization writes `y_q8[ib].ds = make_half2(d, d * (float) sum)` in shared memory (`mmvq-fq.cu:161`); weight scale loads are existing `half` fields | identical formula to stock `quantize_q8_1` (`quantize.cu:205`: same `d = amax/127`, same int8 sum and `make_half2(d, d*sum)`). Overflow/NaN semantics therefore match the stock q8_1 quantization path; no new range limit introduced. Existing PPL/KLD evidence is bit-exact | no new overflow test; parity with the upstream path is the applicable statement |
| 8 | `hip-fa-sparse-quant-kv` | reuse of existing `dequantize_V_q8_0<half,8>` via a template `use_sparse` path (`fattn-common.cuh:391-407`, `:428-524`); gate-off still uses pre-existing f16 conversion | the half2 multiply (`d * make_half2(qs...)`, `:407`) is the same operands/rounding as the FP16 row converter `dequantize_block_q8_0_f16` (`convert.cu:87`, `__hmul2(make_half2(...), __half2half2(d))`), so it is bit-exact and inherits the stock path's saturation/overflow behaviour; no new f32→f16 narrowing; float sibling multiplies in f32 | no new overflow test; 5 eval + perf cases added; bit-exactness evidence |
| 9 | `get-rows-raw-idx-k` | none — raw byte copy in `k_get_rows_raw` (`getrows.cu:133-169`, `uint4`/`uint2`/`uint32_t`/`uint8_t`) and CPU `memcpy` (`ggml-cpu/ops.cpp:5583-5620`) | no conversion; copies raw row bytes preserving `F16`/`BF16`/quantized bit patterns including NaN, Inf and subnormals exactly | not applicable; eval cases include `F16` (`patches/get-rows-raw-idx-k.patch:699,764`) |

## Context: merged transpose-KV clamp (not in the series)

The merged `dequant_transpose.comp` (commit `51071835c`, base) has a
`clamp_f16()` in `store4()` (`dequant_transpose.comp:21-33`): every store path,
both `QUANT_R == 1` and `QUANT_R == 2`, and the zero-fill path (already zero)
convert after clamping to ±65504. `51071835c` added no overflow-input
regression test. In this base no other Vulkan shader contains a `65504` clamp
(the only `packHalf2x16`-family uses are `unpackHalf2x16`; non-transpose
`dequant_*.comp` shaders still write `D_TYPE(...)` directly). In particular,
the "packed-store `packHalf2x16(clamp(...))`" variant is not present in this
tree; check any other upstream shader separately before repeating that claim.
Do not cite the transpose clamp as a repo-wide policy.

Pre-existing conversion helpers used by the series continue to be outside any
new guarantee: `to_fp16` / `ggml_get_to_fp16_cuda` row conversion
(`fattn-common.cuh:849-867`, `889-908`, `convert.cu`) is used unchanged when a
patch still needs an FP16 scratch (sparse-tile quantized prefill, gate-off
sparse quant path); it does not clamp. Likewise generic Vulkan dequant shaders
and other f16 casts are unchanged.

## GDN chunk detail and residual gap

- Internal FP16 WMMA operands (Qh/Kh/Vh rows, T', P, accumulator fragments) are
  the compute format of this kernel, not an output copy. They are unclamped
  round-to-nearest casts from f32. On the expected domain (L2-normalised q/k,
  bounded model activations; test v in [-0.3, 5.0]) values are far inside
  ±65504 and the path passes its NMSE gate. A finite f32 input beyond ±65504
  overflows the FP16 operands to Inf; clamping would turn that into ±65504,
  which is still far from the f32 reference, so no passing overflow comparison
  test exists for arbitrary out-of-range inputs. This is a documented domain
  limit of the FP16-WMMA path, not a new store-rounding bug.
- `gdnc_f32_to_f16_sat()` / `gdnc_f32_to_bf16_rne()` (`gdnc .cuh:15-30`) are
  correct for a saturating 16-bit output copy (NaN preserved, ±Inf finite
  input clamped), but the only current call passes `on_out16 = nullptr` and
  `on_out16_f16 = false` (`gated-delta-net-chunk.cu:646`). Before upstreaming
  the chunk patch, either wire the fused output path or drop the unused helper
  and parameter; an overflow test cannot exercise it as shipped today.
- If upstream wants defined saturation for arbitrary out-of-range GDN inputs,
  add explicit `fminf/fmaxf` clamps before the internal casts and an
  out-of-range `test-backend-ops` case, then re-gate performance (the clamp
  touches the wave inner loop). Not done here; the model-shape gate and
  correctness evidence are on normal-range inputs.

## Verdict

No carried patch other than the GDN chunk path introduces a new f32→f16
scratch store with an open overflow question; the GDN chunk path's FP16
operand range and the currently-unreachable saturating output helper are
recorded above. The remaining patches either add no narrowing conversion
(host heuristics, raw copy, mask bit tests, DSV4 BF16-only), or match an
existing upstream cast formula bit-for-bit (`_fq` q8_1 scales, sparse q8_0
loader vs the row converter). No code change or overflow test was added in
this audit; future upstream PR descriptions should state each patch's own
path rather than claiming consistency with the merged transpose clamp.
