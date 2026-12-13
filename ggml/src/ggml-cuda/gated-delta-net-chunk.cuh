#pragma once

#include "common.cuh"

#include <cstdint>

struct ggml_cuda_gated_delta_net_fused_cache;

// Chunked Gated DeltaNet prefill for RDNA3.5 (S_v = 128, non-KDA, K = 1, no replay).
// Returns true when the chunked kernels ran, false when the caller must run its usual path.
bool ggml_cuda_gdn_chunk_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                const ggml_cuda_gated_delta_net_fused_cache * cache);

#if defined(GGML_USE_HIP)
// the 16-bit activation copies of the fused output norm: round to nearest even, f16 saturated to +-65504
static __device__ __forceinline__ uint16_t gdnc_f32_to_bf16_rne(const float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ uint16_t gdnc_f32_to_f16_sat(const float f) {
    const float c = f != f ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
    const half h = __float2half_rn(c);
    return *(const uint16_t *) &h;
}

static __device__ __forceinline__ uint16_t gdnc_f32_to_act16(const float f, const bool f16) {
    return f16 ? gdnc_f32_to_f16_sat(f) : gdnc_f32_to_bf16_rne(f);
}
#endif // defined(GGML_USE_HIP)
