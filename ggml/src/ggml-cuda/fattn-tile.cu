#include "common-context.cuh"
#include "fattn-tile.cuh"

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  80: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

// The kernel reads K and V as they are if it is compiled for their types and Q has few columns per KV head,
// otherwise they are converted to FP16 on the host.
// Quantized data is read in whole blocks. This path is dense only, the sparse decode loader reads q8_0 blocks
// behind GGML_CUDA_FA_SPARSE_QUANT_KV (ggml_cuda_flash_attn_ext_tile_sparse_quant below).
bool ggml_cuda_flash_attn_ext_tile_can_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool compiled = (GGML_CUDA_FA_Q4_0_Q4_0 && K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) ||
                          (GGML_CUDA_FA_Q8_0_Q8_0 && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    if (!compiled || K->ne[0] % ggml_blck_size(K->type) != 0 || V->ne[0] % ggml_blck_size(V->type) != 0) {
        return false;
    }

#ifdef GGML_USE_HIP
    return !ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, K->ne[0], V->ne[0]);
#else
    GGML_UNUSED(cc);
    return true;
#endif // GGML_USE_HIP
}

// Whether the tile kernel is preferred over the vector and WMMA kernels for quantized K/V data, the caller checks the GPU.
bool ggml_cuda_flash_attn_ext_tile_shall_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (!ggml_cuda_flash_attn_ext_tile_can_use_quant(cc, dst) || logit_softcap != 0.0f) {
        return false;
    }

    // With many Q columns per KV head, dequantizing K/V in each tile can be slower than converting them to FP16 once.
    if (Q->ne[1]*(Q->ne[2]/K->ne[2]) > 64) {
        return false;
    }

    // Q columns per block as in launch_fattn_tile_switch_ncols2 and launch_fattn_tile_switch_ncols1.
    const int  gqa_ratio   = Q->ne[2] / K->ne[2];
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    const int  ncols2      = !use_gqa_opt ? 1 : gqa_ratio % 8 == 0 ? 8 : gqa_ratio % 4 == 0 ? 4 : gqa_ratio % 2 == 0 ? 2 : 1;
    int ncols = std::max(ncols2, 2);
    while (ncols < 64 && ncols < Q->ne[1]*ncols2) {
        ncols *= 2;
    }

    // Not without GQA optimizations, for 32 Q columns with ncols2 < 8 or for 4 Q columns with ncols2 == 2.
    if (ncols2 < 2 || (ncols == 32 && ncols2 < 8) || (ncols == 4 && ncols2 == 2)) {
        return false;
    }

    // Head size 64 with 4 Q columns, head sizes 128 and 256 with 4 to 32 Q columns.
    return (K->ne[0] == 64 && ncols == 4) || ((K->ne[0] == 128 || K->ne[0] == 256) && ncols >= 4 && ncols <= 32);
}

#ifdef GGML_USE_HIP
// Number of Q columns per KV head of the sparse tile launch, 0 if launch_fattn_tile_switch_ncols2 in
// fattn-tile.cuh would not reach a launch that supports sparse attention. The sparse branch is the first one
// there, so a non-zero value with sparse support means the sparse kernel is the one that runs.
// Keep in sync with that function: it picks ncols2 once and then launch_fattn_tile_switch_ncols1 launches it.
static int ggml_cuda_flash_attn_ext_tile_sparse_ncols2(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int  gqa_ratio = Q->ne[2] / K->ne[2];
    // On NVIDIA (Pascal and older) the GQA optimizations seem to be detrimental for small GQA ratios.
    const bool gqa_limited = GGML_CUDA_CC_IS_NVIDIA(cc) && gqa_ratio <= 4 && DV <= 256;
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && (!gqa_limited || Q->ne[1] <= 16) &&
        K->ne[1] % FATTN_KQ_STRIDE == 0;

    if (DKQ == 320) {
        return use_gqa_opt && gqa_ratio % 32 == 0 ? 32 : 0;
    }
    if (DKQ == 576) {
        return !use_gqa_opt ? 0 : gqa_ratio % 16 == 0 ? 16 : gqa_ratio % 4 == 0 ? 4 : 0;
    }
    if (DKQ == 192) {
        return !use_gqa_opt ? 0 : gqa_ratio % 16 == 0 ? 16 : gqa_ratio % 8 == 0 ? 8 : 0;
    }
    // without the GQA optimization these launch with ncols2 == 1, which cannot be sparse
    if (!use_gqa_opt) {
        return 0;
    }
    return gqa_ratio % 8 == 0 ? 8 : gqa_ratio % 4 == 0 ? 4 : gqa_ratio % 2 == 0 ? 2 : 0;
}
#endif // GGML_USE_HIP

// A decode-shaped sparse tile reads q8_0 K/V blocks where the index list points instead of converting the listed
// rows to FP16 first. The loader produces the same half2 values as the FP16 row converter, so this is bit-exact.
// Mirrors the launch condition of the sparse tile: no indexed bias, a compiled head size, ncols2 > 1 and the
// tests of ggml_cuda_flash_attn_ext_tile_may_use_sparse and ggml_cuda_flash_attn_ext_tile_shall_use_sparse.
bool ggml_cuda_flash_attn_ext_tile_sparse_quant(const int cc, const ggml_tensor * dst) {
    static const bool sparse_quant_kv = []() {
        const char * env = getenv("GGML_CUDA_FA_SPARSE_QUANT_KV");
        return env ? atoi(env) != 0 : false;
    }();
    if (!sparse_quant_kv) {
        return false;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (Q->ne[1] > 2) {
        return false;
    }
    if (!(GGML_CUDA_FA_Q8_0_Q8_0 && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0)) {
        return false;
    }
    if (K->ne[0] % QK8_0 != 0 || V->ne[0] % QK8_0 != 0) {
        return false;
    }

#ifdef GGML_USE_HIP
    // the indexed bias disables the sparse branch and takes a dense tile for head sizes 64 and 128
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }

    const int DKQ = (int) K->ne[0];
    const int DV  = (int) V->ne[0];

    // the sparse branch itself tests may_use_sparse and shall_use_sparse; answering true without both would
    // send a dense tile to the blocked loader
    const int ncols2 = ggml_cuda_flash_attn_ext_tile_sparse_ncols2(cc, dst, DKQ, DV);
    if (ncols2 == 0) {
        return false;
    }

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return ggml_cuda_flash_attn_ext_tile_may_use_sparse(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, DKQ, DV, ncols2, logit_softcap != 0.0f) &&
        ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV);
#else
    GGML_UNUSED(cc);
    return false;
#endif // GGML_USE_HIP
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[ctx.device].cc, dst) ||
            ggml_cuda_flash_attn_ext_tile_sparse_quant(ggml_cuda_info().devices[ctx.device].cc, dst)) {
        if constexpr (GGML_CUDA_FA_Q4_0_Q4_0) {
            if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
                return;
            }
        }
        if constexpr (GGML_CUDA_FA_Q8_0_Q8_0) {
            if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
                return;
            }
        }
    }

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
