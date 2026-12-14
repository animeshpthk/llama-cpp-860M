#include "mmvq-fq.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "quantize-types.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdlib>

// -------------------------------------------------------------------------------------------------------------
// RDNA3.5 single-column (decode) MMVQ with the Q8_1 quantization of the activation folded into the matvec.
//
// quantize_row_q8_1_cuda is a separate kernel in front of every MMVQ matvec. On this target it is fully
// serialized with the matvec that consumes its output (PDL is CUDA/Hopper-only, common.cuh), so it costs its
// own kernel time plus a launch gap per matvec. A block of MMVQ_FQ_NWARPS waves - one output row per wave -
// quantizes the activation row once into shared memory, block_q8_1 for block_q8_1 identical to
// quantize_q8_1, and then runs the per-wave K loop of mul_mat_vec_q<type, 1> against that shared copy in the
// same order, so every output row is bit-identical to the two-kernel path. It is a launch reduction, not a
// work reduction: the quantization is replicated per block, which is why the activation length is bounded.
//
// Prior art: halo-box/strix-llama.cpp (ggml/src/ggml-cuda/mmvq.cu, mul_mat_vec_q_fq / mul_mat_vec_q_kq_wide /
// mul_mat_vec_q8_0_fq_rows) tuned on gfx1151. The nwarps choice there is gfx1151's 16; here it is derived from
// nsm, see the launcher.

// Waves per block, and the floor of the nsm-based downshift (see mul_mat_vec_q_fq_launch_host).
#define MMVQ_FQ_NWARPS     16
#define MMVQ_FQ_MIN_NWARPS  4
// Weight blocks of one wave that are loaded (and kept in registers) ahead of the dot products.
#define MMVQ_FQ_PF          2
// Activation length up to which in-kernel quantization pays; above it, and above MMVQ_FQ_MAX_NCOLS_LONG when
// the matrix has few rows, quantize_q8_1 + one wave per row is cheaper (strix: K >= 2560 loses on gfx1151).
#define MMVQ_FQ_MAX_NCOLS       2048
#define MMVQ_FQ_MAX_NCOLS_LONG  4096
#define MMVQ_FQ_MAX_NROWS_LONG  2048
// Shared memory the block fills with the quantized activation: ne10/32 block_q8_1 of 36 B.
#define MMVQ_FQ_LDS_MAX     16384

// K-quant wide-row kernel: V adjacent lanes of the matvec wave are run by one thread.
#define MMVQ_KQW_V          4
#define MMVQ_KQW_NWARPS    16

// Q8_0 whole-row variant for many short rows: the rows are strided over by the grid instead of one block per
// MMVQ_FQ_ROWS_NWARPS rows, so a small grid still covers all rows.
#define MMVQ_FQ_ROWS_MAX_K         512
#define MMVQ_FQ_ROWS_MIN_ROWS     4096
#define MMVQ_FQ_ROWS_NWARPS          8
#define MMVQ_FQ_ROWS_BLOCKS_PER_SM   4

typedef float (*mmvq_fq_vec_dot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs);

// The types of the one-row-per-wave kernel (stage 1 and stage 3).
static constexpr __host__ __device__ bool mmvq_fq_plain_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// The types of the wide-row kernel (stage 2).
static constexpr __host__ __device__ bool mmvq_fq_wide_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

// Whether the vec_dot of the type reads the Q8_1 block sum (ds.y) in addition to the scale. None of the types
// above do in MMVQ (vecdotq.cuh read ds.x only), the sum is computed for the types that may.
static constexpr __host__ __device__ bool mmvq_fq_needs_sum(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return false;
        default:
            return true;
    }
}

static constexpr __device__ mmvq_fq_vec_dot_t mmvq_fq_get_vec_dot(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:   return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:   return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:   return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ4_NL: return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS: return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:  return vec_dot_iq3_s_q8_1;
        default:               return nullptr;
    }
}

static constexpr __host__ __device__ int mmvq_fq_get_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:   return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:   return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:   return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL: return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS: return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:  return VDR_IQ3_S_Q8_1_MMVQ;
        default:               return 1;
    }
}

// The activation quantization of the kernels below, block for block the arithmetic of quantize_q8_1
// (ggml/src/ggml-cuda/quantize.cu): amax over the 32 values of a Q8_1 block, d = amax/127, roundf(x/d)
// truncated to int8, and the block sum as the integer sum of the int8 quants times d.
//
// quantize_q8_1 holds one value per lane of a wave and needs warp_reduce_max<32> for amax and
// warp_reduce_sum<32>((int) q) for the sum. Here a group of 4 lanes holds 8 values each, so the reductions run
// over 4 lanes and 8 registers. Both are exact for any tree: fmaxf is exact and integer addition is
// associative/commutative, so the per-block amax and the integer sum are the same values regardless of the
// reduction shape, and d = amax/127.0f, roundf(x/d) and d*(float) sum reproduce the same block_q8_1 bits.
// float sum (strix mmvq_fq_block_sum) does not, so it is not used.
template <ggml_type type>
static __device__ __forceinline__ void mmvq_fq_quantize_y(
        block_q8_1 * y_q8, const float * y, const int nby, const int tid, const int nthreads) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    for (int i = tid; i < 4*nby; i += nthreads) {
        const int ib  = i >> 2;
        const int sub = i & 3;
        const float4 * yv = (const float4 *) (y + ib*QK8_1 + sub*8);
        const float4 v0 = yv[0];
        const float4 v1 = yv[1];
        const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

        float amax = fabsf(v[0]);
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            amax = fmaxf(amax, fabsf(v[k]));
        }
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, warp_size));
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, warp_size));

        const float d = amax / 127.0f;
        int q[8];
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int8_t qk8 = amax == 0.0f ? 0 : roundf(v[k] / d);
            q[k]  = (int) qk8 & 0xff;
            sum  += qk8;
        }
        if constexpr (mmvq_fq_needs_sum(type)) {
            sum += ggml_cuda_shfl_xor(sum, 1, warp_size);
            sum += ggml_cuda_shfl_xor(sum, 2, warp_size);
        } else {
            sum = 0;
        }

        int * qs = (int *) y_q8[ib].qs;
        qs[2*sub + 0] = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
        qs[2*sub + 1] = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
        if (sub == 0) {
            y_q8[ib].ds = make_half2(d, d * (float) sum);
        }
    }
}

// -------------------------------------------------------------------------------------------------------------
// K-quant wide-row kernel: mul_mat_vec_q<type, 1> gives each row one wave in which 16 lanes share a
// super-block and every lane loads 4-byte pieces of it. Here one thread runs MMVQ_KQW_V adjacent lanes of that
// wave (the lanes that differ in the low index bits), so its weight bytes are contiguous and load as 16-byte
// vectors, and a wave covers MMVQ_KQW_V rows. Each emulated lane keeps its own partial sum and the reduction
// replays the tree of warp_reduce_sum, so every row is bit-identical to quantize_q8_1 + mul_mat_vec_q<type, 1>.

template <ggml_type type, int V>
static __device__ __forceinline__ void mmvq_kq_wide_row(
        float (&tmp)[V], const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int kbx_offset, const int blocks_per_row_x, const int lane) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = mmvq_fq_get_vdr(type);
    constexpr int lanes_per_block = qi/vdr;
    constexpr int blocks_per_iter = vdr * ggml_cuda_get_physical_warp_size() / qi;
    static_assert(lanes_per_block % V == 0, "the emulated lanes of a thread must stay in one weight block");
    constexpr mmvq_fq_vec_dot_t vec_dot = mmvq_fq_get_vec_dot(type);

    const int t0 = lane*V;
    for (int kbx = t0 / lanes_per_block; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int p = 0; p < V; ++p) {
            tmp[p] += vec_dot(vx, &y[kby], kbx_offset + kbx, vdr * ((t0 + p) % lanes_per_block));
        }
    }
}

// warp_reduce_sum<32> over the 32 emulated lanes: lane offsets >= V cross threads, smaller ones stay in the
// thread. The order has to be the one warp_reduce_sum uses on the target, because float addition is not
// associative. GGML_USE_HIP reduces with a DPP tree from offset 1 up (warp_reduce_sum_impl, common.cuh); that
// is the only association this kernel replays. The launcher is RDNA3.5-gated and the base's CUDA path has its
// own kernels, so this file is never launched on a CUDA target, and the CUDA association is not implemented.
template <int V>
static __device__ __forceinline__ float mmvq_kq_wide_reduce(float (&tmp)[V]) {
#pragma unroll
    for (int offset = 1; offset <= 16; offset <<= 1) {
        if (offset < V) {
#pragma unroll
            for (int p = 0; p + offset < V; ++p) {
                tmp[p] = tmp[p] + tmp[p + offset];
            }
        } else {
#pragma unroll
            for (int p = 0; p < V; ++p) {
                tmp[p] += ggml_cuda_shfl_xor(tmp[p], offset/V, 32);
            }
        }
    }
    return tmp[0];
}

template <ggml_type type, bool has_fusion>
__launch_bounds__(MMVQ_KQW_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_kq_wide(
        const void * vx_ptr, const float * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    static_assert(mmvq_fq_wide_type(type));
    // the row/lane split below and the quantize_y call hardcode the emulated wave width of 32
    static_assert(ggml_cuda_get_physical_warp_size() == 32,
        "the K-quant wide kernel assumes a 32-lane warp (RDNA wave32)");
    constexpr int V  = MMVQ_KQW_V;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int lanes_per_row = 32 / V;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;

    extern __shared__ char mmvq_fq_smem[];
    block_q8_1 * y_q8 = (block_q8_1 *) mmvq_fq_smem;

    const int lane = threadIdx.x % lanes_per_row;
    const uint32_t row      = (blockIdx.x*MMVQ_KQW_NWARPS + threadIdx.y)*V + threadIdx.x / lanes_per_row;
    const bool     row_ok   = row < nrows_x;
    const uint32_t row_safe = row_ok ? row : nrows_x - 1;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;

    const int32_t  id        = ids ? ids[channel_dst] : 0;
    const uint32_t channel_x = ids ? (uint32_t) id : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x  = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y  = sample_dst;

    mmvq_fq_quantize_y<type>(y_q8, y_ptr + sample_y*stride_sample_y + channel_y*stride_channel_y,
        ncols_x / QK8_1, threadIdx.y*32 + threadIdx.x, MMVQ_KQW_NWARPS*32);
    __syncthreads();

    if (ids && id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (lane == 0 && row_ok) {
            dst_ptr[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = 0.0f;
        }
        return;
    }
    if (!row_ok) {
        return;
    }

    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row_safe*stride_row_x;

    float tmp[V] = {0.0f};
    [[maybe_unused]] float tmp_gate[V] = {0.0f};
    mmvq_kq_wide_row<type, V>(tmp, vx_ptr, y_q8, kbx_offset, ncols_x / qk, lane);
    if constexpr (has_fusion) {
        if (fusion.gate) {
            mmvq_kq_wide_row<type, V>(tmp_gate, fusion.gate, y_q8, kbx_offset, ncols_x / qk, lane);
        }
    }

    float result = mmvq_kq_wide_reduce<V>(tmp);
    if constexpr (has_fusion) {
        // the epilogue of mul_mat_vec_q<type, 1, true>
        const uint32_t bias_idx = sample_dst*stride_sample_dst + (ids ? channel_x : channel_dst)*stride_channel_dst + row_safe;
        result += fusion.x_bias ? ((const float *) fusion.x_bias)[bias_idx] : 0.0f;
        if (fusion.gate) {
            float gate_value = mmvq_kq_wide_reduce<V>(tmp_gate);
            gate_value += fusion.gate_bias ? ((const float *) fusion.gate_bias)[bias_idx] : 0.0f;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                    break;
                default:
                    result = result * gate_value;
                    break;
            }
        }
    }
    if (lane == 0) {
        dst_ptr[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED(tmp_gate);
    }
}

// -------------------------------------------------------------------------------------------------------------
// Register-staged Q8_0 weight loads: the K loop of one wave is split into chunks of pf iterations whose weight
// blocks are loaded up front, so the DRAM stream starts before the activation quantization and the barrier,
// and each wave keeps pf loads in flight instead of one. The accumulation order per lane is the same for any
// depth, so the results do not change.

struct mmvq_fq_q8_0_chunk {
    int  qs[MMVQ_FQ_PF][VDR_Q8_0_Q8_1_MMVQ];
    half d[MMVQ_FQ_PF];
};

static __device__ __forceinline__ void mmvq_fq_q8_0_load(
        mmvq_fq_q8_0_chunk & c, const block_q8_0 * GGML_CUDA_RESTRICT x, const int kbx0, const int kqs,
        const int blocks_per_row_x) {
    constexpr int blocks_per_iter = VDR_Q8_0_Q8_1_MMVQ * ggml_cuda_get_physical_warp_size() / QI8_0;
#pragma unroll
    for (int i = 0; i < MMVQ_FQ_PF; ++i) {
        const int kbx = kbx0 + i*blocks_per_iter;
        if (kbx < blocks_per_row_x) {
#pragma unroll
            for (int j = 0; j < VDR_Q8_0_Q8_1_MMVQ; ++j) {
                c.qs[i][j] = get_int_b2(x[kbx].qs, kqs + j);
            }
            c.d[i] = x[kbx].d;
        }
    }
}

static __device__ __forceinline__ void mmvq_fq_q8_0_dot(
        float & tmp, const mmvq_fq_q8_0_chunk & c, const block_q8_1 * y, const int kbx0, const int kqs,
        const int blocks_per_row_x) {
    constexpr int blocks_per_iter = VDR_Q8_0_Q8_1_MMVQ * ggml_cuda_get_physical_warp_size() / QI8_0;
#pragma unroll
    for (int i = 0; i < MMVQ_FQ_PF; ++i) {
        const int kbx = kbx0 + i*blocks_per_iter;
        if (kbx < blocks_per_row_x) {
            const block_q8_1 * bq8_1 = &y[kbx]; // qk == QK8_1 for Q8_0
            int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
            for (int j = 0; j < VDR_Q8_0_Q8_1_MMVQ; ++j) {
                u[j] = get_int_b4(bq8_1->qs, kqs + j);
            }
            tmp += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(c.qs[i], u, c.d[i], __low2half(bq8_1->ds));
        }
    }
}

// One output row per wave, nwarps rows per block, the activation quantized once into shared memory.
template <ggml_type type, bool has_fusion, int nwarps>
__launch_bounds__(nwarps * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_fq(
        const void * vx_ptr, const float * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const uint3 sample_ratio, const uint32_t stride_sample_x,
        const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    static_assert(mmvq_fq_plain_type(type));
    constexpr int  pf        = MMVQ_FQ_PF;
    constexpr bool q8_0_path = type == GGML_TYPE_Q8_0;
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = mmvq_fq_get_vdr(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    static_assert(!q8_0_path || qk == QK8_1);
    [[maybe_unused]] constexpr mmvq_fq_vec_dot_t vec_dot = mmvq_fq_get_vec_dot(type);

    extern __shared__ char mmvq_fq_smem[];
    block_q8_1 * y_q8 = (block_q8_1 *) mmvq_fq_smem;

    const int lane = threadIdx.x;
    const int tid  = warp_size*threadIdx.y + lane;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const int32_t  id          = ids ? ids[channel_dst] : 0;
    const uint32_t channel_x   = ids ? (uint32_t) id                    : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    const uint32_t row      = blockIdx.x*nwarps + threadIdx.y;
    const bool     row_ok   = row < nrows_x;
    const uint32_t row_safe = row_ok ? row : nrows_x - 1;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    [[maybe_unused]] const void * vgate = nullptr;
    [[maybe_unused]] const float * x_bias = nullptr;
    [[maybe_unused]] const float * gate_bias = nullptr;
    [[maybe_unused]] ggml_glu_op active_glu;
    [[maybe_unused]] float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
    }

    // 1. start streaming the weights of this wave's row before anything else
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row_safe*stride_row_x;
    const int kqs  = vdr * (lane % (qi/vdr));
    const int kbx0 = lane / (qi/vdr);

    [[maybe_unused]] const block_q8_0 * x  = (const block_q8_0 *) vx + kbx_offset;
    [[maybe_unused]] const block_q8_0 * xg = nullptr;
    [[maybe_unused]] mmvq_fq_q8_0_chunk cx;
    [[maybe_unused]] mmvq_fq_q8_0_chunk cg;
    if constexpr (q8_0_path) {
        mmvq_fq_q8_0_load(cx, x, kbx0, kqs, blocks_per_row_x);
        if constexpr (has_fusion) {
            if (use_gate) {
                xg = (const block_q8_0 *) vgate + kbx_offset;
                mmvq_fq_q8_0_load(cg, xg, kbx0, kqs, blocks_per_row_x);
            }
        }
    }

    // 2. quantize the activation row into shared memory: 4 lanes per Q8_1 block, 8 values per lane
    mmvq_fq_quantize_y<type>(y_q8, y_ptr + sample_y*stride_sample_y + channel_y*stride_channel_y,
        ncols_x / QK8_1, tid, nwarps*warp_size);
    __syncthreads();

    if (ids && id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (lane == 0 && row_ok) {
            dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = 0.0f;
        }
        return;
    }
    if (!row_ok) {
        return;
    }

    [[maybe_unused]] float x_biases    = 0.0f;
    [[maybe_unused]] float gate_biases = 0.0f;
    if constexpr (has_fusion) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (lane == 0) {
            if (use_bias) {
                x_biases = x_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row];
            }
            if (use_gate_bias) {
                gate_biases = gate_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row];
            }
        }
    }

    // 3. the dot products of mul_mat_vec_q<type, 1>, in its k order, against the shared activation
    float tmp      = 0.0f;
    [[maybe_unused]] float tmp_gate = 0.0f;

    if constexpr (!q8_0_path) {
        const block_q8_1 * y = y_q8;
        for (int kbx = kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            tmp += vec_dot(vx, &y[kby], kbx_offset + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate += vec_dot(vgate, &y[kby], kbx_offset + kbx, kqs);
                }
            }
        }
    }
    constexpr int chunk_blocks = pf*blocks_per_iter;
    for (int c0 = kbx0; q8_0_path && c0 < blocks_per_row_x; c0 += chunk_blocks) {
        const int c1 = c0 + chunk_blocks;
        [[maybe_unused]] mmvq_fq_q8_0_chunk nx;
        [[maybe_unused]] mmvq_fq_q8_0_chunk ng;
        if (c1 < blocks_per_row_x) {
            mmvq_fq_q8_0_load(nx, x, c1, kqs, blocks_per_row_x);
            if constexpr (has_fusion) {
                if (use_gate) {
                    mmvq_fq_q8_0_load(ng, xg, c1, kqs, blocks_per_row_x);
                }
            }
        }
        mmvq_fq_q8_0_dot(tmp, cx, y_q8, c0, kqs, blocks_per_row_x);
        if constexpr (has_fusion) {
            if (use_gate) {
                mmvq_fq_q8_0_dot(tmp_gate, cg, y_q8, c0, kqs, blocks_per_row_x);
            }
        }
        if (c1 < blocks_per_row_x) {
            cx = nx;
            if constexpr (has_fusion) {
                if (use_gate) {
                    cg = ng;
                }
            }
        }
    }

    tmp = warp_reduce_sum<warp_size, true>(tmp);
    if constexpr (has_fusion) {
        if (use_gate) {
            tmp_gate = warp_reduce_sum<warp_size, true>(tmp_gate);
        }
    }

    if (lane == 0) {
        float result = tmp;
        if constexpr (has_fusion) {
            result += x_biases;
            if (use_gate) {
                float gate_value = tmp_gate;
                gate_value += gate_biases;
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, glu_limit, gate_bias, x_bias, tmp_gate);
    }
}

// Q8_0 whole-row variant for many short rows (Q8_0 rows with ne00 <= MMVQ_FQ_ROWS_MAX_K and ne01 >=
// MMVQ_FQ_ROWS_MIN_ROWS): one chunk holds the whole row, and the rows are strided over by the grid.
static_assert(MMVQ_FQ_PF * (VDR_Q8_0_Q8_1_MMVQ * 32 / QI8_0) * QK8_0 >= MMVQ_FQ_ROWS_MAX_K,
    "mul_mat_vec_q8_0_fq_rows loads a whole row in one chunk");

template <int nwarps>
__launch_bounds__(nwarps * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q8_0_fq_rows(
        const void * GGML_CUDA_RESTRICT vx, const float * GGML_CUDA_RESTRICT y_ptr, float * GGML_CUDA_RESTRICT dst,
        const int ncols_x, const int nrows_x, const int stride_row_x) {
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    extern __shared__ char mmvq_fq_smem[];
    block_q8_1 * y_q8 = (block_q8_1 *) mmvq_fq_smem;

    const int lane = threadIdx.x;
    const int tid  = warp_size*threadIdx.y + lane;

    const int blocks_per_row_x = ncols_x / QK8_0;
    const int kqs  = vdr * (lane % (qi/vdr));
    const int kbx0 = lane / (qi/vdr);
    const int row_step = gridDim.x*nwarps;

    int row = blockIdx.x*nwarps + threadIdx.y;
    mmvq_fq_q8_0_chunk cx;
    if (row < nrows_x) {
        mmvq_fq_q8_0_load(cx, (const block_q8_0 *) vx + (size_t) row*stride_row_x, kbx0, kqs, blocks_per_row_x);
    }

    mmvq_fq_quantize_y<GGML_TYPE_Q8_0>(y_q8, y_ptr, ncols_x / QK8_1, tid, nwarps*warp_size);
    __syncthreads();

    for (; row < nrows_x; row += row_step) {
        const int next = row + row_step;
        mmvq_fq_q8_0_chunk nx;
        if (next < nrows_x) {
            mmvq_fq_q8_0_load(nx, (const block_q8_0 *) vx + (size_t) next*stride_row_x, kbx0, kqs, blocks_per_row_x);
        }
        float tmp = 0.0f;
        mmvq_fq_q8_0_dot(tmp, cx, y_q8, kbx0, kqs, blocks_per_row_x);
        tmp = warp_reduce_sum<warp_size, true>(tmp);
        if (lane == 0) {
            dst[row] = tmp;
        }
        cx = nx;
    }
}

// -------------------------------------------------------------------------------------------------------------
// Launchers

struct mmvq_fq_args {
    const void * vx;
    const float * y;
    const int32_t * ids;
    float * dst;
    ggml_cuda_mm_fusion_args_device fusion;
    int ncols_x;
    int nrows_x;
    int stride_row_x;
    int nchannels_x;
    int nchannels_dst;
    int nsamples_dst;
    uint3 nchannels_y;
    uint3 channel_ratio;
    uint3 sample_ratio;
    int stride_channel_x;
    int stride_channel_y;
    int stride_channel_dst;
    int stride_sample_x;
    int stride_sample_y;
    int stride_sample_dst;
};

template <ggml_type type, int nwarps>
static void mul_mat_vec_q_fq_launch_pf(const mmvq_fq_args & a, const bool has_fusion,
        const cudaStream_t stream) {
    const dim3 block_nums((a.nrows_x + nwarps - 1) / nwarps, a.nchannels_dst, a.nsamples_dst);
    const dim3 block_dims(ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, nwarps, 1);
    const int  nbytes_shared = (a.ncols_x / QK8_1) * sizeof(block_q8_1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params,
            a.vx, a.y, a.ids, a.fusion, a.dst, (uint32_t) a.ncols_x, (uint32_t) a.nrows_x, a.nchannels_y,
            (uint32_t) a.stride_row_x, a.channel_ratio, (uint32_t) a.stride_channel_x,
            (uint32_t) a.stride_channel_y, (uint32_t) a.stride_channel_dst, a.sample_ratio,
            (uint32_t) a.stride_sample_x, (uint32_t) a.stride_sample_y, (uint32_t) a.stride_sample_dst);
    };

    if (has_fusion) { launch(mul_mat_vec_q_fq<type, true,  nwarps>); }
    else            { launch(mul_mat_vec_q_fq<type, false, nwarps>); }
}

template <ggml_type type>
static void mul_mat_vec_q_fq_launch(const mmvq_fq_args & a, const cudaStream_t stream) {
    const bool has_fusion = a.fusion.gate != nullptr || a.fusion.x_bias != nullptr || a.fusion.gate_bias != nullptr;

    if constexpr (type == GGML_TYPE_Q8_0) {
        // many short rows: one block per MMVQ_FQ_ROWS_NWARPS rows leaves most CUs idle, strided rows do not
        const bool plain = !has_fusion && a.ids == nullptr && a.nchannels_x == 1 && a.nchannels_dst == 1 &&
            a.nsamples_dst == 1 && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
        if (plain && a.ncols_x <= MMVQ_FQ_ROWS_MAX_K && a.nrows_x >= MMVQ_FQ_ROWS_MIN_ROWS) {
            const int nsm     = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
            const int nblocks = std::min((a.nrows_x + MMVQ_FQ_ROWS_NWARPS - 1) / MMVQ_FQ_ROWS_NWARPS,
                MMVQ_FQ_ROWS_BLOCKS_PER_SM*nsm);
            const ggml_cuda_kernel_launch_params params(dim3(nblocks, 1, 1),
                dim3(ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, MMVQ_FQ_ROWS_NWARPS, 1),
                (a.ncols_x / QK8_1) * sizeof(block_q8_1), stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q8_0_fq_rows<MMVQ_FQ_ROWS_NWARPS>, params,
                a.vx, a.y, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x);
            return;
        }
    }

    // One output row per wave. Narrow matrices would give only nrows/MMVQ_FQ_NWARPS blocks, leaving most CUs
    // idle while each wave streams a long row, so the block halves until at least 2 blocks per CU are in flight.
    // Every row is still reduced by a single wave and the activation quantization is replicated per block, so
    // the result does not depend on nwarps. On 8 CUs this keeps 16 waves for every matrix with >= 256 rows,
    // 8 waves for 128-255 rows and 4 waves below that.
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int nwarps = MMVQ_FQ_NWARPS;
    while (nwarps > MMVQ_FQ_MIN_NWARPS &&
            (a.nrows_x + nwarps - 1) / nwarps * a.nchannels_dst * a.nsamples_dst < 2 * nsm) {
        nwarps /= 2;
    }

    switch (nwarps) {
        case 16: mul_mat_vec_q_fq_launch_pf<type, 16>(a, has_fusion, stream); break;
        case  8: mul_mat_vec_q_fq_launch_pf<type,  8>(a, has_fusion, stream); break;
        default: mul_mat_vec_q_fq_launch_pf<type,  4>(a, has_fusion, stream); break;
    }
}

template <ggml_type type>
static void mul_mat_vec_q_kq_wide_launch(const mmvq_fq_args & a, const cudaStream_t stream) {
    constexpr int rows_per_block = MMVQ_KQW_V*MMVQ_KQW_NWARPS;
    const dim3 block_nums((a.nrows_x + rows_per_block - 1) / rows_per_block, a.nchannels_dst, a.nsamples_dst);
    const dim3 block_dims(ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, MMVQ_KQW_NWARPS, 1);
    const int  nbytes_shared = (a.ncols_x / QK8_1) * sizeof(block_q8_1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params,
            a.vx, a.y, a.ids, a.fusion, a.dst, (uint32_t) a.ncols_x, (uint32_t) a.nrows_x, a.nchannels_y,
            (uint32_t) a.stride_row_x, a.channel_ratio, (uint32_t) a.stride_channel_x,
            (uint32_t) a.stride_channel_y, (uint32_t) a.stride_channel_dst, a.sample_ratio,
            (uint32_t) a.stride_sample_x, (uint32_t) a.stride_sample_y, (uint32_t) a.stride_sample_dst);
    };
    if (a.fusion.gate != nullptr || a.fusion.x_bias != nullptr || a.fusion.gate_bias != nullptr) {
        launch(mul_mat_vec_q_kq_wide<type, true>);
    } else {
        launch(mul_mat_vec_q_kq_wide<type, false>);
    }
}

// -------------------------------------------------------------------------------------------------------------
// Stage table and entry points

// The GGML_CUDA_MMVQ_FQ stage, read once.
static int mmvq_fq_stage() {
    static const int stage = []() {
        const char * env = getenv("GGML_CUDA_MMVQ_FQ");
        if (env == nullptr || env[0] == '\0') {
            return 0;
        }
        const long v = strtol(env, nullptr, 10);
        return v >= 1 && v <= 3 ? (int) v : 0;
    }();
    return stage;
}

bool ggml_cuda_mmvq_fq_enabled() {
    return mmvq_fq_stage() > 0;
}

// Stage 1 serves Q8_0 and Q6_K through the one-row-per-wave kernel, stage 3 adds the IQ expert types.
static bool mmvq_fq_plain_stage_ok(ggml_type type, int stage) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
            return stage >= 1;
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return stage >= 3;
        default:
            return false;
    }
}

// Stage 2 serves the K-quants through the wide-row kernel, up to MMVQ_FQ_MAX_NCOLS, or MMVQ_FQ_MAX_NCOLS_LONG
// when the matrix has few rows and there are no expert ids.
static bool mmvq_fq_wide_ok(ggml_type type, int stage, int64_t ne10, int64_t nrows_x, bool has_ids) {
    if (stage < 2 || !mmvq_fq_wide_type(type)) {
        return false;
    }
    return ne10 <= MMVQ_FQ_MAX_NCOLS ||
        (!has_ids && nrows_x <= MMVQ_FQ_MAX_NROWS_LONG && ne10 <= MMVQ_FQ_MAX_NCOLS_LONG);
}

bool ggml_cuda_mmvq_fq_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    const int stage = mmvq_fq_stage();
    if (stage == 0) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    // single column of dst only: decode, not prefill
    if ((ids ? dst->ne[2] : dst->ne[1]) != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (fusion != nullptr) {
        // the shared-expert fusion keeps the two-launch path, and the scales are NVFP4-only
        if (fusion->shared_up != nullptr || fusion->x_scale != nullptr || fusion->gate_scale != nullptr) {
            return false;
        }
        if (ids != nullptr && (fusion->x_bias != nullptr || fusion->gate_bias != nullptr)) {
            return false;
        }
    }
    // the activation is loaded as float4
    if ((uintptr_t) src1->data % 16 != 0 || src1->nb[1] % 16 != 0 || src1->nb[2] % 16 != 0 ||
            src1->nb[3] % 16 != 0) {
        return false;
    }

    const int64_t ne10    = src1->ne[0];
    const int64_t nrows_x = src0->ne[1];
    if (ne10 % QK8_1 != 0 || (ne10 / QK8_1) * (int64_t) sizeof(block_q8_1) > MMVQ_FQ_LDS_MAX) {
        return false;
    }

    if (mmvq_fq_wide_ok(src0->type, stage, ne10, nrows_x, ids != nullptr)) {
        return true;
    }
    if (!mmvq_fq_plain_stage_ok(src0->type, stage)) {
        return false;
    }
    // Q8_0 at ne10 > MMVQ_FQ_MAX_NCOLS (the k = 4096 shape) stays on the two-launch path in every stage:
    // in-kernel quantization loses there (strix measured K >= 2560)
    return ne10 <= MMVQ_FQ_MAX_NCOLS;
}

bool ggml_cuda_mul_mat_vec_q_fq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_mmvq_fq_ok(src0, src1, ids, dst, fusion)) {
        return false;
    }

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    mmvq_fq_args a{};
    a.vx  = src0->data;
    a.y   = (const float *) src1->data;
    a.ids = ids ? (const int32_t *) ids->data : nullptr;
    a.dst = (float *) dst->data;

    if (fusion != nullptr) {
        a.fusion.x_bias    = fusion->x_bias    ? fusion->x_bias->data    : nullptr;
        a.fusion.gate      = fusion->gate      ? fusion->gate->data      : nullptr;
        a.fusion.gate_bias = fusion->gate_bias ? fusion->gate_bias->data : nullptr;
        a.fusion.glu_op    = fusion->glu_op;
        a.fusion.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s3  = dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t nchannels_y        = ids ? src1->ne[1] : src1->ne[2];
    const int64_t nchannels_dst      = ids ? dst->ne[1]  : dst->ne[2];
    const int64_t stride_channel_dst = ids ? s1          : s2;
    const int64_t stride_channel_y   = ids ? s11         : s12;

    a.ncols_x            = (int) src0->ne[0];
    a.nrows_x            = (int) src0->ne[1];
    a.stride_row_x       = (int) s01;
    a.nchannels_x        = (int) src0->ne[2];
    a.nchannels_dst      = (int) nchannels_dst;
    a.nsamples_dst       = (int) dst->ne[3];
    a.nchannels_y        = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    a.channel_ratio      = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / src0->ne[2]);
    a.sample_ratio       = init_fastdiv_values(dst->ne[3] / src0->ne[3]);
    a.stride_channel_x   = (int) s02;
    a.stride_channel_y   = (int) stride_channel_y;
    a.stride_channel_dst = (int) stride_channel_dst;
    a.stride_sample_x    = (int) s03;
    a.stride_sample_y    = (int) s13;
    a.stride_sample_dst  = (int) s3;

    const cudaStream_t stream = ctx.stream();

    // stage 2 first: at stage >= 2 the K-quants it serves take the wide kernel
    if (mmvq_fq_wide_ok(src0->type, mmvq_fq_stage(), a.ncols_x, a.nrows_x, a.ids != nullptr)) {
        switch (src0->type) {
            case GGML_TYPE_Q4_K: mul_mat_vec_q_kq_wide_launch<GGML_TYPE_Q4_K>(a, stream); break;
            case GGML_TYPE_Q5_K: mul_mat_vec_q_kq_wide_launch<GGML_TYPE_Q5_K>(a, stream); break;
            case GGML_TYPE_Q6_K: mul_mat_vec_q_kq_wide_launch<GGML_TYPE_Q6_K>(a, stream); break;
            default: GGML_ABORT("fatal error");
        }
        return true;
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:   mul_mat_vec_q_fq_launch<GGML_TYPE_Q8_0>(a, stream);   break;
        case GGML_TYPE_Q6_K:   mul_mat_vec_q_fq_launch<GGML_TYPE_Q6_K>(a, stream);   break;
        case GGML_TYPE_IQ3_S:  mul_mat_vec_q_fq_launch<GGML_TYPE_IQ3_S>(a, stream);  break;
        case GGML_TYPE_IQ4_NL: mul_mat_vec_q_fq_launch<GGML_TYPE_IQ4_NL>(a, stream); break;
        case GGML_TYPE_IQ4_XS: mul_mat_vec_q_fq_launch<GGML_TYPE_IQ4_XS>(a, stream); break;
        default: GGML_ABORT("fatal error");
    }
    return true;
}
