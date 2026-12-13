#include "gated_delta_net.cuh"
#include "gated-delta-net-chunk.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "unary.cuh"

#include <cstdint>
#include <cstdlib>

#if defined(GGML_USE_HIP)

// Chunked Gated DeltaNet prefill (RDNA3.5, S_v = 128, non-KDA, one state slot (K = 1), no replay).
// Per chunk of CL tokens (G = in-chunk cumsum of g, D[r][s] = exp(G_r - G_s)), the delta-rule in WY form:
//   A[r][s] = beta_r (k_r . k_s) D[r][s] (s < r),   T' = (I + A)^-1 diag(beta)
//   U  = T' (V - diag(e^G) K S0)                         (all delta-rule corrections, one product)
//   O  = scale diag(e^G) Q S0 + P U,   P[r][s] = scale (q_r . k_s) D[r][s] (s <= r)
//   S1 = e^{G_L} S0 + K^T diag(e^{G_L - G}) U
// gdn_chunk_prep_kernel: fully parallel, one block per (chunk, k-head) for its H/Hk value heads. Produces the
//     chunk's q/k and v as fp16 rows, KK^T / QK^T on WMMA, T by a barrier-free wave-level forward substitution,
//     and writes T', P and the gate factors.
// gdn_chunk_scan_kernel: one block (8 waves) per value head, sequential over chunks; wave w owns 16 state
//     columns in fp32 WMMA accumulators. The chunk's q/k/T'/P are staged once per block in LDS (K^T transposed
//     on the way in) and the next chunk is prefetched into registers.
// WMMA operands are fp16 with fp32 accumulation: not bit-identical to the sequential kernel (NMSE ~2e-7).
// The gate is gdn_chunk_eligible_raw: HIP, gfx1152, S_v == 128, !KDA, n_tokens >= 256, H/Hk <= 4, q/k/v 16 B
// aligned with sq1/sq2/sv1/sv2 % 4 == 0, K == 1 and no replay (src[6]). GGML_GDN_CHUNK=0 disables it.
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
#define GDNC_ENABLED 1
#endif
#ifndef GDNC_SCAN_WAVES
#define GDNC_SCAN_WAVES 4
#endif
typedef _Float16 gdnc_v16h __attribute__((ext_vector_type(16)));
typedef float    gdnc_v8f  __attribute__((ext_vector_type(8)));

// Warp reduction without the LDS crossbar: on RDNA the generic warp_reduce_sum compiles to 5 dependent
// ds_bpermute round trips (~100+ cycles each), which dominates the per-token latency of the recurrence.
// Same pairing/order of additions as warp_reduce_sum<32> (xor 16, 8, 4, 2, 1), so the result is bit-identical.
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
template <int mask>
static __device__ __forceinline__ float gdn_dpp_row_xmask(const float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 | mask, 0xf, 0xf, true));
}
static __device__ __forceinline__ float gdn_permlanex16_swap(const float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xFEDCBA98, true, false));
}
static __device__ __forceinline__ float gdn_warp_reduce_sum32(float x) {
    x += gdn_permlanex16_swap(x);
    x += gdn_dpp_row_xmask<8>(x);
    x += gdn_dpp_row_xmask<4>(x);
    x += gdn_dpp_row_xmask<2>(x);
    x += gdn_dpp_row_xmask<1>(x);
    return x;
}
#define GDN_DPP_REDUCE 1
#endif // defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))

template <int width>
static __device__ __forceinline__ float gdn_warp_reduce_sum(const float x) {
#if defined(GDN_DPP_REDUCE)
    if constexpr (width == 32) {
        return gdn_warp_reduce_sum32(x);
    }
#endif // defined(GDN_DPP_REDUCE)
    return warp_reduce_sum<width>(x);
}

#if defined(GDNC_ENABLED)
#define GDNC_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))
// A/B operand fragment from a row-major fp16 matrix: lane holds row (lane & 15), 16 consecutive k
static __device__ __forceinline__ gdnc_v16h gdnc_frag(const _Float16 * base, const int stride, const int row0, const int k0, const int lane) {
    const _Float16 * p = base + (row0 + (lane & 15)) * stride + k0;
    gdnc_v16h f;
    const uint4 a = *(const uint4 *) p, b = *(const uint4 *) (p + 8);
    __builtin_memcpy(&f, &a, 16); __builtin_memcpy(((char *) &f) + 16, &b, 16);
    return f;
}
// accumulator tile (lane: column lane&15, rows 2e + (lane>>4)) -> B fragment (lane: column lane&15, rows 0..15)
static __device__ __forceinline__ gdnc_v16h gdnc_acc_to_frag(const gdnc_v8f & acc, const int lane) {
    gdnc_v16h f;
    const bool hi = lane >= 16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float own = acc[e];
        const float oth = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(own), __float_as_int(own), 0x76543210, 0xFEDCBA98, true, false));
        f[2 * e]     = (_Float16) (hi ? oth : own);
        f[2 * e + 1] = (_Float16) (hi ? own : oth);
    }
    return f;
}
#endif

// inputs of the chunk kernels: the q/k/v views of the GDN op
struct gdnc_in {
    const float * q;  const float * k;  const float * v;
    int64_t       sq1, sq2, sv1, sv2;
    const float * x;  const float * st; const float * cw;   // unused, kept to match the reference kernels
    int64_t       C, qc, kc, vc;                            // unused
};

#if defined(GDNC_ENABLED)
// channels c..c+3 of token t through the causal conv + SiLU; wt[ch][j] = tap j of channel c + ch
static __device__ __forceinline__ float4 gdnc_conv4(const gdnc_in & in, const float (&wt)[4][4], const int64_t t, const int64_t c) {
    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t u = t - 3 + j;
        float xv[4];
        if (u >= 0) {
            const float4 v4 = *(const float4 *) (in.x + u * in.C + c);
            xv[0] = v4.x; xv[1] = v4.y; xv[2] = v4.z; xv[3] = v4.w;
        } else {
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) xv[ch] = in.st[(c + ch) * 3 + (u + 3)];
        }
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) s[ch] = fmaf(xv[ch], wt[ch][j], s[ch]);
    }
    float4 o;
    o.x = ggml_cuda_op_silu_single(s[0] + 0.0f); o.y = ggml_cuda_op_silu_single(s[1] + 0.0f);
    o.z = ggml_cuda_op_silu_single(s[2] + 0.0f); o.w = ggml_cuda_op_silu_single(s[3] + 0.0f);
    return o;
}
static __device__ __forceinline__ void gdnc_load_taps(const gdnc_in & in, const int64_t c, float (&wt)[4][4]) {
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const float4 w4 = *(const float4 *) (in.cw + (c + ch) * 4);
        wt[ch][0] = w4.x; wt[ch][1] = w4.y; wt[ch][2] = w4.z; wt[ch][3] = w4.w;
    }
}
static __device__ __forceinline__ uint2 gdnc_pack4h(const float4 v) {
    const _Float16 h[4] = { (_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w };
    uint2 u;
    __builtin_memcpy(&u, h, 8);
    return u;
}
#endif

// K1: one block per (chunk, k-head), handling the H/Hk value heads that share it. Produces the q/k and v
// of the chunk as fp16 rows (Qh/Kh [Hk, T, 128], Vh [H, T, 128]) for the scan, plus T', P and the gate factors.
template <int CL>
__global__ void __launch_bounds__(256)
gdn_chunk_prep_kernel(const gdnc_in in, const float * __restrict__ g,
        const float * __restrict__ beta, _Float16 * __restrict__ Tb, _Float16 * __restrict__ Pb, float2 * __restrict__ Gb,
        _Float16 * __restrict__ Qh, _Float16 * __restrict__ Kh, _Float16 * __restrict__ Vh,
        const int H, const int Hk, const int n_tokens, const int nch,
        const int64_t sb1, const int64_t sb2, const float scale,
        const float qk_eps, const float qk_mul) {
#if defined(GDNC_ENABLED)
    static_assert(CL == 32, "CL = 64 needs more LDS than the 64 KB limit");
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "the chunk kernels are wave32");
    constexpr int SK   = 136;
    constexpr int NT   = CL / 16;
    constexpr int NTRI = NT * (NT + 1) / 2;
    constexpr int MR   = CL / 32;
    constexpr int CPW  = CL / 8;
    constexpr int NQK  = CL * 32 / 256;
    constexpr int RMAX = 4;
    __shared__ __align__(16) _Float16 Ks[CL * SK];
    __shared__ __align__(16) _Float16 Qs[CL * SK];
    __shared__ float KK[CL][CL + 1];
    __shared__ float QK[CL][CL + 1];
    __shared__ float A[CL][CL + 1];
    __shared__ float Gs[RMAX][CL], bs[RMAX][CL];
    const int hk = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int cl = lane & 15, rh = lane >> 4;
    const int R = H / Hk;
    const int t0 = ch * CL, Lc = min(CL, n_tokens - t0);
    const int i4 = (tid & 31) * 4;   // this thread's 4 channels of every row it handles (row = (idx >> 5))

    {
        float4 kv[NQK], qv[NQK];
        if (in.x) {
            float wq[4][4], wk[4][4];
            gdnc_load_taps(in, in.qc + (int64_t) hk * in.sq1 + i4, wq);
            gdnc_load_taps(in, in.kc + (int64_t) hk * in.sq1 + i4, wk);
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                const int64_t t = t0 + min(r, Lc - 1);
                qv[j] = gdnc_conv4(in, wq, t, in.qc + (int64_t) hk * in.sq1 + i4);
                kv[j] = gdnc_conv4(in, wk, t, in.kc + (int64_t) hk * in.sq1 + i4);
            }
        } else {
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                const int64_t o = (int64_t) (t0 + min(r, Lc - 1)) * in.sq2 + (int64_t) hk * in.sq1 + i4;
                kv[j] = *(const float4 *) (in.k + o);
                qv[j] = *(const float4 *) (in.q + o);
            }
        }
        if (qk_eps >= 0.0f) {
            // fused q/k L2 norm: a row's 128 values are the float4s of one wave (row = idx >> 5)
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const float sk = gdn_warp_reduce_sum<32>(kv[j].x * kv[j].x + kv[j].y * kv[j].y + kv[j].z * kv[j].z + kv[j].w * kv[j].w);
                const float sq = gdn_warp_reduce_sum<32>(qv[j].x * qv[j].x + qv[j].y * qv[j].y + qv[j].z * qv[j].z + qv[j].w * qv[j].w);
                const float fk = qk_mul * rsqrtf(sk + qk_eps), fq = qk_mul * rsqrtf(sq + qk_eps);
                kv[j].x *= fk; kv[j].y *= fk; kv[j].z *= fk; kv[j].w *= fk;
                qv[j].x *= fq; qv[j].y *= fq; qv[j].z *= fq; qv[j].w *= fq;
            }
        }
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int r = (tid + 256 * j) >> 5;
            const bool ok = r < Lc;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint2 kh = gdnc_pack4h(ok ? kv[j] : z4), qh = gdnc_pack4h(ok ? qv[j] : z4);
            *(uint2 *) (Ks + r * SK + i4) = kh;
            *(uint2 *) (Qs + r * SK + i4) = qh;
            if (ok) {
                const int64_t o = ((int64_t) hk * n_tokens + t0 + r) * 128 + i4;
                *(uint2 *) (Kh + o) = kh;
                *(uint2 *) (Qh + o) = qh;
            }
        }
        // v of the R value heads of this k-head -> Vh (fp16)
        for (int jh = 0; jh < R; ++jh) {
            const int h = hk + jh * Hk;
            float wv[4][4];
            if (in.x) gdnc_load_taps(in, in.vc + (int64_t) h * in.sv1 + i4, wv);
#pragma unroll
            for (int j = 0; j < NQK; ++j) {
                const int r = (tid + 256 * j) >> 5;
                if (r >= Lc) continue;
                const int64_t t = t0 + r;
                const float4 vv = in.x ? gdnc_conv4(in, wv, t, in.vc + (int64_t) h * in.sv1 + i4)
                                       : *(const float4 *) (in.v + t * in.sv2 + (int64_t) h * in.sv1 + i4);
                *(uint2 *) (Vh + ((int64_t) h * n_tokens + t) * 128 + i4) = gdnc_pack4h(vv);
            }
        }
    }
    for (int idx = tid; idx < R * CL; idx += 256) {
        const int j = idx / CL, r = idx % CL, h = hk + j * Hk;
        const int64_t o = (int64_t) (t0 + r) * sb2 + (int64_t) h * sb1;
        Gs[j][r] = r < Lc ? g[o]    : 0.0f;
        bs[j][r] = r < Lc ? beta[o] : 0.0f;
    }
    __syncthreads();
    if (tid < R) {
        float gv[CL];
#pragma unroll
        for (int r = 0; r < CL; ++r) gv[r] = Gs[tid][r];
#pragma unroll
        for (int r = 1; r < CL; ++r) gv[r] += gv[r - 1];
#pragma unroll
        for (int r = 0; r < CL; ++r) Gs[tid][r] = gv[r];
    }
    // raw lower-triangular tiles of K K^T and Q K^T (shared by all value heads of this k-head)
    for (int job = wave; job < 2 * NTRI; job += 8) {
        const bool isq = job >= NTRI;
        int jj = isq ? job - NTRI : job, rt = 0;
        while (jj >= rt + 1) { jj -= rt + 1; ++rt; }
        const int st = jj;
        const _Float16 * As = isq ? Qs : Ks;
        gdnc_v8f acc = {};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            acc = GDNC_WMMA(gdnc_frag(As, SK, rt * 16, kk, lane), gdnc_frag(Ks, SK, st * 16, kk, lane), acc);
        }
        float (*D)[CL + 1] = isq ? QK : KK;
#pragma unroll
        for (int e = 0; e < 8; ++e) D[rt * 16 + 2 * e + rh][st * 16 + cl] = acc[e];
    }
    __syncthreads();

    for (int j = 0; j < R; ++j) {
        const int h = hk + j * Hk;
        _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
        for (int idx = tid; idx < CL * CL; idx += 256) {
            const int r = idx / CL, s = idx % CL;
            const float d = s <= r ? expf(Gs[j][r] - Gs[j][s]) : 0.0f;
            A[r][s] = s < r ? bs[j][r] * KK[r][s] * d : 0.0f;
            Pp[idx] = (_Float16) (s <= r ? scale * QK[r][s] * d : 0.0f);
        }
        if (tid < CL) {
            Gb[((int64_t) h * nch + ch) * CL + tid] = make_float2(expf(Gs[j][tid]), expf(Gs[j][CL - 1] - Gs[j][tid]));
        }
        __syncthreads();
        // T = (I + A)^-1 column by column, barrier-free: lane owns rows lane + 32 m, the wave CPW columns
        {
            const int j0 = wave * CPW;
            float x[MR][CPW];
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int c = 0; c < CPW; ++c) x[m][c] = (lane + 32 * m == j0 + c) ? 1.0f : 0.0f;
#pragma unroll
            for (int qq = 0; qq < CL - 1; ++qq) {
                if (qq < j0) continue;
                float a[MR];
#pragma unroll
                for (int m = 0; m < MR; ++m) a[m] = A[lane + 32 * m][qq];
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const float xq = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[qq / 32][c]), qq % 32));
#pragma unroll
                    for (int m = 0; m < MR; ++m) x[m][c] = fmaf(-a[m], xq, x[m][c]);
                }
            }
            _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int r = lane + 32 * m;
                _Float16 tmp[CPW];
#pragma unroll
                for (int c = 0; c < CPW; ++c) tmp[c] = (_Float16) (x[m][c] * bs[j][j0 + c]);
                __builtin_memcpy(Tp + r * CL + j0, tmp, sizeof(tmp));
            }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// K2: one block (8 waves) per value head, wave w owns state columns [16 w, 16 w + 16). The chunk's q/k/T'/P are
// staged once per block in LDS (K^T transposed on the way in); the next chunk is prefetched into registers.
template <int CL>
__global__ void __launch_bounds__(256, GDNC_SCAN_WAVES)
gdn_chunk_scan_kernel(const _Float16 * __restrict__ Qh, const _Float16 * __restrict__ Kh, const _Float16 * __restrict__ Vh,
        const float * __restrict__ curr_state, float * __restrict__ dst, float * __restrict__ state,
        const _Float16 * __restrict__ Tb, const _Float16 * __restrict__ Pb, const float2 * __restrict__ Gb,
        const int H, const int Hk, const int n_tokens, const int nch, const float scale,
        const float * __restrict__ on_w, const float * __restrict__ on_z, float * __restrict__ on_out, uint16_t * __restrict__ on_out16,
        const float on_eps, const bool on_out16_f16) {
#if defined(GDNC_ENABLED)
    static_assert(CL == 32, "CL = 64 needs more LDS than the 64 KB limit");
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "the chunk kernels are wave32");
    constexpr int NT  = CL / 16;
    constexpr int SQ  = 136;
    constexpr int ST  = CL + 8;
    constexpr int NQK = CL * 32 / 256;            // 4-half groups of q (and of k) per thread per chunk
    constexpr int NTP = 2 * CL * CL / 8 / 256;         // uint4 of T'/P per thread per chunk
    static_assert(NTP * 256 == 2 * CL * CL / 8, "T'/P staging must divide evenly");
    __shared__ __align__(16) _Float16 Qs[CL * SQ];
    __shared__ __align__(16) _Float16 Ks[CL * SQ];
    __shared__ __align__(16) _Float16 KTs[128 * ST];
    __shared__ __align__(16) _Float16 Ts[CL * ST];
    __shared__ __align__(16) _Float16 Ps[CL * ST];
    __shared__ float2 Gs[CL];
    __shared__ float  red[CL][9];   // fused gated norm: per-row partial sums of squares of the 8 waves
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int hk = h % Hk;
    const int cl = lane & 15, rh = lane >> 4, col = wave * 16 + cl;

    const float * s_in = curr_state + (int64_t) h * 128 * 128;
    gdnc_v8f S[8];
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) S[it][e] = s_in[col * 128 + it * 16 + 2 * e + rh];

    const _Float16 * kh = Kh + (int64_t) hk * n_tokens * 128;   // prep's fp16 rows: normalized q / k, v
    const _Float16 * qh = Qh + (int64_t) hk * n_tokens * 128;
    const _Float16 * vh = Vh + (int64_t) h * n_tokens * 128 + col;

    uint2 pk[NQK], pq[NQK];
    uint4  ptp[NTP];
    float2 pg = make_float2(0.0f, 0.0f);
    float  pv[NT][8];
    float  pz[NT][8];   // fused output norm: the gate z of this lane's rows / column, prefetched with v
    const float * zh = on_z ? on_z + (int64_t) h * 128 + col : nullptr;
    auto prefetch = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            const int64_t o = (int64_t) min(t0 + r, n_tokens - 1) * 128 + i;
            pk[j] = *(const uint2 *) (kh + o);
            pq[j] = *(const uint2 *) (qh + o);
        }
        const _Float16 * Tp = Tb + ((int64_t) h * nch + ch) * CL * CL;
        const _Float16 * Pp = Pb + ((int64_t) h * nch + ch) * CL * CL;
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            // 2 CL^2 / 8 is a multiple of 256 for CL = 32 / 64: no guard (a divergent guard forces vmcnt(0) at the join)
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8);
            ptp[j] = *(const uint4 *) ((idx < CL * CL / 8 ? Tp : Pp) + w * 8);
        }
        pg = Gb[((int64_t) h * nch + ch) * CL + (tid % CL)];
    };
    // v / z of a chunk: issued right after the previous chunk consumed its own (one register copy each)
    auto prefetch_v = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pv[rt][e] = (float) vh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * 128];
    };
    auto prefetch_z = [&](const int ch) {
        const int t0 = ch * CL;
#pragma unroll
        for (int rt = 0; rt < NT; ++rt)
#pragma unroll
            for (int e = 0; e < 8; ++e) pz[rt][e] = zh[(int64_t) min(t0 + rt * 16 + 2 * e + rh, n_tokens - 1) * H * 128];
    };
    prefetch(0);
    prefetch_v(0);
    if (zh) prefetch_z(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch * CL;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NQK; ++j) {
            const int idx = tid + 256 * j, r = idx >> 5, i = (idx & 31) * 4;
            *(uint2 *) (Ks + r * SQ + i) = pk[j];
            *(uint2 *) (Qs + r * SQ + i) = pq[j];
            _Float16 kk4[4];
            __builtin_memcpy(kk4, &pk[j], 8);
            KTs[(i + 0) * ST + r] = kk4[0]; KTs[(i + 1) * ST + r] = kk4[1];
            KTs[(i + 2) * ST + r] = kk4[2]; KTs[(i + 3) * ST + r] = kk4[3];
        }
#pragma unroll
        for (int j = 0; j < NTP; ++j) {
            const int idx = tid + 256 * j;
            const int w = idx % (CL * CL / 8), r = w / (CL / 8), c8 = (w % (CL / 8)) * 8;
            *(uint4 *) ((idx < CL * CL / 8 ? Ts : Ps) + r * ST + c8) = ptp[j];
        }
        if (tid < CL) Gs[tid] = pg;
        __syncthreads();
        // unconditional (clamped): a branch here makes the compiler drain the prefetch before the compute
        prefetch(min(ch + 1, nch - 1));

        // K S0, Q S0
        gdnc_v8f ks[NT], qs[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) { ks[rt] = gdnc_v8f{}; qs[rt] = gdnc_v8f{}; }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const gdnc_v16h sb = gdnc_acc_to_frag(S[it], lane);
#pragma unroll
            for (int rt = 0; rt < NT; ++rt) {
                ks[rt] = GDNC_WMMA(gdnc_frag(Ks, SQ, rt * 16, it * 16, lane), sb, ks[rt]);
                qs[rt] = GDNC_WMMA(gdnc_frag(Qs, SQ, rt * 16, it * 16, lane), sb, qs[rt]);
            }
        }
        // U = T' (V - diag(e^G) K S0)
        gdnc_v16h YB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f y;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] = fmaf(-Gs[rt * 16 + 2 * e + rh].x, ks[rt][e], pv[rt][e]);
            YB[rt] = gdnc_acc_to_frag(y, lane);
        }
        prefetch_v(min(ch + 1, nch - 1));
        gdnc_v8f U[NT];
        gdnc_v16h UB[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f u = {};
#pragma unroll
            for (int st = 0; st <= rt; ++st) u = GDNC_WMMA(gdnc_frag(Ts, ST, rt * 16, st * 16, lane), YB[st], u);
            U[rt]  = u;
            UB[rt] = gdnc_acc_to_frag(u, lane);
        }
        // S1 = e^{G_L} S0 + K^T diag(e^{G_L - G}) U
        gdnc_v16h UB2[NT];
#pragma unroll
        for (int st = 0; st < NT; ++st) {
            gdnc_v8f u;
#pragma unroll
            for (int e = 0; e < 8; ++e) u[e] = U[st][e] * Gs[st * 16 + 2 * e + rh].y;
            UB2[st] = gdnc_acc_to_frag(u, lane);
        }
        const float eGL = Gs[CL - 1].x;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            gdnc_v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = S[it][e] * eGL;
#pragma unroll
            for (int st = 0; st < NT; ++st) acc = GDNC_WMMA(gdnc_frag(KTs, ST, it * 16, st * 16, lane), UB2[st], acc);
            S[it] = acc;
        }
        // O = scale diag(e^G) Q S0 + P U
        gdnc_v8f O[NT];
#pragma unroll
        for (int rt = 0; rt < NT; ++rt) {
            gdnc_v8f o;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = qs[rt][e] * (Gs[rt * 16 + 2 * e + rh].x * scale);
#pragma unroll
            for (int st = 0; st <= rt; ++st) o = GDNC_WMMA(gdnc_frag(Ps, ST, rt * 16, st * 16, lane), UB[st], o);
            O[rt] = o;
        }
        if (on_z == nullptr) {
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = t0 + rt * 16 + 2 * e + rh;
                    if (t < n_tokens) dst[((int64_t) t * H + h) * 128 + col] = O[rt][e];
                }
        } else {
            // fused gated RMS norm (rms_rows_f32<true>): v = rsqrt(mean(o^2) + eps) * o * w * sigmoid(z)
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float p = O[rt][e] * O[rt][e];
                    p += __shfl_xor(p, 1, 32); p += __shfl_xor(p, 2, 32); p += __shfl_xor(p, 4, 32); p += __shfl_xor(p, 8, 32);
                    if (cl == 0) red[rt * 16 + 2 * e + rh][wave] = p;
                }
            __syncthreads();
            const float wc = on_w[col];
#pragma unroll
            for (int rt = 0; rt < NT; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = rt * 16 + 2 * e + rh, t = t0 + r;
                    float ss = 0.0f;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ss += red[r][w8];
                    if (t < n_tokens) {
                        const int64_t oi = ((int64_t) t * H + h) * 128 + col;
                        const float sc = rsqrtf(ss / 128.0f + on_eps);
                        const float v  = (sc * O[rt][e] * wc) * (1.0f / (1.0f + expf(-pz[rt][e])));
                        if (on_out) on_out[oi] = v;
                        if (on_out16) on_out16[oi] = gdnc_f32_to_act16(v, on_out16_f16);
                    }
                }
            prefetch_z(min(ch + 1, nch - 1));
        }
    }

    float * s_out = state + (int64_t) h * 128 * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_out[col * 128 + it * 16 + 2 * e + rh] = S[it][e];
#else
    NO_DEVICE_CODE;
#endif
}

// the chunked prefill path takes ubatches of this many tokens or more
static constexpr int64_t GDN_CHUNK_MIN_TOKENS = 256;

// CL = 64 needs ~90 KB of LDS for the pair, over the 64 KB limit
static constexpr int GDNC_CL = 32;

// GGML_GDN_CHUNK=0 disables the chunked path; unset or any other value enables it
static bool gdn_chunk_env_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_GDN_CHUNK");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// the dispatch condition of the chunked prefill path (single source of truth)
static bool gdn_chunk_eligible_raw(const int cc, const bool kda, const bool keep_rs, const int64_t S_v, const int64_t H,
        const int64_t Hk, const int64_t n_tokens, const int64_t n_seqs, const int64_t sq1, const int64_t sq2,
        const int64_t sv1, const int64_t sv2, const void * q_d, const void * k_d, const void * v_d) {
    const bool aligned = sq1 % 4 == 0 && sq2 % 4 == 0 && sv1 % 4 == 0 && sv2 % 4 == 0 &&
        ((uintptr_t) q_d) % 16 == 0 && ((uintptr_t) k_d) % 16 == 0 && ((uintptr_t) v_d) % 16 == 0;
    // n_seqs > 1: the chunk kernels run once per sequence on its slices (each exactly a one-sequence prefill)
    return !kda && !keep_rs && GGML_CUDA_CC_IS_RDNA3_5(cc) && S_v == 128 && n_seqs >= 1 && n_tokens >= GDN_CHUNK_MIN_TOKENS &&
        aligned && Hk > 0 && H % Hk == 0 && H / Hk <= 4;
}

bool ggml_cuda_gdn_chunk_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gated_delta_net_fused_cache * cache) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t Hk       = src_q->ne[1];

    // no replay, F32 only and no sequence-broadcast q: the per-sequence slices below walk q/k/v with one
    // stride each
    if (!gdn_chunk_env_enabled() || dst->src[6] != nullptr ||
        src_q->type != GGML_TYPE_F32 || src_k->type != GGML_TYPE_F32 || src_v->type != GGML_TYPE_F32 ||
        src_q->ne[3] != n_seqs) {
        return false;
    }

    const int64_t sq1 = src_q->nb[1] / sizeof(float);
    const int64_t sq2 = src_q->nb[2] / sizeof(float);
    const int64_t sq3 = src_q->nb[3] / sizeof(float);
    const int64_t sv1 = src_v->nb[1] / sizeof(float);
    const int64_t sv2 = src_v->nb[2] / sizeof(float);
    const int64_t sv3 = src_v->nb[3] / sizeof(float);
    const int64_t sb1 = src_beta->nb[1] / sizeof(float);
    const int64_t sb2 = src_beta->nb[2] / sizeof(float);
    const int64_t sb3 = src_beta->nb[3] / sizeof(float);

    const int  cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool kda     = src_g->ne[0] == S_v;
    const bool keep_rs = ggml_get_op_params_i32(dst, 0) > 1;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;

    if (!gdn_chunk_eligible_raw(cc, kda, keep_rs, S_v, H, Hk, n_tokens, n_seqs, sq1, sq2, sv1, sv2,
            q_d, k_d, v_d)) {
        return false;
    }

    const float * g_d   = (const float *) src_g->data;
    const float * b_d   = (const float *) src_beta->data;
    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;
    // the recurrent state follows the scores in dst, or goes to the fused snapshot cache (K == 1: one slot
    // for the final state, which is all the scan writes); same as the MMA path
    float *       state_d = cache != nullptr ? cache->data : dst_d + S_v * H * n_tokens * n_seqs;

    const float scale = 1.0f / sqrtf((float) S_v);
    cudaStream_t stream = ctx.stream();

    constexpr int CL  = GDNC_CL;
    const int     nch = (int) ((n_tokens + CL - 1) / CL);

    for (int64_t is = 0; is < n_seqs; ++is) {
        const gdnc_in in = { q_d + is * sq3, k_d + is * sq3, v_d + is * sv3, sq1, sq2, sv1, sv2,
                             nullptr, nullptr, nullptr, 0, 0, 0, 0 };
        const float * gs   = g_d + is * sb3;
        const float * bs   = b_d + is * sb3;
        const float * s0   = s_d + (size_t) is * S_v * S_v * H;
        float *       so   = state_d + (size_t) is * S_v * S_v * H;
        float *       dsts = dst_d + (size_t) is * n_tokens * H * S_v;

        ggml_cuda_pool_alloc<_Float16> Tb(ctx.pool(), (size_t) H * nch * CL * CL);
        ggml_cuda_pool_alloc<_Float16> Pb(ctx.pool(), (size_t) H * nch * CL * CL);
        ggml_cuda_pool_alloc<float2>   Gb(ctx.pool(), (size_t) H * nch * CL);
        ggml_cuda_pool_alloc<_Float16> Qh(ctx.pool(), (size_t) Hk * n_tokens * S_v);
        ggml_cuda_pool_alloc<_Float16> Kh(ctx.pool(), (size_t) Hk * n_tokens * S_v);
        ggml_cuda_pool_alloc<_Float16> Vh(ctx.pool(), (size_t) H * n_tokens * S_v);
        // qk_eps < 0: the q/k rows are used as given, no fused L2 norm
        gdn_chunk_prep_kernel<CL><<<dim3(Hk, nch), 256, 0, stream>>>(in, gs, bs,
            Tb.get(), Pb.get(), Gb.get(), Qh.get(), Kh.get(), Vh.get(), (int) H, (int) Hk, (int) n_tokens, nch,
            sb1, sb2, scale, -1.0f, 1.0f);
        gdn_chunk_scan_kernel<CL><<<dim3(H), 256, 0, stream>>>(Qh.get(), Kh.get(), Vh.get(), s0, dsts, so,
            Tb.get(), Pb.get(), Gb.get(), (int) H, (int) Hk, (int) n_tokens, nch, scale,
            nullptr, nullptr, nullptr, nullptr, 0.0f, false);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

#else

bool ggml_cuda_gdn_chunk_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gated_delta_net_fused_cache * cache) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(cache);
    return false;
}

#endif // defined(GGML_USE_HIP)
