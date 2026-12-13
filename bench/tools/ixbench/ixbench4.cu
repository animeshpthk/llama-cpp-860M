// Qwen4 indexer tile-shape microbench, v3:
//   template params: MODE (f16q fma / dot2), K_VECS, TOKENS per block
//   runs at n_pool = 4096 (L2-resident keys, = 16K depth) and 16384 (= 64K depth)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define N_EMBD 128
#define NH 4
#define N_EMBD_H2 64

struct timer { hipEvent_t a, b; timer() { hipEventCreate(&a); hipEventCreate(&b); } };

// MODE 0: f32 fma with q in half2; MODE 1: dot2
template <int MODE, int K_VECS, int TOK, int WARPS = 8>
__global__ void ix_tile(const float * __restrict__ Q, const float * __restrict__ K,
                        const __half * __restrict__ MK, const float * __restrict__ W,
                        float * __restrict__ D, int n_tokens, int n_pool) {
    constexpr int KEY_LANES = WARPS * 32 / TOK;
    constexpr int R         = K_VECS / KEY_LANES;

    const int tid      = threadIdx.y * 32 + threadIdx.x;
    const int start_kv = blockIdx.x * K_VECS;
    const int start_b  = blockIdx.y * TOK;

    __shared__ half2 k_h[K_VECS][N_EMBD_H2 + 1];
    __shared__ half2  q_h[NH][TOK][N_EMBD_H2];
    __shared__ float2 q_f[NH][TOK][N_EMBD_H2];
    __shared__ float w_s[NH][TOK];

    for (int i = tid; i < K_VECS * (N_EMBD / 4); i += WARPS * 32) {
        const int r = i / (N_EMBD / 4), c4 = i % (N_EMBD / 4);
        float4 v = make_float4(0, 0, 0, 0);
        if (start_kv + r < n_pool) v = *(const float4 *) (K + (size_t) (start_kv + r) * N_EMBD + c4 * 4);
        k_h[r][2 * c4 + 0] = __floats2half2_rn(v.x, v.y);
        k_h[r][2 * c4 + 1] = __floats2half2_rn(v.z, v.w);
    }
    for (int i = tid; i < NH * TOK; i += WARPS * 32) w_s[i / TOK][i % TOK] =
        (start_b + i % TOK < n_tokens) ? W[(size_t) (start_b + i % TOK) * NH + i / TOK] : 0.f;

    for (int i = tid; i < NH * TOK * (N_EMBD / 4); i += WARPS * 32) {
        const int h = i / (TOK * (N_EMBD / 4)), r = i / (N_EMBD / 4) % TOK, c4 = i % (N_EMBD / 4);
        float4 v = make_float4(0, 0, 0, 0);
        if (start_b + r < n_tokens) v = *(const float4 *) (Q + ((size_t) (h * n_tokens + start_b + r)) * N_EMBD + c4 * 4);
        if constexpr (MODE == 2) {
            q_f[h][r][2 * c4 + 0] = make_float2(v.x, v.y);
            q_f[h][r][2 * c4 + 1] = make_float2(v.z, v.w);
        } else {
            q_h[h][r][2 * c4 + 0] = __floats2half2_rn(v.x, v.y);
            q_h[h][r][2 * c4 + 1] = __floats2half2_rn(v.z, v.w);
        }
    }
    __syncthreads();

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[NH][R];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int j = 0; j < R; ++j) qk[h][j] = 0.0f;

    if constexpr (MODE == 0 || MODE == 2) {
#pragma unroll 4
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 kv[R];
#pragma unroll
            for (int j = 0; j < R; ++j) kv[j] = __half22float2(k_h[kl + j * KEY_LANES][c]);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float2 qv = MODE == 2 ? q_f[h][tl][c] : __half22float2(q_h[h][tl][c]);
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    qk[h][j] = fmaf(kv[j].x, qv.x, qk[h][j]);
                    qk[h][j] = fmaf(kv[j].y, qv.y, qk[h][j]);
                }
            }
        }
    } else {
#pragma unroll 4
        for (int c = 0; c < N_EMBD_H2; ++c) {
            half2 kv[R];
#pragma unroll
            for (int j = 0; j < R; ++j) kv[j] = k_h[kl + j * KEY_LANES][c];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const half2 qv = q_h[h][tl][c];
#pragma unroll
                for (int j = 0; j < R; ++j) qk[h][j] = __builtin_amdgcn_fdot2(kv[j], qv, qk[h][j], false);
            }
        }
    }

    const int ib = start_b + tl;
    if (ib >= n_tokens) return;
    const __half  * mb = MK + (size_t) ib * n_pool;
    float         * db = D  + (size_t) ib * n_pool;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int i_kv = start_kv + kl + j * KEY_LANES;
        if (i_kv < n_pool) {
            float s = 0;
#pragma unroll
            for (int h = 0; h < NH; ++h) s += fmaxf(qk[h][j], 0.0f) * w_s[h][tl];
            db[i_kv] = s + __half2float(mb[i_kv]);
        }
    }
}

int main() {
    const int n_tokens = 512, reps = 20;
    float *Q, *Kx, *D, *Wt;
    __half *MK;
    const size_t maxpool = 32768;
    hipMalloc(&Q, (size_t) NH * n_tokens * N_EMBD * 4);
    hipMalloc(&Kx, maxpool * N_EMBD * 4);
    hipMalloc(&D, (size_t) n_tokens * maxpool * 4);
    hipMalloc(&MK, (size_t) n_tokens * maxpool * 2);
    hipMalloc(&Wt, (size_t) n_tokens * NH * 4);
    std::vector<float> hq((size_t) NH * n_tokens * N_EMBD), hk(maxpool * N_EMBD);
    std::vector<__half> hm((size_t) n_tokens * maxpool), hw((size_t) n_tokens * NH, __float2half(0.09f));
    for (auto & v : hq) v = 0.01f * ((rand() % 200) - 100) / 100.f;
    for (auto & v : hk) v = 0.01f * ((rand() % 200) - 100) / 100.f;
    hipMemcpy(Q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(Kx, hk.data(), hk.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(MK, hm.data(), hm.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(Wt, hw.data(), hw.size() * 4, hipMemcpyHostToDevice);

    timer t;
    for (int n_pool : {4096, 16384}) {
        printf("--- n_pool %d (%s) ---\n", n_pool, n_pool == 4096 ? "16K depth" : "64K depth");
        const double flops = (double) n_tokens * n_pool * NH * N_EMBD * 2.0;
#define RUN(NAME, MODE, KV, TOK, W)                                                                    \
        do {                                                                                        \
            dim3 blk(32, W);                                                                    \
            dim3 g((n_pool + (KV) -1) / (KV), (n_tokens + (TOK) - 1) / (TOK));                      \
            ix_tile<MODE, KV, TOK, W><<<g, blk>>>(Q, Kx, MK, Wt, D, n_tokens, n_pool);               \
            hipError_t e = hipDeviceSynchronize();                                                  \
            if (e != hipSuccess) { printf("%-26s FAILED %s\n", NAME, hipGetErrorString(e)); break; } \
            float ms = 0;                                                                           \
            hipEventRecord(t.a);                                                                    \
            for (int i = 0; i < reps; ++i)                                                          \
                ix_tile<MODE, KV, TOK, W><<<g, blk>>>(Q, Kx, MK, Wt, D, n_tokens, n_pool);           \
            hipEventRecord(t.b); hipEventSynchronize(t.b); hipEventElapsedTime(&ms, t.a, t.b);       \
            printf("%-26s %7.3f ms  %7.1f GF/s  %.0f%% peak\n", NAME, ms / reps,                     \
                   flops * reps / (ms * 1e6), 100.0 * flops * reps / (ms * 1e6) / 2450.0);           \
        } while (0)
        RUN("fma  kv64 tok8  w8", 0, 64, 8, 8);
        RUN("fma  kv64 tok32 w8", 0, 64, 32, 8);
        RUN("exact kv64 tok16 w8", 2, 64, 16, 8);
        RUN("exact kv64 tok8  w8", 2, 64, 8, 8);
        RUN("dot2 kv64 tok16 w8", 1, 64, 16, 8);
        RUN("dot2 kv64 tok32 w8", 1, 64, 32, 8);
        RUN("dot2 kv64 tok32 w16", 1, 64, 32, 16);
        RUN("dot2 kv32 tok32 w8", 1, 32, 32, 8);
    }
    return 0;
}
