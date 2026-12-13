// validate the tok32/dot2 layout against an f16-rounded reference
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstdlib>
#define WARPS 8
#define N_EMBD 128
#define NH 4
#define N_EMBD_H2 64
template <int K_VECS, int TOK>
__global__ void ix_tile(const float *Q, const float *K, float *D, int n_tokens, int n_pool) {
    constexpr int KEY_LANES = WARPS * 32 / TOK;
    constexpr int R = K_VECS / KEY_LANES;
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int start_kv = blockIdx.x*K_VECS, start_b = blockIdx.y*TOK;
    __shared__ half2 k_h[K_VECS][N_EMBD_H2+1];
    __shared__ half2 q_h[NH][TOK][N_EMBD_H2];
    for (int i = tid; i < K_VECS*(N_EMBD/4); i += WARPS*32) {
        const int r = i/(N_EMBD/4), c4 = i%(N_EMBD/4);
        float4 v = make_float4(0,0,0,0);
        if (start_kv+r < n_pool) v = *(const float4*)(K + (size_t)(start_kv+r)*N_EMBD + c4*4);
        k_h[r][2*c4+0] = __floats2half2_rn(v.x,v.y);
        k_h[r][2*c4+1] = __floats2half2_rn(v.z,v.w);
    }
    for (int i = tid; i < NH*TOK*(N_EMBD/4); i += WARPS*32) {
        const int h = i/(TOK*(N_EMBD/4)), r = i/(N_EMBD/4)%TOK, c4 = i%(N_EMBD/4);
        float4 v = make_float4(0,0,0,0);
        if (start_b+r < n_tokens) v = *(const float4*)(Q + (size_t)(h*n_tokens+start_b+r)*N_EMBD + c4*4);
        q_h[h][r][2*c4+0] = __floats2half2_rn(v.x,v.y);
        q_h[h][r][2*c4+1] = __floats2half2_rn(v.z,v.w);
    }
    __syncthreads();
    const int kl = tid%KEY_LANES, tl = tid/KEY_LANES;
    float qk[NH][R];
    for (int h=0;h<NH;++h) for (int j=0;j<R;++j) qk[h][j]=0.f;
    for (int c=0;c<N_EMBD_H2;++c) {
        half2 kv[R];
        for (int j=0;j<R;++j) kv[j] = k_h[kl+j*KEY_LANES][c];
        for (int h=0;h<NH;++h) {
            const half2 qv = q_h[h][tl][c];
            for (int j=0;j<R;++j) qk[h][j] = __builtin_amdgcn_fdot2(kv[j], qv, qk[h][j], false);
        }
    }
    const int ib = start_b+tl;
    if (ib >= n_tokens) return;
    for (int j=0;j<R;++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_pool) {
            float s=0;
            for (int h=0;h<NH;++h) s += fmaxf(qk[h][j],0.f);
            D[(size_t)ib*n_pool + i_kv] = s;
        }
    }
}
int main() {
    const int nt = 512, np = 4096;
    std::vector<float> hq((size_t)NH*nt*N_EMBD), hk((size_t)np*N_EMBD), hd((size_t)nt*np);
    for (auto &v : hq) v = ((rand()%200)-100)/100.f;
    for (auto &v : hk) v = ((rand()%200)-100)/100.f;
    float *Q,*K,*D; hipMalloc(&Q,hq.size()*4); hipMalloc(&K,hk.size()*4); hipMalloc(&D,hd.size()*4);
    hipMemcpy(Q,hq.data(),hq.size()*4,hipMemcpyHostToDevice);
    hipMemcpy(K,hk.data(),hk.size()*4,hipMemcpyHostToDevice);
    dim3 blk(32,WARPS), g(np/64, nt/32);
    ix_tile<64,32><<<g,blk>>>(Q,K,D,nt,np);
    auto e = hipDeviceSynchronize();
    if (e) { printf("FAIL %s\n", hipGetErrorString(e)); return 1; }
    hipMemcpy(hd.data(),D,hd.size()*4,hipMemcpyDeviceToHost);
    double maxerr=0, maxval=0;
    for (int t=0;t<40;++t) {
        int ti = (t*37)%nt, ki = (t*443)%np;
        double ref=0;
        for (int h=0;h<NH;++h) {
            double acc=0;
            for (int c=0;c<N_EMBD;++c) {
                double q = __half2float(__float2half(hq[((size_t)h*nt+ti)*N_EMBD+c]));
                double k = __half2float(__float2half(hk[(size_t)ki*N_EMBD+c]));
                acc += q*k;
            }
            ref += acc>0?acc:0;
        }
        double got = hd[(size_t)ti*np+ki];
        maxerr = fmax(maxerr, fabs(got-ref));
        maxval = fmax(maxval, fabs(ref));
        if (t<4) printf("  t%3d k%5d  ref %10.4f  got %10.4f\n", ti, ki, ref, got);
    }
    printf("max |err| %.6g  over max|score| %.4f  -> rel %.3g\n", maxerr, maxval, maxerr/maxval);
    return 0;
}
