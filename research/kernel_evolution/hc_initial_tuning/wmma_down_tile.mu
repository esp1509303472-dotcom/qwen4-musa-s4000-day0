#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);union{uint32_t u;float f;}y;y.u=((uint32_t)t)<<16;return y.f;}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}

template<int BN, int K>
__global__ void __launch_bounds__(32) down_wmma_tile(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ dw,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int n_out, int use_combine)
{
    constexpr int NT = BN / 16;
    const int row0 = blockIdx.x * 32;
    const int col0 = blockIdx.y * BN;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a[2];
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b[NT];
    fragment<accumulator, 16, 16, 16, float> c[2][NT];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) fill_fragment(c[i][j], 0.0f);
    for (int k = 0; k < K; k += 16) {
        load_matrix_sync(a[0], xn + (int64_t)row0 * K + k, K);
        load_matrix_sync(a[1], xn + (int64_t)(row0 + 16) * K + k, K);
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            load_matrix_sync(b[j], dw + (int64_t)(col0 + j * 16) * K + k, K);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_sync(c[i][j], a[i], b[j], c[i][j]);
    }
    __shared__ float tile[32][BN];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            store_matrix_sync(&tile[i * 16][j * 16], c[i][j], BN, mem_row_major);
    __syncthreads();
    int tid = threadIdx.x;
    for (int i = tid; i < 32 * BN; i += 32) {
        int r = i / BN, cc = i % BN;
        int row = row0 + r, col = col0 + cc;
        if (col < n_out) {
            float v = tile[r][cc];
            if (col < 256) {
                float bv = bf2f(f2bf(v));
                float x = bv / 4.0f;
                float y = x / (1.0f + expf(-x));
                lora[(int64_t)row * 256 + col] = f2bf(y);
            } else if (use_combine) {
                int idx = col - 256;
                if (idx < 4) inj[(int64_t)row * 4 + idx] = f2bf(v);
            }
        }
    }
}
extern "C" int launch_down_tile(int bn,const void* xn,const void* dw,void* lora,void* inj,int M,int n_out,int uc,void* st){
    musaStream_t s=(musaStream_t)st;
    if(bn==32){
        dim3 g(M/32, (n_out+31)/32);
        // guard col tile last may read past weight; only use when n_out%32==0
        down_wmma_tile<32,8192><<<g,32,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,n_out,uc);
    } else {
        dim3 g(M/32, (n_out+15)/16);
        down_wmma_tile<16,8192><<<g,32,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,n_out,uc);
    }
    return (int)musaGetLastError();
}
