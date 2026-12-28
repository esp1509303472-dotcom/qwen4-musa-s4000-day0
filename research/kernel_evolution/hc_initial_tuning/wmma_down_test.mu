#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);union{uint32_t u;float f;}y;y.u=((uint32_t)t)<<16;return y.f;}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}

__global__ void __launch_bounds__(32) down_wmma16(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ dw,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int n_out, int use_combine)
{
    const int row0 = blockIdx.x * 16;
    const int col0 = blockIdx.y * 16;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
    fragment<accumulator, 16, 16, 16, float> c;
    fill_fragment(c, 0.0f);
    for (int k = 0; k < 8192; k += 16) {
        load_matrix_sync(a, xn + (int64_t)row0 * 8192 + k, 8192);
        load_matrix_sync(b, dw + (int64_t)col0 * 8192 + k, 8192);
        mma_sync(c, a, b, c);
    }
    __shared__ float tile[16][16];
    store_matrix_sync(&tile[0][0], c, 16, mem_row_major);
    __syncthreads();
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 32) {
        int r = i >> 4, cc = i & 15;
        int row = row0 + r, col = col0 + cc;
        if (row >= 0 && col < n_out) {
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
extern "C" int launch_down_wmma(const void* xn,const void* dw,void* lora,void* inj,int M,int n_out,int uc,void* st){
    musaStream_t s=(musaStream_t)st;
    dim3 g(M/16, (n_out+15)/16);
    down_wmma16<<<g,32,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,n_out,uc);
    return (int)musaGetLastError();
}
