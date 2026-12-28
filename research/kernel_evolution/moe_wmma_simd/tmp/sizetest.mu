#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u){__mt_bfloat162 r;*reinterpret_cast<uint32_t*>(&r)=u;return r;}
__global__ void k_hfma(const uint32_t* in, uint32_t* out) {
    uint32_t w = in[threadIdx.x];
    __mt_bfloat162 a = as_bf162(w), b = as_bf162(0x3F803F80u), c = as_bf162(0x43004300u);
    #pragma unroll
    for (int i = 0; i < 64; ++i) { a = __hfma2(a, b, c); }
    out[threadIdx.x] = *reinterpret_cast<uint32_t*>(&a);
}
__global__ void k_fma(const float* in, float* out) {
    float a = in[threadIdx.x], b = 1.0f, c = 2.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) { a = fmaf(a, b, c); }
    out[threadIdx.x] = a;
}
extern "C" int go(const void* in, void* out, int which, void* st){
    if(which==0) k_hfma<<<1,128,0,(musaStream_t)st>>>((const uint32_t*)in,(uint32_t*)out);
    else k_fma<<<1,128,0,(musaStream_t)st>>>((const float*)in,(float*)out);
    return (int)musaGetLastError();
}
