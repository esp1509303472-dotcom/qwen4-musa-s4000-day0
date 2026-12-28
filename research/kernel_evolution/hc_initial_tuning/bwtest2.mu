#include <musa_runtime.h>
#include <stdint.h>
template<int PAT>
__global__ void __launch_bounds__(256) read2(const uint32_t* __restrict__ w, float* __restrict__ out) {
    int tid=threadIdx.x; int warp=tid>>5, lane=tid&31;
    int gw=blockIdx.x*8+warp;
    const int h = blockIdx.x*8 + warp;
    float acc=0.f;
    uint4 v[4];
    #pragma unroll
    for(int s=0;s<4;++s){
        int64_t row;
        if(PAT==0) row = (int64_t)gw*4+s;
        else row = (int64_t)s*2048 + h;
        v[s]=*reinterpret_cast<const uint4*>(w + row*128 + lane*4);
    }
    #pragma unroll
    for(int s=0;s<4;++s){
        acc += (float)(v[s].x & 0xffff) + (float)(v[s].y & 0xffff) + (float)(v[s].z & 0xffff) + (float)(v[s].w & 0xffff);
    }
    out[gw] = acc;
}
extern "C" int launch_read2(int pat, const void* w, void* out, void* st){
    musaStream_t s=(musaStream_t)st;
    if(pat==0) read2<0><<<256,256,0,s>>>((const uint32_t*)w,(float*)out);
    else read2<1><<<256,256,0,s>>>((const uint32_t*)w,(float*)out);
    return (int)musaGetLastError();
}
