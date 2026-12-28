#include <musa_runtime.h>
#include <stdint.h>
template<int SW>
__global__ void __launch_bounds__(256) smem_k(float* out, int iters){
    __shared__ uint32_t sm[SW>0?SW:1];
    int tid=threadIdx.x;
    if(SW>0){ sm[tid % (SW>0?SW:1)] = (uint32_t)tid; __syncthreads(); }
    float v = (float)tid*0.001f;
    #pragma unroll 1
    for(int i=0;i<iters;++i){
        v = v*1.0000001f + 0.0000001f;
        if(SW>0 && (i&1023)==1023) v += (float)sm[tid % (SW>0?SW:1)]*1e-9f;
    }
    if(tid==0) out[blockIdx.x]=v;
}
extern "C" int launch_smem(int words, void* out, int iters, void* st){
    musaStream_t s=(musaStream_t)st; float* p=(float*)out;
    if(words==0) smem_k<0><<<64,256,0,s>>>(p,iters);
    else if(words==4) smem_k<4><<<64,256,0,s>>>(p,iters);
    else if(words==256) smem_k<256><<<64,256,0,s>>>(p,iters);
    else if(words==4096) smem_k<4096><<<64,256,0,s>>>(p,iters);
    else if(words==12288) smem_k<12288><<<64,256,0,s>>>(p,iters);
    else return -1;
    return (int)musaGetLastError();
}
