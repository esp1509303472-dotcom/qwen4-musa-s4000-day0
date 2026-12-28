#include <musa_runtime.h>
#include <stdint.h>
template<int MODE>
__global__ void __launch_bounds__(256) bar_k(float* out, int iters){
    __shared__ volatile uint32_t sm[4];
    int tid=threadIdx.x;
    if(MODE==1 || MODE==3){
        sm[tid&3]=(uint32_t)(tid+blockIdx.x+1);
        if(MODE==3) __syncthreads();
        uint32_t keep=sm[tid&3];
        if(keep==0xDEADBEEFu) out[0]=(float)keep;
    }
    if(MODE==2) __syncthreads();
    float v=(float)tid*0.001f;
    #pragma unroll 1
    for(int i=0;i<iters;++i) v=v*1.0000001f+0.0000001f;
    if(tid==0) out[blockIdx.x]=v;
}
extern "C" int launch_bar(int mode,void* out,int iters,void* st){
    musaStream_t s=(musaStream_t)st; float* p=(float*)out;
    if(mode==0) bar_k<0><<<64,256,0,s>>>(p,iters);
    else if(mode==1) bar_k<1><<<64,256,0,s>>>(p,iters);
    else if(mode==2) bar_k<2><<<64,256,0,s>>>(p,iters);
    else if(mode==3) bar_k<3><<<64,256,0,s>>>(p,iters);
    return (int)musaGetLastError();
}
