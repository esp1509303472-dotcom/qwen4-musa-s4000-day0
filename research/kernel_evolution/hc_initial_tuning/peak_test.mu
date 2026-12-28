#include <musa_runtime.h>
__global__ void __launch_bounds__(256) fma_ilp(float* out, int N){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    float a0=(float)(tid&31)*0.001f+1.f, a1=2.f, a2=3.f, a3=4.f;
    float a4=5.f,a5=6.f,a6=7.f,a7=8.f;
    float b=0.99999f, c=(float)(tid&7)*1e-6f;
    for(int i=0;i<N;++i){
        a0=fmaf(a0,b,c); a1=fmaf(a1,b,c); a2=fmaf(a2,b,c); a3=fmaf(a3,b,c);
        a4=fmaf(a4,b,c); a5=fmaf(a5,b,c); a6=fmaf(a6,b,c); a7=fmaf(a7,b,c);
    }
    float s=a0+a1+a2+a3+a4+a5+a6+a7;
    if(s==123456.0f) out[tid]=s;
}
extern "C" int launch_peak(void* out,int N,int blocks,void* st){
    musaStream_t s=(musaStream_t)st;
    fma_ilp<<<blocks,256,0,s>>>((float*)out,N);
    return (int)musaGetLastError();
}
