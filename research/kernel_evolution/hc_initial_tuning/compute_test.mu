#include <musa_runtime.h>
#include <math.h>
#include <mp_ext_30_intrinsics.h>
__global__ void __launch_bounds__(256) fma_test(float* out, int N){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    float a=(float)(tid&31)*0.001f+1.0f, b=0.9999f, c=(float)tid*1e-6f;
    for(int i=0;i<N;++i){ a=fmaf(a,b,c); }
    if(a==12345.0f) out[tid]=a;
}
__global__ void __launch_bounds__(256) shfl_test(float* out, int N){
    int tid=blockIdx.x*blockDim.x+threadIdx.x; int lane=tid&31;
    float a=(float)lane;
    for(int i=0;i<N;++i){
        a+=__shfl_xor_sync(0xffffffffu,a,16,32);
        a+=__shfl_xor_sync(0xffffffffu,a,8,32);
        a+=__shfl_xor_sync(0xffffffffu,a,4,32);
        a+=__shfl_xor_sync(0xffffffffu,a,2,32);
        a+=__shfl_xor_sync(0xffffffffu,a,1,32);
    }
    if(a==12345.0f) out[tid]=a;
}
__global__ void __launch_bounds__(256) exp_test(float* out, int N){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    float a=(float)(tid&31)*0.1f;
    for(int i=0;i<N;++i){ a=1.f/(1.f+expf(-a)); }
    if(a==12345.0f) out[tid]=a;
}
extern "C" int launch_ct(int which, void* out, int N, void* st){
    musaStream_t s=(musaStream_t)st;
    if(which==0) fma_test<<<256,256,0,s>>>((float*)out,N);
    else if(which==1) shfl_test<<<256,256,0,s>>>((float*)out,N);
    else exp_test<<<256,256,0,s>>>((float*)out,N);
    return (int)musaGetLastError();
}
