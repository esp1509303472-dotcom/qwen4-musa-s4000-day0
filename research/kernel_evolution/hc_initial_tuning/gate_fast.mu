#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
#define HIDDEN_N 2048
#define HYPER_D 8192
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
template<int FAST>
__global__ void __launch_bounds__(256) gate_fast_kernel(
    const __mt_bfloat16* __restrict__ gate,const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,int M)
{
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=HIDDEN_N) return;
    int m=blockIdx.y;
    if(m>=M) return;
    const int64_t base=(int64_t)m*HYPER_D+h;
    float acc=0.f;
    #pragma unroll
    for(int s=0;s<4;++s){
        int64_t idx=base+(int64_t)s*HIDDEN_N;
        float g=bf2f(gate[idx]); float x=bf2f(xn[idx]);
        float sig;
        if(FAST==0) sig=1.0f/(1.0f+expf(-g));
        else if(FAST==1) sig=1.0f/(1.0f+__expf(-g));
        else sig=__frcp_rn(1.0f+__expf(-g));
        acc+=sig*x;
    }
    block_input[(int64_t)m*HIDDEN_N+h]=f2bf(acc*0.25f);
}
extern "C" int gate_fast_launch(int fast,const void* gate,const void* xn,void* bi,int M,void* stream_ptr){
    musaStream_t st=(musaStream_t)stream_ptr;
    dim3 g(HIDDEN_N/256,M);
    if(fast==0) gate_fast_kernel<0><<<g,256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M);
    else if(fast==1) gate_fast_kernel<1><<<g,256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M);
    else gate_fast_kernel<2><<<g,256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M);
    return (int)musaGetLastError();
}
