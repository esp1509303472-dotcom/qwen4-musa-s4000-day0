#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mp_ext_30_intrinsics.h>
#include <math.h>
#include <stdint.h>
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
#define UP_THREADS 256
#define MAX_M 8
#define UP_H_PER_BLOCK 8
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float warp_sum32(float v){v+=__shfl_xor_sync(0xffffffffu,v,16,32);v+=__shfl_xor_sync(0xffffffffu,v,8,32);v+=__shfl_xor_sync(0xffffffffu,v,4,32);v+=__shfl_xor_sync(0xffffffffu,v,2,32);v+=__shfl_xor_sync(0xffffffffu,v,1,32);return v;}

template<int MODE>
__global__ void __launch_bounds__(UP_THREADS) k2_var(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input, int M)
{
    __shared__ __mt_bfloat16 s_lora[MAX_M][LORA_N];
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    { int i=tid; while(i<M*LORA_N){ int m=i>>8,k=i&255; s_lora[m][k]=lora_in[i]; i+=UP_THREADS; } }
    __syncthreads();
    const int h=blockIdx.x*UP_H_PER_BLOCK+warp;
    if(h>=HIDDEN_N) return;
    float out_acc[MAX_M];
    #pragma unroll
    for(int m=0;m<MAX_M;++m) out_acc[m]=0.f;
    #pragma unroll
    for(int stream=0;stream<HC_N;++stream){
        const int out_idx=stream*HIDDEN_N+h;
        const __mt_bfloat16* wrow=up_weight+(int64_t)out_idx*LORA_N;
        int k0=lane*8;
        uint4 wv=*reinterpret_cast<const uint4*>(wrow+k0);
        uint32_t words[4]={wv.x,wv.y,wv.z,wv.w};
        float wf[8];
        #pragma unroll
        for(int q=0;q<4;++q){uint32_t ww=words[q];wf[q*2]=(float)(ww&0xFFFFu);wf[q*2+1]=(float)(ww>>16);}
        float dot[MAX_M];
        #pragma unroll
        for(int m=0;m<MAX_M;++m){
            if(m<M){
                float a=0.f;
                if(MODE==3){ a=wf[0]+wf[1]+wf[2]+wf[3]+wf[4]+wf[5]+wf[6]+wf[7]; }
                else {
                    #pragma unroll
                    for(int q=0;q<8;++q) a+=wf[q]*bf2f(s_lora[m][k0+q]);
                    if(MODE!=1) a=warp_sum32(a);
                }
                dot[m]=a;
            } else dot[m]=0.f;
        }
        if(lane==0){
            #pragma unroll
            for(int m=0;m<MAX_M;++m) if(m<M){
                float gate=bf2f(f2bf(dot[m]));
                float sig;
                if(MODE==2) sig=gate;
                else sig=1.f/(1.f+expf(-gate));
                float xv=bf2f(xn[(int64_t)m*HYPER_D+out_idx]);
                out_acc[m]+=sig*xv;
            }
        }
    }
    if(lane==0){
        #pragma unroll
        for(int m=0;m<MAX_M;++m) if(m<M) block_input[(int64_t)m*HIDDEN_N+h]=f2bf(out_acc[m]*0.25f);
    }
}
extern "C" int launch_k2var(int mode, const void* l, const void* w, const void* x, void* bi, int M, void* st){
    musaStream_t s=(musaStream_t)st; dim3 g(HIDDEN_N/UP_H_PER_BLOCK);
    if(mode==0) k2_var<0><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    else if(mode==1) k2_var<1><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    else if(mode==2) k2_var<2><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    else k2_var<3><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    return (int)musaGetLastError();
}
