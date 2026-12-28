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
#define UP_H_PER_BLOCK 8
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float warp_sum32(float v){v+=__shfl_xor_sync(0xffffffffu,v,16,32);v+=__shfl_xor_sync(0xffffffffu,v,8,32);v+=__shfl_xor_sync(0xffffffffu,v,4,32);v+=__shfl_xor_sync(0xffffffffu,v,2,32);v+=__shfl_xor_sync(0xffffffffu,v,1,32);return v;}

template<int M_T>
__global__ void __launch_bounds__(UP_THREADS) k2_opt(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input)
{
    __shared__ __mt_bfloat16 s_lora[M_T][LORA_N];
    const int tid=threadIdx.x;
    {
        int i=tid;
        while(i<M_T*LORA_N){ int m=i>>8,k=i&255; s_lora[m][k]=lora_in[i]; i+=UP_THREADS; }
    }
    __syncthreads();
    const int warp=tid>>5, lane=tid&31;
    const int h=blockIdx.x*UP_H_PER_BLOCK+warp;
    if(h>=HIDDEN_N) return;
    // preload lora slice for this lane into registers
    const int k0=lane*8;
    float lv[M_T][8];
    #pragma unroll
    for(int m=0;m<M_T;++m)
        #pragma unroll
        for(int q=0;q<8;++q) lv[m][q]=bf2f(s_lora[m][k0+q]);

    float out_acc[M_T];
    #pragma unroll
    for(int m=0;m<M_T;++m) out_acc[m]=0.f;

    // issue all 4 stream weight row loads first (4 uint4 = 16 regs)
    uint4 wv[HC_N];
    #pragma unroll
    for(int stream=0;stream<HC_N;++stream){
        int out_idx=stream*HIDDEN_N+h;
        wv[stream]=*reinterpret_cast<const uint4*>(up_weight+(int64_t)out_idx*LORA_N+k0);
    }
    #pragma unroll
    for(int stream=0;stream<HC_N;++stream){
        int out_idx=stream*HIDDEN_N+h;
        uint32_t words[4]={wv[stream].x,wv[stream].y,wv[stream].z,wv[stream].w};
        float wf[8];
        #pragma unroll
        for(int q=0;q<4;++q){
            uint32_t ww=words[q];
            wf[q*2]=bits_to_float((ww&0xFFFFu)<<16);
            wf[q*2+1]=bits_to_float(ww&0xFFFF0000u);
        }
        #pragma unroll
        for(int m=0;m<M_T;++m){
            float a=0.f;
            #pragma unroll
            for(int q=0;q<8;++q) a=fmaf(wf[q],lv[m][q],a);
            float dot=warp_sum32(a);
            if(lane==0){
                float gate=bf2f(f2bf(dot));
                float sig=1.f/(1.f+expf(-gate));
                float xv=bf2f(xn[(int64_t)m*HYPER_D+out_idx]);
                out_acc[m]+=sig*xv;
            }
        }
    }
    if(lane==0){
        #pragma unroll
        for(int m=0;m<M_T;++m)
            block_input[(int64_t)m*HIDDEN_N+h]=f2bf(out_acc[m]*0.25f);
    }
}
extern "C" int launch_k2opt(int M, const void* l, const void* w, const void* x, void* bi, void* st){
    musaStream_t s=(musaStream_t)st; dim3 g(HIDDEN_N/UP_H_PER_BLOCK);
    switch(M){
      case 1: k2_opt<1><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi); break;
      case 2: k2_opt<2><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi); break;
      case 3: k2_opt<3><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi); break;
      case 4: k2_opt<4><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi); break;
      case 8: k2_opt<8><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi); break;
      default: return -1;
    }
    return (int)musaGetLastError();
}
