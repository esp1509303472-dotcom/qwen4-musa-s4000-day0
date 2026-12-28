#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mp_ext_30_intrinsics.h>
#include <math.h>
#include <stdint.h>
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
#define H_PER_BLOCK 8
#define THREADS 256
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float warp_sum32(float v){v+=__shfl_xor_sync(0xffffffffu,v,16,32);v+=__shfl_xor_sync(0xffffffffu,v,8,32);v+=__shfl_xor_sync(0xffffffffu,v,4,32);v+=__shfl_xor_sync(0xffffffffu,v,2,32);v+=__shfl_xor_sync(0xffffffffu,v,1,32);return v;}

template<int M_T>
__global__ void __launch_bounds__(THREADS, 4) up_v5(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input)
{
    __shared__ __mt_bfloat16 s_lora[M_T][LORA_N];
    const int tid=threadIdx.x;
    { int i=tid; while(i<M_T*LORA_N){ s_lora[i>>8][i&255]=lora_in[i]; i+=THREADS; } }
    __syncthreads();
    const int warp=tid>>5, lane=tid&31;
    const int h=blockIdx.x*H_PER_BLOCK+warp;
    if(h>=HIDDEN_N) return;
    const int k0=lane*8;
    #pragma unroll 1
    for(int m=0;m<M_T;++m){
        float lv[8];
        #pragma unroll
        for(int q=0;q<8;++q) lv[q]=bf2f(s_lora[m][k0+q]);
        float out=0.f;
        #pragma unroll 1
        for(int s=0;s<HC_N;++s){
            uint4 wv=*reinterpret_cast<const uint4*>(up_weight+(int64_t)(s*HIDDEN_N+h)*LORA_N+k0);
            uint32_t ww[4]={wv.x,wv.y,wv.z,wv.w};
            float a=0.f;
            #pragma unroll
            for(int q=0;q<4;++q){
                float w0=bits_to_float((ww[q]&0xFFFFu)<<16);
                float w1=bits_to_float(ww[q]&0xFFFF0000u);
                a=fmaf(w0,lv[2*q],fmaf(w1,lv[2*q+1],a));
            }
            float dot=warp_sum32(a);
            if(lane==0){
                float gate=bf2f(f2bf(dot));
                float sig=1.f/(1.f+expf(-gate));
                float xv=bf2f(xn[(int64_t)m*HYPER_D+s*HIDDEN_N+h]);
                out+=sig*xv;
            }
        }
        if(lane==0) block_input[(int64_t)m*HIDDEN_N+h]=f2bf(out*0.25f);
    }
}
// V6: weights reused across M: outer stream, inner m; lv loaded per m? lora in shared.
template<int M_T>
__global__ void __launch_bounds__(THREADS, 4) up_v6(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input)
{
    __shared__ __mt_bfloat16 s_lora[M_T][LORA_N];
    const int tid=threadIdx.x;
    { int i=tid; while(i<M_T*LORA_N){ s_lora[i>>8][i&255]=lora_in[i]; i+=THREADS; } }
    __syncthreads();
    const int warp=tid>>5, lane=tid&31;
    const int h=blockIdx.x*H_PER_BLOCK+warp;
    if(h>=HIDDEN_N) return;
    const int k0=lane*8;
    float outacc[M_T];
    #pragma unroll
    for(int m=0;m<M_T;++m) outacc[m]=0.f;
    #pragma unroll 1
    for(int s=0;s<HC_N;++s){
        uint4 wv=*reinterpret_cast<const uint4*>(up_weight+(int64_t)(s*HIDDEN_N+h)*LORA_N+k0);
        uint32_t ww[4]={wv.x,wv.y,wv.z,wv.w};
        float w0[4],w1[4];
        #pragma unroll
        for(int q=0;q<4;++q){ w0[q]=bits_to_float((ww[q]&0xFFFFu)<<16); w1[q]=bits_to_float(ww[q]&0xFFFF0000u); }
        #pragma unroll 1
        for(int m=0;m<M_T;++m){
            float a=0.f;
            #pragma unroll
            for(int q=0;q<4;++q){
                float l0=bf2f(s_lora[m][k0+2*q]);
                float l1=bf2f(s_lora[m][k0+2*q+1]);
                a=fmaf(w0[q],l0,fmaf(w1[q],l1,a));
            }
            float dot=warp_sum32(a);
            if(lane==0){
                float gate=bf2f(f2bf(dot));
                float sig=1.f/(1.f+expf(-gate));
                float xv=bf2f(xn[(int64_t)m*HYPER_D+s*HIDDEN_N+h]);
                outacc[m]+=sig*xv;
            }
        }
    }
    if(lane==0){
        #pragma unroll
        for(int m=0;m<M_T;++m) block_input[(int64_t)m*HIDDEN_N+h]=f2bf(outacc[m]*0.25f);
    }
}
#define DEF_L(name,kern) extern "C" int launch_##name(const void* l,const void* w,const void* x,void* bi,int M,void* st){ \
    musaStream_t s=(musaStream_t)st; dim3 g(HIDDEN_N/H_PER_BLOCK); \
    switch(M){case 1: kern<1><<<g,THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break; \
    case 2: kern<2><<<g,THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break; \
    case 3: kern<3><<<g,THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break; \
    case 4: kern<4><<<g,THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break; \
    case 8: kern<8><<<g,THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break; \
    default:return -1;} return (int)musaGetLastError(); }
DEF_L(up_v5, up_v5)
DEF_L(up_v6, up_v6)
