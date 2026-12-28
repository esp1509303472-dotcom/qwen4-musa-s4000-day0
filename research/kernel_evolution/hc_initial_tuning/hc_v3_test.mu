#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mp_ext_30_intrinsics.h>
#include <math.h>
#include <stdint.h>
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
#define DS_WARPS 8
#define DS_THREADS 256
#define UP_H_TILE 4
#define UP_THREADS 512
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float warp_sum32(float v){v+=__shfl_xor_sync(0xffffffffu,v,16,32);v+=__shfl_xor_sync(0xffffffffu,v,8,32);v+=__shfl_xor_sync(0xffffffffu,v,4,32);v+=__shfl_xor_sync(0xffffffffu,v,2,32);v+=__shfl_xor_sync(0xffffffffu,v,1,32);return v;}

template<int M_T>
__global__ void __launch_bounds__(UP_THREADS) up_v3(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input)
{
    __shared__ __mt_bfloat16 s_lora[M_T][LORA_N];
    __shared__ float s_contrib[M_T][UP_H_TILE][HC_N];
    const int tid=threadIdx.x;
    { int i=tid; while(i<M_T*LORA_N){ s_lora[i>>8][i&255]=lora_in[i]; i+=UP_THREADS; } }
    __syncthreads();
    const int g=tid>>5, lane=tid&31;
    const int h_local=g&(UP_H_TILE-1);
    const int stream=g>>2;
    const int h=blockIdx.x*UP_H_TILE+h_local;
    const int out_idx=stream*HIDDEN_N+h;
    const int k0=lane*8;
    // prefetch xn values for all tokens (uniform address across warp -> broadcast)
    float xv[M_T];
    #pragma unroll
    for(int m=0;m<M_T;++m) xv[m]=bf2f(xn[(int64_t)m*HYPER_D+out_idx]);
    uint4 wv=*reinterpret_cast<const uint4*>(up_weight+(int64_t)out_idx*LORA_N+k0);
    float acc[M_T];
    #pragma unroll
    for(int m=0;m<M_T;++m) acc[m]=0.f;
    uint32_t wwords[4]={wv.x,wv.y,wv.z,wv.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        uint32_t ww=wwords[q];
        float w0=bits_to_float((ww&0xFFFFu)<<16);
        float w1=bits_to_float(ww&0xFFFF0000u);
        #pragma unroll
        for(int m=0;m<M_T;++m){
            float l0=bf2f(s_lora[m][k0+q*2]);
            float l1=bf2f(s_lora[m][k0+q*2+1]);
            acc[m]=fmaf(w0,l0,fmaf(w1,l1,acc[m]));
        }
    }
    #pragma unroll
    for(int m=0;m<M_T;++m){
        float dot=warp_sum32(acc[m]);
        if(lane==0){
            float gate=bf2f(f2bf(dot));
            float sig=1.f/(1.f+expf(-gate));
            s_contrib[m][h_local][stream]=sig*xv[m];
        }
    }
    __syncthreads();
    if(tid<UP_H_TILE){
        int hh=blockIdx.x*UP_H_TILE+tid;
        #pragma unroll
        for(int m=0;m<M_T;++m){
            float sum=s_contrib[m][tid][0]+s_contrib[m][tid][1]+s_contrib[m][tid][2]+s_contrib[m][tid][3];
            block_input[(int64_t)m*HIDDEN_N+hh]=f2bf(sum*0.25f);
        }
    }
}

template<int M_T>
__global__ void __launch_bounds__(DS_THREADS) down_v3(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ down_weight,
    __mt_bfloat16* __restrict__ lora_out,
    __mt_bfloat16* __restrict__ inject_out,
    int n_down_rows, int use_combine_out)
{
    __shared__ float s_red[DS_WARPS][M_T];
    const int row=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const __mt_bfloat16* wrow=down_weight+(int64_t)row*HYPER_D+warp*1024;
    float acc[M_T];
    #pragma unroll
    for(int m=0;m<M_T;++m) acc[m]=0.f;
    #pragma unroll 1
    for(int it=0;it<4;++it){
        int off=it*256+lane*8;
        uint4 wv=*reinterpret_cast<const uint4*>(wrow+off);
        uint32_t wwords[4]={wv.x,wv.y,wv.z,wv.w};
        float w0[4],w1[4];
        #pragma unroll
        for(int q=0;q<4;++q){
            uint32_t ww=wwords[q];
            w0[q]=bits_to_float((ww&0xFFFFu)<<16);
            w1[q]=bits_to_float(ww&0xFFFF0000u);
        }
        #pragma unroll
        for(int m=0;m<M_T;++m){
            uint4 xv=*reinterpret_cast<const uint4*>(xn+(int64_t)m*HYPER_D+warp*1024+off);
            uint32_t xw[4]={xv.x,xv.y,xv.z,xv.w};
            float a=acc[m];
            #pragma unroll
            for(int q=0;q<4;++q){
                uint32_t xx=xw[q];
                float x0=bits_to_float((xx&0xFFFFu)<<16);
                float x1=bits_to_float(xx&0xFFFF0000u);
                a=fmaf(w0[q],x0,a); a=fmaf(w1[q],x1,a);
            }
            acc[m]=a;
        }
    }
    #pragma unroll
    for(int m=0;m<M_T;++m){
        float ws=warp_sum32(acc[m]);
        if(lane==0) s_red[warp][m]=ws;
    }
    __syncthreads();
    if(tid<M_T){
        float tot=0.f;
        #pragma unroll
        for(int w=0;w<DS_WARPS;++w) tot+=s_red[w][tid];
        if(row<LORA_N){
            float v=bf2f(f2bf(tot));
            float x=v/(float)HC_N;
            float y=x/(1.f+expf(-x));
            lora_out[(int64_t)tid*LORA_N+row]=f2bf(y);
        } else if(use_combine_out){
            int idx=row-LORA_N;
            if(idx<HC_N) inject_out[(int64_t)tid*HC_N+idx]=f2bf(tot);
        }
    }
}
extern "C" int launch_up_v3(const void* l,const void* w,const void* x,void* bi,int M,void* st){
    musaStream_t s=(musaStream_t)st; dim3 g(HIDDEN_N/UP_H_TILE);
    switch(M){case 1: up_v3<1><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break;
    case 2: up_v3<2><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break;
    case 3: up_v3<3><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break;
    case 4: up_v3<4><<<g,UP_THREADS,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi);break;
    default:return -1;}
    return (int)musaGetLastError();
}
extern "C" int launch_down_v3(const void* x,const void* w,void* l,void* io,int M,int nr,int uc,void* st){
    musaStream_t s=(musaStream_t)st;
    switch(M){case 1: down_v3<1><<<nr,DS_THREADS,0,s>>>((const __mt_bfloat16*)x,(const __mt_bfloat16*)w,(__mt_bfloat16*)l,(__mt_bfloat16*)io,nr,uc);break;
    case 2: down_v3<2><<<nr,DS_THREADS,0,s>>>((const __mt_bfloat16*)x,(const __mt_bfloat16*)w,(__mt_bfloat16*)l,(__mt_bfloat16*)io,nr,uc);break;
    case 3: down_v3<3><<<nr,DS_THREADS,0,s>>>((const __mt_bfloat16*)x,(const __mt_bfloat16*)w,(__mt_bfloat16*)l,(__mt_bfloat16*)io,nr,uc);break;
    case 4: down_v3<4><<<nr,DS_THREADS,0,s>>>((const __mt_bfloat16*)x,(const __mt_bfloat16*)w,(__mt_bfloat16*)l,(__mt_bfloat16*)io,nr,uc);break;
    default:return -1;}
    return (int)musaGetLastError();
}
