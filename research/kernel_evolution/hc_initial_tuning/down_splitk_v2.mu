#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ void unpack_u4(uint4 v,float f[8]){
    uint32_t w[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int q=0;q<4;++q){uint32_t ww=w[q];f[2*q]=bits_to_float((ww&0xFFFFu)<<16);f[2*q+1]=bits_to_float(ww&0xFFFF0000u);}
}
template<int BM,int BN,int BK,int THREADS,int TM,int TN,int SPLITS>
__global__ void __launch_bounds__(THREADS) down_sk(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ dw,
    float* __restrict__ partial,
    int M,int n_out)
{
    constexpr int TX = BN/TN;
    const int tid=threadIdx.x;
    const int tx=tid % TX;
    const int ty=tid / TX;
    __shared__ float sA[BM][BK+1];
    __shared__ float sB[BN][BK+1];
    const int row0=blockIdx.x*BM;
    const int col0=blockIdx.y*BN;
    const int split=blockIdx.z;
    constexpr int KCH = 8192/SPLITS;
    const int k_begin=split*KCH;
    const int k_end=k_begin+KCH;
    float acc[TM][TN];
    #pragma unroll
    for(int i=0;i<TM;++i)
        #pragma unroll
        for(int j=0;j<TN;++j) acc[i][j]=0.f;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        for(int base=0; base<BM*BK/8; base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, c=linear%BK;
            int row=row0+r;
            if(row<M){
                uint4 v=*reinterpret_cast<const uint4*>(xn+(int64_t)row*8192+k0+c);
                float f[8]; unpack_u4(v,f);
                #pragma unroll
                for(int q=0;q<8;++q) sA[r][c+q]=f[q];
            } else {
                #pragma unroll
                for(int q=0;q<8;++q) sA[r][c+q]=0.f;
            }
        }
        for(int base=0; base<BN*BK/8; base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, c=linear%BK;
            int col=col0+r;
            if(col<n_out){
                uint4 v=*reinterpret_cast<const uint4*>(dw+(int64_t)col*8192+k0+c);
                float f[8]; unpack_u4(v,f);
                #pragma unroll
                for(int q=0;q<8;++q) sB[r][c+q]=f[q];
            } else {
                #pragma unroll
                for(int q=0;q<8;++q) sB[r][c+q]=0.f;
            }
        }
        __syncthreads();
        #pragma unroll 4
        for(int kk=0;kk<BK;++kk){
            float av[TM], bv[TN];
            #pragma unroll
            for(int i=0;i<TM;++i) av[i]=sA[ty*TM+i][kk];
            #pragma unroll
            for(int j=0;j<TN;++j) bv[j]=sB[tx*TN+j][kk];
            #pragma unroll
            for(int i=0;i<TM;++i)
                #pragma unroll
                for(int j=0;j<TN;++j) acc[i][j]=fmaf(av[i],bv[j],acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<TM;++i){
        int row=row0+ty*TM+i;
        if(row<M){
            #pragma unroll
            for(int j=0;j<TN;++j){
                int col=col0+tx*TN+j;
                if(col<n_out) partial[((int64_t)split*M+row)*n_out+col]=acc[i][j];
            }
        }
    }
}
template<int SPLITS>
__global__ void epi(const float* __restrict__ partial,__mt_bfloat16* __restrict__ lora,__mt_bfloat16* __restrict__ inj,int M,int n_out,int uc){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int total=M*n_out;
    if(idx>=total) return;
    int row=idx/n_out, col=idx-row*n_out;
    float v=0.f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*M+row)*n_out+col];
    if(col<256){
        float bv=bf2f(f2bf(v));
        float x=bv/4.0f;
        lora[(int64_t)row*256+col]=f2bf(x/(1.0f+expf(-x)));
    } else if(uc){
        int ii=col-256;
        if(ii<4) inj[(int64_t)row*4+ii]=f2bf(v);
    }
}
extern "C" int launch_down_v2(int cfg,const void* xn,const void* dw,void* part,void* lora,void* inj,int M,int n_out,int uc,void* st){
    musaStream_t s=(musaStream_t)st; int total=M*n_out;
    #define DEF(NAME,BM,BN,BK,TH,TM,TN,SP) \
    if(cfg==NAME){ dim3 g((M+BM-1)/BM,(n_out+BN-1)/BN,SP); \
        down_sk<BM,BN,BK,TH,TM,TN,SP><<<g,TH,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(float*)part,M,n_out); \
        epi<SP><<<(total+255)/256,256,0,s>>>((const float*)part,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc); }
    DEF(0,32,32,64,128,2,4,8)
    DEF(1,32,32,64,128,2,4,16)
    DEF(2,64,64,64,256,4,4,4)
    DEF(3,64,64,64,256,4,4,8)
    DEF(4,64,32,64,128,4,4,4)
    DEF(5,64,32,64,128,4,4,8)
    #undef DEF
    return (int)musaGetLastError();
}
