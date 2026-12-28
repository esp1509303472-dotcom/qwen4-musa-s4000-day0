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

template<int BM,int BN,int BK,int THREADS,int TM,int TN>
__global__ void __launch_bounds__(THREADS) down_scalar(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ dw,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int n_out,int use_combine)
{
    constexpr int TX = BN/TN; // thread grid x
    constexpr int TY = BM/TM; // thread grid y
    const int tid=threadIdx.x;
    const int tx=tid % TX;
    const int ty=tid / TX;
    __shared__ float sA[BM][BK+1];
    __shared__ float sB[BN][BK+1];
    const int row0=blockIdx.x*BM;
    const int col0=blockIdx.y*BN;
    float acc[TM][TN];
    #pragma unroll
    for(int i=0;i<TM;++i)
        #pragma unroll
        for(int j=0;j<TN;++j) acc[i][j]=0.f;
    for(int k0=0;k0<8192;k0+=BK){
        // load A tile
        #pragma unroll
        for(int idx=0; idx< (BM*BK+7)/8; idx += THREADS){
            int linear = (idx + tid)*8;
            if(linear < BM*BK){
                int r = linear / BK, c = linear % BK;
                int row = row0 + r;
                const __mt_bfloat16* p = xn + (int64_t)row*8192 + k0 + c;
                if(row < M && c + 8 <= BK){
                    uint4 v=*reinterpret_cast<const uint4*>(p);
                    float f[8]; unpack_u4(v,f);
                    #pragma unroll
                    for(int q=0;q<8;++q) sA[r][c+q]=f[q];
                } else {
                    #pragma unroll
                    for(int q=0;q<8;++q) sA[r][c+q]=(row<M && k0+c+q<8192)?bf2f(p[q]):0.f;
                }
            }
        }
        // load B tile
        #pragma unroll
        for(int idx=0; idx< (BN*BK+7)/8; idx += THREADS){
            int linear = (idx + tid)*8;
            if(linear < BN*BK){
                int r = linear / BK, c = linear % BK;
                int col = col0 + r;
                const __mt_bfloat16* p = dw + (int64_t)col*8192 + k0 + c;
                if(col < n_out && c + 8 <= BK){
                    uint4 v=*reinterpret_cast<const uint4*>(p);
                    float f[8]; unpack_u4(v,f);
                    #pragma unroll
                    for(int q=0;q<8;++q) sB[r][c+q]=f[q];
                } else {
                    #pragma unroll
                    for(int q=0;q<8;++q) sB[r][c+q]=(col<n_out && k0+c+q<8192)?bf2f(p[q]):0.f;
                }
            }
        }
        __syncthreads();
        #pragma unroll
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
                if(col<n_out){
                    float v=acc[i][j];
                    if(col<256){
                        float bv=bf2f(f2bf(v));
                        float x=bv/4.0f;
                        float y=x/(1.0f+expf(-x));
                        lora[(int64_t)row*256+col]=f2bf(y);
                    } else if(use_combine){
                        int idx=col-256;
                        if(idx<4) inj[(int64_t)row*4+idx]=f2bf(v);
                    }
                }
            }
        }
    }
}
extern "C" int launch_down_scalar(int cfg,const void* xn,const void* dw,void* lora,void* inj,int M,int n_out,int uc,void* st){
    musaStream_t s=(musaStream_t)st;
    if(cfg==0){
        dim3 g((M+31)/32,(n_out+31)/32);
        down_scalar<32,32,32,64,4,4><<<g,64,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    } else if(cfg==1){
        dim3 g((M+31)/32,(n_out+31)/32);
        down_scalar<32,32,32,128,2,4><<<g,128,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    } else {
        dim3 g((M+63)/64,(n_out+31)/32);
        down_scalar<64,32,32,128,4,4><<<g,128,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    }
    return (int)musaGetLastError();
}
