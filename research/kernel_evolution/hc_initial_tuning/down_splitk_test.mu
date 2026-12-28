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
__global__ void __launch_bounds__(THREADS) down_scalar_splitk(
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
    const int k_begin=split*(8192/SPLITS);
    const int k_end=k_begin+(8192/SPLITS);
    float acc[TM][TN];
    #pragma unroll
    for(int i=0;i<TM;++i)
        #pragma unroll
        for(int j=0;j<TN;++j) acc[i][j]=0.f;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll
        for(int idx=0; idx< (BM*BK+7)/8; idx += THREADS){
            int linear = (idx + tid)*8;
            if(linear < BM*BK){
                int r = linear / BK, c = linear % BK;
                int row = row0 + r;
                const __mt_bfloat16* p = xn + (int64_t)row*8192 + k0 + c;
                if(row < M){
                    uint4 v=*reinterpret_cast<const uint4*>(p);
                    float f[8]; unpack_u4(v,f);
                    #pragma unroll
                    for(int q=0;q<8;++q) sA[r][c+q]=f[q];
                } else {
                    #pragma unroll
                    for(int q=0;q<8;++q) sA[r][c+q]=0.f;
                }
            }
        }
        #pragma unroll
        for(int idx=0; idx< (BN*BK+7)/8; idx += THREADS){
            int linear = (idx + tid)*8;
            if(linear < BN*BK){
                int r = linear / BK, c = linear % BK;
                int col = col0 + r;
                const __mt_bfloat16* p = dw + (int64_t)col*8192 + k0 + c;
                if(col < n_out){
                    uint4 v=*reinterpret_cast<const uint4*>(p);
                    float f[8]; unpack_u4(v,f);
                    #pragma unroll
                    for(int q=0;q<8;++q) sB[r][c+q]=f[q];
                } else {
                    #pragma unroll
                    for(int q=0;q<8;++q) sB[r][c+q]=0.f;
                }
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
                if(col<n_out){
                    partial[((int64_t)split*M + row)*n_out + col] = acc[i][j];
                }
            }
        }
    }
}

template<int SPLITS>
__global__ void down_epilogue(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int n_out,int use_combine)
{
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int total=M*n_out;
    if(idx>=total) return;
    int row=idx/n_out, col=idx-row*n_out;
    float v=0.f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v += partial[((int64_t)s*M + row)*n_out + col];
    if(col<256){
        float bv=bf2f(f2bf(v));
        float x=bv/4.0f;
        float y=x/(1.0f+expf(-x));
        lora[(int64_t)row*256+col]=f2bf(y);
    } else if(use_combine){
        int ii=col-256;
        if(ii<4) inj[(int64_t)row*4+ii]=f2bf(v);
    }
}
extern "C" int launch_down_splitk(int splits,const void* xn,const void* dw,void* partial,void* lora,void* inj,int M,int n_out,int uc,void* st){
    musaStream_t s=(musaStream_t)st;
    if(splits==4){
        dim3 g(M/32,(n_out+31)/32,4);
        down_scalar_splitk<32,32,32,128,2,4,4><<<g,128,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(float*)partial,M,n_out);
        int total=M*n_out;
        down_epilogue<4><<<(total+255)/256,256,0,s>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    } else if(splits==8){
        dim3 g(M/32,(n_out+31)/32,8);
        down_scalar_splitk<32,32,32,128,2,4,8><<<g,128,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(float*)partial,M,n_out);
        int total=M*n_out;
        down_epilogue<8><<<(total+255)/256,256,0,s>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    } else {
        dim3 g(M/32,(n_out+31)/32,16);
        down_scalar_splitk<32,32,32,128,2,4,16><<<g,128,0,s>>>((const __mt_bfloat16*)xn,(const __mt_bfloat16*)dw,(float*)partial,M,n_out);
        int total=M*n_out;
        down_epilogue<16><<<(total+255)/256,256,0,s>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,n_out,uc);
    }
    return (int)musaGetLastError();
}
