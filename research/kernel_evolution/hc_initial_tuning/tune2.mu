#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
template<int BM,int BN,int BK,int THREADS,int SPLITS>
__global__ void __launch_bounds__(THREADS) down_t2(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,int M,int N)
{
    constexpr int K=8192,KCH=K/SPLITS,NR=BM/16,NC=BN/16,NACC=NR*NC;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    int tid=threadIdx.x;
    int row0=blockIdx.x*BM,col0=blockIdx.y*BN,split=blockIdx.z;
    int k_begin=split*KCH,k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NC];
    fragment<accumulator,16,16,16,float> c[NACC];
    #pragma unroll
    for(int k=0;k<NACC;++k) fill_fragment(c[k],0.f);
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll 1
        for(int base=0;base<BM*BK/8;base+=THREADS){
            int linear=(base+tid)*8; int r=linear/BK,cc=linear%BK; int row=row0+r;
            uint4 v=make_uint4(0,0,0,0);
            if(row<M) v=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
            *reinterpret_cast<uint4*>(&sA[r][cc])=v;
        }
        #pragma unroll 1
        for(int base=0;base<BN*BK/8;base+=THREADS){
            int linear=(base+tid)*8; int r=linear/BK,cc=linear%BK; int col=col0+r;
            uint4 v=make_uint4(0,0,0,0);
            if(col<N) v=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+k0+cc);
            *reinterpret_cast<uint4*>(&sB[r][cc])=v;
        }
        __syncthreads();
        if(tid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                #pragma unroll
                for(int i=0;i<NR;++i) load_matrix_sync(a[i],&sA[i*16][kk],BK);
                #pragma unroll
                for(int j=0;j<NC;++j) load_matrix_sync(b[j],&sB[j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<NR;++i)
                    #pragma unroll
                    for(int j=0;j<NC;++j) mma_sync(c[i*NC+j],a[i],b[j],c[i*NC+j]);
            }
        }
        __syncthreads();
    }
    if(tid<32){
        #pragma unroll
        for(int i=0;i<NR;++i)
            #pragma unroll
            for(int j=0;j<NC;++j) store_matrix_sync(&tile[i*16][j*16],c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    for(int idx=tid;idx<BM*BN;idx+=THREADS){
        int r=idx/BN,cc=idx%BN; int row=row0+r,col=col0+cc;
        if(row<M&&col<N) partial[((int64_t)split*M+row)*N+col]=tile[r][cc];
    }
}
template<int SPLITS>
__global__ void down_epi2(const float* __restrict__ partial,__mt_bfloat16* __restrict__ lora,__mt_bfloat16* __restrict__ inj,int M,int N,int uc){
    int idx=blockIdx.x*blockDim.x+threadIdx.x; int total=M*N;
    if(idx>=total) return;
    int row=idx/N,col=idx-row*N; float v=0.f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*M+row)*N+col];
    if(col<LORA_N){
        float bv=bf2f(f2bf(v)); float x=bv/(float)HC_N;
        lora[(int64_t)row*LORA_N+col]=f2bf(x/(1.f+expf(-x)));
    } else if(uc){ int ii=col-LORA_N; if(ii<HC_N) inj[(int64_t)row*HC_N+ii]=f2bf(v); }
}
extern "C" int launch_t2(int cfg,const void* A,const void* B,void* part,void* lora,void* inj,int M,int N,void* st){
    musaStream_t s=(musaStream_t)st; int total=M*N;
    #define D(ID,BM_,BN_,BK_,TH_,SP_) if(cfg==ID){ dim3 g((M+BM_-1)/BM_,(N+BN_-1)/BN_,SP_); \
        down_t2<BM_,BN_,BK_,TH_,SP_><<<g,TH_,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); \
        down_epi2<SP_><<<(total+255)/256,256,0,s>>>((const float*)part,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,1); return (int)musaGetLastError(); }
    D(0,32,32,32,128,8)
    D(1,32,32,32,128,16)
    D(2,32,32,32,64,8)
    D(3,32,32,32,64,16)
    D(4,32,32,16,128,8)
    D(5,32,32,16,128,16)
    D(6,16,32,32,128,8)
    D(7,16,32,32,128,16)
    #undef D
    return -1;
}
// tuned gate kernel: each block 256 threads handles one token? test mapping
template<int OT>
__global__ void __launch_bounds__(256) gate_tuned(const __mt_bfloat16* __restrict__ gate,const __mt_bfloat16* __restrict__ xn,__mt_bfloat16* __restrict__ out,int M){
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=HIDDEN_N) return;
    int m0=blockIdx.y*OT;
    #pragma unroll
    for(int i=0;i<OT;++i){
        int m=m0+i; if(m>=M) break;
        int64_t base=(int64_t)m*HYPER_D+h;
        float acc=0.f;
        #pragma unroll
        for(int s=0;s<4;++s){
            int64_t idx=base+(int64_t)s*HIDDEN_N;
            float g=bf2f(gate[idx]); float x=bf2f(xn[idx]);
            acc+=(1.f/(1.f+expf(-g)))*x;
        }
        out[(int64_t)m*HIDDEN_N+h]=f2bf(acc*0.25f);
    }
}
extern "C" int launch_gate_tune(int ot,const void* gate,const void* xn,void* out,int M,void* st){
    musaStream_t s=(musaStream_t)st;
    if(ot==1){ dim3 g(HIDDEN_N/256,M); gate_tuned<1><<<g,256,0,s>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)out,M); }
    else if(ot==2){ dim3 g(HIDDEN_N/256,(M+1)/2); gate_tuned<2><<<g,256,0,s>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)out,M); }
    else if(ot==4){ dim3 g(HIDDEN_N/256,(M+3)/4); gate_tuned<4><<<g,256,0,s>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)out,M); }
    else if(ot==8){ dim3 g(HIDDEN_N/256,(M+7)/8); gate_tuned<8><<<g,256,0,s>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)out,M); }
    else { dim3 g(HIDDEN_N/128,M); gate_tuned<1><<<g,128,0,s>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)out,M); }
    return (int)musaGetLastError();
}
