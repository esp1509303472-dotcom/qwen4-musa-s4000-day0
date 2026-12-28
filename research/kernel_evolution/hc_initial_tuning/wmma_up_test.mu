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
template<int THREADS>
__global__ void __launch_bounds__(THREADS) wmma_up_gate2(
    const __mt_bfloat16* __restrict__ lora,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input, int M)
{
    constexpr int BM=32, BH=16, BN=64, BK=32, K=LORA_N;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, hbase=blockIdx.y*BH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[2];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[4];
    fragment<accumulator,16,16,16,float> c[8];
    #pragma unroll
    for(int k=0;k<8;++k) fill_fragment(c[k],0.f);
    for(int k0=0;k0<K;k0+=BK){
        #pragma unroll 1
        for(int base=0;base<BM*BK/8;base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, cc=linear%BK;
            int row=row0+r;
            uint4 v=make_uint4(0,0,0,0);
            if(row<M) v=*reinterpret_cast<const uint4*>(lora+(int64_t)row*K+k0+cc);
            *reinterpret_cast<uint4*>(&sA[r][cc])=v;
        }
        #pragma unroll 1
        for(int base=0;base<BN*BK/8;base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, cc=linear%BK;
            int stream=r>>4, jj=r&15;
            int wrow=stream*HIDDEN_N+hbase+jj;
            uint4 v=*reinterpret_cast<const uint4*>(up_weight+(int64_t)wrow*K+k0+cc);
            *reinterpret_cast<uint4*>(&sB[r][cc])=v;
        }
        __syncthreads();
        if(tid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                load_matrix_sync(a[0],&sA[0][kk],BK);
                load_matrix_sync(a[1],&sA[16][kk],BK);
                #pragma unroll
                for(int j=0;j<4;++j) load_matrix_sync(b[j],&sB[j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<2;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) mma_sync(c[i*4+j],a[i],b[j],c[i*4+j]);
            }
        }
        __syncthreads();
    }
    if(tid<32){
        #pragma unroll
        for(int i=0;i<2;++i)
            #pragma unroll
            for(int j=0;j<4;++j) store_matrix_sync(&tile[i*16][j*16],c[i*4+j],BN,mem_row_major);
    }
    __syncthreads();
    for(int idx=tid;idx<BM*BH;idx+=THREADS){
        int r=idx/BH, hl=idx%BH;
        int row=row0+r;
        if(row<M){
            float acc=0.f;
            #pragma unroll
            for(int s=0;s<4;++s){
                float g=bf2f(f2bf(tile[r][s*BH+hl]));
                float x=bf2f(xn[(int64_t)row*HYPER_D+s*HIDDEN_N+hbase+hl]);
                acc+=(1.f/(1.f+expf(-g)))*x;
            }
            block_input[(int64_t)row*HIDDEN_N+hbase+hl]=f2bf(acc*0.25f);
        }
    }
}
extern "C" int launch_up_gate2(int threads,const void* l,const void* w,const void* x,void* bi,int M,void* st){
    musaStream_t s=(musaStream_t)st; dim3 g((M+31)/32,HIDDEN_N/16);
    if(threads==128) wmma_up_gate2<128><<<g,128,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    else if(threads==256) wmma_up_gate2<256><<<g,256,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    else wmma_up_gate2<32><<<g,32,0,s>>>((const __mt_bfloat16*)l,(const __mt_bfloat16*)w,(const __mt_bfloat16*)x,(__mt_bfloat16*)bi,M);
    return (int)musaGetLastError();
}
