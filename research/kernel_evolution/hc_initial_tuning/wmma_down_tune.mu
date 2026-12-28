#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
template<int BM,int BN,int BK,int THREADS,int SPLITS>
__global__ void __launch_bounds__(THREADS) down_tune(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial, int M, int N)
{
    constexpr int K=8192, KCH=K/SPLITS;
    constexpr int NR=BM/16, NC=BN/16, NACC=NR*NC;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NC];
    fragment<accumulator,16,16,16,float> c[NACC];
    #pragma unroll
    for(int k=0;k<NACC;++k) fill_fragment(c[k],0.f);
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll 1
        for(int base=0;base<BM*BK/8;base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, cc=linear%BK;
            int row=row0+r;
            uint4 v=make_uint4(0,0,0,0);
            if(row<M) v=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
            *reinterpret_cast<uint4*>(&sA[r][cc])=v;
        }
        #pragma unroll 1
        for(int base=0;base<BN*BK/8;base+=THREADS){
            int linear=(base+tid)*8;
            int r=linear/BK, cc=linear%BK;
            int col=col0+r;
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
        int r=idx/BN, cc=idx%BN;
        int row=row0+r, col=col0+cc;
        if(row<M && col<N) partial[((int64_t)split*M+row)*N+col]=tile[r][cc];
    }
}
extern "C" int launch_down_tune(int cfg,const void* A,const void* B,void* part,int M,int N,void* st){
    musaStream_t s=(musaStream_t)st;
    #define D(ID,BM_,BN_,BK_,TH_,SP_) if(cfg==ID){ dim3 g((M+BM_-1)/BM_,(N+BN_-1)/BN_,SP_); \
        down_tune<BM_,BN_,BK_,TH_,SP_><<<g,TH_,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }
    D(0,32,64,32,128,8)
    D(1,32,64,32,256,8)
    D(2,32,64,32,128,16)
    D(3,32,64,32,256,16)
    D(4,32,64,32,128,32)
    D(5,32,64,32,256,32)
    D(6,32,32,32,128,8)
    D(7,32,32,32,256,8)
    D(8,32,32,32,128,16)
    D(9,32,32,32,256,16)
    D(10,32,32,32,128,32)
    D(11,32,32,32,256,32)
    D(12,64,64,32,256,8)
    D(13,64,64,32,256,16)
    D(14,32,64,64,256,8)
    D(15,32,64,64,128,8)
    #undef D
    return -1;
}
