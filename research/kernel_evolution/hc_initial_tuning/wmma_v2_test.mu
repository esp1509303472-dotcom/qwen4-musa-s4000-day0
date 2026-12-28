#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}

template<int SPLITS,int BK,int THREADS>
__global__ void __launch_bounds__(THREADS) wmma_down_v2(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial, int M, int N)
{
    constexpr int BM=32, BN=64;
    constexpr int K=8192, KCH=K/SPLITS;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[2];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[4];
    fragment<accumulator,16,16,16,float> c[8];
    #pragma unroll
    for(int k=0;k<8;++k) fill_fragment(c[k],0.f);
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
    for(int idx=tid;idx<BM*BN;idx+=THREADS){
        int r=idx/BN, cc=idx%BN;
        int row=row0+r, col=col0+cc;
        if(row<M && col<N) partial[((int64_t)split*M+row)*N+col]=tile[r][cc];
    }
}
extern "C" int launch_down_v2(int splits,int bk,int threads,const void* A,const void* B,void* part,int M,int N,void* st){
    musaStream_t s=(musaStream_t)st;
    dim3 g((M+31)/32,(N+63)/64,splits);
    #define D(SP,BK_,TH_) if(splits==SP&&bk==BK_&&threads==TH_){ wmma_down_v2<SP,BK_,TH_><<<g,TH_,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }
    D(8,32,128) D(8,64,128) D(8,32,256) D(8,64,256) D(16,64,128) D(8,128,128)
    #undef D
    return -1;
}
