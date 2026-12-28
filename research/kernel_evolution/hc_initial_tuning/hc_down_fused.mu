// HC/QSA v2: old-style 32x32 WMMA split-K down GEMM with fused last-block
// split reduction + SiLU/injection epilogue in a single kernel launch.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define HC_N 4
#define HYPER_D 8192
#define LORA_N 256
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}

template<int SPLITS>
__global__ void __launch_bounds__(128) hc_down_fused_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    unsigned int* __restrict__ counters,
    int M, int N, int use_combine)
{
    constexpr int BM=32, BN=32, BK=32, K=HYPER_D, KCH=K/SPLITS;
    constexpr int NR=2, NC=2, NACC=4;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    __shared__ int is_last;
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int nx=(M+BM-1)/BM, ny=(N+BN-1)/BN;
    const int tile_id=blockIdx.y*nx+blockIdx.x;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NC];
    fragment<accumulator,16,16,16,float> c[NACC];
    #pragma unroll
    for(int i=0;i<NACC;++i) fill_fragment(c[i],0.0f);
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll 1
        for(int base=0;base<BM*BK/8;base+=128){
            int linear=(base+tid)*8;
            int r=linear/BK, cc=linear%BK;
            int row=row0+r;
            uint4 v=make_uint4(0,0,0,0);
            if(row<M) v=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
            *reinterpret_cast<uint4*>(&sA[r][cc])=v;
        }
        #pragma unroll 1
        for(int base=0;base<BN*BK/8;base+=128){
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
            for(int j=0;j<NC;++j)
                store_matrix_sync(&tile[i*16][j*16],c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    const int total=M*N;
    // Guarded tile store to split partial (32x32=1024 elems / 128 = 8 each)
    for(int idx=tid;idx<BM*BN;idx+=128){
        int r=idx/BN, cc=idx%BN;
        int row=row0+r, col=col0+cc;
        if(row<M && col<N)
            partial[((int64_t)split*M+row)*N+col]=tile[r][cc];
    }
    __syncthreads();
    if(tid==0){
        __threadfence();
        unsigned int old=atomicAdd(counters+tile_id,1u);
        is_last = (old==(unsigned int)(SPLITS-1)) ? 1 : 0;
    }
    __syncthreads();
    if(!is_last) return;
    // Last block for this output tile: reduce splits, apply SiLU and store.
    for(int idx=tid;idx<BM*BN;idx+=128){
        int r=idx/BN, cc=idx%BN;
        int row=row0+r, col=col0+cc;
        if(row>=M || col>=N) continue;
        float v=0.f;
        #pragma unroll
        for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*M+row)*N+col];
        if(col<LORA_N){
            float bv=bf2f(f2bf(v));
            float x=bv/(float)HC_N;
            lora[(int64_t)row*LORA_N+col]=f2bf(x/(1.0f+expf(-x)));
        } else if(use_combine){
            int ii=col-LORA_N;
            if(ii<HC_N) inj[(int64_t)row*HC_N+ii]=f2bf(v);
        }
    }
    __syncthreads();
    if(tid==0) counters[tile_id]=0;
}

extern "C" int hc_down_fused_launch(
    int splits, const void* A, const void* B, void* partial,
    void* lora, void* inj, void* counters,
    int M, int N, int use_combine, void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr||lora==nullptr||counters==nullptr) return -150;
    if(use_combine && inj==nullptr) return -151;
    musaStream_t st=(musaStream_t)stream_ptr;
    dim3 g((M+31)/32,(N+31)/32,splits);
    #define FUSED(SP) \
        if(splits==SP){ \
            hc_down_fused_kernel<SP><<<g,128,0,st>>>( \
                (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial, \
                (__mt_bfloat16*)lora,(__mt_bfloat16*)inj,(unsigned int*)counters, \
                M,N,use_combine); \
            return (int)musaGetLastError(); }
    FUSED(4) FUSED(8) FUSED(16) FUSED(32)
    #undef FUSED
    return -152;
}
