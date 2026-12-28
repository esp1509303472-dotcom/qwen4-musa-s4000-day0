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
template<int BM,int BN,int BK,int THREADS,int SPLITS,int STORE_SH>
__global__ void __launch_bounds__(THREADS) hc_down_pipe_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N, int Mpad, int Npad)
{
    constexpr int NR=BM/16, NC=BN/16, NACC=NR*NC;
    constexpr int K=HYPER_D, KCH=K/SPLITS;
    constexpr int AVECS=BM*BK/8, BVECS=BN*BK/8;
    constexpr int NVA=(AVECS+THREADS-1)/THREADS;
    constexpr int NVB=(BVECS+THREADS-1)/THREADS;
    __shared__ __mt_bfloat16 sA[2][BM][BK];
    __shared__ __mt_bfloat16 sB[2][BN][BK];
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NC];
    fragment<accumulator,16,16,16,float> c[NACC];
    if(tid<32){
        #pragma unroll
        for(int i=0;i<NACC;++i) fill_fragment(c[i],0.0f);
    }
    uint4 ar[NVA], br[NVB];
    auto load_regs = [&](int k0){
        #pragma unroll
        for(int t=0;t<NVA;++t){
            int vec=tid+t*THREADS;
            if(vec<AVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                int row=row0+r;
                ar[t]=make_uint4(0,0,0,0);
                if(row<M) ar[t]=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
            }
        }
        #pragma unroll
        for(int t=0;t<NVB;++t){
            int vec=tid+t*THREADS;
            if(vec<BVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                int col=col0+r;
                br[t]=make_uint4(0,0,0,0);
                if(col<N) br[t]=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+k0+cc);
            }
        }
    };
    auto store_shared = [&](int buf){
        #pragma unroll
        for(int t=0;t<NVA;++t){
            int vec=tid+t*THREADS;
            if(vec<AVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                *reinterpret_cast<uint4*>(&sA[buf][r][cc])=ar[t];
            }
        }
        #pragma unroll
        for(int t=0;t<NVB;++t){
            int vec=tid+t*THREADS;
            if(vec<BVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                *reinterpret_cast<uint4*>(&sB[buf][r][cc])=br[t];
            }
        }
    };
    load_regs(k_begin);
    store_shared(0);
    __syncthreads();
    int cur=0;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        int knext=k0+BK;
        bool has_next=(knext<k_end);
        if(has_next) load_regs(knext);
        if(tid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                #pragma unroll
                for(int i=0;i<NR;++i) load_matrix_sync(a[i],&sA[cur][i*16][kk],BK);
                #pragma unroll
                for(int j=0;j<NC;++j) load_matrix_sync(b[j],&sB[cur][j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<NR;++i)
                    #pragma unroll
                    for(int j=0;j<NC;++j) mma_sync(c[i*NC+j],a[i],b[j],c[i*NC+j]);
            }
        }
        if(has_next) store_shared(cur^1);
        __syncthreads();
        cur^=1;
    }
    if(tid<32){
        if(STORE_SH){
            __shared__ float tile[BM][BN];
            #pragma unroll
            for(int i=0;i<NR;++i)
                #pragma unroll
                for(int j=0;j<NC;++j)
                    store_matrix_sync(&tile[i*16][j*16],c[i*NC+j],BN,mem_row_major);
            for(int idx=tid;idx<BM*BN;idx+=32){
                int r=idx/BN, cc=idx%BN;
                int row=row0+r, col=col0+cc;
                if(row<Mpad && col<Npad)
                    partial[((int64_t)split*Mpad+row)*Npad+col]=tile[r][cc];
            }
        } else {
            #pragma unroll
            for(int i=0;i<NR;++i){
                int row=row0+i*16;
                #pragma unroll
                for(int j=0;j<NC;++j){
                    int col=col0+j*16;
                    float* dst=partial+((int64_t)split*Mpad+row)*Npad+col;
                    store_matrix_sync(dst,c[i*NC+j],Npad,mem_row_major);
                }
            }
        }
    }
}
template<int SPLITS,int TH>
__global__ void __launch_bounds__(TH) hc_down_epi_pipe_kernel(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int N,int Mpad,int Npad,int use_combine)
{
    int idx=blockIdx.x*TH+threadIdx.x;
    int total=M*N;
    if(idx>=total) return;
    int row=idx/N, col=idx-row*N;
    float v=0.f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*Mpad+row)*Npad+col];
    if(col<LORA_N){
        float bv=bf2f(f2bf(v));
        float x=bv/(float)HC_N;
        lora[(int64_t)row*LORA_N+col]=f2bf(x/(1.0f+expf(-x)));
    } else if(use_combine && col<LORA_N+HC_N){
        inj[(int64_t)row*HC_N+(col-LORA_N)]=f2bf(v);
    }
}
extern "C" int hc_down_pipe_gemm_launch(
    int cfg,const void* A,const void* B,void* partial,
    int M,int N,int Mpad,int Npad,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr) return -100;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define DEFP(CFG,BM_,BN_,BK_,TH_,SP_,SH_) \
        if(cfg==CFG){ if(splits!=SP_) return -101; \
            dim3 g((Mpad+BM_-1)/BM_,(Npad+BN_-1)/BN_,SP_); \
            hc_down_pipe_kernel<BM_,BN_,BK_,TH_,SP_,SH_><<<g,TH_,0,st>>>( \
                (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N,Mpad,Npad); \
            return (int)musaGetLastError(); }
    DEFP(40,64,64,32,128,16,0)
    DEFP(41,64,64,32,128,8,0)
    DEFP(42,64,64,32,128,32,0)
    DEFP(43,32,64,32,128,16,0)
    DEFP(44,32,64,32,128,8,0)
    DEFP(45,64,32,32,128,16,0)
    DEFP(46,64,32,32,128,8,0)
    DEFP(47,32,32,32,128,16,0)
    DEFP(48,32,32,32,128,8,0)
    DEFP(49,64,64,32,128,16,1)
    DEFP(50,32,64,32,128,24,0)
    DEFP(51,32,64,32,128,12,0)
    #undef DEFP
    return -102;
}
extern "C" int hc_down_pipe_epi_launch(
    int splits,const void* partial,void* lora,void* inj,
    int M,int N,int Mpad,int Npad,int use_combine,void* stream_ptr)
{
    if(M<=0) return 0;
    if(partial==nullptr||lora==nullptr) return -103;
    if(use_combine&&inj==nullptr) return -104;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define EPIP(SP_,TH_) if(splits==SP_){ int total=M*N; \
        hc_down_epi_pipe_kernel<SP_,TH_><<<(total+TH_-1)/TH_,TH_,0,st>>>( \
            (const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,Mpad,Npad,use_combine); \
        return (int)musaGetLastError(); }
    EPIP(8,256) EPIP(16,256) EPIP(32,256) EPIP(24,256) EPIP(12,256)
    #undef EPIP
    return -105;
}
