// HC/QSA v2: multi-warp-block split-K WMMA down GEMM.
// Each 128-thread hardware warp runs one 32-lane WMMA group; warps cooperate
// on shared A/B tiles for high reuse and 4+ groups/SM saturation.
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
template<int BM,int BN,int BK,int WR,int WC,int SPLITS>
__global__ void __launch_bounds__(WR*WC*128) hc_down_mw_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N,int Mpad,int Npad)
{
    constexpr int THREADS=WR*WC*128;
    constexpr int WR_R=BM/WR, WC_C=BN/WC;
    constexpr int NR=WR_R/16, NC=WC_C/16, NACC=NR*NC;
    constexpr int K=HYPER_D, KCH=K/SPLITS;
    constexpr int AVECS=BM*BK/8, BVECS=BN*BK/8, TVECS=AVECS+BVECS;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    const int tid=threadIdx.x;
    const int wid=tid/128;
    const int ltid=tid%128;
    const int wr=wid/WC, wc=wid%WC;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NC];
    fragment<accumulator,16,16,16,float> c[NACC];
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NACC;++i) fill_fragment(c[i],0.0f);
    }
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll
        for(int vec=tid;vec<TVECS;vec+=THREADS){
            if(vec<AVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                int row=row0+r;
                uint4 v=make_uint4(0,0,0,0);
                if(row<M) v=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
                *reinterpret_cast<uint4*>(&sA[r][cc])=v;
            } else {
                int bv=vec-AVECS;
                int r=bv/(BK/8), cc=(bv%(BK/8))*8;
                int col=col0+r;
                uint4 v=make_uint4(0,0,0,0);
                if(col<N) v=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+k0+cc);
                *reinterpret_cast<uint4*>(&sB[r][cc])=v;
            }
        }
        __syncthreads();
        if(ltid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                #pragma unroll
                for(int i=0;i<NR;++i)
                    load_matrix_sync(a[i],&sA[wr*WR_R+i*16][kk],BK);
                #pragma unroll
                for(int j=0;j<NC;++j)
                    load_matrix_sync(b[j],&sB[wc*WC_C+j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<NR;++i)
                    #pragma unroll
                    for(int j=0;j<NC;++j)
                        mma_sync(c[i*NC+j],a[i],b[j],c[i*NC+j]);
            }
        }
        __syncthreads();
    }
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i){
            int row=row0+wr*WR_R+i*16;
            #pragma unroll
            for(int j=0;j<NC;++j){
                int col=col0+wc*WC_C+j*16;
                float* dst=partial+((int64_t)split*Mpad+row)*Npad+col;
                store_matrix_sync(dst,c[i*NC+j],Npad,mem_row_major);
            }
        }
    }
}
template<int SPLITS,int TH>
__global__ void __launch_bounds__(TH) hc_down_mw_epi_kernel(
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
extern "C" int hc_down_mw_gemm_launch(
    int cfg,const void* A,const void* B,void* partial,
    int M,int N,int Mpad,int Npad,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr) return -120;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define DEFM(CFG,BM_,BN_,BK_,WR_,WC_,SP_) \
        if(cfg==CFG){ if(splits!=SP_) return -121; \
            dim3 g((Mpad+BM_-1)/BM_,(Npad+BN_-1)/BN_,SP_); \
            hc_down_mw_kernel<BM_,BN_,BK_,WR_,WC_,SP_><<<g,WR_*WC_*128,0,st>>>( \
                (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N,Mpad,Npad); \
            return (int)musaGetLastError(); }
    DEFM(80,64,64,32,2,2,16)
    DEFM(81,64,64,32,2,2,8)
    DEFM(82,64,64,32,2,2,32)
    DEFM(83,64,64,32,1,2,16)
    DEFM(84,64,64,32,1,2,8)
    DEFM(85,64,128,32,2,2,16)
    DEFM(86,64,128,32,2,2,8)
    DEFM(87,64,128,32,2,4,16)
    DEFM(88,64,128,32,2,4,8)
    DEFM(89,128,64,32,2,2,8)
    DEFM(90,128,64,32,2,2,16)
    DEFM(91,64,32,32,2,1,16)
    DEFM(92,64,32,32,2,1,8)
    DEFM(93,64,96,32,2,3,16)
    DEFM(94,64,96,32,2,3,8)
    DEFM(95,64,96,32,2,3,32)
    DEFM(96,32,96,32,1,3,16)
    DEFM(97,32,96,32,1,3,8)
    DEFM(98,128,96,32,4,3,8)
    DEFM(99,128,96,32,4,3,16)
    DEFM(112,96,96,32,2,2,16)
    DEFM(113,96,96,32,2,2,8)
    DEFM(114,96,96,32,2,2,32)
    DEFM(115,96,64,32,2,1,16)
    DEFM(116,96,64,32,2,1,8)
    DEFM(117,96,128,32,2,2,16)
    DEFM(118,96,128,32,2,2,8)
    DEFM(119,128,96,32,2,2,16)
    DEFM(120,128,96,32,2,2,8)
    DEFM(121,64,64,32,1,1,16)
    DEFM(122,64,64,32,1,1,8)
    DEFM(123,96,96,64,2,2,16)
    DEFM(124,96,96,64,2,2,8)
    DEFM(125,96,96,32,1,2,16)
    DEFM(126,96,96,32,2,1,16)
    #undef DEFM
    return -122;
}
extern "C" int hc_down_mw_epi_launch(
    int splits,const void* partial,void* lora,void* inj,
    int M,int N,int Mpad,int Npad,int use_combine,void* stream_ptr)
{
    if(M<=0) return 0;
    if(partial==nullptr||lora==nullptr) return -123;
    if(use_combine&&inj==nullptr) return -124;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define EPIM(SP_,TH_) if(splits==SP_){ int total=M*N; \
        hc_down_mw_epi_kernel<SP_,TH_><<<(total+TH_-1)/TH_,TH_,0,st>>>( \
            (const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,Mpad,Npad,use_combine); \
        return (int)musaGetLastError(); }
    EPIM(8,256) EPIM(16,256) EPIM(32,256)
    #undef EPIM
    return -125;
}
