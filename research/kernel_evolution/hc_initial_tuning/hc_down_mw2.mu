// HC/QSA v2: warp-specialized multi-warp double-buffered split-K down GEMM.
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
template<int BM,int BN,int BK,int WR,int WC,int SPLITS,int LW>
__global__ void __launch_bounds__((WR*WC+LW)*128) hc_down_mw2_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N,int Mpad,int Npad)
{
    constexpr int NCW=WR*WC;
    constexpr int THREADS=(NCW+LW)*128;
    constexpr int LTH=LW*128;
    constexpr int WR_R=BM/WR, WC_C=BN/WC;
    constexpr int NR=WR_R/16, NCC=WC_C/16, NACC=NR*NCC;
    constexpr int K=HYPER_D, KCH=K/SPLITS;
    constexpr int AVECS=BM*BK/8, BVECS=BN*BK/8, TVECS=AVECS+BVECS;
    __shared__ __mt_bfloat16 sA[2][BM][BK];
    __shared__ __mt_bfloat16 sB[2][BN][BK];
    const int tid=threadIdx.x;
    const int wid=tid/128;
    const int ltid=tid%128;
    const int wr=wid/WC, wc=wid%WC;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NR];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NCC];
    fragment<accumulator,16,16,16,float> c[NACC];
    if(wid<NCW && ltid<32){
        #pragma unroll
        for(int i=0;i<NACC;++i) fill_fragment(c[i],0.0f);
    }
    auto loader_tile=[&](int k0,int buf,int lid){
        #pragma unroll
        for(int vec=lid;vec<TVECS;vec+=LTH){
            if(vec<AVECS){
                int r=vec/(BK/8), cc=(vec%(BK/8))*8;
                int row=row0+r;
                uint4 v=make_uint4(0,0,0,0);
                if(row<M) v=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+k0+cc);
                *reinterpret_cast<uint4*>(&sA[buf][r][cc])=v;
            } else {
                int bv=vec-AVECS;
                int r=bv/(BK/8), cc=(bv%(BK/8))*8;
                int col=col0+r;
                uint4 v=make_uint4(0,0,0,0);
                if(col<N) v=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+k0+cc);
                *reinterpret_cast<uint4*>(&sB[buf][r][cc])=v;
            }
        }
    };
    const int llid=tid-NCW*128;
    if(wid>=NCW) loader_tile(k_begin,0,llid);
    __syncthreads();
    int cur=0;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        int knext=k0+BK;
        bool has_next=(knext<k_end);
        if(wid<NCW){
            if(ltid<32){
                #pragma unroll
                for(int kk=0;kk<BK;kk+=16){
                    #pragma unroll
                    for(int i=0;i<NR;++i)
                        load_matrix_sync(a[i],&sA[cur][wr*WR_R+i*16][kk],BK);
                    #pragma unroll
                    for(int j=0;j<NCC;++j)
                        load_matrix_sync(b[j],&sB[cur][wc*WC_C+j*16][kk],BK);
                    #pragma unroll
                    for(int i=0;i<NR;++i)
                        #pragma unroll
                        for(int j=0;j<NCC;++j)
                            mma_sync(c[i*NCC+j],a[i],b[j],c[i*NCC+j]);
                }
            }
        } else if(has_next){
            loader_tile(knext,cur^1,llid);
        }
        __syncthreads();
        cur^=1;
    }
    if(wid<NCW && ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i){
            int row=row0+wr*WR_R+i*16;
            #pragma unroll
            for(int j=0;j<NCC;++j){
                int col=col0+wc*WC_C+j*16;
                float* dst=partial+((int64_t)split*Mpad+row)*Npad+col;
                store_matrix_sync(dst,c[i*NCC+j],Npad,mem_row_major);
            }
        }
    }
}
template<int SPLITS,int TH>
__global__ void __launch_bounds__(TH) hc_down_mw2_epi_kernel(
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
extern "C" int hc_down_mw2_gemm_launch(
    int cfg,const void* A,const void* B,void* partial,
    int M,int N,int Mpad,int Npad,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr) return -130;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define DEF2(CFG,BM_,BN_,BK_,WR_,WC_,SP_,LW_) \
        if(cfg==CFG){ if(splits!=SP_) return -131; \
            dim3 g((Mpad+BM_-1)/BM_,(Npad+BN_-1)/BN_,SP_); \
            hc_down_mw2_kernel<BM_,BN_,BK_,WR_,WC_,SP_,LW_><<<g,(WR_*WC_+LW_)*128,0,st>>>( \
                (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N,Mpad,Npad); \
            return (int)musaGetLastError(); }
    DEF2(100,64,64,32,2,2,16,1)
    DEF2(101,64,64,32,2,2,8,1)
    DEF2(102,64,64,32,2,2,32,1)
    DEF2(103,64,64,32,2,2,16,2)
    DEF2(104,64,96,32,2,3,16,1)
    DEF2(105,64,96,32,2,3,8,1)
    DEF2(106,64,128,32,2,2,16,1)
    DEF2(107,64,128,32,2,2,8,1)
    DEF2(108,32,64,32,1,2,16,1)
    DEF2(109,32,64,32,1,2,8,1)
    DEF2(110,64,64,32,2,2,16,0)
    DEF2(111,64,96,32,2,3,16,0)
    #undef DEF2
    return -132;
}
extern "C" int hc_down_mw2_epi_launch(
    int splits,const void* partial,void* lora,void* inj,
    int M,int N,int Mpad,int Npad,int use_combine,void* stream_ptr)
{
    if(M<=0) return 0;
    if(partial==nullptr||lora==nullptr) return -133;
    if(use_combine&&inj==nullptr) return -134;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define EPI2(SP_,TH_) if(splits==SP_){ int total=M*N; \
        hc_down_mw2_epi_kernel<SP_,TH_><<<(total+TH_-1)/TH_,TH_,0,st>>>( \
            (const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,Mpad,Npad,use_combine); \
        return (int)musaGetLastError(); }
    EPI2(8,256) EPI2(16,256) EPI2(32,256)
    #undef EPI2
    return -135;
}
