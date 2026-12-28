// HC/QSA v2: explicit register-prefetch double-buffered down GEMM.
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

// ---------------- single-group 64x64 explicit prefetch ----------------
template<int SPLITS>
__global__ void __launch_bounds__(128) down_pf1_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,int M,int N,int Mpad,int Npad)
{
    constexpr int BM=64,BN=64,BK=32,K=HYPER_D,KCH=K/SPLITS;
    __shared__ __mt_bfloat16 sA[2][BM][BK];
    __shared__ __mt_bfloat16 sB[2][BN][BK];
    const int tid=threadIdx.x;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[4];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[4];
    fragment<accumulator,16,16,16,float> c[16];
    if(tid<32){
        #pragma unroll
        for(int i=0;i<16;++i) fill_fragment(c[i],0.0f);
    }
    uint4 ra0,ra1,rb0,rb1;
    #define LOADREGS(K0) { \
        int v0=tid; int r0=v0/4, cc0=(v0%4)*8; int row=row0+r0; \
        ra0=make_uint4(0,0,0,0); \
        if(row<M) ra0=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+(K0)+cc0); \
        int v1=tid+128; int r1=v1/4, cc1=(v1%4)*8; int row1=row0+r1; \
        ra1=make_uint4(0,0,0,0); \
        if(row1<M) ra1=*reinterpret_cast<const uint4*>(A+(int64_t)row1*K+(K0)+cc1); \
        int bv0=tid; int br0=bv0/4, bcc0=(bv0%4)*8; int col=col0+br0; \
        rb0=make_uint4(0,0,0,0); \
        if(col<N) rb0=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+(K0)+bcc0); \
        int bv1=tid+128; int br1=bv1/4, bcc1=(bv1%4)*8; int col1=col0+br1; \
        rb1=make_uint4(0,0,0,0); \
        if(col1<N) rb1=*reinterpret_cast<const uint4*>(B+(int64_t)col1*K+(K0)+bcc1); }
    #define STORESH(BUF) { \
        int v0=tid; *reinterpret_cast<uint4*>(&sA[BUF][v0/4][(v0%4)*8])=ra0; \
        int v1=tid+128; *reinterpret_cast<uint4*>(&sA[BUF][v1/4][(v1%4)*8])=ra1; \
        int bv0=tid; *reinterpret_cast<uint4*>(&sB[BUF][bv0/4][(bv0%4)*8])=rb0; \
        int bv1=tid+128; *reinterpret_cast<uint4*>(&sB[BUF][bv1/4][(bv1%4)*8])=rb1; }
    LOADREGS(k_begin)
    STORESH(0)
    __syncthreads();
    int cur=0;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        int knext=k0+BK;
        bool hn=(knext<k_end);
        if(hn) LOADREGS(knext)
        if(tid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                #pragma unroll
                for(int i=0;i<4;++i) load_matrix_sync(a[i],&sA[cur][i*16][kk],BK);
                #pragma unroll
                for(int j=0;j<4;++j) load_matrix_sync(b[j],&sB[cur][j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<4;++i)
                    #pragma unroll
                    for(int j=0;j<4;++j) mma_sync(c[i*4+j],a[i],b[j],c[i*4+j]);
            }
        }
        if(hn) STORESH(cur^1)
        __syncthreads();
        cur^=1;
    }
    if(tid<32){
        #pragma unroll
        for(int i=0;i<4;++i){
            int row=row0+i*16;
            #pragma unroll
            for(int j=0;j<4;++j){
                int col=col0+j*16;
                float* dst=partial+((int64_t)split*Mpad+row)*Npad+col;
                store_matrix_sync(dst,c[i*4+j],Npad,mem_row_major);
            }
        }
    }
}

// ---------------- multi-warp register prefetch double buffer ----------------
template<int BM,int BN,int BK,int WR,int WC,int SPLITS>
__global__ void __launch_bounds__(WR*WC*128) down_pfmw_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,int M,int N,int Mpad,int Npad)
{
    constexpr int THREADS=WR*WC*128;
    constexpr int WR_R=BM/WR, WC_C=BN/WC;
    constexpr int NR=WR_R/16, NC=WC_C/16, NACC=NR*NC;
    constexpr int K=HYPER_D, KCH=K/SPLITS;
    constexpr int AVECS=BM*BK/8, BVECS=BN*BK/8, TVECS=AVECS+BVECS;
    static_assert(TVECS<=THREADS, "need at most 1 vector per thread");
    __shared__ __mt_bfloat16 sA[2][BM][BK];
    __shared__ __mt_bfloat16 sB[2][BN][BK];
    const int tid=threadIdx.x;
    const int wid=tid/128, ltid=tid%128;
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
    const bool is_a = tid < AVECS;
    const int r = is_a ? (tid/(BK/8)) : ((tid-AVECS)/(BK/8));
    const int cc = (is_a ? (tid%(BK/8)) : ((tid-AVECS)%(BK/8)))*8;
    const int row = row0 + r;
    const int col = col0 + r;
    const bool in_range = is_a ? (tid<AVECS && row<M) : (tid<TVECS && col<N);
    uint4 pref;
    #define LOADP(K0) { \
        pref=make_uint4(0,0,0,0); \
        if(in_range){ \
            if(is_a) pref=*reinterpret_cast<const uint4*>(A+(int64_t)row*K+(K0)+cc); \
            else pref=*reinterpret_cast<const uint4*>(B+(int64_t)col*K+(K0)+cc); } }
    #define STOREP(BUF) { \
        if(tid<AVECS) *reinterpret_cast<uint4*>(&sA[BUF][r][cc])=pref; \
        else if(tid<TVECS) *reinterpret_cast<uint4*>(&sB[BUF][r][cc])=pref; }
    LOADP(k_begin)
    STOREP(0)
    __syncthreads();
    int cur=0;
    for(int k0=k_begin;k0<k_end;k0+=BK){
        int knext=k0+BK;
        bool hn=(knext<k_end);
        if(hn) LOADP(knext)
        if(ltid<32){
            #pragma unroll
            for(int kk=0;kk<BK;kk+=16){
                #pragma unroll
                for(int i=0;i<NR;++i)
                    load_matrix_sync(a[i],&sA[cur][wr*WR_R+i*16][kk],BK);
                #pragma unroll
                for(int j=0;j<NC;++j)
                    load_matrix_sync(b[j],&sB[cur][wc*WC_C+j*16][kk],BK);
                #pragma unroll
                for(int i=0;i<NR;++i)
                    #pragma unroll
                    for(int j=0;j<NC;++j)
                        mma_sync(c[i*NC+j],a[i],b[j],c[i*NC+j]);
            }
        }
        if(hn) STOREP(cur^1)
        __syncthreads();
        cur^=1;
    }
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i){
            int outrow=row0+wr*WR_R+i*16;
            #pragma unroll
            for(int j=0;j<NC;++j){
                int outcol=col0+wc*WC_C+j*16;
                float* dst=partial+((int64_t)split*Mpad+outrow)*Npad+outcol;
                store_matrix_sync(dst,c[i*NC+j],Npad,mem_row_major);
            }
        }
    }
}
template<int SPLITS,int TH>
__global__ void __launch_bounds__(TH) down_pf2_epi_kernel(
    const float* __restrict__ partial,__mt_bfloat16* __restrict__ lora,__mt_bfloat16* __restrict__ inj,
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
extern "C" int hc_down_pf_gemm_launch(
    int cfg,const void* A,const void* B,void* partial,
    int M,int N,int Mpad,int Npad,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr) return -140;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define DEFPF1(CFG,SP_) if(cfg==CFG){ if(splits!=SP_) return -141; \
        dim3 g((Mpad+63)/64,(Npad+63)/64,SP_); \
        down_pf1_kernel<SP_><<<g,128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N,Mpad,Npad); \
        return (int)musaGetLastError(); }
    DEFPF1(130,8) DEFPF1(131,16) DEFPF1(132,32)
    #define DEFPFM(CFG,BM_,BN_,BK_,WR_,WC_,SP_) if(cfg==CFG){ if(splits!=SP_) return -142; \
        dim3 g((Mpad+BM_-1)/BM_,(Npad+BN_-1)/BN_,SP_); \
        down_pfmw_kernel<BM_,BN_,BK_,WR_,WC_,SP_><<<g,WR_*WC_*128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N,Mpad,Npad); \
        return (int)musaGetLastError(); }
    DEFPFM(133,64,64,32,2,2,8)
    DEFPFM(134,64,64,32,2,2,16)
    DEFPFM(135,64,64,32,2,2,32)
    DEFPFM(136,64,96,32,2,3,8)
    DEFPFM(137,64,96,32,2,3,16)
    DEFPFM(138,64,128,32,2,4,8)
    DEFPFM(139,64,128,32,2,4,16)
    #undef DEFPF1
    #undef DEFPFM
    return -143;
}
extern "C" int hc_down_pf_epi_launch(
    int splits,const void* partial,void* lora,void* inj,
    int M,int N,int Mpad,int Npad,int use_combine,void* stream_ptr)
{
    if(M<=0) return 0;
    if(partial==nullptr||lora==nullptr) return -144;
    if(use_combine&&inj==nullptr) return -145;
    musaStream_t st=(musaStream_t)stream_ptr;
    #define EPIPF(SP_,TH_) if(splits==SP_){ int total=M*N; \
        down_pf2_epi_kernel<SP_,TH_><<<(total+TH_-1)/TH_,TH_,0,st>>>( \
            (const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,Mpad,Npad,use_combine); \
        return (int)musaGetLastError(); }
    EPIPF(8,256) EPIPF(16,256) EPIPF(32,256)
    #undef EPIPF
    return -146;
}
