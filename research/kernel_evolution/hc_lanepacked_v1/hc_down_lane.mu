// lane-packed HC: lane-packed shared-memory / contiguous fragment-load WMMA down GEMM
// A[M,8192] BF16 x B[N,8192]^T BF16 -> partial[splits,M,N] fp32 ; epilogue -> lora/inj
// mp_22 lane-packed fragment layout (16x16 BF16 tile = 32 lanes x 16B contiguous):
//   lane L = r*4+q (r=0..7, q=0..3) holds 4 uint32:
//     u0 = pack(T[r][2q],   T[r][2q+1])
//     u1 = pack(T[r][8+2q], T[r][8+2q+1])
//     u2 = pack(T[r+8][2q],   T[r+8][2q+1])
//     u3 = pack(T[r+8][8+2q], T[r+8][8+2q+1])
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

template<int KCHUNKS>
__device__ __forceinline__ void store_lane_chunk(uint32_t* s,int row_local,int kc,uint4 v0,uint4 v1){
    int rowb=row_local>>4;
    int lr=row_local&15;
    int hi=lr>>3;
    int r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*128;
    uint32_t w[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        int lane=r*4+q;
        uint32_t* dst=s+frag_base+lane*4+(hi<<1);
        *reinterpret_cast<uint2*>(dst)=make_uint2(w[q],w[4+q]);
    }
}

__device__ __forceinline__ void load_frag_a(fragment<matrix_a,16,16,16,__mt_bfloat16,row_major>& a,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p);
    uint32_t* f=reinterpret_cast<uint32_t*>(&a);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void load_frag_b(fragment<matrix_b,16,16,16,__mt_bfloat16,col_major>& b,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p);
    uint32_t* f=reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}

template<int SPLITS,int BM,int BN,int BK,int NW,int NWM,int NWN>
__global__ void __launch_bounds__(NW*128) hc_lane_down_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N)
{
    constexpr int THREADS=NW*128;
    constexpr int K=8192, KCH=K/SPLITS;
    constexpr int KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS;
    constexpr int WTM=BM/NWM, WTN=BN/NWN;
    constexpr int NR=WTM/16, NC=WTN/16;
    constexpr int SA_WORDS=BM*BK/2, SB_WORDS=BN*BK/2;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=(SA_WORDS+SB_WORDS>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    uint32_t* sA=smem;
    uint32_t* sB=smem+SA_WORDS;
    const int tid=threadIdx.x;
    const int wid=tid>>7;
    const int ltid=tid&127;
    const int row0=blockIdx.x*BM;
    const int col0=blockIdx.y*BN;
    const int split=blockIdx.z;
    const int k_begin=split*KCH;
    const int k_end=k_begin+KCH;
    const int wm=wid/NWN, wn=wid%NWN;
    const int wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    for(int k0=k_begin;k0<k_end;k0+=BK){
        #pragma unroll 1
        for(int idx=tid; idx<NA+NB; idx+=THREADS){
            if(idx<NA){
                int kc=idx%KCHUNKS;
                int row_local=idx/KCHUNKS;
                int row=row0+row_local;
                uint4 v0=make_uint4(0,0,0,0),v1=make_uint4(0,0,0,0);
                if(row<M){
                    const __mt_bfloat16* src=A+(int64_t)row*K+k0+kc*16;
                    v0=*reinterpret_cast<const uint4*>(src);
                    v1=*reinterpret_cast<const uint4*>(src+8);
                }
                store_lane_chunk<KCHUNKS>(sA,row_local,kc,v0,v1);
            }else{
                int j=idx-NA;
                int kc=j%KCHUNKS;
                int col_local=j/KCHUNKS;
                int col=col0+col_local;
                uint4 v0=make_uint4(0,0,0,0),v1=make_uint4(0,0,0,0);
                if(col<N){
                    const __mt_bfloat16* src=B+(int64_t)col*K+k0+kc*16;
                    v0=*reinterpret_cast<const uint4*>(src);
                    v1=*reinterpret_cast<const uint4*>(src+8);
                }
                store_lane_chunk<KCHUNKS>(sB,col_local,kc,v0,v1);
            }
        }
        __syncthreads();
        if(ltid<32){
            int lane=ltid;
            #pragma unroll
            for(int kk=0;kk<KCHUNKS;++kk){
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                #pragma unroll
                for(int i=0;i<NR;++i){
                    const uint32_t* pa=sA+(((wrowb+i)*KCHUNKS+kk)*128+lane*4);
                    load_frag_a(af[i],pa);
                }
                #pragma unroll
                for(int j=0;j<NC;++j){
                    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                    const uint32_t* pb=sB+(((wcolb+j)*KCHUNKS+kk)*128+lane*4);
                    load_frag_b(bf,pb);
                    #pragma unroll
                    for(int i=0;i<NR;++i)
                        mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
    float* tile=reinterpret_cast<float*>(smem);
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i)
            #pragma unroll
            for(int j=0;j<NC;++j)
                store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    for(int idx=tid; idx<BM*BN; idx+=THREADS){
        int r=idx/BN, cc=idx-r*BN;
        int row=row0+r, col=col0+cc;
        if(row<M && col<N)
            partial[((int64_t)split*M+row)*N+col]=tile[idx];
    }
}

template<int SPLITS>
__global__ void hc_lane_down_epilogue(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int N,int use_combine)
{
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int total=M*N;
    if(idx>=total) return;
    int row=idx/N, col=idx-row*N;
    float v=0.0f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*M+row)*N+col];
    if(col<LORA_N){
        float bv=bf2f(f2bf(v));
        float x=bv/(float)HC_N;
        lora[(int64_t)row*LORA_N+col]=f2bf(x/(1.0f+expf(-x)));
    }else if(use_combine){
        int ii=col-LORA_N;
        if(ii<HC_N) inj[(int64_t)row*HC_N+ii]=f2bf(v);
    }
}

#define DISPATCH_VARIANT(V, SP) \
    if(variant==V && splits==SP){ \
        dim3 g((M+BM-1)/BM,(N+BN-1)/BN,SP); \
        hc_lane_down_kernel<SP,BM,BN,BK,NW,NWM,NWN><<<g,NW*128,0,st>>>( \
            (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N); \
    }

#define INST_SP(SP) \
    { constexpr int BM=32,BN=32,BK=32,NW=1,NWM=1,NWN=1; DISPATCH_VARIANT(0,SP) } \
    { constexpr int BM=32,BN=32,BK=64,NW=1,NWM=1,NWN=1; DISPATCH_VARIANT(1,SP) } \
    { constexpr int BM=64,BN=32,BK=32,NW=1,NWM=1,NWN=1; DISPATCH_VARIANT(2,SP) } \
    { constexpr int BM=32,BN=64,BK=32,NW=1,NWM=1,NWN=1; DISPATCH_VARIANT(3,SP) } \
    { constexpr int BM=64,BN=64,BK=32,NW=1,NWM=1,NWN=1; DISPATCH_VARIANT(4,SP) } \
    { constexpr int BM=32,BN=64,BK=32,NW=2,NWM=1,NWN=2; DISPATCH_VARIANT(5,SP) } \
    { constexpr int BM=64,BN=32,BK=32,NW=2,NWM=2,NWN=1; DISPATCH_VARIANT(6,SP) } \
    { constexpr int BM=64,BN=64,BK=32,NW=4,NWM=2,NWN=2; DISPATCH_VARIANT(7,SP) } \
    { constexpr int BM=64,BN=64,BK=64,NW=4,NWM=2,NWN=2; DISPATCH_VARIANT(8,SP) } \
    { constexpr int BM=64,BN=32,BK=64,NW=2,NWM=2,NWN=1; DISPATCH_VARIANT(9,SP) } \
    { constexpr int BM=32,BN=64,BK=64,NW=2,NWM=1,NWN=2; DISPATCH_VARIANT(10,SP) } \
    { constexpr int BM=64,BN=64,BK=32,NW=2,NWM=2,NWN=1; DISPATCH_VARIANT(11,SP) } \
    { constexpr int BM=64,BN=64,BK=32,NW=2,NWM=1,NWN=2; DISPATCH_VARIANT(12,SP) } \
    { constexpr int BM=128,BN=64,BK=32,NW=4,NWM=4,NWN=1; DISPATCH_VARIANT(13,SP) } \
    { constexpr int BM=64,BN=128,BK=32,NW=4,NWM=2,NWN=2; DISPATCH_VARIANT(14,SP) }

template<int SP>
__device__ __forceinline__ void dummy_inst(){}

extern "C" int hc_lane_down_launch(
    int variant,const void* A,const void* B,void* partial,void* lora,void* inj,
    int M,int N,int use_combine,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(variant==0 && splits==4){INST_SP(4)}
    else if(variant==0 && splits==8){INST_SP(8)}
    else if(variant==0 && splits==16){INST_SP(16)}
    else if(variant==0 && splits==32){INST_SP(32)}
    else {
        if(splits==4){INST_SP(4)}
        else if(splits==8){INST_SP(8)}
        else if(splits==16){INST_SP(16)}
        else if(splits==32){INST_SP(32)}
        else return -82;
    }
    int total=M*N;
    #define EP(SP) if(splits==SP) hc_lane_down_epilogue<SP><<<(total+255)/256,256,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,use_combine)
    EP(4); else EP(8); else EP(16); else EP(32);
    #undef EP
    return (int)musaGetLastError();
}

extern "C" int hc_lane_gemm_only(
    int variant,const void* A,const void* B,void* partial,int M,int N,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(splits==4){INST_SP(4)}
    else if(splits==8){INST_SP(8)}
    else if(splits==16){INST_SP(16)}
    else if(splits==32){INST_SP(32)}
    else return -82;
    return (int)musaGetLastError();
}

extern "C" int hc_lane_epi_only(
    int splits,const void* partial,void* lora,void* inj,int M,int N,int uc,void* stream_ptr)
{
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    int total=M*N;
    #define EP(SP) if(splits==SP) hc_lane_down_epilogue<SP><<<(total+255)/256,256,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,uc)
    EP(4); else EP(8); else EP(16); else EP(32);
    #undef EP
    return (int)musaGetLastError();
}
