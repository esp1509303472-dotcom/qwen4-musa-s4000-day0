#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}

template<int KCHUNKS,int STRIDE>
__device__ __forceinline__ void store_chunk(uint32_t* s,int row_local,int kc,uint4 v0,uint4 v1){
    int rowb=row_local>>4, lr=row_local&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*STRIDE;
    uint32_t w[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        int lane=r*4+q;
        *reinterpret_cast<uint2*>(s+frag_base+lane*4+(hi<<1))=make_uint2(w[q],w[4+q]);
    }
}
__device__ __forceinline__ void load_frag_a(fragment<matrix_a,16,16,16,__mt_bfloat16,row_major>& a,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&a);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void load_frag_b(fragment<matrix_b,16,16,16,__mt_bfloat16,col_major>& b,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}

// DB=0 single-buffer; DB=1 double-buffer prefetch (requires NA+NB <= THREADS)
template<int SPLITS,int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD,int DB>
__global__ void __launch_bounds__(NW*128) pipe_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N)
{
    constexpr int THREADS=NW*128;
    constexpr int K=8192, KCH=K/SPLITS, KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE;
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int BUF_WORDS=SA_WORDS+SB_WORDS;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=(BUF_WORDS*(DB?2:1)>TILE_WORDS)?(BUF_WORDS*(DB?2:1)):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x;
    const int wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    const int wm=wid/NWN, wn=wid%NWN, wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    const bool has_chunk = (tid<NT);
    int my_isA = tid < NA;
    int my_local = my_isA ? (tid/KCHUNKS) : ((tid-NA)/KCHUNKS);
    int my_kc = my_isA ? (tid%KCHUNKS) : ((tid-NA)%KCHUNKS);
    auto load_g = [&](int k0, uint4& v0, uint4& v1){
        v0=make_uint4(0,0,0,0); v1=make_uint4(0,0,0,0);
        if(!has_chunk) return;
        if(my_isA){
            int row=row0+my_local;
            if(row<M){ const __mt_bfloat16* src=A+(int64_t)row*K+k0+my_kc*16; v0=*reinterpret_cast<const uint4*>(src); v1=*reinterpret_cast<const uint4*>(src+8); }
        } else {
            int col=col0+my_local;
            if(col<N){ const __mt_bfloat16* src=B+(int64_t)col*K+k0+my_kc*16; v0=*reinterpret_cast<const uint4*>(src); v1=*reinterpret_cast<const uint4*>(src+8); }
        }
    };
    auto store_g = [&](uint32_t* buf, uint4 v0, uint4 v1){
        if(!has_chunk) return;
        if(my_isA) store_chunk<KCHUNKS,FSTRIDE>(buf,my_local,my_kc,v0,v1);
        else store_chunk<KCHUNKS,FSTRIDE>(buf+SA_WORDS,my_local,my_kc,v0,v1);
    };
    auto do_compute = [&](const uint32_t* sA,const uint32_t* sB){
        if(ltid<32){
            int lane=ltid;
            #pragma unroll
            for(int kk=0;kk<KCHUNKS;++kk){
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                #pragma unroll
                for(int i=0;i<NR;++i) load_frag_a(af[i],sA+(((wrowb+i)*KCHUNKS+kk)*FSTRIDE+lane*4));
                #pragma unroll
                for(int j=0;j<NC;++j){
                    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                    load_frag_b(bf,sB+(((wcolb+j)*KCHUNKS+kk)*FSTRIDE+lane*4));
                    #pragma unroll
                    for(int i=0;i<NR;++i) mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                }
            }
        }
    };
    if(DB==0){
        for(int k0=k_begin;k0<k_end;k0+=BK){
            uint4 v0,v1;
            load_g(k0,v0,v1);
            store_g(smem,v0,v1);
            __syncthreads();
            do_compute(smem,smem+SA_WORDS);
            __syncthreads();
        }
    }else{
        uint4 v0,v1;
        load_g(k_begin,v0,v1);
        store_g(smem,v0,v1);
        __syncthreads();
        int cur=0;
        for(int k0=k_begin;k0<k_end;k0+=BK){
            int nk=k0+BK;
            bool has_next=(nk<k_end);
            if(has_next) load_g(nk,v0,v1);
            uint32_t* buf=smem+cur*BUF_WORDS;
            do_compute(buf,buf+SA_WORDS);
            if(has_next){
                uint32_t* nbuf=smem+(cur^1)*BUF_WORDS;
                store_g(nbuf,v0,v1);
            }
            __syncthreads();
            cur^=1;
        }
    }
    __syncthreads();
    float* tile=reinterpret_cast<float*>(smem);
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i) for(int j=0;j<NC;++j)
            store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    for(int idx=tid; idx<BM*BN; idx+=THREADS){
        int r=idx/BN, cc=idx-r*BN, row=row0+r, col=col0+cc;
        if(row<M && col<N) partial[((int64_t)split*M+row)*N+col]=tile[idx];
    }
}

#define DISPP(V,SP,BM,BN,BK,NW,NWM,NWN,PAD,DB) \
    if(variant==V && splits==SP){ \
        dim3 g((M+BM-1)/BM,(N+BN-1)/BN,SP); \
        pipe_kernel<SP,BM,BN,BK,NW,NWM,NWN,PAD,DB><<<g,NW*128,0,st>>>( \
            (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }
#define ALLVP(SP) \
    DISPP(0,SP,64,64,64,4,2,2,4,0) \
    DISPP(1,SP,64,64,64,4,2,2,4,1) \
    DISPP(2,SP,64,64,32,4,2,2,4,0) \
    DISPP(3,SP,64,64,32,4,2,2,4,1) \
    DISPP(4,SP,64,64,64,8,4,2,4,1) \
    DISPP(5,SP,64,64,64,4,2,2,0,1) \
    DISPP(6,SP,64,64,64,4,2,2,8,1) \
    DISPP(7,SP,64,64,64,4,2,2,12,1)

extern "C" int pipe_gemm(int variant,const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stp;
    if(splits==4){ALLVP(4)}
    else if(splits==8){ALLVP(8)}
    else if(splits==16){ALLVP(16)}
    else if(splits==32){ALLVP(32)}
    else return -82;
    return -77;
}
