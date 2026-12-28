#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ void load_frag_a(fragment<matrix_a,16,16,16,__mt_bfloat16,row_major>& a,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&a);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void load_frag_b(fragment<matrix_b,16,16,16,__mt_bfloat16,col_major>& b,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void put_chunk(uint32_t* dbase,uint4 v0,uint4 v1){
    *reinterpret_cast<uint2*>(dbase+0)=make_uint2(v0.x,v1.x);
    *reinterpret_cast<uint2*>(dbase+4)=make_uint2(v0.y,v1.y);
    *reinterpret_cast<uint2*>(dbase+8)=make_uint2(v0.z,v1.z);
    *reinterpret_cast<uint2*>(dbase+12)=make_uint2(v0.w,v1.w);
}

template<int SPLITS,int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD,int VECCOPY,int PREFETCH>
__global__ void __launch_bounds__(NW*128) fast_kernel(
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
    constexpr int SMEM_WORDS=(BUF_WORDS>TILE_WORDS)?BUF_WORDS:TILE_WORDS;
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
    const bool has=tid<NT;
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA);
    int rowlocal=lidx/KCHUNKS;
    int kc=lidx%KCHUNKS;
    int grow=isA?(row0+rowlocal):(col0+rowlocal);
    bool valid=has && (grow < (isA?M:N));
    int rowb=rowlocal>>4, lr=rowlocal&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?A:B)+(int64_t)grow*K+kc*16):nullptr;
    if(has && !valid){
        *reinterpret_cast<uint2*>(dbase+0)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+4)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+8)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+12)=make_uint2(0,0);
    }
    auto do_load=[&](int k0,uint4& v0,uint4& v1){
        v0=make_uint4(0,0,0,0); v1=make_uint4(0,0,0,0);
        if(valid){ v0=*reinterpret_cast<const uint4*>(gbase+k0); v1=*reinterpret_cast<const uint4*>(gbase+k0+8); }
    };
    auto do_store=[&](int k0,uint4 v0,uint4 v1){
        if(valid){
            if(PREFETCH){ v0=*reinterpret_cast<const uint4*>(gbase+k0); v1=*reinterpret_cast<const uint4*>(gbase+k0+8); }
            put_chunk(dbase,v0,v1);
        }
    };
    auto do_compute=[&](){
        if(ltid<32){
            int lane=ltid;
            const uint32_t* sA=smem;
            const uint32_t* sB=smem+SA_WORDS;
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
    if(!PREFETCH){
        for(int k0=k_begin;k0<k_end;k0+=BK){
            if(valid){
                uint4 v0=*reinterpret_cast<const uint4*>(gbase+k0);
                uint4 v1=*reinterpret_cast<const uint4*>(gbase+k0+8);
                put_chunk(dbase,v0,v1);
            }
            __syncthreads();
            do_compute();
            __syncthreads();
        }
    }else{
        uint4 v0,v1;
        if(valid){ v0=*reinterpret_cast<const uint4*>(gbase+k_begin); v1=*reinterpret_cast<const uint4*>(gbase+k_begin+8); put_chunk(dbase,v0,v1); }
        __syncthreads();
        for(int k0=k_begin;k0<k_end;k0+=BK){
            int nk=k0+BK; bool has_next=(nk<k_end);
            if(has_next && valid){ v0=*reinterpret_cast<const uint4*>(gbase+nk); v1=*reinterpret_cast<const uint4*>(gbase+nk+8); }
            do_compute();
            __syncthreads();
            if(has_next && valid){ put_chunk(dbase,v0,v1); }
            if(has_next) __syncthreads();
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
    if(VECCOPY){
        constexpr int NV=BN/4;
        for(int idx=tid; idx<BM*NV; idx+=THREADS){
            int r=idx/NV, c4=(idx-r*NV)*4;
            int row=row0+r, col=col0+c4;
            if(row<M && col+3<N){
                float4 v=*reinterpret_cast<const float4*>(&tile[r*BN+c4]);
                *reinterpret_cast<float4*>(&partial[((int64_t)split*M+row)*N+col])=v;
            }else if(row<M){
                for(int e=0;e<4;++e){ int cc=col+e; if(cc<N) partial[((int64_t)split*M+row)*N+cc]=tile[r*BN+c4+e]; }
            }
        }
    }else{
        for(int idx=tid; idx<BM*BN; idx+=THREADS){
            int r=idx/BN, cc=idx-r*BN, row=row0+r, col=col0+cc;
            if(row<M && col<N) partial[((int64_t)split*M+row)*N+col]=tile[idx];
        }
    }
}

#define DISPF(V,SP,BM,BN,BK,NW,NWM,NWN,PAD,VC,PF) \
    if(variant==V && splits==SP){ \
        dim3 g((M+BM-1)/BM,(N+BN-1)/BN,SP); \
        fast_kernel<SP,BM,BN,BK,NW,NWM,NWN,PAD,VC,PF><<<g,NW*128,0,st>>>( \
            (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }
#define ALLVF(SP) \
    DISPF(0,SP,64,64,64,4,2,2,4,1,0) \
    DISPF(1,SP,64,64,64,4,2,2,4,0,0) \
    DISPF(2,SP,64,64,64,4,2,2,12,1,0) \
    DISPF(3,SP,64,64,64,4,2,2,0,1,0) \
    DISPF(4,SP,64,64,32,4,2,2,4,1,0) \
    DISPF(5,SP,64,64,64,4,2,2,4,1,1) \
    DISPF(6,SP,64,64,32,4,2,2,4,1,1) \
    DISPF(7,SP,64,64,64,4,2,2,12,1,1)

extern "C" int fast_gemm(int variant,const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stp;
    if(splits==4){ALLVF(4)}
    else if(splits==8){ALLVF(8)}
    else if(splits==16){ALLVF(16)}
    else if(splits==32){ALLVF(32)}
    else return -82;
    return -77;
}
