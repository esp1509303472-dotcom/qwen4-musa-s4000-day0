// retiled HC generalized lane-packed WMMA down GEMM (simple rt-style loader).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define HC_N 4
#define HYPER_D 8192
#define LORA_N 256
#define K_TOTAL 8192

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
__device__ __forceinline__ void zero_chunk(uint32_t* dbase){
    uint2 z=make_uint2(0,0);
    *reinterpret_cast<uint2*>(dbase+0)=z; *reinterpret_cast<uint2*>(dbase+4)=z;
    *reinterpret_cast<uint2*>(dbase+8)=z; *reinterpret_cast<uint2*>(dbase+12)=z;
}

template<int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD,bool DB>
__global__ void __launch_bounds__(NW*128) hh_down_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N,int splits)
{
    constexpr int THREADS=NW*128;
    constexpr int KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
    constexpr int WTM=BM/NWM, WTN=BN/NWN;
    constexpr int NR=WTM/16, NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE;
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int BUF_WORDS=SA_WORDS+SB_WORDS;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int NBUF=DB?2:1;
    constexpr int PING_WORDS=NBUF*BUF_WORDS;
    constexpr int SMEM_WORDS=(PING_WORDS>TILE_WORDS)?PING_WORDS:TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x;
    const int wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int K=K_TOTAL, KCH=K/splits;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    const int wm=wid/NWN, wn=wid%NWN;
    const int wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);

    const bool inb = tid < NT;
    const bool isA = tid < NA;
    int lidx = isA ? tid : (tid - NA);
    if(!inb) lidx = 0;
    int rowlocal = lidx / KCHUNKS;
    int kc = lidx % KCHUNKS;
    int grow = isA ? (row0 + rowlocal) : (col0 + rowlocal);
    bool valid = inb && (grow < (isA ? M : N));
    int rowb=rowlocal>>4, lr=rowlocal&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase = smem + (isA?0:SA_WORDS) + frag_base + r*16 + (hi<<1);
    const __mt_bfloat16* gbase = valid ? ((isA?A:B) + (int64_t)grow*K + kc*16) : nullptr;
    if(inb && !valid) zero_chunk(dbase);
    if(inb && !valid && DB) zero_chunk(dbase+BUF_WORDS);

    if(!DB){
        for(int k0=k_begin;k0<k_end;k0+=BK){
            if(valid){
                uint4 v0=*reinterpret_cast<const uint4*>(gbase+k0);
                uint4 v1=*reinterpret_cast<const uint4*>(gbase+k0+8);
                put_chunk(dbase,v0,v1);
            }
            __syncthreads();
            if(ltid<32){
                int lane=ltid;
                const uint32_t* sA=smem;
                const uint32_t* sB=smem+SA_WORDS;
                #pragma unroll
                for(int kk=0;kk<KCHUNKS;++kk){
                    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                    #pragma unroll
                    for(int i=0;i<NR;++i)
                        load_frag_a(af[i],sA+(((wrowb+i)*KCHUNKS+kk)*FSTRIDE+lane*4));
                    #pragma unroll
                    for(int j=0;j<NC;++j){
                        fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                        load_frag_b(bf,sB+(((wcolb+j)*KCHUNKS+kk)*FSTRIDE+lane*4));
                        #pragma unroll
                        for(int i=0;i<NR;++i)
                            mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                    }
                }
            }
            __syncthreads();
        }
    }else{
        if(valid){
            uint4 v0=*reinterpret_cast<const uint4*>(gbase+k_begin);
            uint4 v1=*reinterpret_cast<const uint4*>(gbase+k_begin+8);
            put_chunk(dbase,v0,v1);
        }
        __syncthreads();
        int buf=0;
        for(int k0=k_begin;k0<k_end;k0+=BK){
            bool has_next=(k0+BK<k_end);
            uint4 nv0,nv1;
            if(has_next && valid){
                nv0=*reinterpret_cast<const uint4*>(gbase+k0+BK);
                nv1=*reinterpret_cast<const uint4*>(gbase+k0+BK+8);
            }
            if(ltid<32){
                int lane=ltid;
                const uint32_t* sA=smem+buf*BUF_WORDS;
                const uint32_t* sB=sA+SA_WORDS;
                #pragma unroll
                for(int kk=0;kk<KCHUNKS;++kk){
                    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                    #pragma unroll
                    for(int i=0;i<NR;++i)
                        load_frag_a(af[i],sA+(((wrowb+i)*KCHUNKS+kk)*FSTRIDE+lane*4));
                    #pragma unroll
                    for(int j=0;j<NC;++j){
                        fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                        load_frag_b(bf,sB+(((wcolb+j)*KCHUNKS+kk)*FSTRIDE+lane*4));
                        #pragma unroll
                        for(int i=0;i<NR;++i)
                            mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                    }
                }
            }
            if(has_next){
                if(valid) put_chunk(dbase+(buf^1)*BUF_WORDS,nv0,nv1);
                __syncthreads();
                buf^=1;
            }
        }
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
    constexpr int NV=BN/4;
    for(int idx=tid; idx<BM*NV; idx+=THREADS){
        int rr=idx/NV, c4=(idx-rr*NV)*4;
        int row=row0+rr, col=col0+c4;
        if(row<M && col+3<N){
            float4 v=*reinterpret_cast<const float4*>(&tile[rr*BN+c4]);
            *reinterpret_cast<float4*>(&partial[((int64_t)split*M+row)*N+col])=v;
        }else if(row<M){
            for(int e=0;e<4;++e){ int cc=col+e; if(cc<N) partial[((int64_t)split*M+row)*N+cc]=tile[rr*BN+c4+e]; }
        }
    }
}

#ifdef HH_SINGLE_TEST
extern "C" int launch_test(const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    musaStream_t st=(musaStream_t)stp;
    dim3 g((M+63)/64,(N+63)/64,splits);
    hh_down_kernel<64,64,64,4,2,2,4,false><<<g,4*128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N,splits);
    hh_down_kernel<64,96,64,8,4,2,4,false><<<((M+63)/64),(N+95)/96,splits,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N,splits);
    return (int)musaGetLastError();
}
#endif
