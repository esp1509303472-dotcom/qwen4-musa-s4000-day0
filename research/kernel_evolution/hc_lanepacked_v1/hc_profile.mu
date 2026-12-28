
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
template<int KCHUNKS>
__device__ __forceinline__ void store_lane_chunk(uint32_t* s,int row_local,int kc,uint4 v0,uint4 v1){
    int rowb=row_local>>4, lr=row_local&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*128;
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
// PROFILE: bit0 skip global load (use zeros); bit1 skip compute; bit2 skip store; bit3 skip shared writes? (keep global load)
template<int SPLITS,int BM,int BN,int BK,int NW,int NWM,int NWN,int PROF>
__global__ void __launch_bounds__(NW*128) prof_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,float* __restrict__ partial,int M,int N)
{
    constexpr int THREADS=NW*128, K=8192, KCH=K/SPLITS, KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS;
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16;
    constexpr int SA_WORDS=BM*BK/2, SB_WORDS=BN*BK/2, TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=(SA_WORDS+SB_WORDS>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    uint32_t* sA=smem; uint32_t* sB=smem+SA_WORDS;
    const int tid=threadIdx.x, wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    const int wm=wid/NWN, wn=wid%NWN, wrow0=wm*WTM, wcol0=wn*WTN, wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    if(PROF & 8){ // init shared once to avoid garbage
        for(int i=tid;i<SMEM_WORDS;i+=THREADS) smem[i]=0;
        __syncthreads();
    }
    for(int k0=k_begin;k0<k_end;k0+=BK){
        if(!(PROF & 8)){
            #pragma unroll 1
            for(int idx=tid; idx<NA+NB; idx+=THREADS){
                uint4 v0=make_uint4(0,0,0,0),v1=make_uint4(0,0,0,0);
                if(!(PROF & 1)){
                    if(idx<NA){
                        int kc=idx%KCHUNKS; int row_local=idx/KCHUNKS; int row=row0+row_local;
                        if(row<M){const __mt_bfloat16* src=A+(int64_t)row*K+k0+kc*16; v0=*reinterpret_cast<const uint4*>(src); v1=*reinterpret_cast<const uint4*>(src+8);}
                    }else{
                        int j=idx-NA; int kc=j%KCHUNKS; int col_local=j/KCHUNKS; int col=col0+col_local;
                        if(col<N){const __mt_bfloat16* src=B+(int64_t)col*K+k0+kc*16; v0=*reinterpret_cast<const uint4*>(src); v1=*reinterpret_cast<const uint4*>(src+8);}
                    }
                }
                if(!(PROF & 16)){
                    if(idx<NA){ int kc=idx%KCHUNKS; int row_local=idx/KCHUNKS; store_lane_chunk<KCHUNKS>(sA,row_local,kc,v0,v1); }
                    else { int j=idx-NA; int kc=j%KCHUNKS; int col_local=j/KCHUNKS; store_lane_chunk<KCHUNKS>(sB,col_local,kc,v0,v1); }
                }
            }
            __syncthreads();
        }
        if(!(PROF & 2)){
            if(ltid<32){
                int lane=ltid;
                #pragma unroll
                for(int kk=0;kk<KCHUNKS;++kk){
                    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                    #pragma unroll
                    for(int i=0;i<NR;++i) load_frag_a(af[i],sA+(((wrowb+i)*KCHUNKS+kk)*128+lane*4));
                    #pragma unroll
                    for(int j=0;j<NC;++j){
                        fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                        load_frag_b(bf,sB+(((wcolb+j)*KCHUNKS+kk)*128+lane*4));
                        #pragma unroll
                        for(int i=0;i<NR;++i) mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
    if(!(PROF & 4)){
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
    } else {
        // keep accum alive
        if(tid==0 && blockIdx.z==999999) partial[0]=1.0f;
    }
}
extern "C" int prof_launch(int cfg,int prof,const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    musaStream_t st=(musaStream_t)stp;
    #define L(CFG,SP,BM,BN,BK,NW,NWM,NWN,PR) if(cfg==CFG && prof==PR && splits==SP){ \
        dim3 g((M+BM-1)/BM,(N+BN-1)/BN,SP); \
        prof_kernel<SP,BM,BN,BK,NW,NWM,NWN,PR><<<g,NW*128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }
    #define ALLP(CFG,SP,BM,BN,BK,NW,NWM,NWN) \
        L(CFG,SP,BM,BN,BK,NW,NWM,NWN,0) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,1) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,2) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,3) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,4) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,8) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,9) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,10) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,11) L(CFG,SP,BM,BN,BK,NW,NWM,NWN,12)
    ALLP(0,8,32,32,32,1,1,1)
    ALLP(1,8,64,64,64,4,2,2)
    return -99;
}
