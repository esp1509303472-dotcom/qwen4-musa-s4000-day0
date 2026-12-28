#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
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
// A: exact TrackY body with template SPLITS
template<int SPLITS>
__global__ void __launch_bounds__(512) ref_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,int M,int N)
{
    constexpr int BM=64,BN=64,BK=64,NW=4,NWM=2,NWN=2,PAD=4;
    constexpr int THREADS=512;
    constexpr int K=8192,KCH=K/SPLITS,KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS,NB=BN*KCHUNKS,NT=NA+NB;
    constexpr int WTM=BM/NWM,WTN=BN/NWN,NR=WTM/16,NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE;
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x;
    const int wid=tid>>7,ltid=tid&127;
    const int row0=blockIdx.x*BM,col0=blockIdx.y*BN,split=blockIdx.z;
    const int k_begin=split*KCH,k_end=k_begin+KCH;
    const int wm=wid/NWN,wn=wid%NWN,wrow0=wm*WTM,wcol0=wn*WTN;
    const int wrowb=wrow0>>4,wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA);
    int rowlocal=lidx/KCHUNKS;
    int kc=lidx%KCHUNKS;
    int grow=isA?(row0+rowlocal):(col0+rowlocal);
    bool valid=(grow<(isA?M:N));
    int rowb=rowlocal>>4,lr=rowlocal&15,hi=lr>>3,r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?A:B)+(int64_t)grow*K+kc*16):nullptr;
    if(!valid){uint2 z=make_uint2(0,0);*(uint2*)(dbase+0)=z;*(uint2*)(dbase+4)=z;*(uint2*)(dbase+8)=z;*(uint2*)(dbase+12)=z;}
    for(int k0=k_begin;k0<k_end;k0+=BK){
        if(valid){uint4 v0=*(const uint4*)(gbase+k0);uint4 v1=*(const uint4*)(gbase+k0+8);put_chunk(dbase,v0,v1);}
        __syncthreads();
        if(ltid<32){
            int lane=ltid;
            const uint32_t* sA=smem; const uint32_t* sB=smem+SA_WORDS;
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
        __syncthreads();
    }
    __syncthreads();
    float* tile=(float*)smem;
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i) for(int j=0;j<NC;++j)
            store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    constexpr int NV=BN/4;
    for(int idx=tid;idx<BM*NV;idx+=THREADS){
        int rr=idx/NV,c4=(idx-rr*NV)*4;
        int row=row0+rr,col=col0+c4;
        if(row<M&&col+3<N){
            float4 v=*(const float4*)(&tile[rr*BN+c4]);
            *(float4*)(&partial[((int64_t)split*M+row)*N+col])=v;
        }else if(row<M){
            for(int e=0;e<4;++e){int cc=col+e;if(cc<N) partial[((int64_t)split*M+row)*N+cc]=tile[rr*BN+c4+e];}
        }
    }
}
// B: same but runtime splits
__global__ void __launch_bounds__(512) rt_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,int M,int N,int splits)
{
    constexpr int BM=64,BN=64,BK=64,NW=4,NWM=2,NWN=2,PAD=4;
    constexpr int THREADS=512;
    constexpr int K=8192,KCHUNKS=BK/16;
    const int KCH=K/splits;
    constexpr int NA=BM*KCHUNKS,NB=BN*KCHUNKS,NT=NA+NB;
    constexpr int WTM=BM/NWM,WTN=BN/NWN,NR=WTM/16,NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE;
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x;
    const int wid=tid>>7,ltid=tid&127;
    const int row0=blockIdx.x*BM,col0=blockIdx.y*BN,split=blockIdx.z;
    const int k_begin=split*KCH,k_end=k_begin+KCH;
    const int wm=wid/NWN,wn=wid%NWN,wrow0=wm*WTM,wcol0=wn*WTN;
    const int wrowb=wrow0>>4,wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA);
    int rowlocal=lidx/KCHUNKS;
    int kc=lidx%KCHUNKS;
    int grow=isA?(row0+rowlocal):(col0+rowlocal);
    bool valid=(grow<(isA?M:N));
    int rowb=rowlocal>>4,lr=rowlocal&15,hi=lr>>3,r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?A:B)+(int64_t)grow*K+kc*16):nullptr;
    if(!valid){uint2 z=make_uint2(0,0);*(uint2*)(dbase+0)=z;*(uint2*)(dbase+4)=z;*(uint2*)(dbase+8)=z;*(uint2*)(dbase+12)=z;}
    for(int k0=k_begin;k0<k_end;k0+=BK){
        if(valid){uint4 v0=*(const uint4*)(gbase+k0);uint4 v1=*(const uint4*)(gbase+k0+8);put_chunk(dbase,v0,v1);}
        __syncthreads();
        if(ltid<32){
            int lane=ltid;
            const uint32_t* sA=smem; const uint32_t* sB=smem+SA_WORDS;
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
        __syncthreads();
    }
    __syncthreads();
    float* tile=(float*)smem;
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i) for(int j=0;j<NC;++j)
            store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    constexpr int NV=BN/4;
    for(int idx=tid;idx<BM*NV;idx+=THREADS){
        int rr=idx/NV,c4=(idx-rr*NV)*4;
        int row=row0+rr,col=col0+c4;
        if(row<M&&col+3<N){
            float4 v=*(const float4*)(&tile[rr*BN+c4]);
            *(float4*)(&partial[((int64_t)split*M+row)*N+col])=v;
        }else if(row<M){
            for(int e=0;e<4;++e){int cc=col+e;if(cc<N) partial[((int64_t)split*M+row)*N+cc]=tile[rr*BN+c4+e];}
        }
    }
}
extern "C" int launch_probe(int mode,const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    musaStream_t st=(musaStream_t)stp;
    dim3 g((M+63)/64,(N+63)/64,splits);
    if(mode==0){ if(splits==8) ref_kernel<8><<<g,512,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); else return -1; }
    else if(mode==1) rt_kernel<<<g,512,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N,splits);
    else return -1;
    return (int)musaGetLastError();
}
