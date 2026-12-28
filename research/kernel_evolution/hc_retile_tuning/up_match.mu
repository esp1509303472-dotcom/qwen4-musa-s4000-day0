#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define LORA_N 256
#define HYPER_D 8192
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
template<int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD>
__global__ void __launch_bounds__(NW*128) up_kernel(
    const __mt_bfloat16* __restrict__ A,const __mt_bfloat16* __restrict__ B,
    __mt_bfloat16* __restrict__ C,int M)
{
    constexpr int THREADS=NW*128, KCHUNKS=BK/16, NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16, FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE, SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x, wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN;
    const int K=LORA_N;
    const int wm=wid/NWN, wn=wid%NWN;
    const int wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    const bool inb=tid<NT;
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA); if(!inb) lidx=0;
    int rowlocal=lidx/KCHUNKS, kc=lidx%KCHUNKS;
    int grow=isA?(row0+rowlocal):(col0+rowlocal);
    bool valid=inb && (grow<(isA?M:HYPER_D));
    int rowb=rowlocal>>4,lr=rowlocal&15,hi=lr>>3,r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?A:B)+(int64_t)grow*K+kc*16):nullptr;
    if(inb && !valid){ uint2 z=make_uint2(0,0); *(uint2*)(dbase+0)=z; *(uint2*)(dbase+4)=z; *(uint2*)(dbase+8)=z; *(uint2*)(dbase+12)=z; }
    for(int k0=0;k0<K;k0+=BK){
        if(valid){
            uint4 v0=*reinterpret_cast<const uint4*>(gbase+k0);
            uint4 v1=*reinterpret_cast<const uint4*>(gbase+k0+8);
            put_chunk(dbase,v0,v1);
        }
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
    float* tile=reinterpret_cast<float*>(smem);
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i)
            #pragma unroll
            for(int j=0;j<NC;++j)
                store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    // write bf16 C row-major
    constexpr int NV=BN/4;
    for(int idx=tid; idx<BM*NV; idx+=THREADS){
        int rr=idx/NV, c4=(idx-rr*NV)*4;
        int row=row0+rr, col=col0+c4;
        if(row<M && col+3<HYPER_D){
            float4 v=*reinterpret_cast<const float4*>(&tile[rr*BN+c4]);
            __mt_bfloat162 h0=__floats2bfloat162_rn(v.x,v.y);
            __mt_bfloat162 h1=__floats2bfloat162_rn(v.z,v.w);
            *reinterpret_cast<uint2*>(C+(int64_t)row*HYPER_D+col)=make_uint2(*reinterpret_cast<uint32_t*>(&h0),*reinterpret_cast<uint32_t*>(&h1));
        }else if(row<M){
            for(int e=0;e<4;++e){ int cc=col+e; if(cc<HYPER_D) C[(int64_t)row*HYPER_D+cc]=f2bf(tile[rr*BN+c4+e]); }
        }
    }
}
extern "C" int launch_up_match(int cfg,const void* A,const void* B,void* C,int M,void* stp){
    musaStream_t st=(musaStream_t)stp;
    #define U(CFG,BM,BN,BK,NW,NWM,NWN,PAD) if(cfg==CFG){ dim3 g((M+BM-1)/BM,HYPER_D/BN); up_kernel<BM,BN,BK,NW,NWM,NWN,PAD><<<g,NW*128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(__mt_bfloat16*)C,M); return (int)musaGetLastError(); }
    U(0,64,64,64,4,2,2,4)
    U(1,32,64,64,4,2,2,4)
    U(2,64,64,32,4,2,2,4)
    U(3,32,32,64,2,2,1,4)
    return -1;
}
