// Fused up GEMM (lora[M,256] x up_weight[8192,256]^T) + gate_mix.
// Bitwise identical to MUDNN BF16 up + HC/QSA gate_mix (verified mma K-order).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define LORA_N 256
#define HIDDEN_N 2048
#define HYPER_D 8192
#define HC_N 4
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
template<int BM,int BH,int BK,int NW,int NWM,int NWN,int PAD>
__global__ void __launch_bounds__(NW*128) up_gate_kernel(
    const __mt_bfloat16* __restrict__ lora,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    constexpr int BN=HC_N*BH;
    constexpr int THREADS=NW*128;
    constexpr int KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16, FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE, SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x, wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM;
    const int hbase=blockIdx.y*BH;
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
    // for B (gate col_local = s*BH + hl), weight row = s*2048 + hbase + hl
    int sidx=0, hl=0;
    if(!isA){ sidx=rowlocal/BH; hl=rowlocal%BH; }
    int grow=isA?(row0+rowlocal):(sidx*HIDDEN_N+hbase+hl);
    bool valid=inb && (isA ? (grow<M) : true);
    int rowb=rowlocal>>4,lr=rowlocal&15,hi=lr>>3,r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?lora:up_weight)+(int64_t)grow*K+kc*16):nullptr;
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
    // Epilogue: same arithmetic as hc_gate_mix_large_kernel
    for(int idx=tid; idx<BM*BH; idx+=THREADS){
        int rr=idx/BH, hh=idx-rr*BH;
        int row=row0+rr;
        if(row>=M) continue;
        const int64_t xbase=(int64_t)row*HYPER_D + hbase + hh;
        float acc=0.0f;
        #pragma unroll
        for(int s=0;s<HC_N;++s){
            float g=bf2f(f2bf(tile[rr*BN+s*BH+hh]));
            float x=bf2f(xn[xbase+(int64_t)s*HIDDEN_N]);
            acc+=(1.0f/(1.0f+__expf(-g)))*x;
        }
        block_input[(int64_t)row*HIDDEN_N+hbase+hh]=f2bf(acc*0.25f);
    }
}
extern "C" int launch_up_gate(int cfg,const void* lora,const void* uw,const void* xn,void* bi,int M,void* stp){
    musaStream_t st=(musaStream_t)stp;
    #define UG(CFG,BM,BH,BK,NW,NWM,NWN,PAD) if(cfg==CFG){ dim3 g((M+BM-1)/BM,HIDDEN_N/BH); up_gate_kernel<BM,BH,BK,NW,NWM,NWN,PAD><<<g,NW*128,0,st>>>((const __mt_bfloat16*)lora,(const __mt_bfloat16*)uw,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); return (int)musaGetLastError(); }
    UG(0,64,16,64,4,2,2,4)
    UG(1,32,16,64,4,2,2,4)
    UG(2,32,8,64,2,2,1,4)
    UG(3,64,8,32,2,2,1,4)
    UG(4,64,8,64,4,4,1,4)
    UG(5,48,16,64,4,1,4,4)
    UG(6,48,8,64,3,3,1,4)
    UG(7,32,32,32,4,2,2,4)
    UG(8,64,16,32,4,2,2,4)
    UG(9,32,8,64,4,2,2,4)
    UG(10,16,16,64,4,1,4,4)
    UG(11,16,8,64,2,1,2,4)
    UG(12,32,16,128,4,2,2,4)
    UG(13,64,16,64,8,4,2,4)
    UG(14,32,16,64,2,2,1,4)
    UG(15,48,8,64,6,3,2,4)
    UG(16,48,32,64,6,3,2,4)
    UG(17,96,16,64,6,3,2,4)
    UG(18,64,32,64,8,4,2,4)
    UG(19,32,32,64,8,2,4,4)
    UG(20,96,8,64,4,2,2,4)
    UG(21,48,32,32,6,3,2,4)
    UG(22,32,16,128,8,2,4,4)
    UG(23,64,8,128,8,4,2,4)
    UG(24,96,8,64,8,4,2,4)
    UG(25,64,8,64,2,2,1,4)
    UG(26,32,32,64,4,2,2,4)
    return -1;
}
