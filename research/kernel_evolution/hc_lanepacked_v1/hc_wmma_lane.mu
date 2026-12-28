// lane-packed HC HC down GEMM: lane-packed WMMA shared-memory layout + explicit
// contiguous per-lane (uint4) fragment loads, hoisted loader pointers, padded
// fragment stride, tiled 64x64x64 with 4x128-thread warps (2x2 warp tiles).
// A[M,8192] BF16 x B[N,8192]^T BF16 -> partial[splits,M,N] fp32 + epilogue.
// Bitwise identical fp32 accumulation order to track_f hc_wmma_split.mu.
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

template<int SPLITS>
__global__ void __launch_bounds__(512) hc_lane_down_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N)
{
    constexpr int BM=64,BN=64,BK=64,NW=4,NWM=2,NWN=2,PAD=4;
    constexpr int THREADS=512;
    constexpr int K=8192, KCH=K/SPLITS, KCHUNKS=BK/16; // 4
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB; // 256+256=512
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16; // 32x32 -> 2x2
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE; // 16*132=2112
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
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
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA);
    int rowlocal=lidx/KCHUNKS;
    int kc=lidx%KCHUNKS;
    int grow=isA?(row0+rowlocal):(col0+rowlocal);
    bool valid=(grow < (isA?M:N));
    int rowb=rowlocal>>4, lr=rowlocal&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?A:B)+(int64_t)grow*K+kc*16):nullptr;
    if(!valid){
        *reinterpret_cast<uint2*>(dbase+0)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+4)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+8)=make_uint2(0,0);
        *reinterpret_cast<uint2*>(dbase+12)=make_uint2(0,0);
    }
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
        for(int i=0;i<NR;++i) for(int j=0;j<NC;++j)
            store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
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
}

// Vectorized epilogue: 4 columns/thread, same reduction order and rounding.
template<int SPLITS>
__global__ void hc_lane_down_epilogue_vec(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int N,int use_combine)
{
    int nv=N/4;
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int total=M*nv;
    if(idx>=total) return;
    int row=idx/nv, c4=(idx-row*nv)*4;
    float4 v=make_float4(0,0,0,0);
    #pragma unroll
    for(int s=0;s<SPLITS;++s){
        float4 p=*reinterpret_cast<const float4*>(&partial[((int64_t)s*M+row)*N+c4]);
        v.x+=p.x; v.y+=p.y; v.z+=p.z; v.w+=p.w;
    }
    float vals[4]={v.x,v.y,v.z,v.w};
    if(c4<LORA_N){
        uint32_t out[2];
        #pragma unroll
        for(int q=0;q<2;++q){
            float o0,o1;
            float b0=bf2f(f2bf(vals[q*2+0])); float x0=b0/(float)HC_N; o0=x0/(1.0f+expf(-x0));
            float b1=bf2f(f2bf(vals[q*2+1])); float x1=b1/(float)HC_N; o1=x1/(1.0f+expf(-x1));
            __mt_bfloat162 h=__floats2bfloat162_rn(o0,o1);
            out[q]=*reinterpret_cast<uint32_t*>(&h);
        }
        *reinterpret_cast<uint2*>(lora+(int64_t)row*LORA_N+c4)=make_uint2(out[0],out[1]);
    }else if(use_combine){
        int ii=c4-LORA_N;
        if(ii==0){
            __mt_bfloat162 h0=__floats2bfloat162_rn(vals[0],vals[1]);
            __mt_bfloat162 h1=__floats2bfloat162_rn(vals[2],vals[3]);
            *reinterpret_cast<uint2*>(inj+(int64_t)row*HC_N)=
                make_uint2(*reinterpret_cast<uint32_t*>(&h0),*reinterpret_cast<uint32_t*>(&h1));
        }
    }
}

#define LD_KERNEL(SP) \
    dim3 grid((M+63)/64,(N+63)/64,SP); \
    hc_lane_down_kernel<SP><<<grid,512,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N)

#define LD_EPI(SP) \
    { int nv=N/4; int tv=M*nv; \
      hc_lane_down_epilogue_vec<SP><<<(tv+255)/256,256,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,use_combine); }

extern "C" int hc_lane_down_launch(
    const void* A,const void* B,void* partial,void* lora,void* inj,
    int M,int N,int use_combine,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr||lora==nullptr) return -80;
    if(use_combine && inj==nullptr) return -81;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(splits==4){ LD_KERNEL(4); LD_EPI(4); }
    else if(splits==8){ LD_KERNEL(8); LD_EPI(8); }
    else if(splits==16){ LD_KERNEL(16); LD_EPI(16); }
    else if(splits==32){ LD_KERNEL(32); LD_EPI(32); }
    else return -82;
    return (int)musaGetLastError();
}
extern "C" int hc_wmma_down_launch(
    const void* A,const void* B,void* partial,void* lora,void* inj,
    int M,int N,int use_combine,int splits,void* stream_ptr)
{
    return hc_lane_down_launch(A,B,partial,lora,inj,M,N,use_combine,splits,stream_ptr);
}
extern "C" int hc_lane_gemm_only(int splits,const void* A,const void* B,void* partial,int M,int N,void* stream_ptr){
    if(M<=0) return 0; musaStream_t st=(musaStream_t)stream_ptr;
    if(splits==4){ LD_KERNEL(4); }
    else if(splits==8){ LD_KERNEL(8); }
    else if(splits==16){ LD_KERNEL(16); }
    else if(splits==32){ LD_KERNEL(32); }
    else return -82;
    return (int)musaGetLastError();
}
extern "C" int hc_lane_epi_only(int splits,const void* partial,void* lora,void* inj,int M,int N,int uc,void* stream_ptr){
    if(M<=0) return 0; musaStream_t st=(musaStream_t)stream_ptr; int use_combine=uc;
    if(splits==4){ LD_EPI(4); }
    else if(splits==8){ LD_EPI(8); }
    else if(splits==16){ LD_EPI(16); }
    else if(splits==32){ LD_EPI(32); }
    else return -82;
    return (int)musaGetLastError();
}
// Compatibility stub: hc_fused.py binds this symbol; MUDNN up GEMM is used.
extern "C" int hc_wmma_up_gate_launch(
    const void* lora,const void* up_weight,const void* xn,void* block_input,
    int M,void* stream_ptr)
{
    (void)lora;(void)up_weight;(void)xn;(void)block_input;(void)M;(void)stream_ptr;
    return -83;
}
