// retiled HC: HC down-projection WMMA GEMM (lane-packed) + vectorized epilogue.
// Wins vs lane-packed HC (libhc_wmma_lane.so):
//   * per-M retile dispatch (32x32 2-warp for M<=64 / M>192, 48x48 3-warp for
//     65..192) verified bitwise identical to HC partials (same
//     split-K boundaries and K-chunk accumulation order).
//   * 1-col/thread scalar epilogue (more blocks/latency hiding; bitwise same).
//   * no-sync dummy shared memory in epilogue -> removes ~19us MUSA transition
//     penalty between zero-shared and shared-memory kernels.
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

template<int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD>
__global__ void __launch_bounds__(NW*128) hc_lane2_down_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N,int splits)
{
    constexpr int THREADS=NW*128;
    constexpr int KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
    static_assert(NT<=THREADS,"loader expects at most one chunk per thread");
    constexpr int WTM=BM/NWM, WTN=BN/NWN;
    constexpr int NR=WTM/16, NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE;
    constexpr int SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x, wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int K=K_TOTAL, KCH=K/splits;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
    const int wm=wid/NWN, wn=wid%NWN;
    const int wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);

    const bool inb = (NT==THREADS) ? true : (tid < NT);
    const bool isA = tid < NA;
    int lidx = isA ? tid : (tid - NA);
    if(NT!=THREADS && !inb) lidx = 0;
    int rowlocal = lidx / KCHUNKS;
    int kc = lidx % KCHUNKS;
    int grow = isA ? (row0 + rowlocal) : (col0 + rowlocal);
    bool valid = inb && (grow < (isA ? M : N));
    int rowb=rowlocal>>4, lr=rowlocal&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase = smem + (isA?0:SA_WORDS) + frag_base + r*16 + (hi<<1);
    const __mt_bfloat16* gbase = valid ? ((isA?A:B) + (int64_t)grow*K + kc*16) : nullptr;
    if(inb && !valid) zero_chunk(dbase);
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

// 1-col/thread epilogue (bitwise identical reduction order + SiLU/inject rules).
// No-sync dummy shared keeps kernel in shared-memory class (~19us transition).
template<int SPLITS>
__global__ void __launch_bounds__(256) hc_lane2_epilogue(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M,int N,int use_combine)
{
    __shared__ volatile uint32_t _sm_pad[4];
    uint32_t _pi = (uint32_t)threadIdx.x & 3u;
    _sm_pad[_pi] = (uint32_t)(threadIdx.x + blockIdx.x + 1u);
    __syncthreads();
    uint32_t _keep = _sm_pad[_pi];
    if(_keep == 0xDEADBEEFu) lora[0] = f2bf((float)_keep);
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
    }else if(use_combine && col<LORA_N+HC_N){
        inj[(int64_t)row*HC_N+(col-LORA_N)]=f2bf(v);
    }
}

template<int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD>
static inline int launch_gemm(const void* A,const void* B,void* part,int M,int N,int splits,musaStream_t st){
    dim3 grid((M+BM-1)/BM,(N+BN-1)/BN,splits);
    hc_lane2_down_kernel<BM,BN,BK,NW,NWM,NWN,PAD><<<grid,NW*128,0,st>>>(
        (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N,splits);
    return (int)musaGetLastError();
}
static inline int launch_gemm_dispatch(const void* A,const void* B,void* part,int M,int N,int splits,musaStream_t st){
    if(M>64 && M<=192){
        return launch_gemm<48,48,64,3,1,3,4>(A,B,part,M,N,splits,st);
    }
    return launch_gemm<32,32,64,2,2,1,4>(A,B,part,M,N,splits,st);
}
#define HH_EPI(SP) do{ int total=M*N; hc_lane2_epilogue<SP><<<(total+255)/256,256,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,use_combine); }while(0)

extern "C" int hc_lane_down_launch(
    const void* A,const void* B,void* partial,void* lora,void* inj,
    int M,int N,int use_combine,int splits,void* stream_ptr)
{
    if(M<=0) return 0;
    if(A==nullptr||B==nullptr||partial==nullptr||lora==nullptr) return -80;
    if(use_combine && inj==nullptr) return -81;
    musaStream_t st=(musaStream_t)stream_ptr;
    int rc=launch_gemm_dispatch(A,B,partial,M,N,splits,st);
    if(rc!=0) return rc;
    if(splits==4){ HH_EPI(4); }
    else if(splits==8){ HH_EPI(8); }
    else if(splits==16){ HH_EPI(16); }
    else if(splits==32){ HH_EPI(32); }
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
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(splits!=4&&splits!=8&&splits!=16&&splits!=32) return -82;
    return launch_gemm_dispatch(A,B,partial,M,N,splits,st);
}
extern "C" int hc_lane_epi_only(int splits,const void* partial,void* lora,void* inj,int M,int N,int uc,void* stream_ptr){
    int use_combine=uc;
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(splits==4){ HH_EPI(4); }
    else if(splits==8){ HH_EPI(8); }
    else if(splits==16){ HH_EPI(16); }
    else if(splits==32){ HH_EPI(32); }
    else return -82;
    return (int)musaGetLastError();
}
#undef HH_EPI
// Compatibility stub: up GEMM is MUDNN or fused kernel in large lib.
extern "C" int hc_wmma_up_gate_launch(
    const void* lora,const void* up_weight,const void* xn,void* block_input,
    int M,void* stream_ptr)
{
    (void)lora;(void)up_weight;(void)xn;(void)block_input;(void)M;(void)stream_ptr;
    return -83;
}
