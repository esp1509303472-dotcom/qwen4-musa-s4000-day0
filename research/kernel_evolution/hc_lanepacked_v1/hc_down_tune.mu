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

// proper version with KCHUNKS
template<int KCHUNKS,int STRIDE>
__device__ __forceinline__ void store_chunk(uint32_t* s,int row_local,int kc,uint4 v0,uint4 v1){
    int rowb=row_local>>4, lr=row_local&15, hi=lr>>3, r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*STRIDE;
    uint32_t w[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        int lane=r*4+q;
        uint32_t* dst=s+frag_base+lane*4+(hi<<1);
        *reinterpret_cast<uint2*>(dst)=make_uint2(w[q],w[4+q]);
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

// STORE: 0 shared tile, 1 direct row-major global, 2 direct lane-major subtile global
template<int SPLITS,int BM,int BN,int BK,int NW,int NWM,int NWN,int PAD,int STORE>
__global__ void __launch_bounds__(NW*128) tune_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M,int N)
{
    constexpr int THREADS=NW*128;
    constexpr int K=8192, KCH=K/SPLITS, KCHUNKS=BK/16;
    constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS;
    constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16;
    constexpr int FSTRIDE=128+PAD;
    constexpr int SFRAGS=(BM/16)*KCHUNKS;
    constexpr int SA_WORDS=SFRAGS*FSTRIDE;
    constexpr int SFRAGSB=(BN/16)*KCHUNKS;
    constexpr int SB_WORDS=SFRAGSB*FSTRIDE;
    constexpr int TILE_WORDS=BM*BN;
    constexpr int SMEM_WORDS=(STORE==0)?(((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS):(SA_WORDS+SB_WORDS);
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    uint32_t* sA=smem;
    uint32_t* sB=smem+SA_WORDS;
    const int tid=threadIdx.x;
    const int wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM, col0=blockIdx.y*BN, split=blockIdx.z;
    const int k_begin=split*KCH, k_end=k_begin+KCH;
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
                int kc=idx%KCHUNKS; int row_local=idx/KCHUNKS; int row=row0+row_local;
                uint4 v0=make_uint4(0,0,0,0),v1=make_uint4(0,0,0,0);
                if(row<M){
                    const __mt_bfloat16* src=A+(int64_t)row*K+k0+kc*16;
                    v0=*reinterpret_cast<const uint4*>(src);
                    v1=*reinterpret_cast<const uint4*>(src+8);
                }
                store_chunk<KCHUNKS,FSTRIDE>(sA,row_local,kc,v0,v1);
            }else{
                int j=idx-NA; int kc=j%KCHUNKS; int col_local=j/KCHUNKS; int col=col0+col_local;
                uint4 v0=make_uint4(0,0,0,0),v1=make_uint4(0,0,0,0);
                if(col<N){
                    const __mt_bfloat16* src=B+(int64_t)col*K+k0+kc*16;
                    v0=*reinterpret_cast<const uint4*>(src);
                    v1=*reinterpret_cast<const uint4*>(src+8);
                }
                store_chunk<KCHUNKS,FSTRIDE>(sB,col_local,kc,v0,v1);
            }
        }
        __syncthreads();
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
        __syncthreads();
    }
    if(STORE==0){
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
    }else if(STORE==1){
        if(ltid<32){
            int lane=ltid;
            int lr_row=lane>>3, lc_col=lane&7;
            bool full=(row0+BM<=M)&&(col0+BN<=N);
            #pragma unroll
            for(int i=0;i<NR;++i){
                #pragma unroll
                for(int j=0;j<NC;++j){
                    float* cf=reinterpret_cast<float*>(&c[i*NC+j]);
                    int sub_row=wrow0+i*16, sub_col=wcol0+j*16;
                    #pragma unroll
                    for(int k=0;k<8;++k){
                        int rr=sub_row+lr_row+((k>>1)<<2);
                        int cc=sub_col+lc_col+((k&1)<<3);
                        if(full){
                            partial[((int64_t)split*M+row0+rr)*N+col0+cc]=cf[k];
                        }else{
                            int gr=row0+rr, gc=col0+cc;
                            if(gr<M&&gc<N) partial[((int64_t)split*M+gr)*N+gc]=cf[k];
                        }
                    }
                }
            }
        }
    }else if(STORE==2){
        // reserved
        if(tid==999999) partial[0]=1.0f;
    }
}

template<int SPLITS>
__global__ void tune_epilogue(const float* __restrict__ partial,__mt_bfloat16* lora,__mt_bfloat16* inj,int M,int N,int uc){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int total=M*N;
    if(idx>=total) return;
    int row=idx/N, col=idx-row*N;
    float v=0.0f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s) v+=partial[((int64_t)s*M+row)*N+col];
    if(col<LORA_N){
        float bv=bf2f(f2bf(v)); float x=bv/(float)HC_N;
        lora[(int64_t)row*LORA_N+col]=f2bf(x/(1.0f+expf(-x)));
    }else if(uc){ int ii=col-LORA_N; if(ii<HC_N) inj[(int64_t)row*HC_N+ii]=f2bf(v); }
}

#define DISP(V,SP,BM,BN,BK,NW,NWM,NWN,PAD,STORE) \
    if(variant==V && splits==SP){ \
        dim3 g((M+BM-1)/BM,(N+BN-1)/BN,SP); \
        tune_kernel<SP,BM,BN,BK,NW,NWM,NWN,PAD,STORE><<<g,NW*128,0,st>>>( \
            (const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)part,M,N); return (int)musaGetLastError(); }

#define ALLV(SP) \
    DISP(0,SP,32,32,32,1,1,1,0,0) \
    DISP(1,SP,32,32,32,1,1,1,0,1) \
    DISP(2,SP,32,32,32,1,1,1,4,1) \
    DISP(3,SP,64,32,32,1,1,1,0,1) \
    DISP(4,SP,32,64,32,1,1,1,0,1) \
    DISP(5,SP,64,64,32,1,1,1,0,1) \
    DISP(6,SP,64,64,64,4,2,2,0,0) \
    DISP(7,SP,64,64,64,4,2,2,0,1) \
    DISP(8,SP,64,64,32,4,2,2,0,1) \
    DISP(9,SP,64,32,32,2,2,1,0,1) \
    DISP(10,SP,32,64,32,2,1,2,0,1) \
    DISP(11,SP,64,32,64,2,2,1,0,1) \
    DISP(12,SP,32,64,64,2,1,2,0,1) \
    DISP(13,SP,64,128,32,4,2,2,0,1) \
    DISP(14,SP,64,128,64,4,2,2,0,1) \
    DISP(15,SP,128,64,32,4,4,1,0,1) \
    DISP(16,SP,128,64,64,4,4,1,0,1) \
    DISP(17,SP,64,64,32,2,2,1,0,1) \
    DISP(18,SP,64,64,64,2,2,1,0,1) \
    DISP(19,SP,64,64,64,2,1,2,0,1) \
    DISP(20,SP,32,128,32,4,1,4,0,1) \
    DISP(21,SP,128,32,32,4,4,1,0,1) \
    DISP(22,SP,64,64,64,4,2,2,4,1) \
    DISP(23,SP,64,128,32,4,2,2,4,1) \
    DISP(24,SP,64,64,64,4,2,2,4,0) \
    DISP(25,SP,64,64,64,4,2,2,8,0) \
    DISP(26,SP,64,64,64,4,2,2,16,0) \
    DISP(27,SP,64,64,32,4,2,2,4,0) \
    DISP(28,SP,64,64,32,4,2,2,0,0) \
    DISP(29,SP,64,64,128,4,2,2,0,0) \
    DISP(30,SP,64,128,64,4,2,2,0,0) \
    DISP(31,SP,128,64,64,4,4,1,0,0) \
    DISP(32,SP,96,64,64,4,2,2,0,0) \
    DISP(33,SP,64,128,32,4,2,2,0,0) \
    DISP(34,SP,128,64,32,4,4,1,0,0) \
    DISP(35,SP,32,64,64,2,1,2,0,0) \
    DISP(36,SP,64,32,64,2,2,1,0,0) \
    DISP(37,SP,32,32,64,1,1,1,0,0) \
    DISP(38,SP,64,64,64,8,4,2,0,0) \
    DISP(40,SP,64,64,64,4,2,2,1,0) \
    DISP(41,SP,64,64,64,4,2,2,2,0) \
    DISP(42,SP,64,64,64,4,2,2,3,0) \
    DISP(43,SP,64,64,64,4,2,2,5,0) \
    DISP(44,SP,64,64,64,4,2,2,6,0) \
    DISP(45,SP,64,64,64,4,2,2,7,0) \
    DISP(46,SP,64,64,64,4,2,2,12,0) \
    DISP(47,SP,64,64,64,4,2,2,32,0)

extern "C" int tune_gemm(int variant,const void* A,const void* B,void* part,int M,int N,int splits,void* stp){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stp;
    if(splits==4){ALLV(4)}
    else if(splits==8){ALLV(8)}
    else if(splits==16){ALLV(16)}
    else if(splits==32){ALLV(32)}
    else return -82;
    return -77;
}
extern "C" int tune_launch(int variant,const void* A,const void* B,void* part,void* lora,void* inj,int M,int N,int uc,int splits,void* stp){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stp;
    if(splits==4){ALLV(4)}
    else if(splits==8){ALLV(8)}
    else if(splits==16){ALLV(16)}
    else if(splits==32){ALLV(32)}
    else return -82;
    int total=M*N;
    #define EP(SP) if(splits==SP) tune_epilogue<SP><<<(total+255)/256,256,0,st>>>((const float*)part,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,uc)
    EP(4); else EP(8); else EP(16); else EP(32);
    return (int)musaGetLastError();
}
