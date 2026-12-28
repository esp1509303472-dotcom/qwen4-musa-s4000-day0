#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ void unpack2(uint32_t w,float f[2]){
    f[0]=bits_to_float((w&0xFFFFu)<<16); f[1]=bits_to_float(w&0xFFFF0000u);
}
__device__ __forceinline__ void unpack_u4(uint4 v,float f[8]){
    uint32_t w[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int q=0;q<4;++q) unpack2(w[q],&f[q*2]);
}

// ---------- Gate mix variants ----------
template<int TH,int EPT>
__global__ void __launch_bounds__(TH) gate_tmpl_kernel(
    const __mt_bfloat16* __restrict__ gate,const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,int M)
{
    __shared__ volatile uint32_t _sm_pad[4];
    if(threadIdx.x<4) _sm_pad[threadIdx.x]=(uint32_t)(threadIdx.x+blockIdx.x);
    __syncthreads();
    uint32_t keep=_sm_pad[threadIdx.x&3];
    if(keep==0xDEADBEEFu) block_input[0]=f2bf((float)keep);
    int m=blockIdx.y;
    if(m>=M) return;
    int h0=blockIdx.x*TH*EPT + threadIdx.x*EPT;
    const int64_t base=(int64_t)m*HYPER_D+h0;
    float acc[EPT];
    #pragma unroll
    for(int q=0;q<EPT;++q) acc[q]=0.0f;
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        int64_t idx=base+(int64_t)s*HIDDEN_N;
        float gf[EPT],xf[EPT];
        if(EPT==8){
            uint4 gv=*reinterpret_cast<const uint4*>(gate+idx);
            uint4 xv=*reinterpret_cast<const uint4*>(xn+idx);
            unpack_u4(gv,gf); unpack_u4(xv,xf);
        }else if(EPT==4){
            uint2 gv=*reinterpret_cast<const uint2*>(gate+idx);
            uint2 xv=*reinterpret_cast<const uint2*>(xn+idx);
            unpack2(gv.x,&gf[0]); unpack2(gv.y,&gf[2]);
            unpack2(xv.x,&xf[0]); unpack2(xv.y,&xf[2]);
        }else if(EPT==2){
            uint32_t gv=*reinterpret_cast<const uint32_t*>(gate+idx);
            uint32_t xv=*reinterpret_cast<const uint32_t*>(xn+idx);
            unpack2(gv,gf); unpack2(xv,xf);
        }else{
            gf[0]=bf2f(gate[idx]); xf[0]=bf2f(xn[idx]);
        }
        #pragma unroll
        for(int q=0;q<EPT;++q) acc[q]+=(1.0f/(1.0f+__expf(-gf[q])))*xf[q];
    }
    __mt_bfloat16 out[EPT];
    #pragma unroll
    for(int q=0;q<EPT;++q) out[q]=f2bf(acc[q]*0.25f);
    if(EPT==8) *reinterpret_cast<uint4*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(out);
    else if(EPT==4) *reinterpret_cast<uint2*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint2*>(out);
    else if(EPT==2) *reinterpret_cast<uint32_t*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint32_t*>(out);
    else block_input[(int64_t)m*HIDDEN_N+h0]=out[0];
}
extern "C" int hh_gate_test(int variant,const void* gate,const void* xn,void* bi,int M,void* stp){
    musaStream_t st=(musaStream_t)stp;
    #define GT(V,TH,EPT) if(variant==V){ dim3 g(HIDDEN_N/(TH*EPT),M); gate_tmpl_kernel<TH,EPT><<<g,TH,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); return (int)musaGetLastError(); }
    GT(0,256,1)      // original config
    GT(1,32,8)
    GT(2,64,4)
    GT(3,128,2)
    GT(4,64,8)       // grid 4,M? 64*8=512 ->4 blocks/row
    GT(5,128,4)      // 512 ->4 blocks/row
    GT(6,256,2)      // 512 ->4 blocks/row
    GT(7,32,4)       // 128 h/block ->16 blocks/row
    GT(8,64,2)       // 128 h/block ->16 blocks/row
    GT(9,128,1)      // 128 h/block ->16 blocks/row
    #undef GT
    return -1;
}

// ---------- Epilogue variants ----------
template<int SPLITS,int VEC,int TH>
__global__ void __launch_bounds__(TH) epi_tmpl_kernel(
    const float* __restrict__ partial,__mt_bfloat16* __restrict__ lora,__mt_bfloat16* __restrict__ inj,
    int M,int N,int uc)
{
    __shared__ volatile uint32_t _sm_pad[4];
    if(threadIdx.x<4) _sm_pad[threadIdx.x]=(uint32_t)(threadIdx.x+blockIdx.x);
    __syncthreads();
    uint32_t keep=_sm_pad[threadIdx.x&3];
    if(keep==0xDEADBEEFu) lora[0]=f2bf((float)keep);
    int nv=N/VEC;
    int idx=blockIdx.x*TH+threadIdx.x;
    int total=M*nv;
    if(idx>=total) return;
    int row=idx/nv; int c0=(idx-row*nv)*VEC;
    float vals[VEC];
    #pragma unroll
    for(int q=0;q<VEC;++q) vals[q]=0.0f;
    #pragma unroll
    for(int s=0;s<SPLITS;++s){
        const float* p=&partial[((int64_t)s*M+row)*N+c0];
        if(VEC==4){ float4 v=*reinterpret_cast<const float4*>(p); vals[0]+=v.x; vals[1]+=v.y; vals[2]+=v.z; vals[3]+=v.w; }
        else if(VEC==2){ float2 v=*reinterpret_cast<const float2*>(p); vals[0]+=v.x; vals[1]+=v.y; }
        else { vals[0]+=p[0]; }
    }
    if(c0<LORA_N){
        if(VEC==4){
            uint32_t out[2];
            #pragma unroll
            for(int q=0;q<2;++q){
                float b0=bf2f(f2bf(vals[q*2+0])); float x0=b0/(float)HC_N; float o0=x0/(1.0f+expf(-x0));
                float b1=bf2f(f2bf(vals[q*2+1])); float x1=b1/(float)HC_N; float o1=x1/(1.0f+expf(-x1));
                __mt_bfloat162 h=__floats2bfloat162_rn(o0,o1);
                out[q]=*reinterpret_cast<uint32_t*>(&h);
            }
            *reinterpret_cast<uint2*>(lora+(int64_t)row*LORA_N+c0)=make_uint2(out[0],out[1]);
        }else if(VEC==2){
            float b0=bf2f(f2bf(vals[0])); float x0=b0/(float)HC_N; float o0=x0/(1.0f+expf(-x0));
            float b1=bf2f(f2bf(vals[1])); float x1=b1/(float)HC_N; float o1=x1/(1.0f+expf(-x1));
            __mt_bfloat162 h=__floats2bfloat162_rn(o0,o1);
            *reinterpret_cast<uint32_t*>(lora+(int64_t)row*LORA_N+c0)=*reinterpret_cast<uint32_t*>(&h);
        }else{
            float b0=bf2f(f2bf(vals[0])); float x0=b0/(float)HC_N; float o0=x0/(1.0f+expf(-x0));
            lora[(int64_t)row*LORA_N+c0]=f2bf(o0);
        }
    }else if(uc){
        if(c0==LORA_N){
            if(VEC==4){
                __mt_bfloat162 h0=__floats2bfloat162_rn(vals[0],vals[1]);
                __mt_bfloat162 h1=__floats2bfloat162_rn(vals[2],vals[3]);
                *reinterpret_cast<uint2*>(inj+(int64_t)row*HC_N)=make_uint2(*reinterpret_cast<uint32_t*>(&h0),*reinterpret_cast<uint32_t*>(&h1));
            }else if(VEC==2){
                __mt_bfloat162 h0=__floats2bfloat162_rn(vals[0],vals[1]);
                *reinterpret_cast<uint32_t*>(inj+(int64_t)row*HC_N)=*reinterpret_cast<uint32_t*>(&h0);
            }else{
                inj[(int64_t)row*HC_N]=f2bf(vals[0]);
            }
        }else if(VEC==1 && c0<LORA_N+HC_N){
            inj[(int64_t)row*HC_N+(c0-LORA_N)]=f2bf(vals[0]);
        }else if(VEC==2 && c0==LORA_N+2){
            __mt_bfloat162 h1=__floats2bfloat162_rn(vals[0],vals[1]);
            *reinterpret_cast<uint32_t*>(inj+(int64_t)row*HC_N+2)=*reinterpret_cast<uint32_t*>(&h1);
        }
    }
}
extern "C" int hh_epi_test(int variant,int splits,const void* partial,void* lora,void* inj,int M,int N,int uc,void* stp){
    musaStream_t st=(musaStream_t)stp;
    #define ET(V,SP,VEC,TH) if(variant==V && splits==SP){ int tv=M*(N/VEC); epi_tmpl_kernel<SP,VEC,TH><<<(tv+TH-1)/TH,TH,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,uc); return (int)musaGetLastError(); }
    #define ETALL(V,VEC,TH) ET(V,4,VEC,TH) ET(V,8,VEC,TH) ET(V,16,VEC,TH) ET(V,32,VEC,TH)
    ETALL(0,4,256)
    ETALL(1,4,128)
    ETALL(2,4,64)
    ETALL(3,2,256)
    ETALL(4,2,128)
    ETALL(5,1,256)
    ETALL(6,1,128)
    ETALL(7,1,64)
    ETALL(8,4,512)
    ETALL(9,2,512)
    ETALL(10,1,512)
    #undef ETALL
    #undef ET
    return -1;
}
