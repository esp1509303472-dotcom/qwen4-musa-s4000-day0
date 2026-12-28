#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float warp_sum32(float v){
    v+=__shfl_xor_sync(0xffffffffu,v,16,32); v+=__shfl_xor_sync(0xffffffffu,v,8,32);
    v+=__shfl_xor_sync(0xffffffffu,v,4,32); v+=__shfl_xor_sync(0xffffffffu,v,2,32);
    v+=__shfl_xor_sync(0xffffffffu,v,1,32); return v;
}
__device__ __forceinline__ void unpack_u4(uint4 v,float f[8]){
    uint32_t w[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int q=0;q<4;++q){uint32_t ww=w[q];f[2*q]=bits_to_float((ww&0xFFFFu)<<16);f[2*q+1]=bits_to_float(ww&0xFFFF0000u);}
}
// Combine norm: grid (S_PER_BLOCK groups, M) where SPR=2 streams per block.
template<int SPR>
__global__ void __launch_bounds__(256) opt2_combine(
    const __mt_bfloat16* __restrict__ residual,const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in,int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,__mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,int M,int is_mix,float eps)
{
    __shared__ float s_red[8];
    __shared__ float s_rrms;
    __shared__ float s_inj[SPR];
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, m=blockIdx.y;
    if(m>=M) return;
    const int s0=blockIdx.x*SPR;
    const int h0=tid*8;
    if(!is_mix && tid<SPR){
        float v=1.f;
        if(inject_in!=nullptr){
            float x=bf2f(inject_in[(int64_t)m*inject_row_stride+s0+tid]);
            v=2.f/(1.f+expf(-x/(float)HC_N));
        }
        s_inj[tid]=v;
    }
    __syncthreads();
    uint4 bv=make_uint4(0,0,0,0);
    if(!is_mix) bv=*reinterpret_cast<const uint4*>(block_output+(int64_t)m*HIDDEN_N+h0);
    float bf[8]; if(!is_mix) unpack_u4(bv,bf);
    #pragma unroll
    for(int k=0;k<SPR;++k){
        int s=s0+k;
        int64_t dbase=(int64_t)m*HYPER_D+s*HIDDEN_N+h0;
        uint4 rv=*reinterpret_cast<const uint4*>(residual+dbase);
        float rf[8]; unpack_u4(rv,rf);
        float ox[8]; float sum=0.f;
        if(is_mix){
            #pragma unroll
            for(int q=0;q<8;++q){ ox[q]=rf[q]; sum+=rf[q]*rf[q]; }
        } else {
            float inj=s_inj[k];
            __mt_bfloat16 ho[8];
            #pragma unroll
            for(int q=0;q<8;++q){
                float o=rf[q]+bf[q]*inj;
                __mt_bfloat16 ob=f2bf(o); float of=bf2f(ob);
                ox[q]=of; sum+=of*of; ho[q]=f2bf(of);
            }
            *reinterpret_cast<uint4*>(hidden_out+dbase)=*reinterpret_cast<const uint4*>(ho);
        }
        float ws=warp_sum32(sum);
        if(lane==0) s_red[warp]=ws;
        __syncthreads();
        if(tid==0){
            float tot=0.f;
            #pragma unroll
            for(int w=0;w<8;++w) tot+=s_red[w];
            s_rrms=rsqrtf(tot/(float)HIDDEN_N+eps);
        }
        __syncthreads();
        float rrms=s_rrms;
        uint4 wv=*reinterpret_cast<const uint4*>(norm_weight+s*HIDDEN_N+h0);
        float wf[8]; unpack_u4(wv,wf);
        __mt_bfloat16 y[8];
        #pragma unroll
        for(int q=0;q<8;++q){ float yy=ox[q]*rrms; yy+=yy*wf[q]; y[q]=f2bf(yy); }
        *reinterpret_cast<uint4*>(xn_out+dbase)=*reinterpret_cast<const uint4*>(y);
        __syncthreads();
    }
}
// gate mix vectorized CPT cols/thread; grid.x = ROWS_PER_TOKEN blocks per token
template<int CPT>
__global__ void __launch_bounds__(256) opt2_gate(
    const __mt_bfloat16* __restrict__ gate,const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,int M)
{
    const int tid=threadIdx.x;
    const int bpt=HIDDEN_N/(256*CPT);
    const int m=blockIdx.x/bpt;
    if(m>=M) return;
    const int h0=(blockIdx.x%bpt)*256*CPT+tid*CPT;
    float acc[CPT];
    #pragma unroll
    for(int q=0;q<CPT;++q) acc[q]=0.f;
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        int64_t base=(int64_t)m*HYPER_D+s*HIDDEN_N+h0;
        if(CPT==8){
            uint4 gv=*reinterpret_cast<const uint4*>(gate+base);
            uint4 xv=*reinterpret_cast<const uint4*>(xn+base);
            float gf[8],xf[8]; unpack_u4(gv,gf); unpack_u4(xv,xf);
            #pragma unroll
            for(int q=0;q<8;++q) acc[q]+=(1.f/(1.f+expf(-gf[q])))*xf[q];
        } else if(CPT==4){
            uint2 gv=*reinterpret_cast<const uint2*>(gate+base);
            uint2 xv=*reinterpret_cast<const uint2*>(xn+base);
            uint32_t gw[2]={gv.x,gv.y}, xw[2]={xv.x,xv.y};
            #pragma unroll
            for(int q=0;q<2;++q){
                float g0=bits_to_float((gw[q]&0xFFFFu)<<16),g1=bits_to_float(gw[q]&0xFFFF0000u);
                float x0=bits_to_float((xw[q]&0xFFFFu)<<16),x1=bits_to_float(xw[q]&0xFFFF0000u);
                acc[2*q]+=(1.f/(1.f+expf(-g0)))*x0;
                acc[2*q+1]+=(1.f/(1.f+expf(-g1)))*x1;
            }
        } else {
            #pragma unroll
            for(int q=0;q<CPT;++q){
                float g=bf2f(gate[base+q]); float x=bf2f(xn[base+q]);
                acc[q]+=(1.f/(1.f+expf(-g)))*x;
            }
        }
    }
    __mt_bfloat16 out[CPT];
    #pragma unroll
    for(int q=0;q<CPT;++q) out[q]=f2bf(acc[q]*0.25f);
    if(CPT==8) *reinterpret_cast<uint4*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(out);
    else if(CPT==4) *reinterpret_cast<uint2*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint2*>(out);
    else {
        #pragma unroll
        for(int q=0;q<CPT;++q) block_input[(int64_t)m*HIDDEN_N+h0+q]=out[q];
    }
}
extern "C" int opt2_combine_launch(int spr,const void* res,const void* blk,void* inj,int64_t istr,const void* nw,void* hid,void* xn,int M,int is_mix,float eps,void* stream_ptr){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(spr==2){
        dim3 g(HC_N/2,M);
        opt2_combine<2><<<g,256,0,st>>>((const __mt_bfloat16*)res,(const __mt_bfloat16*)blk,(const __mt_bfloat16*)inj,istr,(const __mt_bfloat16*)nw,(__mt_bfloat16*)hid,(__mt_bfloat16*)xn,M,is_mix,eps);
    } else if(spr==4){
        dim3 g(1,M);
        opt2_combine<4><<<g,256,0,st>>>((const __mt_bfloat16*)res,(const __mt_bfloat16*)blk,(const __mt_bfloat16*)inj,istr,(const __mt_bfloat16*)nw,(__mt_bfloat16*)hid,(__mt_bfloat16*)xn,M,is_mix,eps);
    } else return -170;
    return (int)musaGetLastError();
}
extern "C" int opt2_gate_launch(int cpt,const void* gate,const void* xn,void* bi,int M,void* stream_ptr){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(cpt==8){ opt2_gate<8><<<M*(HIDDEN_N/(256*8)),256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); }
    else if(cpt==4){ opt2_gate<4><<<M*(HIDDEN_N/(256*4)),256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); }
    else if(cpt==2){ opt2_gate<2><<<M*(HIDDEN_N/(256*2)),256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); }
    else if(cpt==1){ opt2_gate<1><<<M*(HIDDEN_N/256),256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)bi,M); }
    else return -171;
    return (int)musaGetLastError();
}
