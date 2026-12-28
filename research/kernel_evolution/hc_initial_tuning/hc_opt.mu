// HC/QSA v2: one-block-per-token combine_norm + vectorized gate_mix.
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
    v+=__shfl_xor_sync(0xffffffffu,v,16,32);
    v+=__shfl_xor_sync(0xffffffffu,v,8,32);
    v+=__shfl_xor_sync(0xffffffffu,v,4,32);
    v+=__shfl_xor_sync(0xffffffffu,v,2,32);
    v+=__shfl_xor_sync(0xffffffffu,v,1,32);
    return v;
}
__device__ __forceinline__ void unpack_u4(uint4 v,float f[8]){
    uint32_t w[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        uint32_t ww=w[q];
        f[2*q]=bits_to_float((ww&0xFFFFu)<<16);
        f[2*q+1]=bits_to_float(ww&0xFFFF0000u);
    }
}
__global__ void __launch_bounds__(256) hc_opt_combine_norm_kernel(
    const __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in,
    int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,
    int M, int is_mix, float eps)
{
    __shared__ float s_red[8][4];
    __shared__ float s_rrms[4];
    __shared__ float s_inj[4];
    const int tid=threadIdx.x;
    const int warp=tid>>5, lane=tid&31;
    const int m=blockIdx.x;
    if(m>=M) return;
    const int h0=tid*8;
    if(!is_mix && tid<4){
        float v=1.0f;
        if(inject_in!=nullptr){
            float x=bf2f(inject_in[(int64_t)m*inject_row_stride+tid]);
            v=2.0f/(1.0f+expf(-x/(float)HC_N));
        }
        s_inj[tid]=v;
    }
    __syncthreads();
    uint4 bv=make_uint4(0,0,0,0);
    if(!is_mix) bv=*reinterpret_cast<const uint4*>(block_output+(int64_t)m*HIDDEN_N+h0);
    float ox[HC_N][8];
    float ss[HC_N];
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        uint4 rv=*reinterpret_cast<const uint4*>(residual+(int64_t)m*HYPER_D+s*HIDDEN_N+h0);
        float rf[8]; unpack_u4(rv,rf);
        float sum=0.f;
        if(is_mix){
            #pragma unroll
            for(int q=0;q<8;++q){ ox[s][q]=rf[q]; sum+=rf[q]*rf[q]; }
        } else {
            float bf[8]; unpack_u4(bv,bf);
            float inj=s_inj[s];
            __mt_bfloat16 ho[8];
            #pragma unroll
            for(int q=0;q<8;++q){
                float o=rf[q]+bf[q]*inj;
                __mt_bfloat16 ob=f2bf(o);
                float of=bf2f(ob);
                ox[s][q]=of; sum+=of*of; ho[q]=f2bf(of);
            }
            *reinterpret_cast<uint4*>(hidden_out+(int64_t)m*HYPER_D+s*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(ho);
        }
        ss[s]=sum;
    }
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        float ws=warp_sum32(ss[s]);
        if(lane==0) s_red[warp][s]=ws;
    }
    __syncthreads();
    if(tid<HC_N){
        float tot=0.f;
        #pragma unroll
        for(int w=0;w<8;++w) tot+=s_red[w][tid];
        s_rrms[tid]=rsqrtf(tot/(float)HIDDEN_N+eps);
    }
    __syncthreads();
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        uint4 wv=*reinterpret_cast<const uint4*>(norm_weight+s*HIDDEN_N+h0);
        float wf[8]; unpack_u4(wv,wf);
        float rrms=s_rrms[s];
        __mt_bfloat16 y[8];
        #pragma unroll
        for(int q=0;q<8;++q){
            float yy=ox[s][q]*rrms;
            yy+=yy*wf[q];
            y[q]=f2bf(yy);
        }
        *reinterpret_cast<uint4*>(xn_out+(int64_t)m*HYPER_D+s*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(y);
    }
}

__global__ void __launch_bounds__(256) hc_opt_gate_mix_kernel(
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    const int tid=threadIdx.x;
    const int m=blockIdx.x;
    if(m>=M) return;
    const int h0=tid*8;
    float acc[8];
    #pragma unroll
    for(int q=0;q<8;++q) acc[q]=0.f;
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        int64_t base=(int64_t)m*HYPER_D+s*HIDDEN_N+h0;
        uint4 gv=*reinterpret_cast<const uint4*>(gate+base);
        uint4 xv=*reinterpret_cast<const uint4*>(xn+base);
        float gf[8],xf[8]; unpack_u4(gv,gf); unpack_u4(xv,xf);
        #pragma unroll
        for(int q=0;q<8;++q){
            float sig=1.0f/(1.0f+expf(-gf[q]));
            acc[q]+=sig*xf[q];
        }
    }
    __mt_bfloat16 out[8];
    #pragma unroll
    for(int q=0;q<8;++q) out[q]=f2bf(acc[q]*0.25f);
    *reinterpret_cast<uint4*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(out);
}

extern "C" int hc_opt_combine_norm_launch(
    const void* residual,const void* block_output,void* inject_in,int64_t inject_row_stride,
    const void* norm_weight,void* hidden_out,void* xn_out,
    int M,int is_mix,float eps,void* stream_ptr)
{
    if(M<=0) return 0;
    if(residual==nullptr||norm_weight==nullptr||xn_out==nullptr) return -160;
    if(!is_mix && block_output==nullptr) return -161;
    musaStream_t st=(musaStream_t)stream_ptr;
    hc_opt_combine_norm_kernel<<<M,256,0,st>>>(
        (const __mt_bfloat16*)residual,(const __mt_bfloat16*)block_output,
        (const __mt_bfloat16*)inject_in,inject_row_stride,
        (const __mt_bfloat16*)norm_weight,(__mt_bfloat16*)hidden_out,
        (__mt_bfloat16*)xn_out,M,is_mix,eps);
    return (int)musaGetLastError();
}
extern "C" int hc_opt_gate_mix_launch(
    const void* gate,const void* xn,void* block_input,int M,void* stream_ptr)
{
    if(M<=0) return 0;
    if(gate==nullptr||xn==nullptr||block_input==nullptr) return -162;
    musaStream_t st=(musaStream_t)stream_ptr;
    hc_opt_gate_mix_kernel<<<M,256,0,st>>>(
        (const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)block_input,M);
    return (int)musaGetLastError();
}
