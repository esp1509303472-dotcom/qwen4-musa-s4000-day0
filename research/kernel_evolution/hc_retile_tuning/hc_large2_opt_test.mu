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
__device__ __forceinline__ float warp_sum32(float v){
    v += __shfl_xor_sync(0xffffffffu,v,16,32);
    v += __shfl_xor_sync(0xffffffffu,v,8,32);
    v += __shfl_xor_sync(0xffffffffu,v,4,32);
    v += __shfl_xor_sync(0xffffffffu,v,2,32);
    v += __shfl_xor_sync(0xffffffffu,v,1,32);
    return v;
}
__device__ __forceinline__ void unpack_u4(uint4 v,float f[8]){
    uint32_t w[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int q=0;q<4;++q){
        uint32_t ww=w[q];
        f[q*2+0]=bits_to_float((ww&0xFFFFu)<<16);
        f[q*2+1]=bits_to_float(ww&0xFFFF0000u);
    }
}

// Variant A: one block per token, 1024 threads (4 streams x 256-thread groups),
// block_output staged once in shared.  Exact same arithmetic/reduction order.
__global__ void __launch_bounds__(1024) hc_combine_norm_m1_kernel(
    const __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in, int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,
    int M, int is_mix, float eps)
{
    __shared__ __align__(16) __mt_bfloat16 s_blk[HIDDEN_N];
    __shared__ float s_red[4][8];
    __shared__ float s_inj[4];
    __shared__ float s_rrms[4];
    const int tid=threadIdx.x;
    const int sl=tid>>8;
    const int lt=tid&255;
    const int warp=lt>>5, lane=lt&31;
    const int m=blockIdx.x;
    if(m>=M) return;
    if(!is_mix){
        const uint32_t* bp=reinterpret_cast<const uint32_t*>(block_output)+(int64_t)m*(HIDDEN_N/2);
        reinterpret_cast<uint32_t*>(s_blk)[tid]=bp[tid];
        if(lt==0){
            float x=bf2f(inject_in[(int64_t)m*inject_row_stride+sl]);
            s_inj[sl]=2.0f/(1.0f+expf(-x/(float)HC_N));
        }
    }
    __syncthreads();
    const int h0=lt*8;
    const int64_t dbase=(int64_t)m*HYPER_D + sl*HIDDEN_N + h0;
    const int64_t hbase=(int64_t)m*HIDDEN_N + h0;
    uint4 rv=*reinterpret_cast<const uint4*>(residual+dbase);
    float rf[8]; unpack_u4(rv,rf);
    float ox[8]; float local_sq=0.0f;
    if(is_mix){
        #pragma unroll
        for(int q=0;q<8;++q){ ox[q]=rf[q]; local_sq+=rf[q]*rf[q]; }
    }else{
        uint4 bv=*reinterpret_cast<const uint4*>(s_blk+h0);
        float bf[8]; unpack_u4(bv,bf);
        float inj=s_inj[sl];
        #pragma unroll
        for(int q=0;q<8;++q){
            float o=rf[q]+bf[q]*inj;
            __mt_bfloat16 ob=f2bf(o);
            float of=bf2f(ob);
            ox[q]=of; local_sq+=of*of;
        }
    }
    float ws=warp_sum32(local_sq);
    if(lane==0) s_red[sl][warp]=ws;
    __syncthreads();
    if(lt==0){
        float tot=0.0f;
        #pragma unroll
        for(int w=0;w<8;++w) tot+=s_red[sl][w];
        s_rrms[sl]=rsqrtf(tot/(float)HIDDEN_N+eps);
    }
    __syncthreads();
    float rrms=s_rrms[sl];
    uint4 wv=*reinterpret_cast<const uint4*>(norm_weight+sl*HIDDEN_N+h0);
    float wf[8]; unpack_u4(wv,wf);
    __mt_bfloat16 yout[8];
    #pragma unroll
    for(int q=0;q<8;++q){
        float y=ox[q]*rrms;
        y+=y*wf[q];
        yout[q]=f2bf(y);
    }
    *reinterpret_cast<uint4*>(xn_out+dbase)=*reinterpret_cast<const uint4*>(yout);
    if(!is_mix){
        __mt_bfloat16 hout[8];
        #pragma unroll
        for(int q=0;q<8;++q) hout[q]=f2bf(ox[q]);
        *reinterpret_cast<uint4*>(hidden_out+dbase)=*reinterpret_cast<const uint4*>(hout);
    }
}

// Variant B: grid (M,2), 512 threads (2 streams x 256-thread groups).
__global__ void __launch_bounds__(512) hc_combine_norm_m2_kernel(
    const __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in, int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,
    int M, int is_mix, float eps)
{
    __shared__ __align__(16) __mt_bfloat16 s_blk[HIDDEN_N];
    __shared__ float s_red[2][8];
    __shared__ float s_inj[2];
    __shared__ float s_rrms[2];
    const int tid=threadIdx.x;
    const int sl=tid>>8;
    const int lt=tid&255;
    const int warp=lt>>5, lane=lt&31;
    const int m=blockIdx.x;
    const int stream=blockIdx.y*2+sl;
    if(m>=M) return;
    if(!is_mix){
        const uint32_t* bp=reinterpret_cast<const uint32_t*>(block_output)+(int64_t)m*(HIDDEN_N/2);
        reinterpret_cast<uint32_t*>(s_blk)[tid]=bp[tid];
        reinterpret_cast<uint32_t*>(s_blk)[tid+512]=bp[tid+512];
        if(lt==0){
            float x=bf2f(inject_in[(int64_t)m*inject_row_stride+stream]);
            s_inj[sl]=2.0f/(1.0f+expf(-x/(float)HC_N));
        }
    }
    __syncthreads();
    const int h0=lt*8;
    const int64_t dbase=(int64_t)m*HYPER_D + stream*HIDDEN_N + h0;
    const int64_t hbase=(int64_t)m*HIDDEN_N + h0;
    uint4 rv=*reinterpret_cast<const uint4*>(residual+dbase);
    float rf[8]; unpack_u4(rv,rf);
    float ox[8]; float local_sq=0.0f;
    if(is_mix){
        #pragma unroll
        for(int q=0;q<8;++q){ ox[q]=rf[q]; local_sq+=rf[q]*rf[q]; }
    }else{
        uint4 bv=*reinterpret_cast<const uint4*>(s_blk+h0);
        float bf[8]; unpack_u4(bv,bf);
        float inj=s_inj[sl];
        #pragma unroll
        for(int q=0;q<8;++q){
            float o=rf[q]+bf[q]*inj;
            __mt_bfloat16 ob=f2bf(o);
            float of=bf2f(ob);
            ox[q]=of; local_sq+=of*of;
        }
    }
    float ws=warp_sum32(local_sq);
    if(lane==0) s_red[sl][warp]=ws;
    __syncthreads();
    if(lt==0){
        float tot=0.0f;
        #pragma unroll
        for(int w=0;w<8;++w) tot+=s_red[sl][w];
        s_rrms[sl]=rsqrtf(tot/(float)HIDDEN_N+eps);
    }
    __syncthreads();
    float rrms=s_rrms[sl];
    uint4 wv=*reinterpret_cast<const uint4*>(norm_weight+stream*HIDDEN_N+h0);
    float wf[8]; unpack_u4(wv,wf);
    __mt_bfloat16 yout[8];
    #pragma unroll
    for(int q=0;q<8;++q){
        float y=ox[q]*rrms;
        y+=y*wf[q];
        yout[q]=f2bf(y);
    }
    *reinterpret_cast<uint4*>(xn_out+dbase)=*reinterpret_cast<const uint4*>(yout);
    if(!is_mix){
        __mt_bfloat16 hout[8];
        #pragma unroll
        for(int q=0;q<8;++q) hout[q]=f2bf(ox[q]);
        *reinterpret_cast<uint4*>(hidden_out+dbase)=*reinterpret_cast<const uint4*>(hout);
    }
}

// Gate mix vectorized: grid(M), 256 threads x 8 h.
__global__ void __launch_bounds__(256) hc_gate_mix_v2_kernel(
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    __shared__ volatile uint32_t _sm_pad[4];
    if(threadIdx.x<4) _sm_pad[threadIdx.x]=(uint32_t)(threadIdx.x+blockIdx.x);
    __syncthreads();
    uint32_t keep=_sm_pad[threadIdx.x&3];
    if(keep==0xDEADBEEFu) block_input[0]=f2bf((float)keep);
    int m=blockIdx.x;
    if(m>=M) return;
    int h0=threadIdx.x*8;
    const int64_t base=(int64_t)m*HYPER_D + h0;
    float acc[8];
    #pragma unroll
    for(int q=0;q<8;++q) acc[q]=0.0f;
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        int64_t idx=base+(int64_t)s*HIDDEN_N;
        uint4 gv=*reinterpret_cast<const uint4*>(gate+idx);
        uint4 xv=*reinterpret_cast<const uint4*>(xn+idx);
        float gf[8], xf[8];
        unpack_u4(gv,gf); unpack_u4(xv,xf);
        #pragma unroll
        for(int q=0;q<8;++q){
            float g=gf[q];
            float x=xf[q];
            acc[q] += (1.0f/(1.0f+__expf(-g)))*x;
        }
    }
    __mt_bfloat16 out[8];
    #pragma unroll
    for(int q=0;q<8;++q) out[q]=f2bf(acc[q]*0.25f);
    *reinterpret_cast<uint4*>(block_input+(int64_t)m*HIDDEN_N+h0)=*reinterpret_cast<const uint4*>(out);
}

// Original variants for A/B (copy from track_f hc_fused_large.mu)
__global__ void __launch_bounds__(256) hc_combine_norm_orig(
    const __mt_bfloat16* __restrict__ residual,const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in,int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,__mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,int M,int is_mix,float eps)
{
    __shared__ float s_red[8]; __shared__ float s_inj; __shared__ float s_rrms;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int stream=blockIdx.x, m=blockIdx.y;
    if(m>=M) return;
    const int h0=tid*8;
    const int64_t dbase=(int64_t)m*HYPER_D+stream*HIDDEN_N+h0;
    const int64_t hbase=(int64_t)m*HIDDEN_N+h0;
    if(!is_mix){
        if(tid==0){ float v=1.0f; if(inject_in!=nullptr){float x=bf2f(inject_in[(int64_t)m*inject_row_stride+stream]); v=2.0f/(1.0f+expf(-x/(float)HC_N));} s_inj=v; }
        __syncthreads();
    }
    uint4 rv=*reinterpret_cast<const uint4*>(residual+dbase);
    float rf[8]; unpack_u4(rv,rf);
    float ox[8]; float local_sq=0.0f;
    if(is_mix){ for(int q=0;q<8;++q){ ox[q]=rf[q]; local_sq+=rf[q]*rf[q]; } }
    else {
        uint4 bv=*reinterpret_cast<const uint4*>(block_output+hbase);
        float bf[8]; unpack_u4(bv,bf); float inj=s_inj;
        for(int q=0;q<8;++q){ float o=rf[q]+bf[q]*inj; __mt_bfloat16 ob=f2bf(o); float of=bf2f(ob); ox[q]=of; local_sq+=of*of; }
    }
    float ws=warp_sum32(local_sq);
    if(lane==0) s_red[warp]=ws;
    __syncthreads();
    if(tid==0){ float tot=0; for(int w=0;w<8;++w) tot+=s_red[w]; s_rrms=rsqrtf(tot/(float)HIDDEN_N+eps); }
    __syncthreads();
    float rrms=s_rrms;
    uint4 wv=*reinterpret_cast<const uint4*>(norm_weight+stream*HIDDEN_N+h0);
    float wf[8]; unpack_u4(wv,wf);
    __mt_bfloat16 yout[8];
    for(int q=0;q<8;++q){ float y=ox[q]*rrms; y+=y*wf[q]; yout[q]=f2bf(y); }
    *reinterpret_cast<uint4*>(xn_out+dbase)=*reinterpret_cast<const uint4*>(yout);
    if(!is_mix){ __mt_bfloat16 hout[8]; for(int q=0;q<8;++q) hout[q]=f2bf(ox[q]); *reinterpret_cast<uint4*>(hidden_out+dbase)=*reinterpret_cast<const uint4*>(hout); }
}
__global__ void __launch_bounds__(256) hc_gate_mix_orig(
    const __mt_bfloat16* __restrict__ gate,const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,int M)
{
    int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=HIDDEN_N) return;
    int m=blockIdx.y;
    if(m>=M) return;
    const int64_t base=(int64_t)m*HYPER_D+h;
    float acc=0.0f;
    #pragma unroll
    for(int s=0;s<HC_N;++s){
        int64_t idx=base+(int64_t)s*HIDDEN_N;
        float g=bf2f(gate[idx]); float x=bf2f(xn[idx]);
        acc+=(1.0f/(1.0f+__expf(-g)))*x;
    }
    block_input[(int64_t)m*HIDDEN_N+h]=f2bf(acc*0.25f);
}

extern "C" int hh_combine_launch(int variant,
    const void* residual,const void* block_output,const void* inject_in,int64_t inject_row_stride,
    const void* norm_weight,void* hidden_out,void* xn_out,
    int M,int is_mix,float eps,void* stream_ptr)
{
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(variant==0){
        dim3 grid(HC_N,M);
        hc_combine_norm_orig<<<grid,256,0,st>>>((const __mt_bfloat16*)residual,(const __mt_bfloat16*)block_output,(const __mt_bfloat16*)inject_in,inject_row_stride,(const __mt_bfloat16*)norm_weight,(__mt_bfloat16*)hidden_out,(__mt_bfloat16*)xn_out,M,is_mix,eps);
    }else if(variant==1){
        hc_combine_norm_m1_kernel<<<M,1024,0,st>>>((const __mt_bfloat16*)residual,(const __mt_bfloat16*)block_output,(const __mt_bfloat16*)inject_in,inject_row_stride,(const __mt_bfloat16*)norm_weight,(__mt_bfloat16*)hidden_out,(__mt_bfloat16*)xn_out,M,is_mix,eps);
    }else if(variant==2){
        dim3 grid(M,2);
        hc_combine_norm_m2_kernel<<<grid,512,0,st>>>((const __mt_bfloat16*)residual,(const __mt_bfloat16*)block_output,(const __mt_bfloat16*)inject_in,inject_row_stride,(const __mt_bfloat16*)norm_weight,(__mt_bfloat16*)hidden_out,(__mt_bfloat16*)xn_out,M,is_mix,eps);
    }else return -1;
    return (int)musaGetLastError();
}
extern "C" int hh_gate_launch(int variant,const void* gate,const void* xn,void* block_input,int M,void* stream_ptr){
    if(M<=0) return 0;
    musaStream_t st=(musaStream_t)stream_ptr;
    if(variant==0){
        dim3 grid(HIDDEN_N/256,M);
        hc_gate_mix_orig<<<grid,256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)block_input,M);
    }else if(variant==1){
        hc_gate_mix_v2_kernel<<<M,256,0,st>>>((const __mt_bfloat16*)gate,(const __mt_bfloat16*)xn,(__mt_bfloat16*)block_input,M);
    }else return -1;
    return (int)musaGetLastError();
}
