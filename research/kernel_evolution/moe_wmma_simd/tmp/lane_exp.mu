#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
#define BLOCK_M 16
#define THREADS 128
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x){unsigned short t=*reinterpret_cast<unsigned short*>(&x);return bits_to_float(((uint32_t)t)<<16);}
__device__ __forceinline__ float silu_f(float x){return x/(1.0f+expf(-x));}
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u){__mt_bfloat162 r;*reinterpret_cast<uint32_t*>(&r)=u;return r;}
__device__ __forceinline__ uint32_t bf162_u32(__mt_bfloat162 x){return *reinterpret_cast<uint32_t*>(&x);}
__device__ __forceinline__ void unpack_word_simd(uint32_t w, __mt_bfloat162 sc2, uint32_t* o){
    const __mt_bfloat162 one2=as_bf162(0x3F803F80u);
    const __mt_bfloat162 neg136=as_bf162(0xC308C308u);
    uint32_t p01=((w&0xFu)|((w<<12)&0x000F0000u))|0x43004300u;
    uint32_t p23=(((w>>8)&0xFu)|((w<<4)&0x000F0000u))|0x43004300u;
    uint32_t p45=(((w>>16)&0xFu)|((w>>4)&0x000F0000u))|0x43004300u;
    uint32_t p67=(((w>>24)&0xFu)|((w>>12)&0x000F0000u))|0x43004300u;
    o[0]=bf162_u32(__hmul2(__hfma2(as_bf162(p01),one2,neg136),sc2));
    o[1]=bf162_u32(__hmul2(__hfma2(as_bf162(p23),one2,neg136),sc2));
    o[2]=bf162_u32(__hmul2(__hfma2(as_bf162(p45),one2,neg136),sc2));
    o[3]=bf162_u32(__hmul2(__hfma2(as_bf162(p67),one2,neg136),sc2));
}
// fp32 reference unpack for perf A/B (not used by default)
__device__ __forceinline__ void unpack_word_fp32(uint32_t w, float sc, uint32_t* o){
    #pragma unroll
    for(int q=0;q<4;++q){
        float a=(bits_to_float(0x4B000000u|((w>>(8*q))&0xFu))-8388616.0f)*sc;
        float b=(bits_to_float(0x4B000000u|((w>>(8*q+4))&0xFu))-8388616.0f)*sc;
        o[q]=bf162_u32(__floats2bfloat162_rn(a,b));
    }
}
__device__ __forceinline__ void do_unpack(uint32_t w, __mt_bfloat162 sc2, float sc, uint32_t* o){
#ifdef USE_FP32_UNPACK
    unpack_word_fp32(w, sc, o);
#else
    (void)sc; unpack_word_simd(w, sc2, o);
#endif
}
__global__ void __launch_bounds__(256) align_kernel(
    const int32_t* __restrict__ topk_ids,int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,int32_t* __restrict__ num_padded,int routes,int E){
    __shared__ int counts[256]; __shared__ int scan[256]; __shared__ int cursor[256];
    int tid=threadIdx.x; counts[tid]=0; __syncthreads();
    for(int i=tid;i<routes;i+=blockDim.x){int e=topk_ids[i]; if(e>=0&&e<E) atomicAdd(&counts[e],1);} __syncthreads();
    int padded=0; if(tid<E){int c=counts[tid]; padded=((c+15)/16)*16; scan[tid]=padded;} else scan[tid]=0;
    __syncthreads();
    #pragma unroll
    for(int off=1;off<256;off<<=1){int v=(tid>=off)?scan[tid-off]:0; __syncthreads(); scan[tid]+=v; __syncthreads();}
    int total=scan[255]; int start=(tid<E)?(scan[tid]-padded):0;
    if(tid<E){cursor[tid]=start; int nb=padded>>4; int b0=start>>4; for(int j=0;j<nb;++j) expert_ids[b0+j]=tid;}
    for(int i=tid;i<total;i+=blockDim.x) sorted_ids[i]=-1; __syncthreads();
    for(int i=tid;i<routes;i+=blockDim.x){int e=topk_ids[i]; if(e>=0&&e<E){int pos=atomicAdd(&cursor[e],1); sorted_ids[pos]=i;}}
    __syncthreads(); if(tid==0) num_padded[0]=total;
}
// ---------------- w13 lane-packed ----------------
__global__ void __launch_bounds__(THREADS,5) w13_kernel(
    const __mt_bfloat16* __restrict__ hidden,const uint8_t* __restrict__ w13,
    const float* __restrict__ s13,const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,const int32_t* __restrict__ num_padded,
    __mt_bfloat16* __restrict__ act){
    const int Hc=2048,Ic=128;
    constexpr int BK=64;
    __shared__ __align__(32) uint32_t sA[4*128];       // 4 ktiles x 512B
    __shared__ __align__(32) uint32_t sB[16*128];      // 4 nt x 4 ktiles x 512B
    int m_block=blockIdx.x; int nblocks=num_padded[0]>>4;
    if(m_block>=nblocks) return; int expert=expert_ids[m_block]; if(expert<0) return;
    int tid=threadIdx.x; int y=blockIdx.y; int n0=y*32;
    int arow=tid>>3; int ch=tid&7; int ktA=ch>>1; int koff8=ch&1;
    int brow=tid>>1; int bhalf=tid&1;
    int ntB=brow>>4; int rin=brow&15; int hi=rin>>3; int lrow=rin&7;
    int grow=(brow<32)?(n0+brow):(128+n0+(brow-32));
    const uint8_t* wrow=w13+((int64_t)expert*256+grow)*(Hc>>1);
    const float* srow=s13+((int64_t)expert*256+grow)*(Hc>>6);
    int rA=sorted_ids[m_block*16+arow]; int tokA=(rA>=0)?(rA>>3):0;
    const __mt_bfloat16* Arow=(rA>=0)?(hidden+(int64_t)tokA*Hc):nullptr;
    fragment<accumulator,16,16,16,float> c0,c1,c2,c3;
    fill_fragment(c0,0.f); fill_fragment(c1,0.f); fill_fragment(c2,0.f); fill_fragment(c3,0.f);
    #pragma unroll 1
    for(int tile=0;tile<32;++tile){
        uint4 av=make_uint4(0,0,0,0);
        if(Arow!=nullptr) av=*reinterpret_cast<const uint4*>(Arow+tile*BK+ch*8);
        int ua=((arow>>3)<<1)+koff8; int laneA=(arow&7)*4;
        uint32_t* pdstA=sA+ktA*128+ua;
        pdstA[(laneA+0)*4]=av.x; pdstA[(laneA+1)*4]=av.y; pdstA[(laneA+2)*4]=av.z; pdstA[(laneA+3)*4]=av.w;
        uint4 raw=*reinterpret_cast<const uint4*>(wrow+tile*(BK>>1)+bhalf*16);
        float sc=srow[tile]; __mt_bfloat162 sc2=__float2bfloat162_rn(sc);
        uint32_t ox[4],oy[4],oz[4],ow[4];
        do_unpack(raw.x,sc2,sc,ox); do_unpack(raw.y,sc2,sc,oy);
        do_unpack(raw.z,sc2,sc,oz); do_unpack(raw.w,sc2,sc,ow);
        int kt0=bhalf*2; int uB=hi*2;
        int laneB=(lrow*4)*4+uB;
        uint32_t* pb0=sB+(ntB*4+kt0)*128+laneB;
        uint32_t* pb1=sB+(ntB*4+kt0+1)*128+laneB;
        #pragma unroll
        for(int q=0;q<4;++q){
            *reinterpret_cast<uint2*>(pb0+q*4)=make_uint2(ox[q],oy[q]);
            *reinterpret_cast<uint2*>(pb1+q*4)=make_uint2(oz[q],ow[q]);
        }
        __syncthreads();
        if(tid<32){
            int lane=tid;
            #pragma unroll
            for(int kk=0;kk<4;++kk){
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
                fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
                uint4 va=*reinterpret_cast<const uint4*>(sA+(kk*32+lane)*4);
                uint32_t* fa=reinterpret_cast<uint32_t*>(&a); fa[0]=va.x; fa[1]=va.y; fa[2]=va.z; fa[3]=va.w;
                #pragma unroll
                for(int nt=0;nt<4;++nt){
                    uint4 vb=*reinterpret_cast<const uint4*>(sB+((nt*4+kk)*32+lane)*4);
                    uint32_t* fb=reinterpret_cast<uint32_t*>(&b); fb[0]=vb.x; fb[1]=vb.y; fb[2]=vb.z; fb[3]=vb.w;
                    if(nt==0) mma_sync(c0,a,b,c0);
                    else if(nt==1) mma_sync(c1,a,b,c1);
                    else if(nt==2) mma_sync(c2,a,b,c2);
                    else mma_sync(c3,a,b,c3);
                }
            }
        }
        __syncthreads();
    }
    float* tilebuf=reinterpret_cast<float*>(sB);
    if(tid<32){
        store_matrix_sync(tilebuf+0*256,c0,16,mem_row_major);
        store_matrix_sync(tilebuf+1*256,c1,16,mem_row_major);
        store_matrix_sync(tilebuf+2*256,c2,16,mem_row_major);
        store_matrix_sync(tilebuf+3*256,c3,16,mem_row_major);
    }
    __syncthreads();
    {
        int erow=tid>>3; int ecol0=(tid&7)*4;
        int rr=sorted_ids[m_block*16+erow];
        if(rr>=0){
            int t=ecol0>>4; int cc=ecol0&15; uint32_t out2[2];
            #pragma unroll
            for(int q=0;q<2;++q){
                float g0=tilebuf[(t*256)+erow*16+cc+q*2+0];
                float g1=tilebuf[(t*256)+erow*16+cc+q*2+1];
                float u0=tilebuf[((2+t)*256)+erow*16+cc+q*2+0];
                float u1=tilebuf[((2+t)*256)+erow*16+cc+q*2+1];
                __mt_bfloat162 v=__floats2bfloat162_rn(silu_f(g0)*u0,silu_f(g1)*u1);
                out2[q]=bf162_u32(v);
            }
            *reinterpret_cast<uint2*>(act+(int64_t)rr*Ic+n0+ecol0)=make_uint2(out2[0],out2[1]);
        }
    }
}
// ---------------- w2 lane-packed ----------------
__global__ void __launch_bounds__(THREADS,3) w2_kernel(
    const __mt_bfloat16* __restrict__ act,const uint8_t* __restrict__ w2,
    const float* __restrict__ s2,const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,const int32_t* __restrict__ num_padded,
    const void* __restrict__ topk_weights,int weights_bf16,__mt_bfloat16* __restrict__ y_buf){
    const int Hc=2048,Ic=128;
    __shared__ __align__(32) uint32_t sA[8*128];   // 8 ktiles x512B = 4096B
    __shared__ __align__(32) uint32_t sB[32*128];  // 4 nt x8 ktiles x512B = 16384B
    int m_block=blockIdx.x; int nblocks=num_padded[0]>>4;
    if(m_block>=nblocks) return; int expert=expert_ids[m_block]; if(expert<0) return;
    int tid=threadIdx.x; int n0=blockIdx.y*64;
#ifndef SKIP_STAGE
    int arow=tid>>3; int ahalf=tid&7;
    int rA=sorted_ids[m_block*16+arow];
    int hiA=arow>>3; int laneAbase=(arow&7)*4;
    uint4 av0=make_uint4(0,0,0,0),av1=make_uint4(0,0,0,0);
    if(rA>=0){
        const __mt_bfloat16* ap=act+(int64_t)rA*Ic+ahalf*16;
        av0=*reinterpret_cast<const uint4*>(ap);
        av1=*reinterpret_cast<const uint4*>(ap+8);
    }
    uint32_t* pa=sA+ahalf*128+hiA*2;
    uint32_t aa[4]={av0.x,av0.y,av0.z,av0.w};
    uint32_t ab[4]={av1.x,av1.y,av1.z,av1.w};
    #pragma unroll
    for(int q=0;q<4;++q) *reinterpret_cast<uint2*>(pa+(laneAbase+q)*4)=make_uint2(aa[q],ab[q]);
    int brow=tid>>1; int bhalf=tid&1;
    int ntB=brow>>4; int rin=brow&15; int hiB=rin>>3; int lrow=rin&7;
    int grow=n0+brow;
    const uint8_t* wp=w2+((int64_t)expert*Hc+grow)*(Ic>>1)+bhalf*32;
    uint4 w0=*reinterpret_cast<const uint4*>(wp);
    uint4 w1=*reinterpret_cast<const uint4*>(wp+16);
    float sc=s2[((int64_t)expert*Hc+grow)*(Ic>>6)+bhalf];
    __mt_bfloat162 sc2=__float2bfloat162_rn(sc);
    uint32_t o[8][4];
    uint32_t words[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
    #pragma unroll
    for(int i=0;i<8;++i) do_unpack(words[i],sc2,sc,o[i]);
    int lanebase=(lrow*4)*4+hiB*2;
    #pragma unroll
    for(int kk=0;kk<4;++kk){
        uint32_t* pb=sB+(ntB*8+(bhalf*4+kk))*128+lanebase;
        uint32_t* ox=o[kk*2+0]; uint32_t* oy=o[kk*2+1];
        #pragma unroll
        for(int q=0;q<4;++q) *reinterpret_cast<uint2*>(pb+q*4)=make_uint2(ox[q],oy[q]);
    }
#endif
    __syncthreads();
    fragment<accumulator,16,16,16,float> c0,c1,c2,c3;
    fill_fragment(c0,0.f); fill_fragment(c1,0.f); fill_fragment(c2,0.f); fill_fragment(c3,0.f);
#ifndef SKIP_MMA
    if(tid<32){
        int lane=tid;
        #pragma unroll
        for(int kk=0;kk<8;++kk){
            fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
            fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
            uint4 va=*reinterpret_cast<const uint4*>(sA+(kk*32+lane)*4);
            uint32_t* fa=reinterpret_cast<uint32_t*>(&a); fa[0]=va.x; fa[1]=va.y; fa[2]=va.z; fa[3]=va.w;
            #pragma unroll
            for(int nt=0;nt<4;++nt){
                uint4 vb=*reinterpret_cast<const uint4*>(sB+((nt*8+kk)*32+lane)*4);
                uint32_t* fb=reinterpret_cast<uint32_t*>(&b); fb[0]=vb.x; fb[1]=vb.y; fb[2]=vb.z; fb[3]=vb.w;
                if(nt==0) mma_sync(c0,a,b,c0);
                else if(nt==1) mma_sync(c1,a,b,c1);
                else if(nt==2) mma_sync(c2,a,b,c2);
                else mma_sync(c3,a,b,c3);
            }
        }
        float* tilebuf=reinterpret_cast<float*>(sB);
        store_matrix_sync(tilebuf+0*256,c0,16,mem_row_major);
        store_matrix_sync(tilebuf+1*256,c1,16,mem_row_major);
        store_matrix_sync(tilebuf+2*256,c2,16,mem_row_major);
        store_matrix_sync(tilebuf+3*256,c3,16,mem_row_major);
    }
#endif
    __syncthreads();
    {
        int erow=tid>>3; int ecol0=(tid&7)*8;
        int rr=sorted_ids[m_block*16+erow];
        if(rr>=0){
            float w_=weights_bf16?bf2f(reinterpret_cast<const __mt_bfloat16*>(topk_weights)[rr]):reinterpret_cast<const float*>(topk_weights)[rr];
            float* tilebuf=reinterpret_cast<float*>(sB);
            int nt=ecol0>>4; int cc=ecol0&15;
            const float* src=tilebuf+nt*256+erow*16+cc;
            float4 v0=*reinterpret_cast<const float4*>(src);
            float4 v1=*reinterpret_cast<const float4*>(src+4);
            __mt_bfloat162 h0=__floats2bfloat162_rn(v0.x*w_,v0.y*w_);
            __mt_bfloat162 h1=__floats2bfloat162_rn(v0.z*w_,v0.w*w_);
            __mt_bfloat162 h2=__floats2bfloat162_rn(v1.x*w_,v1.y*w_);
            __mt_bfloat162 h3=__floats2bfloat162_rn(v1.z*w_,v1.w*w_);
            uint4 outv=make_uint4(bf162_u32(h0),bf162_u32(h1),bf162_u32(h2),bf162_u32(h3));
            *reinterpret_cast<uint4*>(y_buf+(int64_t)rr*Hc+n0+ecol0)=outv;
        }
    }
}
__global__ void __launch_bounds__(128) reduce_kernel(const __mt_bfloat16* __restrict__ y_buf,__mt_bfloat16* __restrict__ out,int M,int topk,int H){
    int m=blockIdx.x; int h0=blockIdx.y*512+threadIdx.x*4;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f; const __mt_bfloat16* base=y_buf+(int64_t)(m*topk)*H+h0;
    for(int k=0;k<topk;++k){uint2 v=*reinterpret_cast<const uint2*>(base+(int64_t)k*H);
        a0+=bits_to_float((v.x&0xFFFFu)<<16); a1+=bits_to_float(v.x&0xFFFF0000u);
        a2+=bits_to_float((v.y&0xFFFFu)<<16); a3+=bits_to_float(v.y&0xFFFF0000u);}
    __mt_bfloat16* dst=out+(int64_t)m*H+h0;
    __mt_bfloat162 p0=__floats2bfloat162_rn(a0,a1),p1=__floats2bfloat162_rn(a2,a3);
    *reinterpret_cast<uint2*>(dst)=make_uint2(bf162_u32(p0),bf162_u32(p1));
}
extern "C" int qwen4_fast_moe_launch(const void* hidden,const int32_t* topk_ids,const void* topk_weights,
    const uint8_t* w13,const float* s13,const uint8_t* w2,const float* s2,void* out,
    void* ws_sorted_ids,void* ws_expert_ids,void* ws_num_padded,void* ws_act,void* ws_y,
    int M,int topk,int E,int H,int I,int weights_bf16,void* stream_ptr){
    if(M<=0||topk<=0||E<=0||E>256) return -1;
    if(topk!=8||H!=2048||I!=128) return -2;
    musaStream_t stream=(musaStream_t)stream_ptr; int routes=M*topk; int min_e=(routes<E)?routes:E;
    int max_blocks=(routes+15*min_e)>>4;
    align_kernel<<<1,256,0,stream>>>(topk_ids,(int32_t*)ws_sorted_ids,(int32_t*)ws_expert_ids,(int32_t*)ws_num_padded,routes,E);
    dim3 g13(max_blocks,I/32);
    w13_kernel<<<g13,THREADS,0,stream>>>((const __mt_bfloat16*)hidden,w13,s13,(const int32_t*)ws_sorted_ids,(const int32_t*)ws_expert_ids,(const int32_t*)ws_num_padded,(__mt_bfloat16*)ws_act);
    dim3 g2(max_blocks,H/64);
    w2_kernel<<<g2,THREADS,0,stream>>>((const __mt_bfloat16*)ws_act,w2,s2,(const int32_t*)ws_sorted_ids,(const int32_t*)ws_expert_ids,(const int32_t*)ws_num_padded,topk_weights,weights_bf16,(__mt_bfloat16*)ws_y);
    dim3 gr(M,H/512);
    reduce_kernel<<<gr,128,0,stream>>>((const __mt_bfloat16*)ws_y,(__mt_bfloat16*)out,M,topk,H);
    return (int)musaGetLastError();
}
extern "C" int qwen4_fast_moe_debug(const void* hidden,const int32_t* topk_ids,const void* topk_weights,
    const uint8_t* w13,const float* s13,const uint8_t* w2,const float* s2,void* out,
    void* ws_sorted_ids,void* ws_expert_ids,void* ws_num_padded,void* ws_act,void* ws_y,
    int M,int topk,int E,int H,int I,int weights_bf16,void* stream_ptr,int which){
    musaStream_t stream=(musaStream_t)stream_ptr; int routes=M*topk; int min_e=(routes<E)?routes:E;
    int max_blocks=(routes+15*min_e)>>4;
    if(which==0) align_kernel<<<1,256,0,stream>>>(topk_ids,(int32_t*)ws_sorted_ids,(int32_t*)ws_expert_ids,(int32_t*)ws_num_padded,routes,E);
    else if(which==1){dim3 g13(max_blocks,I/32); w13_kernel<<<g13,THREADS,0,stream>>>((const __mt_bfloat16*)hidden,w13,s13,(const int32_t*)ws_sorted_ids,(const int32_t*)ws_expert_ids,(const int32_t*)ws_num_padded,(__mt_bfloat16*)ws_act);}
    else if(which==2){dim3 g2(max_blocks,H/64); w2_kernel<<<g2,THREADS,0,stream>>>((const __mt_bfloat16*)ws_act,w2,s2,(const int32_t*)ws_sorted_ids,(const int32_t*)ws_expert_ids,(const int32_t*)ws_num_padded,topk_weights,weights_bf16,(__mt_bfloat16*)ws_y);}
    else {dim3 gr(M,H/512); reduce_kernel<<<gr,128,0,stream>>>((const __mt_bfloat16*)ws_y,(__mt_bfloat16*)out,M,topk,H);}
    return (int)musaGetLastError();
}
