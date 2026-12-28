#include <musa_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float4 load_f4(const float* p){return *reinterpret_cast<const float4*>(p);}
__device__ __forceinline__ float b2f(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float nibf(uint32_t n){return b2f(0x4B000000u|n)-8388616.0f;}
template<int BAR>
__global__ void __launch_bounds__(1024, 2) k_inner13(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s=reinterpret_cast<float*>(smem);
    uint8_t* B_s=smem+10240;
    int tid=threadIdx.x;
    for(int i=tid;i<8*320;i+=1024)A_s[i]=(float)(i&7)*0.01f;
    for(int i=tid;i<16384;i+=1024)B_s[i]=(uint8_t)(i*37);
    __syncthreads();
    int part=tid>>6, rg=tid&63;
    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
    const float* Arow=A_s+part*20;
    float tsg=0.01f, tsu=0.02f;
    #pragma unroll 1
    for(int tile=0;tile<8;++tile){
        uint2 wvg2,wvu2;
        {int glog=part>>1,off8=(part&1)*8;
         int physg=glog^(rg&7);
         wvg2=*reinterpret_cast<const uint2*>(B_s+rg*128+physg*16+off8);
         int urow=64+rg; int physu=glog^(urow&7);
         wvu2=*reinterpret_cast<const uint2*>(B_s+urow*128+physu*16+off8);}
        #pragma unroll 1
        for(int h=0;h<4;++h){
            uint32_t wgword=(h&2)?wvg2.y:wvg2.x;
            uint32_t wuword=(h&2)?wvu2.y:wvu2.x;
            uint32_t sh=(h&1)*16;
            uint32_t hwg=(wgword>>sh)&0xFFFFu;
            uint32_t hwu=(wuword>>sh)&0xFFFFu;
            float wg0=nibf(hwg&0xFu)*tsg, wg1=nibf((hwg>>4)&0xFu)*tsg;
            float wg2=nibf((hwg>>8)&0xFu)*tsg, wg3=nibf((hwg>>12)&0xFu)*tsg;
            float wu0=nibf(hwu&0xFu)*tsu, wu1=nibf((hwu>>4)&0xFu)*tsu;
            float wu2=nibf((hwu>>8)&0xFu)*tsu, wu3=nibf((hwu>>12)&0xFu)*tsu;
            int off=h*4;
            #define DT(TT,GV,UV) do{float4 a=load_f4(Arow+(TT)*320+off); \
              GV=fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
              UV=fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV))));}while(0)
            DT(0,g0,u0);DT(1,g1,u1);DT(2,g2,u2);DT(3,g3,u3);
            DT(4,g4,u4);DT(5,g5,u5);DT(6,g6,u6);DT(7,g7,u7);
            #undef DT
        }
        if (BAR) __syncthreads();
    }
    float s=g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_probe13(float* out,int bar,int nblocks,void* stream){
    if(bar) k_inner13<1><<<nblocks,1024,35840,(musaStream_t)stream>>>(out);
    else k_inner13<0><<<nblocks,1024,35840,(musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}
