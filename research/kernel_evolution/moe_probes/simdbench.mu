#include <musa_runtime.h>
#include <musa_fp16.h>
#include <stdint.h>
__global__ void k_f32(float* out,int iters){
    float a0=1.001f,a1=1.002f,a2=1.003f,a3=1.004f,a4=1.005f,a5=1.006f,a6=1.007f,a7=1.008f;
    float x=(threadIdx.x&7)*0.01f+0.1f, y=x+0.1f;
    for(int i=0;i<iters;++i){
        a0=fmaf(a0,x,y);a1=fmaf(a1,x,y);a2=fmaf(a2,x,y);a3=fmaf(a3,x,y);
        a4=fmaf(a4,x,y);a5=fmaf(a5,x,y);a6=fmaf(a6,x,y);a7=fmaf(a7,x,y);
    }
    float s=a0+a1+a2+a3+a4+a5+a6+a7; if(s==12345.f)out[0]=s;
}
__global__ void k_h2(float* out,int iters){
    __half2 x=__float2half2_rn(1.001f), y=__float2half2_rn(0.999f);
    __half2 a0=x,a1=x,a2=x,a3=x,a4=x,a5=x,a6=x,a7=x;
    for(int i=0;i<iters;++i){
        a0=__hfma2(a0,x,y);a1=__hfma2(a1,x,y);a2=__hfma2(a2,x,y);a3=__hfma2(a3,x,y);
        a4=__hfma2(a4,x,y);a5=__hfma2(a5,x,y);a6=__hfma2(a6,x,y);a7=__hfma2(a7,x,y);
    }
    float s=__low2float(a0)+__high2float(a7); if(s==12345.f)out[0]=s;
}
__global__ void k_dp4a(float* out,int iters){
    int x=0x01020304, y=0x05060708;
    int a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for(int i=0;i<iters;++i){
        a0=__dp4a(x,y,a0);a1=__dp4a(x,y,a1);a2=__dp4a(x,y,a2);a3=__dp4a(x,y,a3);
        a4=__dp4a(x,y,a4);a5=__dp4a(x,y,a5);a6=__dp4a(x,y,a6);a7=__dp4a(x,y,a7);
    }
    int s=a0+a1+a2+a3+a4+a5+a6+a7; if(s==12345)out[0]=1.f;
}
extern "C" int launch_simd(float* out,int which,int iters,int blocks,void* stream){
    musaStream_t st=(musaStream_t)stream;
    if(which==0)k_f32<<<blocks,256,0,st>>>(out,iters);
    else if(which==1)k_h2<<<blocks,256,0,st>>>(out,iters);
    else k_dp4a<<<blocks,256,0,st>>>(out,iters);
    return (int)musaGetLastError();
}
