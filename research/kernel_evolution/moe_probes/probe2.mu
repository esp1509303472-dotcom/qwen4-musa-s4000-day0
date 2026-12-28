#include <musa_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float4 load_f4(const float* p){return *reinterpret_cast<const float4*>(p);}
__device__ __forceinline__ float b2f(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float nibf(uint32_t n){return b2f(0x4B000000u|n)-8388616.0f;}
__global__ void __launch_bounds__(1024, 2) k_inner2(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s=reinterpret_cast<float*>(smem);
    uint8_t* B_s=smem+5120;
    int tid=threadIdx.x;
    for(int i=tid;i<8*160;i+=1024)A_s[i]=(float)(i&7)*0.01f;
    for(int i=tid;i<16384;i+=1024)B_s[i]=(uint8_t)(i*37);
    __syncthreads();
    int part=tid>>7, rg=tid&127;
    float t00=0,t01=0,t02=0,t03=0,t04=0,t05=0,t06=0,t07=0;
    float t10=0,t11=0,t12=0,t13=0,t14=0,t15=0,t16=0,t17=0;
    const float* Arow=A_s+part*20;
    uint2 wv0,wv1;
    {int r0=rg*2,r1=r0+1,chunk=part>>1,off8=(part&1)*8;
     int p0=chunk^((r0>>1)&3), p1=chunk^((r1>>1)&3);
     wv0=*reinterpret_cast<const uint2*>(B_s+r0*64+p0*16+off8);
     wv1=*reinterpret_cast<const uint2*>(B_s+r1*64+p1*16+off8);}
    #pragma unroll 1
    for(int h=0;h<4;++h){
        uint32_t w0word=(h&2)?wv0.y:wv0.x;
        uint32_t w1word=(h&2)?wv1.y:wv1.x;
        uint32_t sh=(h&1)*16;
        uint32_t hw0=(w0word>>sh)&0xFFFFu;
        uint32_t hw1=(w1word>>sh)&0xFFFFu;
        float a0=nibf(hw0&0xFu),a1=nibf((hw0>>4)&0xFu),a2=nibf((hw0>>8)&0xFu),a3=nibf((hw0>>12)&0xFu);
        float b0=nibf(hw1&0xFu),b1=nibf((hw1>>4)&0xFu),b2=nibf((hw1>>8)&0xFu),b3=nibf((hw1>>12)&0xFu);
        int off=h*4;
        #define D2(TT,A,B) do{float4 v=load_f4(Arow+(TT)*160+off); \
          A=fmaf(a0,v.x,fmaf(a1,v.y,fmaf(a2,v.z,fmaf(a3,v.w,A)))); \
          B=fmaf(b0,v.x,fmaf(b1,v.y,fmaf(b2,v.z,fmaf(b3,v.w,B))));}while(0)
        D2(0,t00,t10);D2(1,t01,t11);D2(2,t02,t12);D2(3,t03,t13);
        D2(4,t04,t14);D2(5,t05,t15);D2(6,t06,t16);D2(7,t07,t17);
        #undef D2
    }
    float s=t00+t01+t02+t03+t04+t05+t06+t07+t10+t11+t12+t13+t14+t15+t16+t17;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_probe2(float* out,int nblocks,void* stream){
    k_inner2<<<nblocks,1024,32768,(musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}
