#include <musa_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float4 load_f4(const float* p){return *reinterpret_cast<const float4*>(p);}
__device__ __forceinline__ float b2f(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float nibf(uint32_t n){return b2f(0x4B000000u|n)-8388616.0f;}
template<int MODE>
__global__ void __launch_bounds__(512, 2) k_r4(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s=reinterpret_cast<float*>(smem); // 8*288? use token stride288 floats
    uint8_t* B_s=smem+9216;
    int tid=threadIdx.x;
    for(int i=tid;i<8*288;i+=512)A_s[i]=(float)(i&7)*0.01f;
    for(int i=tid;i<16384;i+=512)B_s[i]=(uint8_t)(i*37);
    __syncthreads();
    int part=tid>>5; // 0..15
    int rg=tid&31;   // 0..31; 4 rows
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    float b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
    float c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
    float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
    const float* Arow=A_s+part*18; // 32k? K_TILE256 split16=16k; A token stride16*18? use 288/16=18
    float ts=0.01f;
    #pragma unroll 1
    for(int tile=0;tile<8;++tile){
        uint4 wv0=*reinterpret_cast<const uint4*>(B_s+(rg*4%64)*128+((part^(rg&7))*16));
        uint4 wv1=wv0,wv2=wv0,wv3=wv0;
        #pragma unroll 1
        for(int h=0;h<4;++h){
            int wi=h>>1, sh=(h&1)*16;
            uint32_t w0=(wi==0)?wv0.x:(wi==1)?wv0.y:(wi==2)?wv0.z:wv0.w;
            uint32_t w1=(wi==0)?wv1.x:(wi==1)?wv1.y:(wi==2)?wv1.z:wv1.w;
            uint32_t w2=(wi==0)?wv2.x:(wi==1)?wv2.y:(wi==2)?wv2.z:wv2.w;
            uint32_t w3=(wi==0)?wv3.x:(wi==1)?wv3.y:(wi==2)?wv3.z:wv3.w;
            uint32_t h0=(w0>>sh)&0xFFFFu, h1=(w1>>sh)&0xFFFFu, h2=(w2>>sh)&0xFFFFu, h3=(w3>>sh)&0xFFFFu;
            float p0=0.1f,p1=0.2f,p2=0.3f,p3=0.4f;
            float q0=0.5f,q1=0.6f,q2=0.7f,q3=0.8f;
            float r0=0.9f,r1=1.0f,r2=1.1f,r3=1.2f;
            float s0=1.3f,s1=1.4f,s2=1.5f,s3=1.6f;
            if (MODE >= 2) {
                p0=nibf(h0&0xF)*ts;p1=nibf((h0>>4)&0xF)*ts;p2=nibf((h0>>8)&0xF)*ts;p3=nibf((h0>>12)&0xF)*ts;
                q0=nibf(h1&0xF)*ts;q1=nibf((h1>>4)&0xF)*ts;q2=nibf((h1>>8)&0xF)*ts;q3=nibf((h1>>12)&0xF)*ts;
                r0=nibf(h2&0xF)*ts;r1=nibf((h2>>4)&0xF)*ts;r2=nibf((h2>>8)&0xF)*ts;r3=nibf((h2>>12)&0xF)*ts;
                s0=nibf(h3&0xF)*ts;s1=nibf((h3>>4)&0xF)*ts;s2=nibf((h3>>8)&0xF)*ts;s3=nibf((h3>>12)&0xF)*ts;
            }
            int off=h*4;
            #define DR4(TT,A,B,C,D) do{float4 v = (MODE==0) ? make_float4(0.1f,0.2f,0.3f,0.4f) : load_f4(Arow+(TT)*288+off); \
              A=fmaf(p0,v.x,fmaf(p1,v.y,fmaf(p2,v.z,fmaf(p3,v.w,A)))); \
              B=fmaf(q0,v.x,fmaf(q1,v.y,fmaf(q2,v.z,fmaf(q3,v.w,B)))); \
              C=fmaf(r0,v.x,fmaf(r1,v.y,fmaf(r2,v.z,fmaf(r3,v.w,C)))); \
              D=fmaf(s0,v.x,fmaf(s1,v.y,fmaf(s2,v.z,fmaf(s3,v.w,D)))); }while(0)
            DR4(0,a0,b0,c0,d0); DR4(1,a1,b1,c1,d1);
            DR4(2,a2,b2,c2,d2); DR4(3,a3,b3,c3,d3);
            DR4(4,a4,b4,c4,d4); DR4(5,a5,b5,c5,d5);
            DR4(6,a6,b6,c6,d6); DR4(7,a7,b7,c7,d7);
            #undef DR4
        }
    }
    float s=a0+a1+a2+a3+a4+a5+a6+a7+b0+b1+b2+b3+b4+b5+b6+b7+c0+c1+c2+c3+c4+c5+c6+c7+d0+d1+d2+d3+d4+d5+d6+d7;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_r4(float* out,int mode,int nblocks,void* stream){
    if(mode==0) k_r4<0><<<nblocks,512,25600,(musaStream_t)stream>>>(out);
    else if(mode==1) k_r4<1><<<nblocks,512,25600,(musaStream_t)stream>>>(out);
    else k_r4<2><<<nblocks,512,25600,(musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}
