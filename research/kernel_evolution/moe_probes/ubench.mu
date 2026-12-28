#include <musa_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float4 load_f4(const float* p){return *reinterpret_cast<const float4*>(p);}
__device__ __forceinline__ float b2f(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float nibm(uint32_t hw,int i,float sc,float bias){
    uint32_t u=0x4B000000u|((hw>>(i*4))&0xFu);
    return fmaf(b2f(u),sc,bias);
}
#define DO1(TT,GV,UV) do{float4 a=load_f4(Arow+(TT)*288+off); \
  GV=fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
  UV=fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); }while(0)
#define DO0(TT,GV,UV) do{ \
  GV=fmaf(wg0,ca.x,fmaf(wg1,ca.y,fmaf(wg2,ca.z,fmaf(wg3,ca.w,GV)))); \
  UV=fmaf(wu0,ca.x,fmaf(wu1,ca.y,fmaf(wu2,ca.z,fmaf(wu3,ca.w,UV)))); }while(0)

template<int MODE>
__global__ void __launch_bounds__(512, 2) k_micro(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s=reinterpret_cast<float*>(smem);
    uint8_t* B_s=smem+9216;
    int tid=threadIdx.x;
    for(int i=tid;i<8*288;i+=512)A_s[i]=(float)(i&7)*0.01f;
    for(int i=tid;i<16384;i+=512)B_s[i]=(uint8_t)(i*37);
    __syncthreads();
    int part=tid>>6, rg=tid&63;
    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
    const float* Arow=A_s+part*36;
    float tsg=0.01f, tsu=0.02f;
    float bg=-8388616.0f*tsg, bu=-8388616.0f*tsu;
    float4 ca=make_float4(0.1f,0.2f,0.3f,0.4f);
    #pragma unroll 1
    for(int tile=0;tile<8;++tile){
        uint4 wvg=*reinterpret_cast<const uint4*>(B_s+rg*128+((part^(rg&7))*16));
        int urow=64+rg;
        uint4 wvu=*reinterpret_cast<const uint4*>(B_s+urow*128+((part^(urow&7))*16));
        #pragma unroll 1
        for(int h=0;h<8;++h){
            float wg0=0.1f,wg1=0.2f,wg2=0.3f,wg3=0.4f;
            float wu0=0.5f,wu1=0.6f,wu2=0.7f,wu3=0.8f;
            if (MODE>=2) {
                int wi=h>>1, sh=(h&1)*16;
                uint32_t wgword=(wi==0)?wvg.x:(wi==1)?wvg.y:(wi==2)?wvg.z:wvg.w;
                uint32_t wuword=(wi==0)?wvu.x:(wi==1)?wvu.y:(wi==2)?wvu.z:wvu.w;
                uint32_t hwg=(wgword>>sh)&0xFFFFu;
                uint32_t hwu=(wuword>>sh)&0xFFFFu;
                wg0=nibm(hwg,0,tsg,bg); wg1=nibm(hwg,1,tsg,bg);
                wg2=nibm(hwg,2,tsg,bg); wg3=nibm(hwg,3,tsg,bg);
                wu0=nibm(hwu,0,tsu,bu); wu1=nibm(hwu,1,tsu,bu);
                wu2=nibm(hwu,2,tsu,bu); wu3=nibm(hwu,3,tsu,bu);
            }
            int off=h*4;
            if (MODE==0 || MODE==2) {
                DO0(0,g0,u0); DO0(1,g1,u1); DO0(2,g2,u2); DO0(3,g3,u3);
                DO0(4,g4,u4); DO0(5,g5,u5); DO0(6,g6,u6); DO0(7,g7,u7);
            } else {
                DO1(0,g0,u0); DO1(1,g1,u1); DO1(2,g2,u2); DO1(3,g3,u3);
                DO1(4,g4,u4); DO1(5,g5,u5); DO1(6,g6,u6); DO1(7,g7,u7);
            }
        }
    }
    float s=g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_micro(float* out,int mode,int nblocks,void* stream){
    musaStream_t st=(musaStream_t)stream;
    if(mode==0) k_micro<0><<<nblocks,512,25600,st>>>(out);
    else if(mode==1) k_micro<1><<<nblocks,512,25600,st>>>(out);
    else if(mode==2) k_micro<2><<<nblocks,512,25600,st>>>(out);
    else k_micro<3><<<nblocks,512,25600,st>>>(out);
    return (int)musaGetLastError();
}
__global__ void __launch_bounds__(1024, 2) k_micro1024(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    // A_s: 8 tokens * 16 parts * 20 floats = 10240B ; B_s: 128 rows*128B=16384B
    float* A_s=reinterpret_cast<float*>(smem);
    uint8_t* B_s=smem+10240;
    int tid=threadIdx.x;
    for(int i=tid;i<8*320;i+=1024)A_s[i]=(float)(i&7)*0.01f;
    for(int i=tid;i<16384;i+=1024)B_s[i]=(uint8_t)(i*37);
    __syncthreads();
    int part=tid>>6, rg=tid&63; // part 0..15 (16k each), rg rowpair
    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
    const float* Arow=A_s+part*20;
    float tsg=0.01f, tsu=0.02f;
    float bg=-8388616.0f*tsg, bu=-8388616.0f*tsu;
    #pragma unroll 1
    for(int tile=0;tile<8;++tile){
        uint2 wvg2, wvu2;
        {
            int chunk=part>>1;
            int phys=chunk^(rg&7);
            wvg2=*reinterpret_cast<const uint2*>(B_s+rg*128+phys*16+(part&1)*8);
            int urow=64+rg;
            int physu=chunk^(urow&7);
            wvu2=*reinterpret_cast<const uint2*>(B_s+urow*128+physu*16+(part&1)*8);
        }
        uint32_t wgwords[2]={wvg2.x,wvg2.y};
        uint32_t wuwords[2]={wvu2.x,wvu2.y};
        #pragma unroll 1
        for(int h=0;h<4;++h){
            int wi=h>>1, sh=(h&1)*16;
            uint32_t wgword=(wi==0)?wgwords[0]:wgwords[1];
            uint32_t wuword=(wi==0)?wuwords[0]:wuwords[1];
            uint32_t hwg=(wgword>>sh)&0xFFFFu;
            uint32_t hwu=(wuword>>sh)&0xFFFFu;
            float wg0=nibm(hwg,0,tsg,bg), wg1=nibm(hwg,1,tsg,bg);
            float wg2f=nibm(hwg,2,tsg,bg), wg3=nibm(hwg,3,tsg,bg);
            float wu0=nibm(hwu,0,tsu,bu), wu1=nibm(hwu,1,tsu,bu);
            float wu2=nibm(hwu,2,tsu,bu), wu3=nibm(hwu,3,tsu,bu);
            int off=h*4;
            #define DO1024(TT,GV,UV) do { \
                float4 a=load_f4(Arow+(TT)*320+off); \
                GV=fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2f,a.z,fmaf(wg3,a.w,GV)))); \
                UV=fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); }while(0)
            DO1024(0,g0,u0);DO1024(1,g1,u1);DO1024(2,g2,u2);DO1024(3,g3,u3);
            DO1024(4,g4,u4);DO1024(5,g5,u5);DO1024(6,g6,u6);DO1024(7,g7,u7);
            #undef DO1024
        }
    }
    float s=g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_micro1024(float* out,int nblocks,void* stream){
    k_micro1024<<<nblocks,1024,26624,(musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}
