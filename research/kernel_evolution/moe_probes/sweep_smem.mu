#include <musa_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float4 load_f4(const float* p){return *reinterpret_cast<const float4*>(p);}
__device__ __forceinline__ float b2f(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ float nibf(uint32_t n){return b2f(0x4B000000u|n)-8388616.0f;}
__global__ void __launch_bounds__(1024, 2) k_sweep(float* out) {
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
        #pragma unroll 1
        for(int h=0;h<4;++h){
            float wg0=0.1f,wg1=0.2f,wg2=0.3f,wg3=0.4f;
            float wu0=0.5f,wu1=0.6f,wu2=0.7f,wu3=0.8f;
            int off=h*4;
            #define DT(TT,GV,UV) do{float4 a=load_f4(Arow+(TT)*320+off); \
              GV=fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
              UV=fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV))));}while(0)
            DT(0,g0,u0);DT(1,g1,u1);DT(2,g2,u2);DT(3,g3,u3);
            DT(4,g4,u4);DT(5,g5,u5);DT(6,g6,u6);DT(7,g7,u7);
            #undef DT
        }
    }
    float s=g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if(s==12345.f)out[0]=s;
}
extern "C" int launch_sweep(float* out,int nblocks,int smem,void* stream){
    k_sweep<<<nblocks,1024,smem,(musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}
