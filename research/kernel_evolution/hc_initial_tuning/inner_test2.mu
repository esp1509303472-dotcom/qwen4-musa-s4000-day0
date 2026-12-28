#include <musa_runtime.h>
#include <stdint.h>
template<int R,int C,int HX,int HY,int BM,int BN,int MODE>
__global__ void __launch_bounds__(HX*HY) inner2(float* out,int iters){
    constexpr int PA=BM+4, PB=BN+4;
    __shared__ float sA[32][PA];
    __shared__ float sB[32][PB];
    int tid=threadIdx.x; int tx=tid%HX, ty=tid/HX;
    for(int i=tid;i<32*PA;i+=blockDim.x) ((float*)sA)[i]=0.001f*(i&7);
    for(int i=tid;i<32*PB;i+=blockDim.x) ((float*)sB)[i]=0.001f*(i&7);
    __syncthreads();
    float acc[R][C];
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) acc[i][j]=0.f;
    for(int it=0;it<iters;++it){
        #pragma unroll 1
        for(int kk=0;kk<32;kk+=4){
            float4 av[R],bv[C];
            #pragma unroll
            for(int i=0;i<R;++i) av[i]=*reinterpret_cast<const float4*>(&sA[kk][ty*R]);
            #pragma unroll
            for(int j=0;j<C;++j) bv[j]=*reinterpret_cast<const float4*>(&sB[kk][tx*C]);
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<C;++j){
                    acc[i][j]=fmaf(av[i].x,bv[j].x,acc[i][j]);
                    acc[i][j]=fmaf(av[i].y,bv[j].y,acc[i][j]);
                    acc[i][j]=fmaf(av[i].z,bv[j].z,acc[i][j]);
                    acc[i][j]=fmaf(av[i].w,bv[j].w,acc[i][j]);
                }
        }
    }
    float s=0.f;
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) s+=acc[i][j];
    if(s==12345.f) out[blockIdx.x*blockDim.x+tid]=s;
}
// MODE 1: each kk scalar but two floats per row using float2? same transposed layout scalar kk
template<int R,int C,int HX,int HY,int BM,int BN>
__global__ void __launch_bounds__(HX*HY) inner3(float* out,int iters){
    constexpr int PA=BM+4, PB=BN+4;
    __shared__ float sA[32][PA];
    __shared__ float sB[32][PB];
    int tid=threadIdx.x; int tx=tid%HX, ty=tid/HX;
    for(int i=tid;i<32*PA;i+=blockDim.x) ((float*)sA)[i]=0.001f*(i&7);
    for(int i=tid;i<32*PB;i+=blockDim.x) ((float*)sB)[i]=0.001f*(i&7);
    __syncthreads();
    float acc[R][C];
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) acc[i][j]=0.f;
    for(int it=0;it<iters;++it){
        #pragma unroll 1
        for(int kk=0;kk<32;kk+=4){
            float4 av[R],bv[C];
            #pragma unroll
            for(int i=0;i<R;++i) av[i]=*reinterpret_cast<const float4*>(&sA[kk][ty*R]);
            #pragma unroll
            for(int j=0;j<C;++j) bv[j]=*reinterpret_cast<const float4*>(&sB[kk][tx*C]);
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<C;++j){
                    float a0=av[i].x,a1=av[i].y,a2=av[i].z,a3=av[i].w;
                    float b0=bv[j].x,b1=bv[j].y,b2=bv[j].z,b3=bv[j].w;
                    acc[i][j]=fmaf(a0,b0,acc[i][j]);
                    acc[i][j]=fmaf(a1,b1,acc[i][j]);
                    acc[i][j]=fmaf(a2,b2,acc[i][j]);
                    acc[i][j]=fmaf(a3,b3,acc[i][j]);
                }
        }
    }
    float s=0.f;
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) s+=acc[i][j];
    if(s==12345.f) out[blockIdx.x*blockDim.x+tid]=s;
}
extern "C" int launch_inner2(int mode,int r,int c,int hx,int hy,int bm,int bn,int iters,int blocks,void* out,void* st){
    musaStream_t s=(musaStream_t)st;
    #define D(R_,C_,HX_,HY_,BM_,BN_) if(r==R_&&c==C_&&hx==HX_&&hy==HY_&&bm==BM_&&bn==BN_){ \
        if(mode==0) inner2<R_,C_,HX_,HY_,BM_,BN_,0><<<blocks,HX_*HY_,0,s>>>((float*)out,iters); \
        else inner3<R_,C_,HX_,HY_,BM_,BN_><<<blocks,HX_*HY_,0,s>>>((float*)out,iters); return (int)musaGetLastError(); }
    D(4,4,16,16,64,64) D(2,4,8,16,32,64) D(4,4,8,8,32,32) D(4,8,8,16,32,64) D(8,4,16,8,64,32) D(2,4,8,8,16,32)
    return -1;
}
