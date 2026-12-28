#include <musa_runtime.h>
template<int R,int C,int HX,int HY,int BM,int BN>
__global__ void __launch_bounds__(HX*HY) inner4(float* out,int iters){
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
        for(int kk=0;kk<32;++kk){
            float av[R];
            float bv[C];
            #pragma unroll
            for(int i=0;i<R;i+=4){
                float4 a=*reinterpret_cast<const float4*>(&sA[kk][ty*R+i]);
                av[i]=a.x; av[i+1]=a.y; av[i+2]=a.z; av[i+3]=a.w;
            }
            #pragma unroll
            for(int j=0;j<C;j+=4){
                float4 b=*reinterpret_cast<const float4*>(&sB[kk][tx*C+j]);
                bv[j]=b.x; bv[j+1]=b.y; bv[j+2]=b.z; bv[j+3]=b.w;
            }
            #pragma unroll
            for(int i=0;i<R;++i)
                #pragma unroll
                for(int j=0;j<C;++j) acc[i][j]=fmaf(av[i],bv[j],acc[i][j]);
        }
    }
    float s=0.f;
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) s+=acc[i][j];
    if(s==12345.f) out[blockIdx.x*blockDim.x+tid]=s;
}
extern "C" int launch_inner4(int mode,int r,int c,int hx,int hy,int bm,int bn,int iters,int blocks,void* out,void* st){
    musaStream_t s=(musaStream_t)st;
    #define D(R_,C_,HX_,HY_,BM_,BN_) if(r==R_&&c==C_&&hx==HX_&&hy==HY_&&bm==BM_&&bn==BN_){ \
        inner4<R_,C_,HX_,HY_,BM_,BN_><<<blocks,HX_*HY_,0,s>>>((float*)out,iters); return (int)musaGetLastError(); }
    D(4,4,16,16,64,64) D(4,8,8,16,64,64) D(8,4,16,8,64,64) D(4,8,8,8,32,64) D(8,8,8,8,64,64)
    return -1;
}
