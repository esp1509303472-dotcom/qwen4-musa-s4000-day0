#include <musa_runtime.h>
#include <stdint.h>
template<int R, int C, int HX, int HY, int BKP, int MODE>
__global__ void __launch_bounds__(HX*HY) inner_test(float* out,int iters){
    __shared__ float sA[HY*R][BKP];
    __shared__ float sB[HX*C][BKP];
    int tid=threadIdx.x; int tx=tid%HX, ty=tid/HX;
    for(int i=tid;i<HY*R*BKP;i+=blockDim.x) ((float*)sA)[i]=0.001f*(i&7);
    for(int i=tid;i<HX*C*BKP;i+=blockDim.x) ((float*)sB)[i]=0.001f*(i&7);
    __syncthreads();
    float acc[R][C];
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) acc[i][j]=0.f;
    for(int it=0;it<iters;++it){
        if(MODE==0){
            #pragma unroll 1
            for(int kk=0;kk<32;++kk){
                float av[R],bv[C];
                #pragma unroll
                for(int i=0;i<R;++i) av[i]=sA[ty*R+i][kk];
                #pragma unroll
                for(int j=0;j<C;++j) bv[j]=sB[tx*C+j][kk];
                #pragma unroll
                for(int i=0;i<R;++i)
                    #pragma unroll
                    for(int j=0;j<C;++j) acc[i][j]=fmaf(av[i],bv[j],acc[i][j]);
            }
        } else {
            #pragma unroll 1
            for(int kk=0;kk<32;kk+=4){
                float4 av[R],bv[C];
                #pragma unroll
                for(int i=0;i<R;++i) av[i]=*reinterpret_cast<const float4*>(&sA[ty*R+i][kk]);
                #pragma unroll
                for(int j=0;j<C;++j) bv[j]=*reinterpret_cast<const float4*>(&sB[tx*C+j][kk]);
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
    }
    float s=0.f;
    #pragma unroll
    for(int i=0;i<R;++i)
        #pragma unroll
        for(int j=0;j<C;++j) s+=acc[i][j];
    if(s==12345.f) out[blockIdx.x*blockDim.x+tid]=s;
}
extern "C" int launch_inner(int mode,int r,int c,int hx,int hy,int bkp,int iters,int blocks,void* out,void* st){
    musaStream_t s=(musaStream_t)st;
    #define D(R_,C_,HX_,HY_,BKP_) if(r==R_&&c==C_&&hx==HX_&&hy==HY_&&bkp==BKP_){ \
        if(mode==0) inner_test<R_,C_,HX_,HY_,BKP_,0><<<blocks,HX_*HY_,0,s>>>((float*)out,iters); \
        else inner_test<R_,C_,HX_,HY_,BKP_,1><<<blocks,HX_*HY_,0,s>>>((float*)out,iters); return (int)musaGetLastError(); }
    D(4,4,16,16,33) D(4,4,16,16,36) D(2,4,8,16,33) D(4,4,8,8,33) D(2,4,8,8,33)
    D(8,8,8,8,65) D(8,8,8,8,36) D(4,8,8,16,65) D(4,8,8,16,68) D(8,4,16,8,65) D(8,4,16,8,68)
    D(8,8,8,8,68) D(4,8,8,16,33) D(8,4,16,8,33) D(8,8,8,8,33)
    return -1;
}
