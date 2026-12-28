#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
template<int TH, int GUARD32>
__global__ void __launch_bounds__(TH) peak_g(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps){
    __shared__ __mt_bfloat16 sA[256];
    __shared__ __mt_bfloat16 sB[256];
    for(int i=threadIdx.x;i<256;i+=TH){sA[i]=A[i];sB[i]=B[i];}
    __syncthreads();
    if(!GUARD32 || threadIdx.x<32){
        fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
        fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
        fragment<accumulator,16,16,16,float> c[4];
        #pragma unroll
        for(int i=0;i<4;++i) fill_fragment(c[i],0.f);
        for(int st=0;st<steps;++st){
            load_matrix_sync(a,sA,16);
            load_matrix_sync(b,sB,16);
            #pragma unroll
            for(int i=0;i<4;++i) mma_sync(c[i],a,b,c[i]);
        }
        #pragma unroll
        for(int i=0;i<4;++i){
            int off = (threadIdx.x/32)*4*256 + i*256;
            store_matrix_sync(C+off,c[i],16,mem_row_major);
        }
    }
}
// 4 groups all execute, each writes its own tile
__global__ void __launch_bounds__(128) groups4(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps){
    __shared__ __mt_bfloat16 sA[16][32];
    __shared__ __mt_bfloat16 sB[16][32];
    int tid=threadIdx.x;
    for(int i=tid;i<16*32;i+=128){ ((uint16_t*)sA)[i]=((const uint16_t*)A)[i%256]; ((uint16_t*)sB)[i]=((const uint16_t*)B)[i%256]; }
    __syncthreads();
    int g=tid/32;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
    fragment<accumulator,16,16,16,float> c[4];
    #pragma unroll
    for(int i=0;i<4;++i) fill_fragment(c[i],0.f);
    for(int st=0;st<steps;++st){
        load_matrix_sync(a,&sA[0][0],32);
        load_matrix_sync(b,&sB[0][0],32);
        #pragma unroll
        for(int i=0;i<4;++i) mma_sync(c[i],a,b,c[i]);
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        store_matrix_sync(C + (g*4+i)*256, c[i], 16, mem_row_major);
    }
}
extern "C" int launch_peak_g(int cfg,int steps,int blocks,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(cfg==0) peak_g<32,0><<<blocks,32,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(cfg==1) peak_g<128,1><<<blocks,128,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(cfg==2) peak_g<256,1><<<blocks,256,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(cfg==3) groups4<<<blocks,128,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    return (int)musaGetLastError();
}
