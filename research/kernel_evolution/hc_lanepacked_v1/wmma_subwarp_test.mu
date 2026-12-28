#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__global__ void __launch_bounds__(128) subwarp_test(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps,int mode){
    __shared__ __mt_bfloat16 sA[256];
    __shared__ __mt_bfloat16 sB[256];
    int tid=threadIdx.x;
    for(int i=tid;i<256;i+=128){ sA[i]=A[i]; sB[i]=B[i]; }
    __syncthreads();
    int g=tid/32;
    if(mode==0 && g!=0) return;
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
    float* base = C + g*4*256;
    #pragma unroll
    for(int i=0;i<4;++i) store_matrix_sync(base+i*256,c[i],16,mem_row_major);
}
extern "C" int launch_sub(int mode,int steps,int blocks,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    subwarp_test<<<blocks,128,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps,mode);
    return (int)musaGetLastError();
}
