#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
template<int NG>
__global__ void __launch_bounds__(128*NG) warp_groups(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps){
    __shared__ __mt_bfloat16 sA[256];
    __shared__ __mt_bfloat16 sB[256];
    int tid=threadIdx.x;
    for(int i=tid;i<256;i+=128*NG){sA[i]=A[i];sB[i]=B[i];}
    __syncthreads();
    int wid=tid/128;
    int ltid=tid%128;
    if(ltid<32){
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
        for(int i=0;i<4;++i) store_matrix_sync(C+(wid*4+i)*256,c[i],16,mem_row_major);
    }
}
extern "C" int launch_wg(int ng,int steps,int blocks,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(ng==1) warp_groups<1><<<blocks,128,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(ng==2) warp_groups<2><<<blocks,256,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(ng==4) warp_groups<4><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(ng==8) warp_groups<8><<<blocks,1024,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    return (int)musaGetLastError();
}
