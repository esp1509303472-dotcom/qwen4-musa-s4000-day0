#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;
template<int NACC>
__global__ void __launch_bounds__(32) wmma_peak(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps){
    __shared__ __mt_bfloat16 sA[16*16];
    __shared__ __mt_bfloat16 sB[16*16];
    for(int i=threadIdx.x;i<256;i+=32){sA[i]=A[i];sB[i]=B[i];}
    __syncthreads();
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
    fragment<accumulator,16,16,16,float> c[NACC];
    #pragma unroll
    for(int i=0;i<NACC;++i) fill_fragment(c[i],0.f);
    for(int st=0;st<steps;++st){
        load_matrix_sync(a,sA,16);
        load_matrix_sync(b,sB,16);
        #pragma unroll
        for(int i=0;i<NACC;++i) mma_sync(c[i],a,b,c[i]);
    }
    #pragma unroll
    for(int i=0;i<NACC;++i) store_matrix_sync(C+i*256,c[i],16,mem_row_major);
}
extern "C" int launch_wmma_peak(int nacc,int steps,int blocks,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(nacc==1) wmma_peak<1><<<blocks,32,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(nacc==2) wmma_peak<2><<<blocks,32,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(nacc==4) wmma_peak<4><<<blocks,32,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else wmma_peak<8><<<blocks,32,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    return (int)musaGetLastError();
}
