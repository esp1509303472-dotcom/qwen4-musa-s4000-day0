#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;
template<int MODE>
__global__ void __launch_bounds__(128) wmma_sh(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int steps){
    __shared__ __mt_bfloat16 sA[16*16];
    __shared__ __mt_bfloat16 sB[16*16];
    for(int i=threadIdx.x;i<256;i+=blockDim.x){ sA[i]=A[i]; sB[i]=B[i]; }
    __syncthreads();
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
    fragment<accumulator,16,16,16,float> c;
    fill_fragment(c,0.0f);
    for(int st=0;st<steps;++st){
        if(MODE!=2){
            load_matrix_sync(a, sA, 16);
            load_matrix_sync(b, sB, 16);
        }
        mma_sync(c,a,b,c);
    }
    __shared__ float tile[16][16];
    store_matrix_sync(&tile[0][0],c,16,mem_row_major);
    __syncthreads();
    if(threadIdx.x<32) for(int i=threadIdx.x;i<256;i+=32) C[i]=tile[i>>4][i&15];
}
extern "C" int launch_sh(int mode,int steps,int threads,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(mode==0) wmma_sh<0><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else if(mode==1) wmma_sh<1><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    else wmma_sh<2><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,steps);
    return (int)musaGetLastError();
}
