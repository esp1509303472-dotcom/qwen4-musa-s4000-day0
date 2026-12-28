#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;
template<int GROUPS>
__global__ void wmma_multi(const __mt_bfloat16* A, const __mt_bfloat16* B, float* C,
                           int lda, int ldb, int ldc, int K){
    int g = threadIdx.x >> 5;
    if (g >= GROUPS) return;
    int row = g * 16;
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
    fragment<accumulator,16,16,16,float> c;
    fill_fragment(c,0.0f);
    for(int k=0;k<K;k+=16){
        load_matrix_sync(a, A + (int64_t)row*lda + k, lda);
        load_matrix_sync(b, B + k, ldb);
        mma_sync(c,a,b,c);
    }
    store_matrix_sync(C + (int64_t)row*ldc, c, ldc, mem_row_major);
}
extern "C" int launch_multi(const void* A,const void* B,void* C,int lda,int ldb,int ldc,int K,int groups,void* st){
    musaStream_t s=(musaStream_t)st;
    if(groups==4) wmma_multi<4><<<1,128,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,lda,ldb,ldc,K);
    else wmma_multi<8><<<1,256,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,lda,ldb,ldc,K);
    return (int)musaGetLastError();
}
