#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;

__global__ void wmma_gemm16(
    const __mt_bfloat16* A, const __mt_bfloat16* B, float* C,
    int lda, int ldb, int ldc, int K)
{
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
    fragment<accumulator, 16, 16, 16, float> c;
    fill_fragment(c, 0.0f);
    for (int k = 0; k < K; k += 16) {
        load_matrix_sync(a, A + k, lda);
        // B is [N, K] row-major; viewed as [K, N] col-major starting at B + n0
        load_matrix_sync(b, B + k, ldb);
        mma_sync(c, a, b, c);
    }
    store_matrix_sync(C, c, ldc, mem_row_major);
}
extern "C" int launch_wmma(const void* A, const void* B, void* C, int lda,int ldb,int ldc,int K,int threads,void* st){
    musaStream_t s=(musaStream_t)st;
    wmma_gemm16<<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,lda,ldb,ldc,K);
    return (int)musaGetLastError();
}
