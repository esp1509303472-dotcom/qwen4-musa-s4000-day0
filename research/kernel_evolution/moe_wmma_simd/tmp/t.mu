#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;
__global__ void k(const __mt_bfloat16* A, const __mt_bfloat16* B, float* C){
  fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
  fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
  fragment<accumulator,16,16,16,float> c;
  fill_fragment(c,0.f);
  if(threadIdx.x<32){
    load_matrix_sync(a,A,80);
    load_matrix_sync(b,B,80);
    mma_sync(c,a,b,c);
    store_matrix_sync(C,c,16,mem_row_major);
  }
}
extern "C" int go(const void* A,const void* B,void* C,void* st){k<<<1,128,0,(musaStream_t)st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);return (int)musaGetLastError();}
