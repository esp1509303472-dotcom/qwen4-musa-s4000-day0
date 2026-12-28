#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
__global__ void __launch_bounds__(32) acc_map_kernel(__mt_bfloat16* A,__mt_bfloat16* B,float* tile,float* raw){
    __shared__ __mt_bfloat16 sA[256];
    __shared__ __mt_bfloat16 sB[256];
    __shared__ float stile[256];
    int tid=threadIdx.x;
    for(int i=tid;i<256;i+=32){sA[i]=A[i];sB[i]=B[i];}
    __syncthreads();
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
    fragment<accumulator,16,16,16,float> c;
    load_matrix_sync(a,sA,16);
    load_matrix_sync(b,sB,16);
    fill_fragment(c,0.f);
    mma_sync(c,a,b,c);
    store_matrix_sync(stile,c,16,mem_row_major);
    __syncthreads();
    for(int i=tid;i<256;i+=32) tile[i]=stile[i];
    float* cf=reinterpret_cast<float*>(&c);
    #pragma unroll
    for(int k=0;k<8;++k) raw[tid*8+k]=cf[k];
}
extern "C" int launch_acc_map(void* A,void* B,void* tile,void* raw,void* st){
    acc_map_kernel<<<1,32,0,(musaStream_t)st>>>((__mt_bfloat16*)A,(__mt_bfloat16*)B,(float*)tile,(float*)raw);
    return (int)musaGetLastError();
}
