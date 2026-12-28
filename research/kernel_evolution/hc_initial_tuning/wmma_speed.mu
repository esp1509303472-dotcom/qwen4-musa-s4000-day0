#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
using namespace mtmusa::wmma;
template<int NACC>
__global__ void __launch_bounds__(128) wmma_loop(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C,int K,int steps){
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[NACC];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[NACC];
    fragment<accumulator,16,16,16,float> c[NACC];
    #pragma unroll
    for(int i=0;i<NACC;++i) fill_fragment(c[i],0.0f);
    for(int st=0;st<steps;++st){
        int k0=(st*NACC*16) % (K-16*NACC+1);
        #pragma unroll
        for(int i=0;i<NACC;++i){
            load_matrix_sync(a[i], A + k0 + i*16, K);
            load_matrix_sync(b[i], B + k0 + i*16, K);
        }
        #pragma unroll
        for(int i=0;i<NACC;++i) mma_sync(c[i],a[i],b[i],c[i]);
    }
    __shared__ float tile[16][16];
    #pragma unroll
    for(int i=0;i<NACC;++i) store_matrix_sync(&tile[0][0], c[i], 16, mem_row_major);
    __syncthreads();
    if(threadIdx.x<32) for(int i=threadIdx.x;i<256;i+=32) C[i]=tile[i>>4][i&15];
}
extern "C" int launch_speed(int nacc,int K,int steps,int threads,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(nacc==1) wmma_loop<1><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,K,steps);
    else if(nacc==2) wmma_loop<2><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,K,steps);
    else wmma_loop<4><<<1,threads,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C,K,steps);
    return (int)musaGetLastError();
}
