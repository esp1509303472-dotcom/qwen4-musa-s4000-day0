#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
template<int NT, int SYNC>
__global__ void __launch_bounds__(512) sync_test(const __mt_bfloat16* A,const __mt_bfloat16* B,float* C){
    __shared__ __mt_bfloat16 sA[64][32];
    __shared__ __mt_bfloat16 sB[64][32];
    int tid=threadIdx.x; int wid=tid/128, ltid=tid%128;
    int wr=wid/2, wc=wid%2;
    for(int i=tid;i<64*32;i+=512){ ((uint16_t*)sA)[i]=((const uint16_t*)A)[i%256]; ((uint16_t*)sB)[i]=((const uint16_t*)B)[i%256]; }
    __syncthreads();
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a[2];
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b[2];
    fragment<accumulator,16,16,16,float> c[4];
    #pragma unroll
    for(int i=0;i<4;++i) fill_fragment(c[i],0.f);
    for(int kt=0;kt<NT;++kt){
        if(SYNC==1) __syncthreads();
        if(wid<4 && ltid<32){
            #pragma unroll
            for(int kk=0;kk<32;kk+=16){
                #pragma unroll
                for(int i=0;i<2;++i) load_matrix_sync(a[i],&sA[wr*32+i*16][kk],32);
                #pragma unroll
                for(int j=0;j<2;++j) load_matrix_sync(b[j],&sB[wc*32+j*16][kk],32);
                #pragma unroll
                for(int i=0;i<2;++i)
                    #pragma unroll
                    for(int j=0;j<2;++j) mma_sync(c[i*2+j],a[i],b[j],c[i*2+j]);
            }
        }
        if(SYNC==2) __syncthreads();
    }
    if(wid<4 && ltid<32){
        #pragma unroll
        for(int i=0;i<2;++i)
            #pragma unroll
            for(int j=0;j<2;++j){
                float* dst=C+((int64_t)blockIdx.x*64*64 + (wr*32+i*16)*64 + wc*32+j*16);
                store_matrix_sync(dst,c[i*2+j],64,mem_row_major);
            }
    }
}
extern "C" int launch_sync_test(int mode,int nt,int blocks,const void* A,const void* B,void* C,void* st){
    musaStream_t s=(musaStream_t)st;
    if(mode==0) sync_test<16,0><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);
    else if(nt==16 && mode==1) sync_test<16,1><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);
    else if(nt==16 && mode==2) sync_test<16,2><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);
    else if(mode==3) sync_test<4,1><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);
    else if(mode==4) sync_test<8,1><<<blocks,512,0,s>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)C);
    return (int)musaGetLastError();
}
