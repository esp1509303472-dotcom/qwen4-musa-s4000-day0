#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
template <typename Frag>
__device__ __forceinline__ void load_frag_a_direct(
    Frag& a, const __mt_bfloat16* p, int ldm, int lane) {
    unsigned offset = ((unsigned)lane >> 2) * ((unsigned)ldm >> 1) + ((unsigned)lane & 3u);
    __musa_hmma_m16n16k16_ld_abc_32_x4((int *)&a, 0, (const int *)p, offset, 4u, (unsigned)ldm << 2);
}
__global__ void __launch_bounds__(128,3) direct_kernel(float* out, int active, int kind) {
    __shared__ __align__(32) __mt_bfloat16 sA[16*144];
    __shared__ __align__(32) __mt_bfloat16 sB[64*144];
    int tid=threadIdx.x;
    if((int)blockIdx.x>=active) return;
    if(tid<16){sA[tid]=__float2bfloat16(1.f);sB[tid]=__float2bfloat16(1.f);}
    __syncthreads();
    fragment<accumulator,16,16,16,float> c0,c1,c2,c3;
    fill_fragment(c0,0.f); fill_fragment(c1,0.f); fill_fragment(c2,0.f); fill_fragment(c3,0.f);
    if(tid<32){
        int lane=tid;
        fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> a;
        fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> b;
        if(kind==0){
            #pragma unroll
            for(int kk=0;kk<8;++kk){
                int koff=kk*16;
                load_frag_a_direct(a,sA+koff,144,lane);
                #pragma unroll
                for(int nt=0;nt<4;++nt){
                    load_frag_a_direct(b,sB+nt*16*144+koff,144,lane);
                    mma_sync(c0,a,b,c0);
                }
            }
        } else {
            // direct loads only
            uint32_t acc=0;
            #pragma unroll
            for(int kk=0;kk<8;++kk){
                int koff=kk*16;
                load_frag_a_direct(a,sA+koff,144,lane);
                uint32_t* fa=reinterpret_cast<uint32_t*>(&a); acc^=fa[0]^fa[1]^fa[2]^fa[3];
                #pragma unroll
                for(int nt=0;nt<4;++nt){
                    load_frag_a_direct(b,sB+nt*16*144+koff,144,lane);
                    uint32_t* fb=reinterpret_cast<uint32_t*>(&b); acc^=fb[0]^fb[1]^fb[2]^fb[3];
                }
            }
            out[blockIdx.x*128+tid]=__uint_as_float(acc); return;
        }
        float* f0=reinterpret_cast<float*>(&c0); float s=0.f;
        for(int q=0;q<8;++q) s+=f0[q];
        out[blockIdx.x*128+tid]=s;
    }
}
extern "C" int launch_direct(void* out,int blocks,int active,int kind,void* st){
    direct_kernel<<<blocks,128,0,(musaStream_t)st>>>((float*)out,active,kind);
    return (int)musaGetLastError();
}
