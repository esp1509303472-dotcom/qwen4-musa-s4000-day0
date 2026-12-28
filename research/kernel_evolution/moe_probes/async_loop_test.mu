#include <musa_runtime.h>
#include <stdint.h>
#define AS1 __attribute__((address_space(1)))
#define AS3 __attribute__((address_space(3)))
__device__ __forceinline__ void cpa(void* sm, const void* gm){ __musa_memcpy_g2s((void AS3*)sm,(const void AS1*)gm,8,0); }
template<int MODE>
__global__ void kloop(const uint8_t* g, uint8_t* out){
    extern __shared__ __align__(16) uint8_t sm[];
    int tid=threadIdx.x;
    for(int t=0;t<16;++t){
        uint8_t* buf=sm+((t&1)<<13);
        if(MODE==0){
            cpa(buf+tid*8, g + t*8192 + tid*8);
            __musa_memcpy_g2s_commit_group();
            __musa_memcpy_g2s_wait_group(0);
        } else if(MODE==1){
            cpa(buf+tid*8, g + t*8192 + tid*8);
            __musa_memcpy_g2s_commit_group();
            __musa_memcpy_g2s_wait_group(1);
        } else {
            if(t+1<16){
                cpa(buf+tid*8, g + (t+1)*8192 + tid*8);
                __musa_memcpy_g2s_commit_group();
                __musa_memcpy_g2s_wait_group(1);
            } else {
                __musa_memcpy_g2s_wait_group(0);
            }
        }
        __syncthreads();
        if(tid==0) out[t]=sm[tid];
        __syncthreads();
    }
}
extern "C" int launch_aloop(const void* g, void* out, int mode, void* stream){
    musaStream_t st=(musaStream_t)stream;
    if(mode==0) kloop<0><<<1,1024,16384,st>>>((const uint8_t*)g,(uint8_t*)out);
    else if(mode==1) kloop<1><<<1,1024,16384,st>>>((const uint8_t*)g,(uint8_t*)out);
    else kloop<2><<<1,1024,16384,st>>>((const uint8_t*)g,(uint8_t*)out);
    return (int)musaGetLastError();
}
