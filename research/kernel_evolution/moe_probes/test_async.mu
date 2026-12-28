#include <musa_runtime.h>
#include <stdint.h>
#define AS1 __attribute__((address_space(1)))
#define AS3 __attribute__((address_space(3)))
extern "C" __global__ void test_async_kernel(const void* g, void* out) {
    __shared__ __align__(16) char s[64];
    int tid = threadIdx.x;
    if (tid < 4) {
        __musa_memcpy_g2s((void AS3*)(s + tid*16), (const void AS1*)((const char*)g + tid*16), 16, 0);
    }
    __musa_memcpy_g2s_commit_group();
    __musa_memcpy_g2s_wait_group(0);
    __syncthreads();
    ((char*)out)[tid] = s[tid];
}
extern "C" int launch_test_async(const void* g, void* out, void* stream) {
    test_async_kernel<<<1, 64, 0, (musaStream_t)stream>>>(g, out);
    return (int)musaGetLastError();
}
