#include <musa_runtime.h>
#include <stdint.h>
__global__ void clock_kernel(unsigned long long* out, int iters) {
    unsigned long long t0 = clock64();
    uint32_t x = threadIdx.x;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) x = x * 1664525u + 1013904223u;
    unsigned long long t1 = clock64();
    if (threadIdx.x == 0) { out[blockIdx.x*2] = t0; out[blockIdx.x*2+1] = t1; }
    if (x == 0xdeadbeef) out[0] = x;
}
extern "C" int launch_clock(void* out, int blocks, int iters, void* st) {
    clock_kernel<<<blocks, 128, 0, (musaStream_t)st>>>((unsigned long long*)out, iters);
    return (int)musaGetLastError();
}
