#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

__global__ void add_kernel(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1.0f;
}

extern "C" int launch_add(const float* a, float* b, int n, void* stream) {
    dim3 grid((n + 127) / 128);
    dim3 block(128);
    add_kernel<<<grid, block, 0, (musaStream_t)stream>>>(a, b, n);
    return (int)musaGetLastError();
}

__global__ void bf_test(const __mt_bfloat16* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}
extern "C" int launch_bf(const __mt_bfloat16* in, float* out, int n, void* stream) {
    dim3 grid((n + 127) / 128);
    dim3 block(128);
    bf_test<<<grid, block, 0, (musaStream_t)stream>>>(in, out, n);
    return (int)musaGetLastError();
}
