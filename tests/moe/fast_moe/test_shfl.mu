#include <musa_runtime.h>
extern "C" __global__ void shfl_kernel(float* out, int width) {
    int lane = threadIdx.x;
    float v = (float)lane;
    float a = __shfl_xor_sync(0xFFFFFFFFu, v, 1, width);
    float b = __shfl_xor_sync(0xFFFFFFFFu, v, 2, width);
    float c = __shfl_xor_sync(0xFFFFFFFFu, v, 4, width);
    out[lane*3+0] = a; out[lane*3+1] = b; out[lane*3+2] = c;
}
extern "C" int launch_shfl(float* out, int width, void* stream) {
    shfl_kernel<<<1,128,0,(musaStream_t)stream>>>(out, width);
    return (int)musaGetLastError();
}
