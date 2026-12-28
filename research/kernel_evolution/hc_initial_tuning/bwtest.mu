#include <musa_runtime.h>
#include <stdint.h>
#include <musa_bf16.h>

__global__ void read_u4(const uint32_t* __restrict__ w, float* __restrict__ out, int n_rows) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_rows / 4) return;
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t* p = w + ((int64_t)warp * 4 + r) * 128; // 256 bf16 = 128 u32
        uint4 v = *reinterpret_cast<const uint4*>(p + lane * 4); // 16B = 4 u32 = 8 bf16
        acc += (float)(v.x & 0xffff) + (float)(v.y & 0xffff) + (float)(v.z & 0xffff) + (float)(v.w & 0xffff);
    }
    if (acc == 12345.0f) out[warp] = acc;
}
__global__ void read_u32(const uint32_t* __restrict__ w, float* __restrict__ out, int n_rows) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_rows / 4) return;
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t* p = w + ((int64_t)warp * 4 + r) * 128;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t v = p[lane + j * 32];
            acc += (float)(v & 0xffff) + (float)(v >> 16);
        }
    }
    if (acc == 46340.0f) out[warp] = acc;
}
__global__ void read_u2(const uint32_t* __restrict__ w, float* __restrict__ out, int n_rows) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_rows / 4) return;
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t* p = w + ((int64_t)warp * 4 + r) * 128;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint2 v = *reinterpret_cast<const uint2*>(p + (lane + j * 32) * 2);
            acc += (float)(v.x & 0xffff) + (float)(v.y & 0xffff);
        }
    }
    if (acc == 46340.0f) out[warp] = acc;
}
extern "C" int launch_bw(int which, const void* w, void* out, int n_rows, int warps_per_block, void* stream) {
    int warps = n_rows / 4;
    int blocks = (warps + warps_per_block - 1) / warps_per_block;
    musaStream_t st = (musaStream_t)stream;
    if (which == 0) read_u4<<<blocks, warps_per_block*32, 0, st>>>((const uint32_t*)w, (float*)out, n_rows);
    else if (which == 1) read_u32<<<blocks, warps_per_block*32, 0, st>>>((const uint32_t*)w, (float*)out, n_rows);
    else read_u2<<<blocks, warps_per_block*32, 0, st>>>((const uint32_t*)w, (float*)out, n_rows);
    return (int)musaGetLastError();
}
