#include <musa_runtime.h>
#include <stdint.h>

__global__ void bw_kernel(const uint4* __restrict__ in, float* __restrict__ out, int64_t n4, int iters) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int it = 0; it < iters; ++it) {
        for (int64_t i = idx; i < n4; i += stride) {
            uint4 v = in[i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0xdeadbeefu) out[0] = 1.0f;
}

__global__ void fma_kernel(float* __restrict__ out, int iters) {
    float a = (float)(threadIdx.x & 7) * 0.001f + 1.0f;
    float b = a + 0.5f;
    float c0=a, c1=b, c2=a+b, c3=a-b, c4=a*0.5f, c5=b*0.5f, c6=a+1.f, c7=b+1.f;
    for (int i = 0; i < iters; ++i) {
        c0 = fmaf(c0, a, 0.0001f); c1 = fmaf(c1, b, 0.0001f);
        c2 = fmaf(c2, a, 0.0001f); c3 = fmaf(c3, b, 0.0001f);
        c4 = fmaf(c4, a, 0.0001f); c5 = fmaf(c5, b, 0.0001f);
        c6 = fmaf(c6, a, 0.0001f); c7 = fmaf(c7, b, 0.0001f);
    }
    float s = c0+c1+c2+c3+c4+c5+c6+c7;
    if (s == 1234567.0f) out[0] = s;
}

__global__ void lds_kernel(const float* __restrict__ in, float* __restrict__ out, int iters) {
    __shared__ float sm[8*64];
    for (int i = threadIdx.x; i < 8*64; i += blockDim.x) sm[i] = in[i];
    __syncthreads();
    float acc = 0;
    int t = threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(sm[j*64 + (t & 63)], acc, 0.001f);
    }
    if (acc == 12345.0f) out[0] = acc;
}

extern "C" int launch_bw(const void* in, void* out, int64_t n4, int iters, int blocks, int threads, void* stream) {
    bw_kernel<<<blocks, threads, 0, (musaStream_t)stream>>>((const uint4*)in, (float*)out, n4, iters);
    return (int)musaGetLastError();
}
extern "C" int launch_fma(void* out, int iters, int blocks, int threads, void* stream) {
    fma_kernel<<<blocks, threads, 0, (musaStream_t)stream>>>((float*)out, iters);
    return (int)musaGetLastError();
}
extern "C" int launch_lds(const void* in, void* out, int iters, int blocks, int threads, void* stream) {
    lds_kernel<<<blocks, threads, 0, (musaStream_t)stream>>>((const float*)in, (float*)out, iters);
    return (int)musaGetLastError();
}

// Row-stream pattern: each thread streams one row of `row_bytes` in 16B chunks.
// Row stride = 1024B (w13 packed K), 64B (w2 packed K).
__global__ void rowload_kernel(const uint8_t* __restrict__ base, float* __restrict__ out,
                               int nrows, int row_bytes, int rows_per_block) {
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int r = blk * rows_per_block + tid;
    if (tid >= rows_per_block) return;
    uint32_t acc = 0;
    const uint8_t* p = base + (int64_t)r * row_bytes;
    int n16 = row_bytes >> 4;
    for (int i = 0; i < n16; ++i) {
        uint4 v = *(const uint4*)(p + i * 16);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = 1.0f;
}
extern "C" int launch_rowload(const void* base, void* out, int nrows, int row_bytes, int rows_per_block, int threads, void* stream) {
    int blocks = (nrows + rows_per_block - 1) / rows_per_block;
    rowload_kernel<<<blocks, threads, 0, (musaStream_t)stream>>>((const uint8_t*)base, (float*)out, nrows, row_bytes, rows_per_block);
    return (int)musaGetLastError();
}

// Tiled coalesced weight load: each block covers `rows_per_block` rows, each row
// `row_bytes` long; tile K into chunks of `seg_bytes` (16*threads_per_row).
// threads_per_row = 8 => seg 128B (full cache line), 4 => 64B.
__global__ void tiledload_kernel(const uint8_t* __restrict__ base, float* __restrict__ out,
                                 int nrows, int row_bytes, int rows_per_block,
                                 int threads_per_row) {
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int chunk = tid % threads_per_row;
    int row_in_iter = tid / threads_per_row;
    int rows_per_iter = nthreads / threads_per_row;
    int seg_bytes = threads_per_row * 16;
    int nseg = row_bytes / seg_bytes;
    int blk = blockIdx.x;
    uint32_t acc = 0;
    for (int s = 0; s < nseg; ++s) {
        for (int rb = 0; rb < rows_per_block; rb += rows_per_iter) {
            int r = blk * rows_per_block + rb + row_in_iter;
            if (r < nrows && (rb + row_in_iter) < rows_per_block) {
                const uint8_t* p = base + (int64_t)r * row_bytes + s * seg_bytes + chunk * 16;
                uint4 v = *(const uint4*)p;
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
        }
    }
    if (acc == 0xdeadbeefu) out[0] = 1.0f;
}
extern "C" int launch_tiledload(const void* base, void* out, int nrows, int row_bytes, int rows_per_block, int threads_per_row, int threads, void* stream) {
    int blocks = (nrows + rows_per_block - 1) / rows_per_block;
    tiledload_kernel<<<blocks, threads, 0, (musaStream_t)stream>>>((const uint8_t*)base, (float*)out, nrows, row_bytes, rows_per_block, threads_per_row);
    return (int)musaGetLastError();
}
