#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u) { __mt_bfloat162 r; *reinterpret_cast<uint32_t*>(&r)=u; return r; }
__device__ __forceinline__ uint32_t bf162_u32(__mt_bfloat162 x) { return *reinterpret_cast<uint32_t*>(&x); }
__global__ void __launch_bounds__(128) op_kernel(uint32_t* out, int iters, int kind) {
    int tid = threadIdx.x;
    uint32_t a0 = tid, a1 = tid + 1, a2 = tid + 2, a3 = tid + 3;
    float f0 = (float)tid, f1 = f0 + 1.f, f2 = f0 + 2.f, f3 = f0 + 3.f;
    __mt_bfloat162 b0 = as_bf162(0x3F803F80u ^ tid), b1 = as_bf162(0x3F803F80u ^ (tid+1));
    __mt_bfloat162 b2 = as_bf162(0x3F803F80u ^ (tid+2)), b3 = as_bf162(0x3F803F80u ^ (tid+3));
    const __mt_bfloat162 c1 = as_bf162(0x3F803F80u), c2 = as_bf162(0x34003400u);
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        if (kind == 0) { // 8 independent uint adds per iter
            a0 += a1; a2 += a3; a0 ^= a2; a1 ^= a3; a0 += 3u; a1 += 5u; a2 += 7u; a3 += 11u;
        } else if (kind == 1) { // 8 fp32 fma independent
            f0 = fmaf(f0, 1.0001f, 0.5f); f1 = fmaf(f1, 1.0001f, 0.5f);
            f2 = fmaf(f2, 1.0001f, 0.5f); f3 = fmaf(f3, 1.0001f, 0.5f);
            f0 = fmaf(f0, 0.9999f, 0.25f); f1 = fmaf(f1, 0.9999f, 0.25f);
            f2 = fmaf(f2, 0.9999f, 0.25f); f3 = fmaf(f3, 0.9999f, 0.25f);
        } else if (kind == 2) { // 4 __hfma2 = 8 scalar bf16 fma + 4 __hmul2 = 8 scalar bf16 mul
            b0 = __hfma2(b0, c1, c2); b1 = __hfma2(b1, c1, c2);
            b2 = __hfma2(b2, c1, c2); b3 = __hfma2(b3, c1, c2);
            b0 = __hmul2(b0, c1); b1 = __hmul2(b1, c1);
            b2 = __hmul2(b2, c1); b3 = __hmul2(b3, c1);
        } else { // bit trick one word unpack (4 pairs) = 16 bf16 scalar ops + ~12 int
            uint32_t w = a0;
            uint32_t p01 = ((w & 0xFu) | ((w << 12) & 0x000F0000u)) | 0x43004300u;
            uint32_t p23 = (((w >> 8) & 0xFu) | ((w << 4) & 0x000F0000u)) | 0x43004300u;
            uint32_t p45 = (((w >> 16) & 0xFu) | ((w >> 4) & 0x000F0000u)) | 0x43004300u;
            uint32_t p67 = (((w >> 24) & 0xFu) | ((w >> 12) & 0x000F0000u)) | 0x43004300u;
            a1 ^= bf162_u32(__hmul2(__hfma2(as_bf162(p01), c1, c2), c1));
            a2 ^= bf162_u32(__hmul2(__hfma2(as_bf162(p23), c1, c2), c1));
            a3 ^= bf162_u32(__hmul2(__hfma2(as_bf162(p45), c1, c2), c1));
            a0 ^= bf162_u32(__hmul2(__hfma2(as_bf162(p67), c1, c2), c1));
        }
    }
    uint32_t res = a0 ^ a1 ^ a2 ^ a3 ^ bf162_u32(b0) ^ bf162_u32(b1) ^ bf162_u32(b2) ^ bf162_u32(b3);
    if (kind == 1) res ^= (uint32_t)(f0 + f1 + f2 + f3);
    out[blockIdx.x * 128 + tid] = res;
}
extern "C" int launch_op(void* out, int blocks, int iters, int kind, void* st) {
    op_kernel<<<blocks, 128, 0, (musaStream_t)st>>>((uint32_t*)out, iters, kind);
    return (int)musaGetLastError();
}
