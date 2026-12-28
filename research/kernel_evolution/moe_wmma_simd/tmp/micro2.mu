#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u) {
    __mt_bfloat162 r; *reinterpret_cast<uint32_t*>(&r) = u; return r;
}
__device__ __forceinline__ uint32_t bf162_u32(__mt_bfloat162 x) {
    return *reinterpret_cast<uint32_t*>(&x);
}
__device__ __forceinline__ uint32_t u_from_f(float f) {
    union { uint32_t u; float f; } x; x.f = f; return x.u;
}
__device__ __forceinline__ float f_from_u(uint32_t u) {
    union { uint32_t u; float f; } x; x.u = u; return x.f;
}
// kind 0: bit trick hfma2/hmul2 (4 words independent per thread)
// kind 1: fp32 dequant + floats2bfloat162_rn
// kind 2: bit ops only
// kind 3: hfma2 only
// kind 4: hmul2 only
__global__ void unpack_bench2(const uint32_t* in, const float* scin, uint32_t* out, int iters, int kind) {
    int tid = threadIdx.x;
    uint32_t w[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) w[q] = in[tid * 4 + q];
    float sc = scin[tid];
    __mt_bfloat162 sc2 = __float2bfloat162_rn(sc);
    const __mt_bfloat162 one2 = as_bf162(0x3F803F80u);
    const __mt_bfloat162 neg136 = as_bf162(0xC308C308u);
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            uint32_t ww = w[qi] + (uint32_t)it;
            uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            if (kind == 0) {
                uint32_t p01 = ((ww & 0xFu) | ((ww << 12) & 0x000F0000u)) | 0x43004300u;
                uint32_t p23 = (((ww >> 8) & 0xFu) | ((ww << 4) & 0x000F0000u)) | 0x43004300u;
                uint32_t p45 = (((ww >> 16) & 0xFu) | ((ww >> 4) & 0x000F0000u)) | 0x43004300u;
                uint32_t p67 = (((ww >> 24) & 0xFu) | ((ww >> 12) & 0x000F0000u)) | 0x43004300u;
                o0 = bf162_u32(__hmul2(__hfma2(as_bf162(p01), one2, neg136), sc2));
                o1 = bf162_u32(__hmul2(__hfma2(as_bf162(p23), one2, neg136), sc2));
                o2 = bf162_u32(__hmul2(__hfma2(as_bf162(p45), one2, neg136), sc2));
                o3 = bf162_u32(__hmul2(__hfma2(as_bf162(p67), one2, neg136), sc2));
            } else if (kind == 1) {
                float q0 = (f_from_u(0x4B000000u | (ww & 0xFu)) - 8388616.0f) * sc;
                float q1 = (f_from_u(0x4B000000u | ((ww >> 4) & 0xFu)) - 8388616.0f) * sc;
                float q2 = (f_from_u(0x4B000000u | ((ww >> 8) & 0xFu)) - 8388616.0f) * sc;
                float q3 = (f_from_u(0x4B000000u | ((ww >> 12) & 0xFu)) - 8388616.0f) * sc;
                float q4 = (f_from_u(0x4B000000u | ((ww >> 16) & 0xFu)) - 8388616.0f) * sc;
                float q5 = (f_from_u(0x4B000000u | ((ww >> 20) & 0xFu)) - 8388616.0f) * sc;
                float q6 = (f_from_u(0x4B000000u | ((ww >> 24) & 0xFu)) - 8388616.0f) * sc;
                float q7 = (f_from_u(0x4B000000u | ((ww >> 28) & 0xFu)) - 8388616.0f) * sc;
                o0 = bf162_u32(__floats2bfloat162_rn(q0, q1));
                o1 = bf162_u32(__floats2bfloat162_rn(q2, q3));
                o2 = bf162_u32(__floats2bfloat162_rn(q4, q5));
                o3 = bf162_u32(__floats2bfloat162_rn(q6, q7));
            } else if (kind == 2) {
                uint32_t p01 = ((ww & 0xFu) | ((ww << 12) & 0x000F0000u)) | 0x43004300u;
                uint32_t p23 = (((ww >> 8) & 0xFu) | ((ww << 4) & 0x000F0000u)) | 0x43004300u;
                uint32_t p45 = (((ww >> 16) & 0xFu) | ((ww >> 4) & 0x000F0000u)) | 0x43004300u;
                uint32_t p67 = (((ww >> 24) & 0xFu) | ((ww >> 12) & 0x000F0000u)) | 0x43004300u;
                o0 = p01 ^ 0x1234; o1 = p23 ^ 0x5678; o2 = p45 ^ 0x9abc; o3 = p67 ^ 0xdef0;
            } else if (kind == 3) {
                uint32_t p01 = ((ww & 0xFu) | ((ww << 12) & 0x000F0000u)) | 0x43004300u;
                o0 = bf162_u32(__hfma2(as_bf162(p01), one2, neg136));
                o1 = bf162_u32(__hfma2(as_bf162(ww), one2, neg136));
                o2 = bf162_u32(__hfma2(as_bf162(p01), one2, neg136));
                o3 = bf162_u32(__hfma2(as_bf162(ww), one2, neg136));
            } else {
                o0 = bf162_u32(__hmul2(as_bf162(ww), sc2));
                o1 = bf162_u32(__hmul2(as_bf162(ww ^ 0x1111), sc2));
                o2 = bf162_u32(__hmul2(as_bf162(ww), sc2));
                o3 = bf162_u32(__hmul2(as_bf162(ww ^ 0x1111), sc2));
            }
            if (qi == 0) { acc0 ^= o0 ^ o1 ^ o2 ^ o3; }
            else if (qi == 1) { acc1 ^= o0 ^ o1 ^ o2 ^ o3; }
            else if (qi == 2) { acc2 ^= o0 ^ o1 ^ o2 ^ o3; }
            else { acc3 ^= o0 ^ o1 ^ o2 ^ o3; }
        }
    }
    out[tid * 4 + 0] = acc0; out[tid * 4 + 1] = acc1;
    out[tid * 4 + 2] = acc2; out[tid * 4 + 3] = acc3;
}
extern "C" int launch_unpack2(const void* in, const void* sc, void* out, int blocks, int iters, int kind, void* st) {
    unpack_bench2<<<blocks, 128, 0, (musaStream_t)st>>>((const uint32_t*)in, (const float*)sc, (uint32_t*)out, iters, kind);
    return (int)musaGetLastError();
}
