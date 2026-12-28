#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float bits_to_float(uint32_t u) {
    union { uint32_t u; float f; } x; x.u = u; return x.f;
}
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u) {
    __mt_bfloat162 r;
    *reinterpret_cast<uint32_t*>(&r) = u;
    return r;
}
__device__ __forceinline__ uint32_t bf162_u32(__mt_bfloat162 x) {
    return *reinterpret_cast<uint32_t*>(&x);
}
__device__ __forceinline__ void unpack_word_simd(uint32_t w, __mt_bfloat162 sc2, uint32_t* o) {
    const __mt_bfloat162 one2 = as_bf162(0x3F803F80u);
    const __mt_bfloat162 neg136 = as_bf162(0xC308C308u);
    uint32_t p01 = ((w & 0xFu) | ((w << 12) & 0x000F0000u)) | 0x43004300u;
    uint32_t p23 = (((w >> 8) & 0xFu) | ((w << 4) & 0x000F0000u)) | 0x43004300u;
    uint32_t p45 = (((w >> 16) & 0xFu) | ((w >> 4) & 0x000F0000u)) | 0x43004300u;
    uint32_t p67 = (((w >> 24) & 0xFu) | ((w >> 12) & 0x000F0000u)) | 0x43004300u;
    o[0] = bf162_u32(__hmul2(__hfma2(as_bf162(p01), one2, neg136), sc2));
    o[1] = bf162_u32(__hmul2(__hfma2(as_bf162(p23), one2, neg136), sc2));
    o[2] = bf162_u32(__hmul2(__hfma2(as_bf162(p45), one2, neg136), sc2));
    o[3] = bf162_u32(__hmul2(__hfma2(as_bf162(p67), one2, neg136), sc2));
}
__device__ __forceinline__ float deq_nib_ref(uint32_t nib, float sc) {
    return (bits_to_float(0x4B000000u | nib) - 8388616.0f) * sc;
}
__global__ void unpack_test_kernel(const uint32_t* in, const float* sc_in,
                                   uint32_t* out_simd, uint32_t* out_ref, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t w = in[i];
    float sc = sc_in[i];
    __mt_bfloat162 sc2 = __float2bfloat162_rn(sc);
    uint32_t o[4];
    unpack_word_simd(w, sc2, o);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        out_simd[i * 4 + q] = o[q];
        uint32_t n0 = (w >> (8 * q)) & 0xFu;
        uint32_t n1 = (w >> (8 * q + 4)) & 0xFu;
        __mt_bfloat162 r = __floats2bfloat162_rn(deq_nib_ref(n0, sc), deq_nib_ref(n1, sc));
        out_ref[i * 4 + q] = bf162_u32(r);
    }
}
extern "C" int unpack_check_launch(const void* in, const void* sc, void* os, void* orf, int n, void* st) {
    int th = 256, bl = (n + th - 1) / th;
    unpack_test_kernel<<<bl, th, 0, (musaStream_t)st>>>((const uint32_t*)in, (const float*)sc,
        (uint32_t*)os, (uint32_t*)orf, n);
    return (int)musaGetLastError();
}
