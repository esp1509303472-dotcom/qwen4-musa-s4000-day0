#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;

__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u) {
    __mt_bfloat162 r; *reinterpret_cast<uint32_t*>(&r) = u; return r;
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
__device__ __forceinline__ void load_frag_a(
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major>& a,
    const __mt_bfloat16* s, int ldm, int koff, int lane) {
    int r0 = lane >> 2, q = lane & 3, r1 = r0 + 8;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s + r0 * ldm + koff);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s + r1 * ldm + koff);
    uint32_t* fa = reinterpret_cast<uint32_t*>(&a);
    fa[0] = p0[q]; fa[1] = p0[4 + q]; fa[2] = p1[q]; fa[3] = p1[4 + q];
}
__device__ __forceinline__ void load_frag_b(
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major>& b,
    const __mt_bfloat16* s, int ldm, int koff, int lane) {
    int n0 = lane >> 2, q = lane & 3, n1 = n0 + 8;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s + n0 * ldm + koff);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s + n1 * ldm + koff);
    uint32_t* fb = reinterpret_cast<uint32_t*>(&b);
    fb[0] = p0[q]; fb[1] = p0[4 + q]; fb[2] = p1[q]; fb[3] = p1[4 + q];
}
__global__ void mma_bench_kernel(const __mt_bfloat16* in, float* out, int iters, int all128) {
    __shared__ __align__(32) __mt_bfloat16 sA[16 * 80];
    __shared__ __align__(32) __mt_bfloat16 sB[64 * 80];
    int tid = threadIdx.x;
    for (int i = tid; i < 16 * 80; i += 128) sA[i] = in[i];
    for (int i = tid; i < 64 * 80; i += 128) sB[i] = in[i + 16 * 80];
    __syncthreads();
    fragment<accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    fill_fragment(c0, 0.f); fill_fragment(c1, 0.f); fill_fragment(c2, 0.f); fill_fragment(c3, 0.f);
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
    bool active = all128 ? true : (tid < 32);
    if (active) {
        int lane = tid & 31;
        load_frag_a(a, sA, 80, 0, lane);
        load_frag_b(b, sB, 80, 0, lane);
        #pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            mma_sync(c0, a, b, c0);
            mma_sync(c1, a, b, c1);
            mma_sync(c2, a, b, c2);
            mma_sync(c3, a, b, c3);
        }
        float* f0 = reinterpret_cast<float*>(&c0);
        float s = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) s += f0[q];
        out[blockIdx.x * 128 + tid] = s;
    }
}
__global__ void unpack_bench_kernel(const uint32_t* in, const float* scin, uint32_t* out, int iters) {
    int tid = threadIdx.x;
    uint32_t w = in[tid];
    float sc = scin[tid];
    __mt_bfloat162 sc2 = __float2bfloat162_rn(sc);
    uint32_t acc = 0;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        uint32_t o[4];
        unpack_word_simd(w + acc, sc2, o);
        acc ^= o[0] ^ o[1] ^ o[2] ^ o[3];
    }
    out[tid] = acc;
}
extern "C" int launch_mma(const void* in, void* out, int blocks, int iters, int all128, void* st) {
    mma_bench_kernel<<<blocks, 128, 0, (musaStream_t)st>>>((const __mt_bfloat16*)in, (float*)out, iters, all128);
    return (int)musaGetLastError();
}
extern "C" int launch_unpack(const void* in, const void* sc, void* out, int blocks, int iters, void* st) {
    unpack_bench_kernel<<<blocks, 128, 0, (musaStream_t)st>>>((const uint32_t*)in, (const float*)sc, (uint32_t*)out, iters);
    return (int)musaGetLastError();
}
