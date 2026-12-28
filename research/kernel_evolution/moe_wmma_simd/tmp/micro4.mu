#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <stdint.h>
using namespace mtmusa::wmma;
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
// kind 0: unrolled 8 kk manual loads + 4 mma
// kind 1: non-unrolled 8 kk manual loads + 4 mma
// kind 2: fragments loaded once, 32 mma (no shared loads)
// kind 3: only shared loads (4 uint32 x 5 per kk x8), xor into out
// kind 4: load_matrix_sync version unrolled
__global__ void __launch_bounds__(128, 3) mma_struct_kernel(
    const __mt_bfloat16* in, float* out, int active, int kind) {
    __shared__ __align__(32) __mt_bfloat16 sA[16 * 144];
    __shared__ __align__(32) __mt_bfloat16 sB[64 * 144];
    int tid = threadIdx.x;
    if ((int)blockIdx.x >= active) return;
    for (int i = tid; i < 16 * 144; i += 128) sA[i] = in[i];
    for (int i = tid; i < 64 * 144; i += 128) sB[i] = in[i + 16 * 144];
    __syncthreads();
    fragment<accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    fill_fragment(c0, 0.f); fill_fragment(c1, 0.f); fill_fragment(c2, 0.f); fill_fragment(c3, 0.f);
    if (tid < 32) {
        int lane = tid;
        fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
        fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
        if (kind == 0) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_frag_a(a, sA, 144, koff, lane);
                load_frag_b(b, sB + 0 * 16 * 144, 144, koff, lane);
                mma_sync(c0, a, b, c0);
                load_frag_b(b, sB + 1 * 16 * 144, 144, koff, lane);
                mma_sync(c1, a, b, c1);
                load_frag_b(b, sB + 2 * 16 * 144, 144, koff, lane);
                mma_sync(c2, a, b, c2);
                load_frag_b(b, sB + 3 * 16 * 144, 144, koff, lane);
                mma_sync(c3, a, b, c3);
            }
        } else if (kind == 1) {
            #pragma unroll 1
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_frag_a(a, sA, 144, koff, lane);
                load_frag_b(b, sB + 0 * 16 * 144, 144, koff, lane);
                mma_sync(c0, a, b, c0);
                load_frag_b(b, sB + 1 * 16 * 144, 144, koff, lane);
                mma_sync(c1, a, b, c1);
                load_frag_b(b, sB + 2 * 16 * 144, 144, koff, lane);
                mma_sync(c2, a, b, c2);
                load_frag_b(b, sB + 3 * 16 * 144, 144, koff, lane);
                mma_sync(c3, a, b, c3);
            }
        } else if (kind == 2) {
            load_frag_a(a, sA, 144, 0, lane);
            load_frag_b(b, sB, 144, 0, lane);
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                mma_sync(c0, a, b, c0);
                mma_sync(c1, a, b, c1);
                mma_sync(c2, a, b, c2);
                mma_sync(c3, a, b, c3);
            }
        } else if (kind == 3) {
            uint32_t acc = 0;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_frag_a(a, sA, 144, koff, lane);
                uint32_t* fa = reinterpret_cast<uint32_t*>(&a);
                acc ^= fa[0] ^ fa[1] ^ fa[2] ^ fa[3];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    load_frag_b(b, sB + nt * 16 * 144, 144, koff, lane);
                    uint32_t* fb = reinterpret_cast<uint32_t*>(&b);
                    acc ^= fb[0] ^ fb[1] ^ fb[2] ^ fb[3];
                }
            }
            out[(blockIdx.x * 32 + lane)] = __uint_as_float(acc);
            return;
        } else {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_matrix_sync(a, sA + koff, 144);
                load_matrix_sync(b, sB + 0 * 16 * 144 + koff, 144);
                mma_sync(c0, a, b, c0);
                load_matrix_sync(b, sB + 1 * 16 * 144 + koff, 144);
                mma_sync(c1, a, b, c1);
                load_matrix_sync(b, sB + 2 * 16 * 144 + koff, 144);
                mma_sync(c2, a, b, c2);
                load_matrix_sync(b, sB + 3 * 16 * 144 + koff, 144);
                mma_sync(c3, a, b, c3);
            }
        }
        float* f0 = reinterpret_cast<float*>(&c0);
        float* f1 = reinterpret_cast<float*>(&c1);
        float* f2 = reinterpret_cast<float*>(&c2);
        float* f3 = reinterpret_cast<float*>(&c3);
        float s = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) s += f0[q] + f1[q] + f2[q] + f3[q];
        out[blockIdx.x * 128 + tid] = s;
    }
}
extern "C" int launch_mma_struct(const void* in, void* out, int blocks, int active, int kind, void* st) {
    dim3 g(blocks, 1);
    mma_struct_kernel<<<g, 128, 0, (musaStream_t)st>>>((const __mt_bfloat16*)in, (float*)out, active, kind);
    return (int)musaGetLastError();
}
