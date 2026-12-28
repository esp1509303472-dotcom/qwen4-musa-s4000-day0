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
__global__ void __launch_bounds__(128, 3) pure_kernel(float* out, int active, int kind) {
    __shared__ __align__(32) __mt_bfloat16 sA[16 * 144];
    __shared__ __align__(32) __mt_bfloat16 sB[64 * 144];
    int tid = threadIdx.x;
    if ((int)blockIdx.x >= active) return;
    // initialize minimally (avoid uninit?)
    if (tid < 16) { sA[tid] = __float2bfloat16(1.0f); sB[tid] = __float2bfloat16(1.0f); }
    __syncthreads();
    fragment<accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    fill_fragment(c0, 0.f); fill_fragment(c1, 0.f); fill_fragment(c2, 0.f); fill_fragment(c3, 0.f);
    if (tid < 32) {
        int lane = tid;
        fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
        fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
        if (kind == 0 || kind == 4) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_frag_a(a, sA, 144, koff, lane);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    load_frag_b(b, sB + nt * 16 * 144, 144, koff, lane);
                    mma_sync(c0, a, b, c0);
                }
            }
        } else if (kind == 1) {
            load_frag_a(a, sA, 0, 0, lane);
            load_frag_b(b, sB, 144, 0, lane);
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                mma_sync(c0, a, b, c0);
                mma_sync(c1, a, b, c1);
                mma_sync(c2, a, b, c2);
                mma_sync(c3, a, b, c3);
            }
        } else if (kind == 2) {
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
            out[blockIdx.x * 128 + tid] = __uint_as_float(acc);
            return;
        } else if (kind == 3) {
            // lane-packed: one uint4 per fragment
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                uint4 va = *reinterpret_cast<const uint4*>(sA + (kk * 32 + lane) * 8);
                uint32_t* fa = reinterpret_cast<uint32_t*>(&a);
                fa[0] = va.x; fa[1] = va.y; fa[2] = va.z; fa[3] = va.w;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint4 vb = *reinterpret_cast<const uint4*>(sB + ((nt * 8 + kk) * 32 + lane) * 8);
                    uint32_t* fb = reinterpret_cast<uint32_t*>(&b);
                    fb[0] = vb.x; fb[1] = vb.y; fb[2] = vb.z; fb[3] = vb.w;
                    mma_sync(c0, a, b, c0);
                }
            }
        } else if (kind == 5) {
            // load_matrix_sync
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int koff = kk * 16;
                load_matrix_sync(a, sA + koff, 144);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    load_matrix_sync(b, sB + nt * 16 * 144 + koff, 144);
                    mma_sync(c0, a, b, c0);
                }
            }
        }
        float* f0 = reinterpret_cast<float*>(&c0);
        float s = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) s += f0[q];
        out[blockIdx.x * 128 + tid] = s;
    }
}
extern "C" int launch_pure(void* out, int blocks, int active, int kind, void* st) {
    pure_kernel<<<blocks, 128, 0, (musaStream_t)st>>>((float*)out, active, kind);
    return (int)musaGetLastError();
}
