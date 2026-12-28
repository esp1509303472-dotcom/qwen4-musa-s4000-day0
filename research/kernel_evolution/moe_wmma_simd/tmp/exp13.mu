// FastMoE: single-warp (THREADS=128 = 1 MUSA hardware warp) WMMA BM16
// W4A16 grouped MoE for MTT S4000 (mp_22).
//   - BLOCK_M=16, NACC=4 (64 output columns per CTA), fragA reused across 4 N tiles.
//   - Only low 32 lanes (tid<32) issue mma_sync (16x16x16 BF16 -> FP32).
//   - w13: grid (max_blocks, I/32=4), BK=64, SMEM stride LDM=80, ~12.5KiB, 5 blk/SM.
//   - w2 : grid (max_blocks, H/64=32), single-pass BK=128, LDM=144, ~22.5KiB, 3 blk/SM.
//   - Zero-fp32-conversion 0x43004300u bf16x2 dual SIMD nibble unpack.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace mtmusa::wmma;

#define BLOCK_M 16
#define THREADS 128

__device__ __forceinline__ float bits_to_float(uint32_t u) {
    union { uint32_t u; float f; } x; x.u = u; return x.f;
}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f) {
    return __float2bfloat16_rn(f);
}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x) {
    unsigned short t = *reinterpret_cast<unsigned short*>(&x);
    return bits_to_float(((uint32_t)t) << 16);
}
__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ __mt_bfloat162 as_bf162(uint32_t u) {
    __mt_bfloat162 r;
    *reinterpret_cast<uint32_t*>(&r) = u;
    return r;
}
__device__ __forceinline__ uint32_t bf162_u32(__mt_bfloat162 x) {
    return *reinterpret_cast<uint32_t*>(&x);
}

// Zero-fp32-conversion dual SIMD nibble unpack.
// Each nibble n in 0..15 becomes bf16 value (n-8)*scale:
//   BF16 exponent 134 (0x4300 = 128.0, ULP=1.0) + n -> exact 128+n in bf16;
//   hfma2(p, 1.0, -136.0) -> exact n-8 in bf16; hmul2 by bf16 scale.
// Scale is bf16-exact in runtime (checkpoint scales upcast bf16->fp32), so the
// bf16 product rounds identically to fp32 multiply -> bf16 pack.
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


// Manual WMMA fragment loads from standard row-major (A) / weight-row-major (B)
// shared tiles with stride ldm.  Fragment lane l holds:
//   row0 = l>>2, row1 = row0+8, k-pairs q = l&3 at k=2q,2q+1 and 8+2q,8+2q+1.
// Avoids load_matrix_sync's generic-pointer addrspace branch/scalar fallback.
__device__ __forceinline__ void load_frag_a(
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major>& a,
    const __mt_bfloat16* s, int ldm, int koff, int lane)
{
    int r0 = lane >> 2;
    int q = lane & 3;
    int r1 = r0 + 8;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s + r0 * ldm + koff);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s + r1 * ldm + koff);
    uint32_t* fa = reinterpret_cast<uint32_t*>(&a);
    fa[0] = p0[q];
    fa[1] = p0[4 + q];
    fa[2] = p1[q];
    fa[3] = p1[4 + q];
}
__device__ __forceinline__ void load_frag_b(
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major>& b,
    const __mt_bfloat16* s, int ldm, int koff, int lane)
{
    int n0 = lane >> 2;
    int q = lane & 3;
    int n1 = n0 + 8;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s + n0 * ldm + koff);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s + n1 * ldm + koff);
    uint32_t* fb = reinterpret_cast<uint32_t*>(&b);
    fb[0] = p0[q];
    fb[1] = p0[4 + q];
    fb[2] = p1[q];
    fb[3] = p1[4 + q];
}

// ---------------------------------------------------------------------------
// 1) Align topk ids into BLOCK_M=16 groups, E <= 256.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) align_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_padded,
    int routes, int E)
{
    __shared__ int counts[256];
    __shared__ int scan[256];
    __shared__ int cursor[256];
    int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < routes; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    int padded = 0;
    if (tid < E) {
        int c = counts[tid];
        padded = ((c + BLOCK_M - 1) / BLOCK_M) * BLOCK_M;
        scan[tid] = padded;
    } else {
        scan[tid] = 0;
    }
    __syncthreads();
    #pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    int total = scan[255];
    int start = (tid < E) ? (scan[tid] - padded) : 0;
    if (tid < E) {
        cursor[tid] = start;
        int nb = padded >> 4;
        int b0 = start >> 4;
        for (int j = 0; j < nb; ++j) expert_ids[b0 + j] = tid;
    }
    for (int i = tid; i < total; i += blockDim.x) sorted_ids[i] = -1;
    __syncthreads();
    for (int i = tid; i < routes; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&cursor[e], 1);
            sorted_ids[pos] = i;
        }
    }
    __syncthreads();
    if (tid == 0) num_padded[0] = total;
}

// ---------------------------------------------------------------------------
// 2) W13 + fused SiLU(gate)*up.
//    BM=16, 1 warp=128 threads, NACC=4 (32 gate + 32 up = 64 weight rows),
//    BK=64, K=2048 -> 32 tiles. SMEM: A[16][80]+B[64][80] bf16 = 12800B.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS, 5) w13_kernel(
    const __mt_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ w13,
    const float* __restrict__ s13,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_padded,
    __mt_bfloat16* __restrict__ act)
{
    const int Hc = 2048, Ic = 128;
    constexpr int BK = 64;
    constexpr int LDM = 80;
    __shared__ __align__(32) __mt_bfloat16 sA[16 * LDM];   // 2560B
    __shared__ __align__(32) __mt_bfloat16 sB[64 * LDM];   // 10240B

    int m_block = blockIdx.x;
    int nblocks = num_padded[0] >> 4;
    if (m_block >= nblocks) return;
    int expert = expert_ids[m_block];
    if (expert < 0) return;

    int tid = threadIdx.x;   // 0..127
    int y = blockIdx.y;      // 0..3, covers 32 I-channels
    int n0 = y * 32;

    // A staging mapping: 16 token rows x 8 uint4 chunks (8 bf16 each) = 128 threads.
    int arow = tid >> 3;
    int ak = (tid & 7) * 8;
    // B staging mapping: 64 weight rows x 2 halves (32 nibbles = 16B) = 128 threads.
    int brow = tid >> 1;
    int bhalf = tid & 1;
    int grow = (brow < 32) ? (n0 + brow) : (128 + n0 + (brow - 32));
    const uint8_t* wrow = w13 + ((int64_t)expert * (2 * Ic) + grow) * (Hc >> 1);
    const float* srow = s13 + ((int64_t)expert * (2 * Ic) + grow) * (Hc >> 6);

    int rA = sorted_ids[m_block * 16 + arow];
    int tokA = (rA >= 0) ? (rA >> 3) : 0;
    const __mt_bfloat16* Arow = (rA >= 0) ? (hidden + (int64_t)tokA * Hc) : nullptr;

    fragment<accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    fill_fragment(c0, 0.f);
    fill_fragment(c1, 0.f);
    fill_fragment(c2, 0.f);
    fill_fragment(c3, 0.f);

    #pragma unroll 1
    for (int tile = 0; tile < 32; ++tile) {
#ifndef SKIP13_STAGE
        // Stage A tile 16 x 64 bf16.
        uint4 av = make_uint4(0, 0, 0, 0);
        if (Arow != nullptr) {
            av = *reinterpret_cast<const uint4*>(Arow + tile * BK + ak);
        }
        *reinterpret_cast<uint4*>(sA + arow * LDM + ak) = av;

        // Stage + unpack B tile 64 rows x 64 bf16 (scale applies to whole tile).
        uint4 raw = *reinterpret_cast<const uint4*>(wrow + tile * (BK >> 1) + bhalf * 16);
        float sc = srow[tile];
        __mt_bfloat162 sc2 = __float2bfloat162_rn(sc);
        uint32_t o[16];
        unpack_word_simd(raw.x, sc2, o + 0);
        unpack_word_simd(raw.y, sc2, o + 4);
        unpack_word_simd(raw.z, sc2, o + 8);
        unpack_word_simd(raw.w, sc2, o + 12);
        uint4* bdst = reinterpret_cast<uint4*>(sB + brow * LDM + bhalf * 32);
        bdst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        bdst[1] = make_uint4(o[4], o[5], o[6], o[7]);
        bdst[2] = make_uint4(o[8], o[9], o[10], o[11]);
        bdst[3] = make_uint4(o[12], o[13], o[14], o[15]);

#endif
        __syncthreads();
#ifndef SKIP13_MMA
        if (tid < 32) {
            int lane = tid;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int koff = kk * 16;
                fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
                fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
                load_frag_a(a, sA, LDM, koff, lane);
                load_frag_b(b, sB + 0 * 16 * LDM, LDM, koff, lane);
                mma_sync(c0, a, b, c0);
                load_frag_b(b, sB + 1 * 16 * LDM, LDM, koff, lane);
                mma_sync(c1, a, b, c1);
                load_frag_b(b, sB + 2 * 16 * LDM, LDM, koff, lane);
                mma_sync(c2, a, b, c2);
                load_frag_b(b, sB + 3 * 16 * LDM, LDM, koff, lane);
                mma_sync(c3, a, b, c3);
            }
        }
#endif
        __syncthreads();
    }

    // Epilogue: store 4 accumulators to SMEM (reuse sB), fuse SiLU(gate)*up.
    float* tilebuf = reinterpret_cast<float*>(sB);
#ifndef SKIP13_STORE
    if (tid < 32) {
        store_matrix_sync(tilebuf + 0 * 256, c0, 16, mem_row_major);
        store_matrix_sync(tilebuf + 1 * 256, c1, 16, mem_row_major);
        store_matrix_sync(tilebuf + 2 * 256, c2, 16, mem_row_major);
        store_matrix_sync(tilebuf + 3 * 256, c3, 16, mem_row_major);
    }
#endif
    __syncthreads();
#ifndef SKIP13_EPI
    {
        int erow = tid >> 3;          // 0..15 token row
        int ecol0 = (tid & 7) * 4;    // 0..28 step 4 within 32 I
        int rr = sorted_ids[m_block * 16 + erow];
        if (rr >= 0) {
            int t = ecol0 >> 4;       // 0 or 1 (16-col tile inside 32)
            int cc = ecol0 & 15;
            uint32_t out2[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                float g0 = tilebuf[(t * 256) + erow * 16 + cc + q * 2 + 0];
                float g1 = tilebuf[(t * 256) + erow * 16 + cc + q * 2 + 1];
                float u0 = tilebuf[((2 + t) * 256) + erow * 16 + cc + q * 2 + 0];
                float u1 = tilebuf[((2 + t) * 256) + erow * 16 + cc + q * 2 + 1];
                __mt_bfloat162 v = __floats2bfloat162_rn(silu_f(g0) * u0, silu_f(g1) * u1);
                out2[q] = bf162_u32(v);
            }
            *reinterpret_cast<uint2*>(act + (int64_t)rr * Ic + n0 + ecol0) =
                make_uint2(out2[0], out2[1]);
        }
#endif
    }
}

// ---------------------------------------------------------------------------
// 3) W2 + topk weight multiply.
//    BM=16, 1 warp=128 threads, NACC=4 (64 output cols), single-pass K=128.
//    SMEM: A[16][144]+B[64][144] bf16 = 23040B. Exactly 2 __syncthreads.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS, 3) w2_kernel(
    const __mt_bfloat16* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ s2,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_padded,
    const void* __restrict__ topk_weights,
    int weights_bf16,
    __mt_bfloat16* __restrict__ y_buf)
{
    const int Hc = 2048, Ic = 128;
    constexpr int K = 128;
    constexpr int LDM = 144;
    __shared__ __align__(32) __mt_bfloat16 sA[16 * LDM];   // 4608B
    __shared__ __align__(32) __mt_bfloat16 sB[64 * LDM];   // 18432B

    int m_block = blockIdx.x;
    int nblocks = num_padded[0] >> 4;
    if (m_block >= nblocks) return;
    int expert = expert_ids[m_block];
    if (expert < 0) return;

    int tid = threadIdx.x;
    int n0 = blockIdx.y * 64;

    // A: 16 rows x 8 chunks of 16 bf16 (32B) = 128 threads.
    int arow = tid >> 3;
    int ak = (tid & 7) * 16;
    int rA = sorted_ids[m_block * 16 + arow];
    uint4 av0 = make_uint4(0, 0, 0, 0), av1 = make_uint4(0, 0, 0, 0);
    if (rA >= 0) {
        const __mt_bfloat16* ap = act + (int64_t)rA * Ic + ak;
        av0 = *reinterpret_cast<const uint4*>(ap);
        av1 = *reinterpret_cast<const uint4*>(ap + 8);
    }
    *reinterpret_cast<uint4*>(sA + arow * LDM + ak) = av0;
    *reinterpret_cast<uint4*>(sA + arow * LDM + ak + 8) = av1;

    // B: 64 rows x 2 halves of 64 nibbles (32B) = 128 threads; 1 scale per half.
    int brow = tid >> 1;
    int bhalf = tid & 1;
    int grow = n0 + brow;
    const uint8_t* wp = w2 + ((int64_t)expert * Hc + grow) * (Ic >> 1) + bhalf * 32;
    uint4 w0 = *reinterpret_cast<const uint4*>(wp);
    uint4 w1 = *reinterpret_cast<const uint4*>(wp + 16);
    float sc = s2[((int64_t)expert * Hc + grow) * (Ic >> 6) + bhalf];
    __mt_bfloat162 sc2 = __float2bfloat162_rn(sc);
    uint32_t o[32];
    unpack_word_simd(w0.x, sc2, o + 0);
    unpack_word_simd(w0.y, sc2, o + 4);
    unpack_word_simd(w0.z, sc2, o + 8);
    unpack_word_simd(w0.w, sc2, o + 12);
    unpack_word_simd(w1.x, sc2, o + 16);
    unpack_word_simd(w1.y, sc2, o + 20);
    unpack_word_simd(w1.z, sc2, o + 24);
    unpack_word_simd(w1.w, sc2, o + 28);
    uint4* bdst = reinterpret_cast<uint4*>(sB + brow * LDM + bhalf * 64);
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        bdst[q] = make_uint4(o[q * 4 + 0], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]);
    }

    __syncthreads();

    fragment<accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    fill_fragment(c0, 0.f);
    fill_fragment(c1, 0.f);
    fill_fragment(c2, 0.f);
    fill_fragment(c3, 0.f);
    if (tid < 32) {
        int lane = tid;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int koff = kk * 16;
            fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a;
            fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
            load_frag_a(a, sA, LDM, koff, lane);
            load_frag_b(b, sB + 0 * 16 * LDM, LDM, koff, lane);
            mma_sync(c0, a, b, c0);
            load_frag_b(b, sB + 1 * 16 * LDM, LDM, koff, lane);
            mma_sync(c1, a, b, c1);
            load_frag_b(b, sB + 2 * 16 * LDM, LDM, koff, lane);
            mma_sync(c2, a, b, c2);
            load_frag_b(b, sB + 3 * 16 * LDM, LDM, koff, lane);
            mma_sync(c3, a, b, c3);
        }
        float* tilebuf = reinterpret_cast<float*>(sB);
        store_matrix_sync(tilebuf + 0 * 256, c0, 16, mem_row_major);
        store_matrix_sync(tilebuf + 1 * 256, c1, 16, mem_row_major);
        store_matrix_sync(tilebuf + 2 * 256, c2, 16, mem_row_major);
        store_matrix_sync(tilebuf + 3 * 256, c3, 16, mem_row_major);
    }
    __syncthreads();

    // Epilogue: 16 rows x 8 threads x 8 cols = 1024 outputs, uint4 store.
    {
        int erow = tid >> 3;          // 0..15 token row
        int ecol0 = (tid & 7) * 8;    // 0..56 step 8, entirely inside one 16-col tile
        int rr = sorted_ids[m_block * 16 + erow];
        if (rr >= 0) {
            float w_;
            if (weights_bf16)
                w_ = bf2f(reinterpret_cast<const __mt_bfloat16*>(topk_weights)[rr]);
            else
                w_ = reinterpret_cast<const float*>(topk_weights)[rr];
            float* tilebuf = reinterpret_cast<float*>(sB);
            int nt = ecol0 >> 4;
            int cc = ecol0 & 15;
            const float* src = tilebuf + nt * 256 + erow * 16 + cc;
            float4 v0 = *reinterpret_cast<const float4*>(src);
            float4 v1 = *reinterpret_cast<const float4*>(src + 4);
            __mt_bfloat162 h0 = __floats2bfloat162_rn(v0.x * w_, v0.y * w_);
            __mt_bfloat162 h1 = __floats2bfloat162_rn(v0.z * w_, v0.w * w_);
            __mt_bfloat162 h2 = __floats2bfloat162_rn(v1.x * w_, v1.y * w_);
            __mt_bfloat162 h3 = __floats2bfloat162_rn(v1.z * w_, v1.w * w_);
            uint4 outv = make_uint4(bf162_u32(h0), bf162_u32(h1),
                                    bf162_u32(h2), bf162_u32(h3));
            *reinterpret_cast<uint4*>(y_buf + (int64_t)rr * Hc + n0 + ecol0) = outv;
        }
    }
}

// ---------------------------------------------------------------------------
// 4) Top-k reduce.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) reduce_kernel(
    const __mt_bfloat16* __restrict__ y_buf,
    __mt_bfloat16* __restrict__ out,
    int M, int topk, int H)
{
    int m = blockIdx.x;
    int h0 = blockIdx.y * 512 + threadIdx.x * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const __mt_bfloat16* base = y_buf + (int64_t)(m * topk) * H + h0;
    for (int k = 0; k < topk; ++k) {
        uint2 v = *reinterpret_cast<const uint2*>(base + (int64_t)k * H);
        a0 += bits_to_float((v.x & 0xFFFFu) << 16);
        a1 += bits_to_float(v.x & 0xFFFF0000u);
        a2 += bits_to_float((v.y & 0xFFFFu) << 16);
        a3 += bits_to_float(v.y & 0xFFFF0000u);
    }
    __mt_bfloat16* dst = out + (int64_t)m * H + h0;
    __mt_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
    __mt_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
    *reinterpret_cast<uint2*>(dst) = make_uint2(bf162_u32(p0), bf162_u32(p1));
}

extern "C" int qwen4_fast_moe_launch(
    const void* hidden,
    const int32_t* topk_ids,
    const void* topk_weights,
    const uint8_t* w13,
    const float* s13,
    const uint8_t* w2,
    const float* s2,
    void* out,
    void* ws_sorted_ids,
    void* ws_expert_ids,
    void* ws_num_padded,
    void* ws_act,
    void* ws_y,
    int M, int topk, int E, int H, int I,
    int weights_bf16,
    void* stream_ptr)
{
    if (M <= 0 || topk <= 0 || E <= 0 || E > 256) return -1;
    if (topk != 8 || H != 2048 || I != 128) return -2;
    musaStream_t stream = (musaStream_t)stream_ptr;
    int routes = M * topk;
    int min_e = (routes < E) ? routes : E;
    int max_padded = routes + (BLOCK_M - 1) * min_e;
    int max_blocks = max_padded >> 4;

    align_kernel<<<1, 256, 0, stream>>>(
        topk_ids, (int32_t*)ws_sorted_ids, (int32_t*)ws_expert_ids,
        (int32_t*)ws_num_padded, routes, E);

    dim3 g13(max_blocks, I / 32);
    w13_kernel<<<g13, THREADS, 0, stream>>>(
        (const __mt_bfloat16*)hidden, w13, s13,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, (__mt_bfloat16*)ws_act);

    dim3 g2(max_blocks, H / 64);
    w2_kernel<<<g2, THREADS, 0, stream>>>(
        (const __mt_bfloat16*)ws_act, w2, s2,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, topk_weights, weights_bf16,
        (__mt_bfloat16*)ws_y);

    dim3 gr(M, H / 512);
    reduce_kernel<<<gr, 128, 0, stream>>>(
        (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);

    return (int)musaGetLastError();
}

extern "C" int qwen4_fast_moe_debug(
    const void* hidden, const int32_t* topk_ids, const void* topk_weights,
    const uint8_t* w13, const float* s13, const uint8_t* w2, const float* s2,
    void* out, void* ws_sorted_ids, void* ws_expert_ids, void* ws_num_padded,
    void* ws_act, void* ws_y,
    int M, int topk, int E, int H, int I, int weights_bf16, void* stream_ptr, int which)
{
    musaStream_t stream = (musaStream_t)stream_ptr;
    int routes = M * topk;
    int min_e = (routes < E) ? routes : E;
    int max_blocks = (routes + (BLOCK_M - 1) * min_e) >> 4;
    if (which == 0) {
        align_kernel<<<1, 256, 0, stream>>>(
            topk_ids, (int32_t*)ws_sorted_ids, (int32_t*)ws_expert_ids,
            (int32_t*)ws_num_padded, routes, E);
    } else if (which == 1) {
        dim3 g13(max_blocks, I / 32);
        w13_kernel<<<g13, THREADS, 0, stream>>>(
            (const __mt_bfloat16*)hidden, w13, s13,
            (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
            (const int32_t*)ws_num_padded, (__mt_bfloat16*)ws_act);
    } else if (which == 2) {
        dim3 g2(max_blocks, H / 64);
        w2_kernel<<<g2, THREADS, 0, stream>>>(
            (const __mt_bfloat16*)ws_act, w2, s2,
            (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
            (const int32_t*)ws_num_padded, topk_weights, weights_bf16,
            (__mt_bfloat16*)ws_y);
    } else {
        dim3 gr(M, H / 512);
        reduce_kernel<<<gr, 128, 0, stream>>>(
            (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);
    }
    return (int)musaGetLastError();
}
