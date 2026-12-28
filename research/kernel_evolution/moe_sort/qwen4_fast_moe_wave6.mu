// Pure MUSA C++ fast grouped MoE for W4A16 (group64, uint4b8 low-nibble-first).
// TP4 verify shapes: M tokens, E=256 experts, topk=8, H=2048, I_tp=128.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <stdint.h>

#define BLOCK_M 8
#define W13_THREADS 512
#define W13_SMEM 35968
#define W2_THREADS 512
#define W2_SMEM 23552
#define RED_THREADS 128

__device__ __forceinline__ float bits_to_float(uint32_t u) {
    union { uint32_t u; float f; } x; x.u = u; return x.f;
}
__device__ __forceinline__ uint32_t float_to_bits(float f) {
    union { uint32_t u; float f; } x; x.f = f; return x.u;
}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f) {
    return __float2bfloat16_rn(f);
}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x) {
    unsigned short tmp = *reinterpret_cast<unsigned short*>(&x);
    return bits_to_float(((uint32_t)tmp) << 16);
}
__device__ __forceinline__ void load4_bf16(const __mt_bfloat16* p, float& a, float& b, float& c, float& d) {
    uint2 v = *reinterpret_cast<const uint2*>(p);
    a = bits_to_float((v.x & 0xFFFFu) << 16);
    b = bits_to_float(v.x & 0xFFFF0000u);
    c = bits_to_float((v.y & 0xFFFFu) << 16);
    d = bits_to_float(v.y & 0xFFFF0000u);
}
__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float4 load_f4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
// Exact narrow int4 (0..15) -> float (nibble - 8) via float mantissa trick.
__device__ __forceinline__ float nib_to_f(uint32_t nib) {
    return bits_to_float(0x4B000000u | nib) - 8388616.0f;
}
__device__ __forceinline__ uint16_t f2h_bits(float f) {
    __half h = __float2half_rn(f);
    return *reinterpret_cast<uint16_t*>(&h);
}
__device__ __forceinline__ uint32_t f2h2_bits(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float h_bits2f(uint16_t u) {
    __half h = *reinterpret_cast<__half*>(&u);
    return __half2float(h);
}

// ---------------------------------------------------------------------------
// 1) Single-block alignment, block_size=8, E <= 256.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) align_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_padded,
    int routes, int E)
{
    __shared__ int counts[256];
    __shared__ int cursor[256];
    int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < routes; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    // Wave6: warp-shuffle inclusive prefix scan (replaces 16-barrier Hillis-Steele).
    int padded = (tid < E) ? ((((counts[tid] + BLOCK_M - 1) / BLOCK_M)) * BLOCK_M) : 0;
    int lane = tid & 31;
    int warp = tid >> 5;
    int xscan = padded;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int y = __shfl_up_sync(0xFFFFFFFFu, xscan, off);
        if (lane >= off) xscan += y;
    }
    __shared__ int warp_totals[8];
    if (lane == 31) warp_totals[warp] = xscan;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < 8) ? warp_totals[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int y = __shfl_up_sync(0xFFFFFFFFu, t, off);
            if (lane >= off) t += y;
        }
        if (lane < 8) warp_totals[lane] = t;
    }
    __syncthreads();
    int prefix = xscan + ((warp > 0) ? warp_totals[warp - 1] : 0);
    int total = warp_totals[7];
    int start = prefix - padded;
    if (tid < E) {
        cursor[tid] = start;
        int nb = padded >> 3;
        int b0 = start >> 3;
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
// 2) W13 + fused SiLU*up.
//    BM=8, R=2 rows/thread, block covers 64 gate+64 up rows (BN_I=64),
//    K split 16 (16k/thread/tile), 1024 threads, K_TILE=256, 16 warps/SM.
//    tid = part*64 + rg ; owns gate row rg and up row 64+rg.
//    Shared: A_s 10240B + B_s 16384B + scale_s 9216B = 35840B.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(W13_THREADS, 2) w13_kernel(
    const __mt_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ w13,
    const float* __restrict__ s13,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_padded,
    __mt_bfloat16* __restrict__ act)
{
    const int Hc = 2048, Ic = 128;
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);            // 8 * 320 floats = 10240B
    uint8_t* B_s = smem + 10240;                             // 128 rows * 128B = 16384B
    uint8_t* S_s = smem + 26624;                             // 128 rows * 72B (bf16 padded) = 9216B
    uint64_t* Aptr_s = reinterpret_cast<uint64_t*>(smem + 35840);
    int32_t* route_s = reinterpret_cast<int32_t*>(smem + 35840 + 64);
    uint64_t* actptr_s = reinterpret_cast<uint64_t*>(smem + 35840 + 96);

    int m_block = blockIdx.x;
    int nblocks = num_padded[0] >> 3;
    if (m_block >= nblocks) return;
    int expert = expert_ids[m_block];
    if (expert < 0) return;

    int tid = threadIdx.x;     // 0..511
    // Warp remap: each warp covers 8 K-parts x 16 row-groups so the 4-wide
    // A_s shared loads from 8 distinct parts hit all 32 banks.
    int wrp = tid >> 7;
    int lane = tid & 127;
    int part = ((wrp & 1) << 3) | (lane >> 4);   // 0..15
    int rg = ((wrp >> 1) << 4) | (lane & 15);    // 0..31

    // Preload all scales as bf16 (exact: input scales are upcast bf16).
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        int cid = q * 512 + tid;
        int srow = cid >> 3;
        int schunk = cid & 7;
        int s_nrow = (srow < 64) ? (blockIdx.y * 64 + srow) : (Ic + blockIdx.y * 64 + (srow - 64));
        const float* sp = s13 + ((int64_t)expert * (2 * Ic) + s_nrow) * (Hc >> 6);
        float4 sv = *reinterpret_cast<const float4*>(sp + schunk * 4);
        uint32_t a = (float_to_bits(sv.x) >> 16) | ((float_to_bits(sv.y) >> 16) << 16);
        uint32_t b = (float_to_bits(sv.z) >> 16) | ((float_to_bits(sv.w) >> 16) << 16);
        *reinterpret_cast<uint2*>(S_s + srow * 72 + schunk * 8) = make_uint2(a, b);
    }
    if (tid < 8) {
        int r = sorted_ids[m_block * 8 + tid];
        route_s[tid] = r;
        int tok = (r >= 0) ? (r >> 3) : 0;
        Aptr_s[tid] = (r >= 0)
            ? (uint64_t)(hidden + (int64_t)tok * Hc + 0)
            : 0ull;
    }
    if (tid == 0) actptr_s[0] = (uint64_t)act;

    // Thread's 4 local B rows: slot0=gate rg, slot1=gate 32+rg,
    // slot2=up rg, slot3=up 32+rg. B_s rows are local 0..127.
    int w_nrow[4];
    w_nrow[0] = rg;
    w_nrow[1] = 32 + rg;
    w_nrow[2] = 64 + rg;
    w_nrow[3] = 96 + rg;
    int sgrad[4];
    sgrad[0] = rg * 72; sgrad[1] = (32 + rg) * 72;
    sgrad[2] = (64 + rg) * 72; sgrad[3] = (96 + rg) * 72;
    __syncthreads();

    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f; // gate i=rg
    float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f; // gate i=32+rg
    float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f; // up i=rg
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f,d4=0.f,d5=0.f,d6=0.f,d7=0.f; // up i=32+rg

    // Precompute staging pointers for this thread's two (row, chunk) slots.
    int sbrow0 = tid >> 3;
    int sbchunk = tid & 7;
    int sb_nrow0 = (sbrow0 < 64) ? (blockIdx.y * 64 + sbrow0) : (Ic + blockIdx.y * 64 + (sbrow0 - 64));
    int sbrow1 = 64 + (tid >> 3);
    int sb_nrow1 = (Ic + blockIdx.y * 64 + ((tid >> 3)));
    const uint8_t* wstage0 = w13 + ((int64_t)expert * (2 * Ic) + sb_nrow0) * (Hc >> 1) + sbchunk * 16;
    const uint8_t* wstage1 = w13 + ((int64_t)expert * (2 * Ic) + sb_nrow1) * (Hc >> 1) + sbchunk * 16;
    int bphys0 = sbchunk ^ (sbrow0 & 7);
    int bphys1 = sbchunk ^ (sbrow1 & 7);
    uint8_t* bdst0 = B_s + sbrow0 * 128 + bphys0 * 16;
    uint8_t* bdst1 = B_s + sbrow1 * 128 + bphys1 * 16;
    uint4 bv0 = *reinterpret_cast<const uint4*>(wstage0);
    uint4 bv1 = *reinterpret_cast<const uint4*>(wstage1);

    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        // Store prefetched B tile into shared.
        *reinterpret_cast<uint4*>(bdst0) = bv0;
        *reinterpret_cast<uint4*>(bdst1) = bv1;
        // Stage A: 512 threads load 4 bf16 each.
        {
            int at = tid >> 6;
            int k0 = (tid & 63) * 4;
            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
            uint64_t hp = Aptr_s[at];
            if (hp != 0ull) {
                load4_bf16(reinterpret_cast<const __mt_bfloat16*>(hp) + tile * 256 + k0,
                           x0, x1, x2, x3);
            }
            int pp = k0 >> 4;
            int off = k0 & 15;
            *reinterpret_cast<float4*>(A_s + at * 320 + pp * 20 + off) =
                make_float4(x0, x1, x2, x3);
        }
        __syncthreads();

        // Prefetch next B tile into registers (overlaps compute); clamp last tile.
        int ntile = (tile + 1 < 8) ? (tile + 1) : 7;
        bv0 = *reinterpret_cast<const uint4*>(wstage0 + (int64_t)ntile * 128);
        bv1 = *reinterpret_cast<const uint4*>(wstage1 + (int64_t)ntile * 128);

        // Load 4 weight rows' uint2 chunks (16k per part).
        uint2 wv0, wv1, wv2, wv3;
        {
            int glog = part >> 1;
            int off8 = (part & 1) * 8;
            int p0 = glog ^ (w_nrow[0] & 7);
            int p1 = glog ^ (w_nrow[1] & 7);
            int p2 = glog ^ (w_nrow[2] & 7);
            int p3 = glog ^ (w_nrow[3] & 7);
            // local B row indices: 0..127 corresponding to w_nrow
            int lr0 = rg, lr1 = 32 + rg, lr2 = 64 + rg, lr3 = 96 + rg;
            wv0 = *reinterpret_cast<const uint2*>(B_s + lr0 * 128 + p0 * 16 + off8);
            wv1 = *reinterpret_cast<const uint2*>(B_s + lr1 * 128 + p1 * 16 + off8);
            wv2 = *reinterpret_cast<const uint2*>(B_s + lr2 * 128 + p2 * 16 + off8);
            wv3 = *reinterpret_cast<const uint2*>(B_s + lr3 * 128 + p3 * 16 + off8);
        }
        int gglob = tile * 4 + (part >> 2);
        uint16_t hs0 = *reinterpret_cast<const uint16_t*>(S_s + sgrad[0] + gglob * 2);
        uint16_t hs1 = *reinterpret_cast<const uint16_t*>(S_s + sgrad[1] + gglob * 2);
        uint16_t hs2 = *reinterpret_cast<const uint16_t*>(S_s + sgrad[2] + gglob * 2);
        uint16_t hs3 = *reinterpret_cast<const uint16_t*>(S_s + sgrad[3] + gglob * 2);
        float ts0 = bits_to_float(((uint32_t)hs0) << 16);
        float ts1 = bits_to_float(((uint32_t)hs1) << 16);
        float ts2 = bits_to_float(((uint32_t)hs2) << 16);
        float ts3 = bits_to_float(((uint32_t)hs3) << 16);

        const float* Arow = A_s + part * 20;
        #pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            uint32_t sh = (h & 1) * 16;
            int wi = h >> 1;
            uint32_t ww0 = (wi == 0) ? wv0.x : wv0.y;
            uint32_t ww1 = (wi == 0) ? wv1.x : wv1.y;
            uint32_t ww2 = (wi == 0) ? wv2.x : wv2.y;
            uint32_t ww3 = (wi == 0) ? wv3.x : wv3.y;
            uint32_t hw0 = (ww0 >> sh) & 0xFFFFu;
            uint32_t hw1 = (ww1 >> sh) & 0xFFFFu;
            uint32_t hw2 = (ww2 >> sh) & 0xFFFFu;
            uint32_t hw3 = (ww3 >> sh) & 0xFFFFu;
            float p0 = nib_to_f(hw0 & 0xFu) * ts0;
            float p1 = nib_to_f((hw0 >> 4) & 0xFu) * ts0;
            float p2 = nib_to_f((hw0 >> 8) & 0xFu) * ts0;
            float p3 = nib_to_f((hw0 >> 12) & 0xFu) * ts0;
            float q0 = nib_to_f(hw1 & 0xFu) * ts1;
            float q1 = nib_to_f((hw1 >> 4) & 0xFu) * ts1;
            float q2 = nib_to_f((hw1 >> 8) & 0xFu) * ts1;
            float q3 = nib_to_f((hw1 >> 12) & 0xFu) * ts1;
            float r0 = nib_to_f(hw2 & 0xFu) * ts2;
            float r1 = nib_to_f((hw2 >> 4) & 0xFu) * ts2;
            float r2 = nib_to_f((hw2 >> 8) & 0xFu) * ts2;
            float r3 = nib_to_f((hw2 >> 12) & 0xFu) * ts2;
            float s0 = nib_to_f(hw3 & 0xFu) * ts3;
            float s1 = nib_to_f((hw3 >> 4) & 0xFu) * ts3;
            float s2 = nib_to_f((hw3 >> 8) & 0xFu) * ts3;
            float s3 = nib_to_f((hw3 >> 12) & 0xFu) * ts3;
            int off = h * 4;
            #define DR4(TT, A, B, C, D) do { \
                float4 v = load_f4(Arow + (TT) * 320 + off); \
                A = fmaf(p0,v.x,fmaf(p1,v.y,fmaf(p2,v.z,fmaf(p3,v.w,A)))); \
                B = fmaf(q0,v.x,fmaf(q1,v.y,fmaf(q2,v.z,fmaf(q3,v.w,B)))); \
                C = fmaf(r0,v.x,fmaf(r1,v.y,fmaf(r2,v.z,fmaf(r3,v.w,C)))); \
                D = fmaf(s0,v.x,fmaf(s1,v.y,fmaf(s2,v.z,fmaf(s3,v.w,D)))); \
            } while (0)
            DR4(0,a0,b0,c0,d0); DR4(1,a1,b1,c1,d1);
            DR4(2,a2,b2,c2,d2); DR4(3,a3,b3,c3,d3);
            DR4(4,a4,b4,c4,d4); DR4(5,a5,b5,c5,d5);
            DR4(6,a6,b6,c6,d6); DR4(7,a7,b7,c7,d7);
            #undef DR4
        }
        __syncthreads();
    }

    // fp32 epilogue: 2 batches (channels 0..31, 32..63), 16 parts.
    __mt_bfloat16* act_out = reinterpret_cast<__mt_bfloat16*>(*actptr_s);
    float* P = reinterpret_cast<float*>(smem);
    float* Sums = P + 8448;
    #pragma unroll 1
    for (int batch = 0; batch < 2; ++batch) {
        #pragma unroll
        for (int tt = 0; tt < 8; ++tt) {
            float gv, uv;
            if (batch == 0) {
                gv = (tt==0)?a0:(tt==1)?a1:(tt==2)?a2:(tt==3)?a3:(tt==4)?a4:(tt==5)?a5:(tt==6)?a6:a7;
                uv = (tt==0)?c0:(tt==1)?c1:(tt==2)?c2:(tt==3)?c3:(tt==4)?c4:(tt==5)?c5:(tt==6)?c6:c7;
            } else {
                gv = (tt==0)?b0:(tt==1)?b1:(tt==2)?b2:(tt==3)?b3:(tt==4)?b4:(tt==5)?b5:(tt==6)?b6:b7;
                uv = (tt==0)?d0:(tt==1)?d1:(tt==2)?d2:(tt==3)?d3:(tt==4)?d4:(tt==5)?d5:(tt==6)?d6:d7;
            }
            P[((0*8 + tt)*16 + part)*33 + rg] = gv;
            P[((1*8 + tt)*16 + part)*33 + rg] = uv;
        }
        __syncthreads();
        {
            int c = tid & 31;
            int tt = (tid >> 5) & 7;
            int half = tid >> 8;
            const float* Pr = P + ((half*8 + tt)*16)*33 + c;
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int p = 0; p < 16; p += 2) {
                s0 += Pr[p*33];
                s1 += Pr[(p+1)*33];
            }
            Sums[tid] = s0 + s1;
        }
        __syncthreads();
        if (tid < 256) {
            int cc = tid & 31;
            int t2 = tid >> 5;
            float g = Sums[tid];
            float u = Sums[tid + 256];
            int r = route_s[t2];
            if (r >= 0) {
                act_out[(int64_t)r * Ic + blockIdx.y * 64 + batch*32 + cc] = f2bf(silu_f(g) * u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3) W2 + topk weight multiply.
//    BM=8, R=2 rows/thread, BN=256 rows, K split 8 (16k/thread), 1024 threads.
//    tid = part*128 + rg ; owns rows 2*rg and 2*rg+1.
//    Shared: A_s 5120B + B_s 16384B + scale_s 2048B = 23552B.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(W2_THREADS, 3) w2_kernel(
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
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);      // 8 tokens * 8 parts * 20 = 5120B
    uint8_t* B_s = smem + 5120;                        // 256 rows * 64B swizzled = 16384B
    float* S_s = reinterpret_cast<float*>(smem + 21504); // 256 rows * 2 floats = 2048B

    int m_block = blockIdx.x;
    int n_chunk = blockIdx.y;
    int nblocks = num_padded[0] >> 3;
    if (m_block >= nblocks) return;
    int expert = expert_ids[m_block];
    if (expert < 0) return;

    int tid = threadIdx.x;        // 0..511
    int part = tid >> 6;          // 0..7 (16k each)
    int rg = tid & 63;            // row-group 0..63 -> rows 4*rg..4*rg+3
    int n0 = n_chunk * 256;
    int col0 = n0 + rg * 4;

    // Stage activations (first 256 threads).
    if (tid < 256) {
        int at = tid >> 5;
        int k0 = (tid & 31) * 4;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int r = sorted_ids[m_block * 8 + at];
        if (r >= 0) load4_bf16(act + (int64_t)r * Ic + k0, a0, a1, a2, a3);
        int pp = k0 >> 4;
        int off = k0 & 15;
        *reinterpret_cast<float4*>(A_s + at * 160 + pp * 20 + off) =
            make_float4(a0, a1, a2, a3);
    }
    // Stage B_s: 256 rows * 64B contiguous = 16384B, two uint4 per thread.
    {
        const uint8_t* wbase = w2 + ((int64_t)expert * Hc + n0) * (Ic >> 1);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int linear = q * 8192 + tid * 16;
            uint4 v = *reinterpret_cast<const uint4*>(wbase + linear);
            int r = linear >> 6;
            int chunk = (linear & 63) >> 4;
            int phys = chunk ^ ((r >> 1) & 3);
            *reinterpret_cast<uint4*>(B_s + r * 64 + phys * 16) = v;
        }
    }
    if (tid < 256) {
        float2 sv = *reinterpret_cast<const float2*>(
            s2 + ((int64_t)expert * Hc + n0 + tid) * (Ic >> 6));
        *reinterpret_cast<float2*>(S_s + tid * 2) = sv;
    }
    __syncthreads();

    int gsel = part >> 2;
    float sc0 = S_s[(rg * 4 + 0) * 2 + gsel];
    float sc1 = S_s[(rg * 4 + 1) * 2 + gsel];
    float sc2 = S_s[(rg * 4 + 2) * 2 + gsel];
    float sc3 = S_s[(rg * 4 + 3) * 2 + gsel];

    uint2 wv0, wv1, wv2, wv3;
    {
        int r0 = rg * 4;
        int r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        int chunk = part >> 1;
        int off8 = (part & 1) * 8;
        int p0 = chunk ^ ((r0 >> 1) & 3);
        int p1 = chunk ^ ((r1 >> 1) & 3);
        int p2 = chunk ^ ((r2 >> 1) & 3);
        int p3 = chunk ^ ((r3 >> 1) & 3);
        wv0 = *reinterpret_cast<const uint2*>(B_s + r0 * 64 + p0 * 16 + off8);
        wv1 = *reinterpret_cast<const uint2*>(B_s + r1 * 64 + p1 * 16 + off8);
        wv2 = *reinterpret_cast<const uint2*>(B_s + r2 * 64 + p2 * 16 + off8);
        wv3 = *reinterpret_cast<const uint2*>(B_s + r3 * 64 + p3 * 16 + off8);
    }
    const float* Arow = A_s + part * 20;

    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
    float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f;
    float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f;
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f,d4=0.f,d5=0.f,d6=0.f,d7=0.f;

    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        uint32_t sh = (h & 1) * 16;
        int wi = h >> 1;
        uint32_t ww0 = (wi == 0) ? wv0.x : wv0.y;
        uint32_t ww1 = (wi == 0) ? wv1.x : wv1.y;
        uint32_t ww2 = (wi == 0) ? wv2.x : wv2.y;
        uint32_t ww3 = (wi == 0) ? wv3.x : wv3.y;
        uint32_t hw0 = (ww0 >> sh) & 0xFFFFu;
        uint32_t hw1 = (ww1 >> sh) & 0xFFFFu;
        uint32_t hw2 = (ww2 >> sh) & 0xFFFFu;
        uint32_t hw3 = (ww3 >> sh) & 0xFFFFu;
        float p0 = nib_to_f(hw0 & 0xFu);
        float p1 = nib_to_f((hw0 >> 4) & 0xFu);
        float p2 = nib_to_f((hw0 >> 8) & 0xFu);
        float p3 = nib_to_f((hw0 >> 12) & 0xFu);
        float q0 = nib_to_f(hw1 & 0xFu);
        float q1 = nib_to_f((hw1 >> 4) & 0xFu);
        float q2 = nib_to_f((hw1 >> 8) & 0xFu);
        float q3 = nib_to_f((hw1 >> 12) & 0xFu);
        float r0v = nib_to_f(hw2 & 0xFu);
        float r1v = nib_to_f((hw2 >> 4) & 0xFu);
        float r2v = nib_to_f((hw2 >> 8) & 0xFu);
        float r3v = nib_to_f((hw2 >> 12) & 0xFu);
        float s0v = nib_to_f(hw3 & 0xFu);
        float s1v = nib_to_f((hw3 >> 4) & 0xFu);
        float s2v = nib_to_f((hw3 >> 8) & 0xFu);
        float s3v = nib_to_f((hw3 >> 12) & 0xFu);
        int off = h * 4;
        #define DR2(TT, A, B, C, D) do { \
            float4 v = load_f4(Arow + (TT) * 160 + off); \
            A = fmaf(p0,v.x,fmaf(p1,v.y,fmaf(p2,v.z,fmaf(p3,v.w,A)))); \
            B = fmaf(q0,v.x,fmaf(q1,v.y,fmaf(q2,v.z,fmaf(q3,v.w,B)))); \
            C = fmaf(r0v,v.x,fmaf(r1v,v.y,fmaf(r2v,v.z,fmaf(r3v,v.w,C)))); \
            D = fmaf(s0v,v.x,fmaf(s1v,v.y,fmaf(s2v,v.z,fmaf(s3v,v.w,D)))); \
        } while (0)
        DR2(0,a0,b0,c0,d0); DR2(1,a1,b1,c1,d1);
        DR2(2,a2,b2,c2,d2); DR2(3,a3,b3,c3,d3);
        DR2(4,a4,b4,c4,d4); DR2(5,a5,b5,c5,d5);
        DR2(6,a6,b6,c6,d6); DR2(7,a7,b7,c7,d7);
        #undef DR2
    }

    a0*=sc0; a1*=sc0; a2*=sc0; a3*=sc0; a4*=sc0; a5*=sc0; a6*=sc0; a7*=sc0;
    b0*=sc1; b1*=sc1; b2*=sc1; b3*=sc1; b4*=sc1; b5*=sc1; b6*=sc1; b7*=sc1;
    c0*=sc2; c1*=sc2; c2*=sc2; c3*=sc2; c4*=sc2; c5*=sc2; c6*=sc2; c7*=sc2;
    d0*=sc3; d1*=sc3; d2*=sc3; d3*=sc3; d4*=sc3; d5*=sc3; d6*=sc3; d7*=sc3;

    // Reduce 8 K-parts in two 4-token batches with fp16 partials.
    // P[tid][row4][token4] halves = 512*16*2 = 16384B <= W2_SMEM.
    uint8_t* P = smem;
    #pragma unroll 1
    for (int batch = 0; batch < 2; ++batch) {
        __syncthreads();
        {
            uint32_t* dst = reinterpret_cast<uint32_t*>(P + tid * 32);
            if (batch == 0) {
                dst[0] = f2h2_bits(a0, a1); dst[1] = f2h2_bits(a2, a3);
                dst[2] = f2h2_bits(b0, b1); dst[3] = f2h2_bits(b2, b3);
                dst[4] = f2h2_bits(c0, c1); dst[5] = f2h2_bits(c2, c3);
                dst[6] = f2h2_bits(d0, d1); dst[7] = f2h2_bits(d2, d3);
            } else {
                dst[0] = f2h2_bits(a4, a5); dst[1] = f2h2_bits(a6, a7);
                dst[2] = f2h2_bits(b4, b5); dst[3] = f2h2_bits(b6, b7);
                dst[4] = f2h2_bits(c4, c5); dst[5] = f2h2_bits(c6, c7);
                dst[6] = f2h2_bits(d4, d5); dst[7] = f2h2_bits(d6, d7);
            }
        }
        __syncthreads();
        const uint16_t* Ph = reinterpret_cast<const uint16_t*>(P);
        for (int idx = tid; idx < 1024; idx += 512) {
            int tb = idx >> 8;          // 0..3 token within batch
            int tt = batch * 4 + tb;
            int row = idx & 255;
            int r_input = row >> 2;
            int slot = row & 3;
            float v = 0.f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int ts = p * 64 + r_input;
                v += h_bits2f(Ph[ts * 16 + slot * 4 + tb]);
            }
            int rr = sorted_ids[m_block * 8 + tt];
            if (rr >= 0) {
                float w_;
                if (weights_bf16) w_ = bf2f(reinterpret_cast<const __mt_bfloat16*>(topk_weights)[rr]);
                else w_ = reinterpret_cast<const float*>(topk_weights)[rr];
                y_buf[(int64_t)rr * Hc + n0 + row] = f2bf(v * w_);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4) Top-k reduce.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t bf_bits(float f) {
    __mt_bfloat16 b = f2bf(f);
    return *reinterpret_cast<uint16_t*>(&b);
}
__device__ __forceinline__ uint32_t bf_pack2(float a, float b) {
    return ((uint32_t)bf_bits(a)) | (((uint32_t)bf_bits(b)) << 16);
}
// Wave6: uint4 (8 bf16) vectorized top-k reduce, 256 threads, 1 block/row.
// Adds a tiny shared+barrier class marker so it shares the SMEM/barrier launch
// class with w13/w2/epilogue (removes class-switch transition penalty).
__global__ void __launch_bounds__(256) reduce_kernel(
    const __mt_bfloat16* __restrict__ y_buf,
    __mt_bfloat16* __restrict__ out,
    int M, int topk, int H)
{
    __shared__ volatile int _cls_smem;
    if (threadIdx.x == 0) _cls_smem = 0;
    __syncthreads();
    int m = blockIdx.x;
    int h0 = threadIdx.x * 8;
    if (m >= M || h0 >= H) return;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
    const __mt_bfloat16* base = y_buf + (int64_t)(m * topk) * H + h0;
    for (int k = 0; k < topk; ++k) {
        uint4 v = *reinterpret_cast<const uint4*>(base + (int64_t)k * H);
        a0 += bits_to_float((v.x & 0xFFFFu) << 16);
        a1 += bits_to_float(v.x & 0xFFFF0000u);
        a2 += bits_to_float((v.y & 0xFFFFu) << 16);
        a3 += bits_to_float(v.y & 0xFFFF0000u);
        a4 += bits_to_float((v.z & 0xFFFFu) << 16);
        a5 += bits_to_float(v.z & 0xFFFF0000u);
        a6 += bits_to_float((v.w & 0xFFFFu) << 16);
        a7 += bits_to_float(v.w & 0xFFFF0000u);
    }
    uint4 o;
    o.x = bf_pack2(a0, a1); o.y = bf_pack2(a2, a3);
    o.z = bf_pack2(a4, a5); o.w = bf_pack2(a6, a7);
    *reinterpret_cast<uint4*>(out + (int64_t)m * H + h0) = o;
}

// Wave6: fused top-k reduce + shared-expert shared-expert epilogue (bit-exact).
// routed = bf16(sum_k y_buf); out = bf16(routed + bf16(s * shared_down)),
// s = bf16(sigmoid_bf16(gate)). Eliminates one kernel launch + M*H bf16 round-trip.
__global__ void __launch_bounds__(256) reduce_epilogue_kernel(
    const __mt_bfloat16* __restrict__ y_buf,
    const __mt_bfloat16* __restrict__ shared_down,
    const __mt_bfloat16* __restrict__ gate,
    __mt_bfloat16* __restrict__ out,
    int M, int topk, int H)
{
    __shared__ float s_val;
    int m = blockIdx.x;
    if (threadIdx.x == 0 && m < M) {
        float gf = bf2f(gate[m]);
        float sig = 1.0f / (1.0f + expf(-gf));
        __mt_bfloat16 sb = f2bf(sig);
        s_val = bf2f(sb);
    }
    __syncthreads();
    float s = s_val;
    int h0 = threadIdx.x * 8;
    if (m >= M || h0 >= H) return;
    float a[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.f;
    const __mt_bfloat16* base = y_buf + (int64_t)(m * topk) * H + h0;
    for (int k = 0; k < topk; ++k) {
        uint4 v = *reinterpret_cast<const uint4*>(base + (int64_t)k * H);
        a[0] += bits_to_float((v.x & 0xFFFFu) << 16);
        a[1] += bits_to_float(v.x & 0xFFFF0000u);
        a[2] += bits_to_float((v.y & 0xFFFFu) << 16);
        a[3] += bits_to_float(v.y & 0xFFFF0000u);
        a[4] += bits_to_float((v.z & 0xFFFFu) << 16);
        a[5] += bits_to_float(v.z & 0xFFFF0000u);
        a[6] += bits_to_float((v.w & 0xFFFFu) << 16);
        a[7] += bits_to_float(v.w & 0xFFFF0000u);
    }
    uint4 dv = *reinterpret_cast<const uint4*>(shared_down + (int64_t)m * H + h0);
    uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    uint32_t rp[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float d0 = bits_to_float((dp[q] & 0xFFFFu) << 16);
        float d1 = bits_to_float(dp[q] & 0xFFFF0000u);
        float r0 = bf2f(f2bf(a[2*q]));
        float r1 = bf2f(f2bf(a[2*q+1]));
        float t0 = bf2f(f2bf(s * d0));
        float t1 = bf2f(f2bf(s * d1));
        rp[q] = bf_pack2(r0 + t0, r1 + t1);
    }
    uint4 o = make_uint4(rp[0], rp[1], rp[2], rp[3]);
    *reinterpret_cast<uint4*>(out + (int64_t)m * H + h0) = o;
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
    int max_blocks = max_padded >> 3;

    align_kernel<<<1, 256, 0, stream>>>(
        topk_ids, (int32_t*)ws_sorted_ids, (int32_t*)ws_expert_ids,
        (int32_t*)ws_num_padded, routes, E);

    dim3 g13(max_blocks, I / 64);
    w13_kernel<<<g13, W13_THREADS, W13_SMEM, stream>>>(
        (const __mt_bfloat16*)hidden, w13, s13,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, (__mt_bfloat16*)ws_act);

    dim3 g2(max_blocks, H / 256);
    w2_kernel<<<g2, W2_THREADS, W2_SMEM, stream>>>(
        (const __mt_bfloat16*)ws_act, w2, s2,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, topk_weights, weights_bf16,
        (__mt_bfloat16*)ws_y);

    reduce_kernel<<<M, 256, 0, stream>>>(
        (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);

    return (int)musaGetLastError();
}

// Wave6: same as qwen4_fast_moe_launch but fuses top-k reduce + shared-expert epilogue.
extern "C" int qwen4_fast_moe_launch_epi(
    const void* hidden,
    const int32_t* topk_ids,
    const void* topk_weights,
    const uint8_t* w13,
    const float* s13,
    const uint8_t* w2,
    const float* s2,
    const void* shared_down,
    const void* gate,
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
    int max_blocks = max_padded >> 3;
    align_kernel<<<1, 256, 0, stream>>>(
        topk_ids, (int32_t*)ws_sorted_ids, (int32_t*)ws_expert_ids,
        (int32_t*)ws_num_padded, routes, E);
    dim3 g13(max_blocks, I / 64);
    w13_kernel<<<g13, W13_THREADS, W13_SMEM, stream>>>(
        (const __mt_bfloat16*)hidden, w13, s13,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, (__mt_bfloat16*)ws_act);
    dim3 g2(max_blocks, H / 256);
    w2_kernel<<<g2, W2_THREADS, W2_SMEM, stream>>>(
        (const __mt_bfloat16*)ws_act, w2, s2,
        (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
        (const int32_t*)ws_num_padded, topk_weights, weights_bf16,
        (__mt_bfloat16*)ws_y);
    reduce_epilogue_kernel<<<M, 256, 0, stream>>>(
        (const __mt_bfloat16*)ws_y,
        (const __mt_bfloat16*)shared_down,
        (const __mt_bfloat16*)gate,
        (__mt_bfloat16*)out, M, topk, H);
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
    int max_blocks = (routes + (BLOCK_M - 1) * min_e) >> 3;
    if (which == 0) {
        align_kernel<<<1, 256, 0, stream>>>(
            topk_ids, (int32_t*)ws_sorted_ids, (int32_t*)ws_expert_ids,
            (int32_t*)ws_num_padded, routes, E);
    } else if (which == 1) {
        dim3 g13(max_blocks, I / 64);
        w13_kernel<<<g13, W13_THREADS, W13_SMEM, stream>>>(
            (const __mt_bfloat16*)hidden, w13, s13,
            (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
            (const int32_t*)ws_num_padded, (__mt_bfloat16*)ws_act);
    } else if (which == 2) {
        dim3 g2(max_blocks, H / 256);
        w2_kernel<<<g2, W2_THREADS, W2_SMEM, stream>>>(
            (const __mt_bfloat16*)ws_act, w2, s2,
            (const int32_t*)ws_sorted_ids, (const int32_t*)ws_expert_ids,
            (const int32_t*)ws_num_padded, topk_weights, weights_bf16,
            (__mt_bfloat16*)ws_y);
    } else {
        reduce_kernel<<<M, 256, 0, stream>>>(
            (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);
    }
    return (int)musaGetLastError();
}
