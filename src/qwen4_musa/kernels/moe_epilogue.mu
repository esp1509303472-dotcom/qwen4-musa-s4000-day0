// MoE epilogue fusion kernels (MUSA, mp_22).
//
// Variant A: barrier-free epilogue (bit-identical to shared-expert epilogue).
//   routed_out = bf16(routed_out + bf16(bf16(sigmoid(gate)) * shared_down))
// Variant B: fused shared-down BF16 GEMM + epilogue in one barrier-free kernel:
//   shared_down[m,n] = bf16(sum_k act[m,k] * W[n,k])  (fp32 accumulate)
//   then same epilogue rounding order as Variant A / shared-expert.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float w6_bf2f(uint16_t u) {
    union { uint32_t u; float f; } x;
    x.u = ((uint32_t)u) << 16;
    return x.f;
}
__device__ __forceinline__ uint16_t w6_f2bf(float f) {
    __mt_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<uint16_t*>(&b);
}
__device__ __forceinline__ uint32_t w6_pack2(uint16_t lo, uint16_t hi) {
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}
__device__ __forceinline__ uint16_t w6_epi(uint16_t rb, uint16_t db, float s) {
    float dv = w6_bf2f(db);
    uint16_t tb = w6_f2bf(s * dv);
    float outv = w6_bf2f(rb) + w6_bf2f(tb);
    return w6_f2bf(outv);
}
__device__ __forceinline__ uint32_t w6_epi_pair(uint32_t rp, uint32_t dp, float s) {
    return w6_pack2(w6_epi((uint16_t)(rp & 0xFFFFu), (uint16_t)(dp & 0xFFFFu), s),
                    w6_epi((uint16_t)(rp >> 16), (uint16_t)(dp >> 16), s));
}
__device__ __forceinline__ float w6_sig_bf16(uint16_t gb) {
    float gf = w6_bf2f(gb);
    float sig = 1.0f / (1.0f + expf(-gf));
    return w6_bf2f(w6_f2bf(sig));
}

// ---------------- Variant A: no shared memory, no __syncthreads ----------------
__global__ void epilogue_nobar_kernel(
    uint16_t* __restrict__ routed,
    const uint16_t* __restrict__ shared_down,
    const uint16_t* __restrict__ gate,
    int M, int H, int hvecs)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    // Every thread derives the scalar itself; avoids shared+barrier class.
    float s = w6_sig_bf16(gate[row]);
    size_t base = (size_t)row * (size_t)H;
    for (int v = (int)threadIdx.x; v < hvecs; v += (int)blockDim.x) {
        size_t off = base + (size_t)v * 8;
        uint4 rv = *reinterpret_cast<uint4*>(routed + off);
        uint4 dv = *reinterpret_cast<const uint4*>(shared_down + off);
        uint4 ov;
        ov.x = w6_epi_pair(rv.x, dv.x, s);
        ov.y = w6_epi_pair(rv.y, dv.y, s);
        ov.z = w6_epi_pair(rv.z, dv.z, s);
        ov.w = w6_epi_pair(rv.w, dv.w, s);
        *reinterpret_cast<uint4*>(routed + off) = ov;
    }
}

// ---------------- Variant B: fused down GEMM + epilogue ----------------
// One warp: R rows x 1 col per reduction pass; lane owns 4 contiguous k elems.
// Block = 8 warps, each warp handles C=4 consecutive cols -> 32 cols/block.
// Grid: x = ceil(H/32), y = ceil(M/R). No shared memory, no barrier.
#define W6_R 8
#define W6_C 4
#define W6_WARPS 8
__global__ void fused_down_epilogue_kernel(
    uint16_t* __restrict__ routed,
    const uint16_t* __restrict__ act,      // [M, 128]
    const uint16_t* __restrict__ W,        // [H, 128] row-major
    const uint16_t* __restrict__ gate,     // [M]
    int M, int H)
{
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int col_base = ((int)blockIdx.x * W6_WARPS + warp) * W6_C;
    int row_base = (int)blockIdx.y * W6_R;
    if (col_base >= H) return;

    int kb = lane * 4; // 0..124
    float a[W6_R][4];
    float srow[W6_R];
    uint16_t gb[W6_R];
    #pragma unroll
    for (int r = 0; r < W6_R; ++r) {
        int row = row_base + r;
        if (row < M) {
            uint2 av = *reinterpret_cast<const uint2*>(act + (size_t)row * 128 + kb);
            a[r][0] = w6_bf2f((uint16_t)(av.x & 0xFFFFu));
            a[r][1] = w6_bf2f((uint16_t)(av.x >> 16));
            a[r][2] = w6_bf2f((uint16_t)(av.y & 0xFFFFu));
            a[r][3] = w6_bf2f((uint16_t)(av.y >> 16));
            gb[r] = gate[row];
            srow[r] = w6_sig_bf16(gb[r]);
        } else {
            a[r][0] = a[r][1] = a[r][2] = a[r][3] = 0.0f;
            srow[r] = 0.0f;
        }
    }

    for (int c = 0; c < W6_C; ++c) {
        int col = col_base + c;
        if (col >= H) break;
        uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t)col * 128 + kb);
        float w0 = w6_bf2f((uint16_t)(wv.x & 0xFFFFu));
        float w1 = w6_bf2f((uint16_t)(wv.x >> 16));
        float w2 = w6_bf2f((uint16_t)(wv.y & 0xFFFFu));
        float w3 = w6_bf2f((uint16_t)(wv.y >> 16));
        float acc[W6_R];
        #pragma unroll
        for (int r = 0; r < W6_R; ++r) {
            acc[r] = a[r][0] * w0 + a[r][1] * w1 + a[r][2] * w2 + a[r][3] * w3;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int r = 0; r < W6_R; ++r) {
                acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], off, 32);
            }
        }
        // Lanes 0..R-1 each own one row result and apply exact epilogue rounding.
        if (lane < W6_R) {
            int row = row_base + lane;
            if (row < M) {
                uint16_t db = w6_f2bf(acc[lane]);
                size_t off = (size_t)row * (size_t)H + col;
                uint16_t rb = routed[off];
                routed[off] = w6_epi(rb, db, srow[lane]);
            }
        }
    }
}

extern "C" int qwen4_wave6_epilogue_nobar_launch(
    void* routed, const void* shared_down, const void* gate,
    int M, int H, void* stream_ptr)
{
    if (M < 0) return -10;
    if (M == 0) return 0;
    if (!routed || !shared_down || !gate) return -11;
    if (H <= 0 || (H & 7)) return -12;
    int hvecs = H >> 3;
    int block = hvecs < 256 ? hvecs : 256;
    if (block < 32) block = 32;
    block = (block + 31) & ~31;
    musaStream_t stream = (musaStream_t)stream_ptr;
    epilogue_nobar_kernel<<<M, block, 0, stream>>>(
        (uint16_t*)routed, (const uint16_t*)shared_down,
        (const uint16_t*)gate, M, H, hvecs);
    return (int)musaGetLastError();
}

extern "C" int qwen4_wave6_fused_down_epilogue_launch(
    void* routed, const void* act, const void* W, const void* gate,
    int M, int H, void* stream_ptr)
{
    if (M < 0) return -20;
    if (M == 0) return 0;
    if (!routed || !act || !W || !gate) return -21;
    if (H <= 0 || (H % 32)) return -22;
    int gx = (H + W6_WARPS * W6_C - 1) / (W6_WARPS * W6_C);
    int gy = (M + W6_R - 1) / W6_R;
    dim3 grid((unsigned)gx, (unsigned)gy);
    musaStream_t stream = (musaStream_t)stream_ptr;
    fused_down_epilogue_kernel<<<grid, 32 * W6_WARPS, 0, stream>>>(
        (uint16_t*)routed, (const uint16_t*)act,
        (const uint16_t*)W, (const uint16_t*)gate, M, H);
    return (int)musaGetLastError();
}

extern "C" int qwen4_wave6_epilogue_abi(void) { return 1; }

// ---- Tunable fused down+epilogue variants (same math/rounding) ----
template<int R, int C>
__global__ void fused_down_epilogue_tpl(
    uint16_t* __restrict__ routed,
    const uint16_t* __restrict__ act,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ gate,
    int M, int H)
{
    const int WARPS = 8;
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int col_base = ((int)blockIdx.x * WARPS + warp) * C;
    int row_base = (int)blockIdx.y * R;
    if (col_base >= H) return;
    int kb = lane * 4;
    float a[R][4];
    float srow[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            uint2 av = *reinterpret_cast<const uint2*>(act + (size_t)row * 128 + kb);
            a[r][0] = w6_bf2f((uint16_t)(av.x & 0xFFFFu));
            a[r][1] = w6_bf2f((uint16_t)(av.x >> 16));
            a[r][2] = w6_bf2f((uint16_t)(av.y & 0xFFFFu));
            a[r][3] = w6_bf2f((uint16_t)(av.y >> 16));
            srow[r] = w6_sig_bf16(gate[row]);
        } else {
            a[r][0] = a[r][1] = a[r][2] = a[r][3] = 0.0f;
            srow[r] = 0.0f;
        }
    }
    for (int c = 0; c < C; ++c) {
        int col = col_base + c;
        if (col >= H) break;
        uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t)col * 128 + kb);
        float w0 = w6_bf2f((uint16_t)(wv.x & 0xFFFFu));
        float w1 = w6_bf2f((uint16_t)(wv.x >> 16));
        float w2 = w6_bf2f((uint16_t)(wv.y & 0xFFFFu));
        float w3 = w6_bf2f((uint16_t)(wv.y >> 16));
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] = a[r][0]*w0 + a[r][1]*w1 + a[r][2]*w2 + a[r][3]*w3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], off, 32);
        }
        if (lane < R) {
            int row = row_base + lane;
            if (row < M) {
                uint16_t db = w6_f2bf(acc[lane]);
                size_t off = (size_t)row * (size_t)H + col;
                routed[off] = w6_epi(routed[off], db, srow[lane]);
            }
        }
    }
}

extern "C" int qwen4_wave6_fused_down_tpl_launch(
    void* routed, const void* act, const void* W, const void* gate,
    int M, int H, int variant, void* stream_ptr)
{
    if (M < 0) return -30;
    if (M == 0) return 0;
    if (!routed || !act || !W || !gate) return -31;
    if (H <= 0 || (H % 64)) return -32;
    musaStream_t stream = (musaStream_t)stream_ptr;
    if (variant == 0) {          // R=4, C=8
        int gx = (H + 8 * 8 - 1) / (8 * 8);
        int gy = (M + 4 - 1) / 4;
        fused_down_epilogue_tpl<4, 8><<<dim3((unsigned)gx, (unsigned)gy), 256, 0, stream>>>(
            (uint16_t*)routed, (const uint16_t*)act, (const uint16_t*)W, (const uint16_t*)gate, M, H);
    } else if (variant == 1) {   // R=8, C=8
        int gx = (H + 8 * 8 - 1) / (8 * 8);
        int gy = (M + 8 - 1) / 8;
        fused_down_epilogue_tpl<8, 8><<<dim3((unsigned)gx, (unsigned)gy), 256, 0, stream>>>(
            (uint16_t*)routed, (const uint16_t*)act, (const uint16_t*)W, (const uint16_t*)gate, M, H);
    } else if (variant == 2) {   // R=4, C=4
        int gx = (H + 8 * 4 - 1) / (8 * 4);
        int gy = (M + 4 - 1) / 4;
        fused_down_epilogue_tpl<4, 4><<<dim3((unsigned)gx, (unsigned)gy), 256, 0, stream>>>(
            (uint16_t*)routed, (const uint16_t*)act, (const uint16_t*)W, (const uint16_t*)gate, M, H);
    } else {
        return -33;
    }
    return (int)musaGetLastError();
}
