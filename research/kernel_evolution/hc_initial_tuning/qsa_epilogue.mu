// HC/QSA: fused pure-MUSA QSA main-attention epilogue for Qwen4 TP4 decode.
// Replaces the scattered QKV gate/q split copies, QK GemmaRMSNorm, partial
// interleaved MRoPE (or 1D RoPE), K/V paged-cache write, and gate copy with a
// single kernel launch.
//
// Fixed layout (validated by wrapper guards):
//   qkv             : [M, (2*HQ + HK)*D] bf16, per Q head [q(D) | gate(D)],
//                     then K(HK*D), then V(HK*D); Qwen4 TP4: HQ=4, HK=1, D=256
//   q_out/gate_out  : [M, HQ, D] bf16 contiguous
//   k_out/v_out     : optional [M, HK*D] bf16 contiguous
//   kv_cache        : [B, HK, N, 2*D] (or any layout with last-dim stride 1),
//                     K stored at dims [0,D), V at [D,2D)
//   positions       : [M] or [3,M], int32/int64
//   cos_sin_cache   : [max_pos, rotary_dim] bf16, packed [cos | sin]
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

#define HEAD_DIM_C 256
#define ROT_DIM_C 64
#define HALF_ROT_C 32

__device__ __forceinline__ float bits_to_float(uint32_t u) {
    union { uint32_t u; float f; } x; x.u = u; return x.f;
}
__device__ __forceinline__ float bf2f(__mt_bfloat16 x) {
    unsigned short t = *reinterpret_cast<unsigned short*>(&x);
    return bits_to_float(((uint32_t)t) << 16);
}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f) {
    return __float2bfloat16_rn(f);
}
__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}
__device__ __forceinline__ int64_t load_pos(
    const void* ptr, int64_t off, int is_i64)
{
    if (is_i64) return ((const int64_t*)ptr)[off];
    return (int64_t)((const int32_t*)ptr)[off];
}
__device__ __forceinline__ int64_t load_slot(
    const void* ptr, int64_t idx, int is_i64)
{
    if (is_i64) return ((const int64_t*)ptr)[idx];
    return (int64_t)((const int32_t*)ptr)[idx];
}

// Process one Q or K head row: GemmaRMSNorm + partial RoPE over first
// ROT_DIM_C=64 dims (NeoX half-split, interleaved MRoPE or 1D), writing either
// to out or to kv cache (when cache_dst != nullptr).
__device__ __forceinline__ void norm_rope_head(
    const __mt_bfloat16* __restrict__ src,
    const __mt_bfloat16* __restrict__ weight,
    const __mt_bfloat16* __restrict__ cos_sin_cache,
    int64_t cos_stride_pos,
    const void* __restrict__ positions,
    int is_2d_pos, int pos_is_i64,
    int64_t pos_stride_axis, int64_t pos_stride_token,
    int token, int lane,
    int is_mrope, int mrope_h, int mrope_w,
    float eps,
    __mt_bfloat16* __restrict__ out,      // nullable
    __mt_bfloat16* __restrict__ kv_dst)   // nullable; points at head start
{
    float x[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        float v = bf2f(src[d]);
        x[j] = v;
        sq += v * v;
    }
    float inv = rsqrtf(warp_sum32(sq) / (float)HEAD_DIM_C + eps);

    // determine rotary position for this pair index (lane in [0,32))
    int64_t pos;
    if (is_2d_pos) {
        int64_t pt = load_pos(positions,
            (int64_t)0 * pos_stride_axis + (int64_t)token * pos_stride_token,
            pos_is_i64);
        if (is_mrope) {
            bool is_h = ((lane % 3) == 1) && (lane < 3 * mrope_h);
            bool is_w = ((lane % 3) == 2) && (lane < 3 * mrope_w);
            if (is_h) {
                pos = load_pos(positions,
                    (int64_t)1 * pos_stride_axis + (int64_t)token * pos_stride_token,
                    pos_is_i64);
            } else if (is_w) {
                pos = load_pos(positions,
                    (int64_t)2 * pos_stride_axis + (int64_t)token * pos_stride_token,
                    pos_is_i64);
            } else {
                pos = pt;
            }
        } else {
            pos = pt;
        }
    } else {
        pos = load_pos(positions, (int64_t)token * pos_stride_token, pos_is_i64);
    }
    float cos_v = bf2f(cos_sin_cache[pos * cos_stride_pos + lane]);
    float sin_v = bf2f(cos_sin_cache[pos * cos_stride_pos + HALF_ROT_C + lane]);

    // dims 0..31 (j=0) and 32..63 (j=1)
    float w0 = bf2f(weight[lane]) + 1.0f;
    float w1 = bf2f(weight[lane + 32]) + 1.0f;
    float x1 = bf2f(f2bf(x[0] * inv * w0));
    float x2 = bf2f(f2bf(x[1] * inv * w1));
    // Match the unfused vLLM triton_mrope BF16 path: each bf16 multiply
    // result is rounded to bf16 before the add/sub (verified bitwise on GPU3).
    float p1 = bf2f(f2bf(x1 * cos_v));
    float p2 = bf2f(f2bf(x2 * sin_v));
    float p3 = bf2f(f2bf(x2 * cos_v));
    float p4 = bf2f(f2bf(x1 * sin_v));
    float o1 = bf2f(p1 - p2);
    float o2 = bf2f(p3 + p4);

    // pass-through dims 64..255 (j=2..7), norm only
    __mt_bfloat16 pass[6];
    #pragma unroll
    for (int j = 2; j < 8; ++j) {
        int d = lane + j * 32;
        float w = bf2f(weight[d]) + 1.0f;
        pass[j - 2] = f2bf(x[j] * inv * w);
    }
    if (out != nullptr) {
        out[lane] = f2bf(o1);
        out[32 + lane] = f2bf(o2);
        #pragma unroll
        for (int j = 2; j < 8; ++j) out[lane + j * 32] = pass[j - 2];
    }
    if (kv_dst != nullptr) {
        kv_dst[lane] = f2bf(o1);
        kv_dst[32 + lane] = f2bf(o2);
        #pragma unroll
        for (int j = 2; j < 8; ++j) kv_dst[lane + j * 32] = pass[j - 2];
    }
}

__global__ void __launch_bounds__(32) qsa_epilogue_kernel(
    const __mt_bfloat16* __restrict__ qkv,
    int64_t qkv_row_stride,
    const void* __restrict__ positions,
    int is_2d_pos, int pos_is_i64,
    int64_t pos_stride_axis, int64_t pos_stride_token,
    const __mt_bfloat16* __restrict__ cos_sin_cache,
    int64_t cos_stride_pos,
    const __mt_bfloat16* __restrict__ q_norm_w,
    const __mt_bfloat16* __restrict__ k_norm_w,
    float eps,
    __mt_bfloat16* __restrict__ q_out,
    __mt_bfloat16* __restrict__ gate_out,
    __mt_bfloat16* __restrict__ k_out,
    __mt_bfloat16* __restrict__ v_out,
    __mt_bfloat16* __restrict__ kv_cache,
    int64_t kv_stride_block, int64_t kv_stride_token, int64_t kv_stride_head,
    int64_t kv_block_size, int64_t kv_num_blocks,
    const void* __restrict__ slot_mapping, int slot_is_i64,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
    int is_mrope, int mrope_h, int mrope_w)
{
    const int m = blockIdx.x;
    const int role = blockIdx.y;
    if (m >= M) return;
    if (blockIdx.y >= num_q_heads + 2 * num_kv_heads) return;
    const int lane = threadIdx.x;
    const __mt_bfloat16* row = qkv + (int64_t)m * qkv_row_stride;

    int64_t slot = -1;
    if (slot_mapping != nullptr) slot = load_slot(slot_mapping, m, slot_is_i64);
    // Page size is runtime: deployment uses block_size=544 (hybrid mamba page
    // alignment), not a hardcoded 32.  Guard slots out of range to avoid OOB
    // KV-cache writes on padding/malformed slots.
    bool slot_ok = (kv_cache != nullptr) && (slot >= 0)
                && (kv_block_size > 0) && (kv_num_blocks > 0);
    int64_t kv_blk = -1, kv_tok = -1;
    if (slot_ok) {
        kv_blk = slot / kv_block_size;
        kv_tok = slot - kv_blk * kv_block_size;
        slot_ok = (kv_blk < kv_num_blocks);
    }

    if (role < num_q_heads) {
        int head = role;
        const __mt_bfloat16* src = row + head * 2 * head_dim;
        int64_t out_base = ((int64_t)m * num_q_heads + head) * head_dim;
        if (gate_out != nullptr) {
            __mt_bfloat16* gdst = gate_out + out_base;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int d = lane + j * 32;
                gdst[d] = src[head_dim + d];
            }
        }
        norm_rope_head(src, q_norm_w, cos_sin_cache, cos_stride_pos,
                       positions, is_2d_pos, pos_is_i64,
                       pos_stride_axis, pos_stride_token, m, lane,
                       is_mrope, mrope_h, mrope_w, eps,
                       q_out != nullptr ? q_out + out_base : nullptr, nullptr);
        return;
    }
    int kh = role - num_q_heads;
    if (kh < num_kv_heads) {
        const __mt_bfloat16* src = row + (2 * num_q_heads + kh) * head_dim;
        __mt_bfloat16* kdst = nullptr;
        if (slot_ok) {
            kdst = kv_cache + kv_blk * kv_stride_block + kv_tok * kv_stride_token
                 + (int64_t)kh * kv_stride_head;
        }
        norm_rope_head(src, k_norm_w, cos_sin_cache, cos_stride_pos,
                       positions, is_2d_pos, pos_is_i64,
                       pos_stride_axis, pos_stride_token, m, lane,
                       is_mrope, mrope_h, mrope_w, eps,
                       k_out != nullptr ? k_out + (int64_t)m * (num_kv_heads * head_dim)
                                        + kh * head_dim : nullptr,
                       kdst);
        return;
    }
    int vh = kh - num_kv_heads;
    if (vh < num_kv_heads) {
        const __mt_bfloat16* src = row + (2 * num_q_heads + num_kv_heads + vh) * head_dim;
        __mt_bfloat16* vdst = nullptr;
        if (slot_ok) {
            vdst = kv_cache + kv_blk * kv_stride_block + kv_tok * kv_stride_token
                 + (int64_t)vh * kv_stride_head + head_dim;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            __mt_bfloat16 val = src[d];
            if (v_out != nullptr) {
                v_out[(int64_t)m * (num_kv_heads * head_dim) + vh * head_dim + d] = val;
            }
            if (vdst != nullptr) vdst[d] = val;
        }
    }
}

extern "C" int qsa_epilogue_launch(
    const void* qkv, int64_t qkv_row_stride,
    const void* positions, int is_2d_pos, int pos_is_i64,
    int64_t pos_stride_axis, int64_t pos_stride_token,
    const void* cos_sin_cache, int64_t cos_stride_pos,
    const void* q_norm_w, const void* k_norm_w, float eps,
    void* q_out, void* gate_out, void* k_out, void* v_out,
    void* kv_cache,
    int64_t kv_stride_block, int64_t kv_stride_token, int64_t kv_stride_head,
    int64_t kv_block_size, int64_t kv_num_blocks,
    const void* slot_mapping, int slot_is_i64,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
    int is_mrope, int mrope_h, int mrope_w,
    void* stream_ptr)
{
    if (M <= 0) return 0;
    if (qkv == nullptr || positions == nullptr || cos_sin_cache == nullptr
        || q_norm_w == nullptr || k_norm_w == nullptr) return -60;
    if (q_out == nullptr || gate_out == nullptr) return -61;
    if (head_dim != HEAD_DIM_C || rotary_dim != ROT_DIM_C) return -62;
    if (num_q_heads <= 0 || num_kv_heads <= 0) return -63;
    if (kv_cache != nullptr && slot_mapping == nullptr) return -64;
    if (kv_cache != nullptr && (kv_block_size <= 0 || kv_num_blocks <= 0)) return -65;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(M, num_q_heads + 2 * num_kv_heads);
    qsa_epilogue_kernel<<<grid, 32, 0, st>>>(
        (const __mt_bfloat16*)qkv, qkv_row_stride,
        positions, is_2d_pos, pos_is_i64,
        pos_stride_axis, pos_stride_token,
        (const __mt_bfloat16*)cos_sin_cache, cos_stride_pos,
        (const __mt_bfloat16*)q_norm_w, (const __mt_bfloat16*)k_norm_w,
        eps,
        (__mt_bfloat16*)q_out, (__mt_bfloat16*)gate_out,
        (__mt_bfloat16*)k_out, (__mt_bfloat16*)v_out,
        (__mt_bfloat16*)kv_cache,
        kv_stride_block, kv_stride_token, kv_stride_head,
        kv_block_size, kv_num_blocks,
        slot_mapping, slot_is_i64,
        M, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        is_mrope, mrope_h, mrope_w);
    return (int)musaGetLastError();
}
