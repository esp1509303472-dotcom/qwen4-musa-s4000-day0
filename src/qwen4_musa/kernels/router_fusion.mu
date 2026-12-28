// router fusion: fused router-gate + shared-expert post-GEMM + router softmax/top-k kernel (MUSA).
//
// Superset of shared-expert's post_gemm_kernel plus an exact port of vLLM MUSA
// topkGating<8, 256, 4, 16, 32, int, __mt_bfloat16, SCORING_SOFTMAX> semantics.
//
// Layout contract:
//   fused_out: bf16 [M, fused_stride], columns:
//       [0, 256)                    router gate logits (E = 256)
//       [256, 256 + inter_n)        shared gate_proj (local TP shard)
//       [256 + inter_n, 256 + 2*inter_n) shared up_proj (local shard)
//       [256 + 2*inter_n]           shared_expert_gate logit
//       remaining columns ignored padding
//   router_out:   bf16 [M, 256] contiguous, may be NULL to skip the store
//   act_out:      bf16 [M, inter_n] contiguous (SwiGLU output, shared-expert exact)
//   gate_out:     bf16 [M] contiguous (shared gate logit, shared-expert exact)
//   topk_weights: fp32 [M, k] contiguous (k <= 8)
//   topk_ids:     int32 [M, k] contiguous
//   is_padding:   optional uint8 [M] (bool tensor bytes); padding rows get ids=-1
//                 exactly like vLLM topkGating when a padding mask is supplied.
//
// Router algorithm (matches vLLM csrc/moe/topk_softmax_kernels.cu topkGating path
// for bf16 logits, E=256, BYTES_PER_LDG=16, VPT=8, THREADS_PER_ROW=32):
//   * one 32-lane subgroup per row; lane t owns contiguous experts [8t, 8t+8)
//   * fp32 softmax: thread-local max, XOR butterfly max over 32 lanes, expf,
//     thread-local sum, XOR butterfly sum over masks 16,8,4,2,1, reciprocal
//     multiply, clamp NaN/Inf to 0
//   * top-k loop: local strict-> argmax (lowest expert tie), XOR butterfly
//     argmax with (other == best && other_expert < expert), winner slot set to
//     -10000.0f, selected_sum accumulated in selection order on lane 0
//   * final weights = prob * (routed_scaling_factor / selected_sum) with
//     routed_scaling_factor == 1.0 and selected_sum > 0 ? selected_sum : 1.0
//
// Block layout: dim3(32, 4), grid ceil(M/4) -- identical to vLLM topkGating.
// Each of the four 32-lane subgroups handles one row (router + SwiGLU + gate).

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float bf2f_bits(uint16_t u) {
    union { uint32_t u; float f; } x;
    x.u = ((uint32_t)u) << 16;
    return x.f;
}
__device__ __forceinline__ uint16_t f2bf_bits(float f) {
    __mt_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<uint16_t*>(&b);
}
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}
__device__ __forceinline__ uint16_t swiglu_one(uint16_t gb, uint16_t ub) {
    float gf = bf2f_bits(gb);
    float sig = 1.0f / (1.0f + expf(-gf));
    uint16_t sb = f2bf_bits(sig);
    float sf = bf2f_bits(sb);
    uint16_t silb = f2bf_bits(gf * sf);
    float silf = bf2f_bits(silb);
    float uf = bf2f_bits(ub);
    return f2bf_bits(silf * uf);
}
__device__ __forceinline__ uint32_t swiglu_pair(uint32_t gp, uint32_t up) {
    return pack2(swiglu_one((uint16_t)(gp & 0xFFFFu), (uint16_t)(up & 0xFFFFu)),
                 swiglu_one((uint16_t)(gp >> 16), (uint16_t)(up >> 16)));
}

__device__ __forceinline__ float shfl_xor_f32(float v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
}
__device__ __forceinline__ int shfl_xor_i32(int v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
}
__device__ __forceinline__ float fmaxf_abi(float a, float b) {
    // Matches MUSA/CUDA device max(float, float) == fmaxf for NaN handling.
    return fmaxf(a, b);
}

__global__ void __launch_bounds__(128) fused_post_gemm_router_kernel(
    const uint16_t* __restrict__ fused,
    uint16_t* __restrict__ router_out,
    uint16_t* __restrict__ act_out,
    uint16_t* __restrict__ gate_out,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ is_padding,
    int M, int router_n, int inter_n, int stride, int k, int renormalize)
{
#ifdef MUSA_BARRIER_ALIGN
    // Keep adjacent kernels in the mp_22 barrier scheduling class (~19 us/switch).
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
    const int lane = (int)threadIdx.x;          // 0..31 within 32-lane subgroup
    const int sub = (int)threadIdx.y;           // 0..3 rows per CTA
    const int row = (int)blockIdx.x * 4 + sub;
    if (row >= M) return;

    const uint16_t* rowp = fused + (size_t)row * (size_t)stride;

    // ---------------- router logits: lane owns 8 contiguous experts ----------------
    uint4 v = *reinterpret_cast<const uint4*>(rowp + (size_t)lane * 8);
    if (router_out != nullptr) {
        *reinterpret_cast<uint4*>(router_out + (size_t)row * 256 + (size_t)lane * 8) = v;
    }
    float x[8];
    x[0] = bf2f_bits((uint16_t)(v.x & 0xFFFFu));
    x[1] = bf2f_bits((uint16_t)(v.x >> 16));
    x[2] = bf2f_bits((uint16_t)(v.y & 0xFFFFu));
    x[3] = bf2f_bits((uint16_t)(v.y >> 16));
    x[4] = bf2f_bits((uint16_t)(v.z & 0xFFFFu));
    x[5] = bf2f_bits((uint16_t)(v.z >> 16));
    x[6] = bf2f_bits((uint16_t)(v.w & 0xFFFFu));
    x[7] = bf2f_bits((uint16_t)(v.w >> 16));

    // ---------------- fp32 softmax, exact reduction order ----------------
    float thread_max = x[0];
    #pragma unroll
    for (int ii = 1; ii < 8; ++ii) {
        thread_max = fmaxf_abi(thread_max, x[ii]);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        thread_max = fmaxf_abi(thread_max, shfl_xor_f32(thread_max, mask));
    }

    float row_sum = 0.0f;
    #pragma unroll
    for (int ii = 0; ii < 8; ++ii) {
        x[ii] = expf(x[ii] - thread_max);
        row_sum += x[ii];
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        row_sum = row_sum + shfl_xor_f32(row_sum, mask);
    }

    const float recip = 1.0f / row_sum;
    float choice[8];
    #pragma unroll
    for (int ii = 0; ii < 8; ++ii) {
        x[ii] = x[ii] * recip;
        if (isnan(x[ii]) || isinf(x[ii])) {
            x[ii] = 0.0f;
        }
        choice[ii] = x[ii];
    }

    // ---------------- top-k selection, exact tie/clear order ----------------
    float selected_sum = 0.0f;
    float out_vals[8];
    int out_ids[8];
    const int start_col = lane * 8;

    for (int ki = 0; ki < k; ++ki) {
        float best_choice = choice[0];
        float best_val = x[0];
        int best_expert = start_col;
        #pragma unroll
        for (int ii = 0; ii < 8; ++ii) {
            float vc = choice[ii];
            float vv = x[ii];
            if (vc > best_choice) {
                best_choice = vc;
                best_val = vv;
                best_expert = start_col + ii;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float oc = shfl_xor_f32(best_choice, mask);
            float ov = shfl_xor_f32(best_val, mask);
            int oe = shfl_xor_i32(best_expert, mask);
            if (oc > best_choice || (oc == best_choice && oe < best_expert)) {
                best_choice = oc;
                best_val = ov;
                best_expert = oe;
            }
        }
        if (lane == 0) {
            out_vals[ki] = best_val;
            out_ids[ki] = best_expert;
            if (renormalize) {
                selected_sum += best_val;
            }
        }
        if (ki + 1 < k) {
            const int owner_lane = (best_expert / 8) % 32;
            const int offset = best_expert % 8;
            if (lane == owner_lane) {
                choice[offset] = -10000.0f;
            }
        }
    }

    if (lane == 0) {
        float scale = 1.0f;
        if (renormalize) {
            const float denom = selected_sum > 0.0f ? selected_sum : 1.0f;
            scale = scale / denom;
        }
        const int is_pad = (is_padding != nullptr) ? ((int)is_padding[row] != 0) : 0;
        float* wrow = topk_weights + (size_t)row * (size_t)k;
        int32_t* irow = topk_ids + (size_t)row * (size_t)k;
        for (int ki = 0; ki < k; ++ki) {
            wrow[ki] = out_vals[ki] * scale;
            irow[ki] = is_pad ? -1 : out_ids[ki];
        }
    }

    // ---------------- shared SwiGLU + gate (shared-expert bit-exact) ----------------
    const int ivecs = inter_n >> 3;
    for (int vcol = lane; vcol < ivecs; vcol += 32) {
        const int c = vcol * 8;
        const uint16_t* gp = rowp + router_n + c;
        const uint16_t* up = rowp + router_n + inter_n + c;
        uint4 gv = *reinterpret_cast<const uint4*>(gp);
        uint4 uv = *reinterpret_cast<const uint4*>(up);
        uint4 o;
        o.x = swiglu_pair(gv.x, uv.x);
        o.y = swiglu_pair(gv.y, uv.y);
        o.z = swiglu_pair(gv.z, uv.z);
        o.w = swiglu_pair(gv.w, uv.w);
        *reinterpret_cast<uint4*>(act_out + (size_t)row * (size_t)inter_n + c) = o;
    }
    if (lane == 0) {
        gate_out[row] = rowp[router_n + 2 * inter_n];
    }
}

extern "C" int qwen4_track_w_router_post_gemm_launch(
    const void* fused,
    void* router_out,
    void* act_out,
    void* gate_out,
    void* topk_weights,
    void* topk_ids,
    const void* is_padding,
    int M, int router_n, int inter_n, int stride,
    int k, int renormalize,
    void* stream_ptr)
{
    if (M < 0) return -10;
    if (M == 0) return 0;
    if (!fused || !act_out || !gate_out || !topk_weights || !topk_ids) return -11;
    if (router_n != 256) return -16;
    if (inter_n <= 0 || (inter_n & 7)) return -12;
    if (stride <= 0 || (stride & 7)) return -13;
    if (stride < router_n + 2 * inter_n + 1) return -14;
    if (k < 1 || k > 8) return -17;
    if (renormalize != 0 && renormalize != 1) return -18;
    const int grid = (M + 3) >> 2;
    musaStream_t stream = (musaStream_t)stream_ptr;
    fused_post_gemm_router_kernel<<<grid, dim3(32, 4), 0, stream>>>(
        (const uint16_t*)fused,
        (uint16_t*)router_out,
        (uint16_t*)act_out,
        (uint16_t*)gate_out,
        (float*)topk_weights,
        (int32_t*)topk_ids,
        (const uint8_t*)is_padding,
        M, router_n, inter_n, stride, k, renormalize);
    return (int)musaGetLastError();
}

extern "C" int qwen4_track_w_router_abi(void) { return 1; }
