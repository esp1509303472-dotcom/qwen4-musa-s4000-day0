// Wave6 native MUSA RMSNormGated kernel for Qwen4 GDN decode/output norm.
// Semantics match vLLM RMSNormGated hidden=128, group_size=None, BF16 x/z/out,
// BF16 or FP32 weight (and optional BF16/FP32 bias), eps, activation silu|sigmoid,
// norm_before_gate True/False. One warp per (token, head) row of 128 elements.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HD = 128;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS = 32 * WARPS_PER_BLOCK;

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float ld_scalar(const void* p, int64_t idx, int is_fp32) {
    if (is_fp32) return ((const float*)p)[idx];
    return __bfloat162float(((const __mt_bfloat16*)p)[idx]);
}

__device__ __forceinline__ float gate_act(float z, int activation) {
    // activation: 0 = silu/swish, 1 = sigmoid
    const float s = 1.0f / (1.0f + expf(-z));
    return (activation == 0) ? z * s : s;
}

__global__ void __launch_bounds__(THREADS) rmsnorm_gated_kernel(
    const __mt_bfloat16* __restrict__ x, int64_t x_tok_stride, int64_t x_head_stride,
    const __mt_bfloat16* __restrict__ z, int64_t z_tok_stride, int64_t z_head_stride,
    const void* __restrict__ weight, int weight_fp32,
    const void* __restrict__ bias, int has_bias, int bias_fp32,
    __mt_bfloat16* __restrict__ out, int64_t out_tok_stride, int64_t out_head_stride,
    int64_t num_rows, int num_heads,
    float eps, int activation, int norm_before_gate)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= num_rows) return;

    const int64_t tok = row / num_heads;
    const int64_t h = row - tok * num_heads;
    const int64_t xoff = tok * x_tok_stride + h * x_head_stride;
    const int64_t zoff = tok * z_tok_stride + h * z_head_stride;
    const int64_t ooff = tok * out_tok_stride + h * out_head_stride;

    float xv[4];
    float zv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = lane + 32 * i;
        float xf = __bfloat162float(x[xoff + v]);
        const float zf = __bfloat162float(z[zoff + v]);
        if (!norm_before_gate) {
            xf *= gate_act(zf, activation);
            zv[i] = 0.0f;
        } else {
            zv[i] = zf;
        }
        xv[i] = xf;
        sq += xf * xf;
    }
    sq = warp_sum32(sq);
    const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = lane + 32 * i;
        const float w = ld_scalar(weight, v, weight_fp32);
        float y = (xv[i] * rstd) * w;
        if (has_bias) y += ld_scalar(bias, v, bias_fp32);
        if (norm_before_gate) y *= gate_act(zv[i], activation);
        out[ooff + v] = __float2bfloat16_rn(y);
    }
}

} // namespace

extern "C" int gdn_rmsnorm_gated_launch(
    const void* x, int64_t x_tok_stride, int64_t x_head_stride,
    const void* z, int64_t z_tok_stride, int64_t z_head_stride,
    const void* weight, int weight_fp32,
    const void* bias, int has_bias, int bias_fp32,
    void* out, int64_t out_tok_stride, int64_t out_head_stride,
    int num_tokens, int num_heads,
    float eps, int activation, int norm_before_gate,
    void* stream)
{
    if (num_tokens <= 0 || num_heads <= 0) return -1;
    if (activation != 0 && activation != 1) return -2;
    const int64_t num_rows = (int64_t)num_tokens * (int64_t)num_heads;
    const int blocks = (int)((num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    dim3 grid(blocks, 1, 1);
    dim3 block(THREADS, 1, 1);
    rmsnorm_gated_kernel<<<grid, block, 0, (musaStream_t)stream>>>(
        (const __mt_bfloat16*)x, x_tok_stride, x_head_stride,
        (const __mt_bfloat16*)z, z_tok_stride, z_head_stride,
        weight, weight_fp32, bias, has_bias, bias_fp32,
        (__mt_bfloat16*)out, out_tok_stride, out_head_stride,
        num_rows, num_heads, eps, activation, norm_before_gate);
    return 0;
}
