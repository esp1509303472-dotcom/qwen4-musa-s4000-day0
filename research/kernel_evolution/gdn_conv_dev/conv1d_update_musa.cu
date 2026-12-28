// Wave6 native MUSA causal_conv1d_update kernel for Qwen4 GDN decode.
// Exact drop-in semantics for vLLM Triton _causal_conv1d_update_kernel:
//   * width 2..6 (dilation=1, weight (dim, width))
//   * BF16 x / weight / bias / conv_state / out
//   * optional bias, silu/swish or no activation
//   * 3 input modes: varlen packed 2D (query_start_loc + max_query_len),
//     batch-2D (seqlen=1), batch-3D (dim-first, seqlen 1..4)
//   * optional conv_state_indices + null_block_id skip
//   * optional num_accepted_tokens (spec decode rolling window)
//   * arbitrary conv_state strides (DS contiguous or SD transposed view)
// Matches Triton reference: bf16*bf16 product rounded to bf16 per tap,
// fp32 accumulation in tap order, silu = acc / (1 + expf(-acc)),
// conv_state rolling as in _causal_conv1d_update_kernel STEP 2.
// No local arrays / dynamic indexing; state roll is done ascending in-place
// before output writes so out==x in-place aliasing is safe (cols pre-saved).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int BLOCK_N = 256;
constexpr int MAX_WIDTH = 6;

__device__ __forceinline__ float bf2f(__mt_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __mt_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float conv_tap(float xv, float wv) {
    // Triton computes matrix_x * matrix_w in bf16, then promotes to fp32 for acc.
    return bf2f(f2bf(xv * wv));
}

__device__ __forceinline__ float silu_act(float x) {
#ifdef WAVE6_FAST_EXP
    return __fdividef(x, 1.0f + __expf(-x));
#else
    return x / (1.0f + expf(-x));
#endif
}

template <int W>
__global__ void __launch_bounds__(BLOCK_N) causal_conv1d_update_kernel(
    const __mt_bfloat16* __restrict__ x,
    int64_t x_seq_stride, int64_t x_dim_stride, int64_t x_tok_stride,
    const __mt_bfloat16* __restrict__ w,
    int64_t w_dim_stride, int64_t w_width_stride,
    const void* __restrict__ bias, int bias_fp32,
    __mt_bfloat16* __restrict__ conv_state,
    int64_t cs_seq_stride, int64_t cs_dim_stride, int64_t cs_tok_stride,
    const int* __restrict__ state_indices, int64_t si_stride,
    const int* __restrict__ num_accepted,
    const int* __restrict__ query_start_loc,
    __mt_bfloat16* __restrict__ out,
    int64_t o_seq_stride, int64_t o_dim_stride, int64_t o_tok_stride,
    int dim, int batch, int max_query_len,
    int is_varlen, int is_spec, int activation,
    int null_block_id, int has_null_block, int has_indices)
{
    const int seq = blockIdx.y;
    if (seq >= batch) return;
    const int ch = blockIdx.x * BLOCK_N + threadIdx.x;
    if (ch >= dim) return;

    int coord;
    if (has_indices) {
        coord = state_indices[(int64_t)seq * si_stride];
        if (has_null_block && coord == null_block_id) return;
    } else {
        coord = seq;
    }

    int tok0, T;
    if (is_varlen) {
        tok0 = query_start_loc[seq];
        T = query_start_loc[seq + 1] - tok0;
        if (T <= 0) return;
    } else {
        tok0 = 0;
        T = max_query_len;
    }
    if (T <= 0) return;

    // Effective state length exactly as Triton kernel computes it.
    int S;
    if (is_spec) {
        S = (W - 1) + (max_query_len - 1);
        if (is_varlen) S -= (max_query_len - T);
    } else {
        S = (W - 1);
        if (is_varlen) S -= (max_query_len - T);
    }
    if (S <= 0 || S > 8 || T > 4) return;

    const int off = is_spec ? (num_accepted[seq] - 1) : 0;

    float wv[W];
    const int64_t wbase = (int64_t)ch * w_dim_stride;
    #pragma unroll
    for (int j = 0; j < W; ++j) wv[j] = bf2f(w[wbase + (int64_t)j * w_width_stride]);

    float bv = 0.0f;
    if (bias != nullptr) {
        if (bias_fp32) bv = ((const float*)bias)[ch];
        else bv = bf2f(((const __mt_bfloat16*)bias)[ch]);
    }

    __mt_bfloat16* st = conv_state + (int64_t)coord * cs_seq_stride
                                   + (int64_t)ch * cs_dim_stride;
    const int64_t tok_stride = cs_tok_stride;
    const int64_t x_base = (is_varlen ? 0 : (int64_t)seq * x_seq_stride)
                         + (int64_t)ch * x_dim_stride;
    const int64_t o_base = (is_varlen ? 0 : (int64_t)seq * o_seq_stride)
                         + (int64_t)ch * o_dim_stride;

    float col[W - 1];
    #pragma unroll
    for (int j = 0; j < W - 1; ++j) col[j] = bf2f(st[(int64_t)(off + j) * tok_stride]);

    // STEP 2: state roll. Ascending targets never overwrite a later source
    // (spec source = off+j+1 > j; non-spec source = j+T > j). Reads original x
    // before output loop mutates out==x.
    for (int j = 0; j < S; ++j) {
        __mt_bfloat16 val;
        if (j + T < S) {
            const int src = off + j + (is_spec ? 1 : T);
            val = st[(int64_t)src * tok_stride];
        } else {
            const int xi = j - (S - T);
            val = x[x_base + (int64_t)(tok0 + xi) * x_tok_stride];
        }
        st[(int64_t)j * tok_stride] = val;
    }

    // STEP 5: sequential convolution over T tokens + optional silu.
    for (int t = 0; t < T; ++t) {
        const int64_t tok = tok0 + t;
        const float xv = bf2f(x[x_base + tok * x_tok_stride]);
        float acc = bv;
        #pragma unroll
        for (int j = 0; j < W - 1; ++j) acc += conv_tap(col[j], wv[j]);
        acc += conv_tap(xv, wv[W - 1]);
        if (activation == 1) acc = silu_act(acc);
        out[o_base + tok * o_tok_stride] = f2bf(acc);
        #pragma unroll
        for (int j = 0; j < W - 2; ++j) col[j] = col[j + 1];
        col[W - 2] = xv;
    }
}

} // namespace

extern "C" int conv1d_update_musa_launch(
    const void* x, int64_t x_seq_stride, int64_t x_dim_stride, int64_t x_tok_stride,
    const void* weight, int64_t w_dim_stride, int64_t w_width_stride,
    const void* bias, int bias_fp32,
    void* conv_state,
    int64_t cs_seq_stride, int64_t cs_dim_stride, int64_t cs_tok_stride,
    const void* state_indices, int64_t si_stride,
    const void* num_accepted,
    const void* query_start_loc,
    void* out, int64_t o_seq_stride, int64_t o_dim_stride, int64_t o_tok_stride,
    int dim, int width, int batch, int max_query_len,
    int is_varlen, int is_spec, int activation,
    int null_block_id, int has_null_block,
    void* stream)
{
    if (width < 2 || width > MAX_WIDTH) return -1;
    if (dim <= 0 || batch <= 0 || max_query_len <= 0 || max_query_len > 8) return -2;
    if (is_spec && (is_varlen == 0 || num_accepted == nullptr)) return -3;
    if (activation < 0 || activation > 1) return -4;

    dim3 grid((dim + BLOCK_N - 1) / BLOCK_N, batch, 1);
    dim3 block(BLOCK_N, 1, 1);
    musaStream_t s = (musaStream_t)stream;
    const int has_indices = (state_indices != nullptr) ? 1 : 0;
    const auto* xp = (const __mt_bfloat16*)x;
    const auto* wp = (const __mt_bfloat16*)weight;
    auto* stp = (__mt_bfloat16*)conv_state;
    auto* op = (__mt_bfloat16*)out;
    const auto* sip = (const int*)state_indices;
    const auto* nap = (const int*)num_accepted;
    const auto* qsp = (const int*)query_start_loc;

#define LAUNCH_W(W_) causal_conv1d_update_kernel<W_><<<grid, block, 0, s>>>( \
        xp, x_seq_stride, x_dim_stride, x_tok_stride, \
        wp, w_dim_stride, w_width_stride, \
        bias, bias_fp32, \
        stp, cs_seq_stride, cs_dim_stride, cs_tok_stride, \
        sip, si_stride, nap, qsp, \
        op, o_seq_stride, o_dim_stride, o_tok_stride, \
        dim, batch, max_query_len, is_varlen, is_spec, activation, \
        null_block_id, has_null_block, has_indices)

    switch (width) {
        case 2: LAUNCH_W(2); break;
        case 3: LAUNCH_W(3); break;
        case 4: LAUNCH_W(4); break;
        case 5: LAUNCH_W(5); break;
        case 6: LAUNCH_W(6); break;
        default: return -1;
    }
#undef LAUNCH_W
    return 0;
}
