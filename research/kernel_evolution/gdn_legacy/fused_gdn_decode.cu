// Fused GDN spec-decode kernel for Qwen4 (MUSA / MTT S4000)
// Per-(request, k_head) block computes:
//   [conv1d_update ->] qkv split + q/k L2 norm + float32 gated delta rule
//   + RMSNormGated (per value head) for uniform/varlen spec tokens.
// Head dims fixed at K=V=128, conv width 4, GQA group G=HV/HK=2 (TP4: HK=4,HV=8).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
#include <mp_ext_30_intrinsics.h>

namespace {

constexpr int HD = 128;
constexpr int CONV_WIDTH = 4;
constexpr int THREADS = 512;       // 128 state rows x 4 lanes; also 512 conv channels/block
constexpr int G = 2;               // v heads per k head
constexpr int MAX_T = 8;
constexpr int VEC_PAD = 4 * 33;    // 132: 4 sub-chunks of 32 padded to 33

struct Shared {
    __mt_bfloat16 qkv[MAX_T][512]; // [t]: q(0..127), k(128..255), v0(256..383), v1(384..511)
    float q[MAX_T][VEC_PAD];
    float k[MAX_T][VEC_PAD];
    float o[MAX_T][HD];
    float decay[MAX_T][G];
    float beta[MAX_T][G];
    float normw[HD];
};

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float lane4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
    return v;
}

__device__ __forceinline__ float bf16_u16_to_f32(unsigned short u) {
    return __int_as_float((int)((unsigned int)u << 16));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    const unsigned int l = (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const unsigned int h = (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return l | (h << 16);
}

__device__ __forceinline__ float ld_scalar(const void* p, int64_t idx, int is_fp32) {
    if (is_fp32) return ((const float*)p)[idx];
    return __bfloat162float(((const __mt_bfloat16*)p)[idx]);
}

__device__ __forceinline__ int ld_i32(const int* p, int64_t idx) { return p[idx]; }

template <bool DO_CONV, bool ST_FP32>
__global__ void __launch_bounds__(THREADS) gdn_decode_kernel(
    const __mt_bfloat16* __restrict__ mixed_qkv,
    int64_t mq_row_stride,
    const __mt_bfloat16* __restrict__ a,
    const __mt_bfloat16* __restrict__ b,
    int64_t ab_tok_stride,
    const void* __restrict__ A_log, int a_log_fp32,
    const void* __restrict__ dt_bias, int dt_fp32,
    const int* __restrict__ state_indices, int64_t si_row_stride,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted,
    void* __restrict__ ssm_state,
    int64_t st_block_stride, int64_t st_head_stride,
    const __mt_bfloat16* __restrict__ output_gate,
    int64_t og_tok_stride, int64_t og_head_stride,
    const void* __restrict__ norm_weight, int nw_fp32,
    __mt_bfloat16* __restrict__ out,
    int64_t out_tok_stride, int64_t out_head_stride,
    __mt_bfloat16* __restrict__ conv_state,
    int64_t cs_block_stride, int64_t cs_dim_stride, int64_t cs_tok_stride,
    const __mt_bfloat16* __restrict__ conv_weight,
    int num_k_heads_local, int num_requests,
    float scale, float norm_eps, int activation)
{
    __shared__ Shared smem;

    const int nhk = num_k_heads_local;
    const int bid = blockIdx.x;
    const int req = bid / nhk;
    const int kh = bid % nhk;
    if (req >= num_requests) return;

    const int tok0 = ld_i32(cu_seqlens, req);
    const int tok1 = ld_i32(cu_seqlens, req + 1);
    const int T = tok1 - tok0;
    if (T <= 0 || T > MAX_T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int KD = nhk * HD;
    int c_global;
    if (tid < 128) c_global = kh * HD + tid;
    else if (tid < 256) c_global = KD + kh * HD + (tid - 128);
    else if (tid < 384) c_global = 2 * KD + (kh * G) * HD + (tid - 256);
    else c_global = 2 * KD + (kh * G + 1) * HD + (tid - 384);

    // ------------------------------------------------------------------
    // Phase 0: conv1d_update (or post-conv load)
    // ------------------------------------------------------------------
    if (DO_CONV) {
        const int conv_block = ld_i32(state_indices, (int64_t)req * si_row_stride);
        if (conv_block > 0) {
            const int off = ld_i32(num_accepted, req) - 1;
            const __mt_bfloat16* wptr = conv_weight + (int64_t)c_global * CONV_WIDTH;
            const float w0 = __bfloat162float(wptr[0]);
            const float w1 = __bfloat162float(wptr[1]);
            const float w2 = __bfloat162float(wptr[2]);
            const float w3 = __bfloat162float(wptr[3]);
            const int64_t base = (int64_t)conv_block * cs_block_stride
                               + (int64_t)c_global * cs_dim_stride;
            const int64_t p0 = base + (int64_t)off * cs_tok_stride;
            float c0 = __bfloat162float(conv_state[p0]);
            float c1 = __bfloat162float(conv_state[p0 + cs_tok_stride]);
            float c2 = __bfloat162float(conv_state[p0 + 2 * cs_tok_stride]);
            conv_state[base] = __float2bfloat16_rn(c1);
            conv_state[base + cs_tok_stride] = __float2bfloat16_rn(c2);
            for (int t = 0; t < T; ++t) {
                const int tok = tok0 + t;
                const float xv = __bfloat162float(mixed_qkv[(int64_t)tok * mq_row_stride + c_global]);
                // Match Triton: bf16*bf16 product rounded to bf16, summed in fp32.
                float acc = __bfloat162float(__float2bfloat16_rn(c0 * w0));
                acc += __bfloat162float(__float2bfloat16_rn(c1 * w1));
                acc += __bfloat162float(__float2bfloat16_rn(c2 * w2));
                acc += __bfloat162float(__float2bfloat16_rn(xv * w3));
                acc = acc / (1.0f + expf(-acc));
                smem.qkv[t][tid] = __float2bfloat16_rn(acc);
                conv_state[base + (int64_t)(2 + t) * cs_tok_stride] = __float2bfloat16_rn(xv);
                c0 = c1; c1 = c2; c2 = xv;
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const int tok = tok0 + t;
                smem.qkv[t][tid] = mixed_qkv[(int64_t)tok * mq_row_stride + c_global];
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            const int tok = tok0 + t;
            smem.qkv[t][tid] = mixed_qkv[(int64_t)tok * mq_row_stride + c_global];
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 1: q/k L2 norm into padded fp32 shared; decay/beta; norm weight
    // ------------------------------------------------------------------
    const int nvecs = 2 * T;
    if (wid < nvecs) {
        const int t = wid >> 1;
        const int is_k = wid & 1;
        const int ch_base = is_k ? 128 : 0;
        float vals[4];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = lane + 32 * i;
            const float x = __bfloat162float(smem.qkv[t][ch_base + v]);
            vals[i] = x;
            sq += x * x;
        }
        sq = warp_sum32(sq);
        float inv = rsqrtf(sq + 1e-6f);
        if (!is_k) inv *= scale;
        float* dst = is_k ? smem.k[t] : smem.q[t];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = lane + 32 * i;
            dst[i * 33 + lane] = vals[i] * inv;
        }
    }
    if (tid < T) {
        const int t = tid;
        const int tok = tok0 + t;
        #pragma unroll
        for (int gv = 0; gv < G; ++gv) {
            const int hv = kh * G + gv;
            const float A = ld_scalar(A_log, hv, a_log_fp32);
            const float dt = ld_scalar(dt_bias, hv, dt_fp32);
            const float av = __bfloat162float(a[(int64_t)tok * ab_tok_stride + hv]);
            const float bv = __bfloat162float(b[(int64_t)tok * ab_tok_stride + hv]);
            const float x = av + dt;
            const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
            const float bg = -expf(A) * sp;
            smem.decay[t][gv] = expf(bg);
            smem.beta[t][gv] = 1.0f / (1.0f + expf(-bv));
        }
    }
    if (tid < HD) {
        smem.normw[tid] = ld_scalar(norm_weight, tid, nw_fp32);
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // Phase 2: delta rule recurrence + RMSNormGated per v head
    // ------------------------------------------------------------------
    const int init_t = ld_i32(num_accepted, req) - 1;
    const int init_state_idx = ld_i32(state_indices, (int64_t)req * si_row_stride + init_t);
    if (init_state_idx <= 0) {
        const int total = T * G * HD;
        for (int idx = tid; idx < total; idx += THREADS) {
            const int t = idx / (G * HD);
            const int rem = idx - t * (G * HD);
            const int gv = rem / HD;
            const int v = rem - gv * HD;
            const int hv = kh * G + gv;
            const int tok = tok0 + t;
            out[(int64_t)tok * out_tok_stride + (int64_t)hv * out_head_stride + v]
                = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const int row = tid >> 2;      // 0..127
    const int sub = tid & 3;       // 0..3
    const int k_start = sub * 32;

    for (int gv = 0; gv < G; ++gv) {
        const int hv = kh * G + gv;
        const int64_t sbase = (int64_t)init_state_idx * st_block_stride
                            + (int64_t)hv * st_head_stride
                            + (int64_t)row * HD;
        float h[32];
        if (ST_FP32) {
            const float* st = reinterpret_cast<const float*>(ssm_state);
            #pragma unroll
            for (int j4 = 0; j4 < 8; ++j4) {
                const float4 v = *reinterpret_cast<const float4*>(st + sbase + k_start + j4 * 4);
                h[j4 * 4 + 0] = v.x; h[j4 * 4 + 1] = v.y;
                h[j4 * 4 + 2] = v.z; h[j4 * 4 + 3] = v.w;
            }
        } else {
            // Vectorized bf16 load: 4 x uint4 = 32 bf16 = 64 B per thread.
            const unsigned short* st = reinterpret_cast<const unsigned short*>(ssm_state);
            const uint4* p = reinterpret_cast<const uint4*>(st + sbase + k_start);
            #pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const uint4 v = p[j4];
                const unsigned int ws[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned int w = ws[i];
                    h[j4 * 8 + i * 2 + 0] = bf16_u16_to_f32((unsigned short)(w & 0xffffu));
                    h[j4 * 8 + i * 2 + 1] = bf16_u16_to_f32((unsigned short)(w >> 16));
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            const float decay = smem.decay[t][gv];
            const float beta = smem.beta[t][gv];
            const float* kvec = smem.k[t];
            float kv[32];
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float kval = kvec[sub * 33 + j];
                kv[j] = kval;
                h[j] *= decay;
                dot += h[j] * kval;
            }
            dot = lane4_sum(dot);
            const int v_chan = (gv == 0 ? 256 : 384) + row;
            const float vin = __bfloat162float(smem.qkv[t][v_chan]);
            const float vnew = (vin - dot) * beta;
            const float* qvec = smem.q[t];
            float opart = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float kval = kv[j];
                h[j] += vnew * kval;
                opart += h[j] * qvec[sub * 33 + j];
            }
            const float o = lane4_sum(opart);
            if (sub == 0) {
                smem.o[t][row] = __bfloat162float(__float2bfloat16_rn(o));
            }
            const int final_idx = ld_i32(state_indices, (int64_t)req * si_row_stride + t);
            if (final_idx > 0) {
                const int64_t fbase = (int64_t)final_idx * st_block_stride
                                    + (int64_t)hv * st_head_stride
                                    + (int64_t)row * HD;
                if (ST_FP32) {
                    float* st = reinterpret_cast<float*>(ssm_state);
                    #pragma unroll
                    for (int j4 = 0; j4 < 8; ++j4) {
                        const float4 v = make_float4(h[j4 * 4 + 0], h[j4 * 4 + 1],
                                                     h[j4 * 4 + 2], h[j4 * 4 + 3]);
                        *reinterpret_cast<float4*>(st + fbase + k_start + j4 * 4) = v;
                    }
                } else {
                    // Vectorized bf16 store: 4 x uint4, RTNE via __float2bfloat16_rn.
                    unsigned short* st = reinterpret_cast<unsigned short*>(ssm_state);
                    uint4* p = reinterpret_cast<uint4*>(st + fbase + k_start);
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; ++j4) {
                        const int b = j4 * 8;
                        uint4 v;
                        v.x = pack_bf16x2_rn(h[b + 0], h[b + 1]);
                        v.y = pack_bf16x2_rn(h[b + 2], h[b + 3]);
                        v.z = pack_bf16x2_rn(h[b + 4], h[b + 5]);
                        v.w = pack_bf16x2_rn(h[b + 6], h[b + 7]);
                        p[j4] = v;
                    }
                }
            }
        }
        __syncthreads();

        if (wid < T) {
            const int t = wid;
            const int tok = tok0 + t;
            float ov[4];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v = lane + 32 * i;
                const float x = smem.o[t][v];
                ov[i] = x;
                sq += x * x;
            }
            sq = warp_sum32(sq);
            const float rstd = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v = lane + 32 * i;
                const float w = smem.normw[v];
                const float z = __bfloat162float(output_gate[(int64_t)tok * og_tok_stride
                                                              + (int64_t)hv * og_head_stride + v]);
                float y = ov[i] * rstd * w;
                if (activation == 0) {
                    y *= z / (1.0f + expf(-z));
                } else {
                    y *= 1.0f / (1.0f + expf(-z));
                }
                out[(int64_t)tok * out_tok_stride + (int64_t)hv * out_head_stride + v]
                    = __float2bfloat16_rn(y);
            }
        }
        __syncthreads();
    }
}

} // namespace

extern "C" int gdn_fused_decode_mtp_launch(
    const void* mixed_qkv, int64_t mq_row_stride,
    const void* a, const void* b, int64_t ab_tok_stride,
    const void* A_log, int a_log_fp32,
    const void* dt_bias, int dt_fp32,
    const void* state_indices, int64_t si_row_stride,
    const void* cu_seqlens,
    const void* num_accepted,
    void* ssm_state, int64_t st_block_stride, int64_t st_head_stride, int st_fp32,
    const void* output_gate, int64_t og_tok_stride, int64_t og_head_stride,
    const void* norm_weight, int nw_fp32,
    void* out, int64_t out_tok_stride, int64_t out_head_stride,
    const void* conv_state, int64_t cs_block_stride, int64_t cs_dim_stride, int64_t cs_tok_stride,
    const void* conv_weight,
    int num_k_heads_local, int num_v_heads_local,
    int num_requests, int qmax, int state_len,
    float scale, float norm_eps, int activation,
    void* stream)
{
    if (num_v_heads_local != num_k_heads_local * G) return -1;
    if (qmax > MAX_T) return -2;
    if (state_len < qmax + 2) return -3;
    if (st_fp32) {
        if ((st_block_stride % 4) != 0 || (st_head_stride % 4) != 0) return -4;
    } else {
        if ((st_block_stride % 8) != 0 || (st_head_stride % 8) != 0) return -4;
    }
    dim3 grid(num_requests * num_k_heads_local, 1, 1);
    dim3 block(THREADS, 1, 1);
    if (st_fp32) {
        gdn_decode_kernel<true, true><<<grid, block, 0, (musaStream_t)stream>>>(
            (const __mt_bfloat16*)mixed_qkv, mq_row_stride,
            (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, ab_tok_stride,
            A_log, a_log_fp32, dt_bias, dt_fp32,
            (const int*)state_indices, si_row_stride,
            (const int*)cu_seqlens, (const int*)num_accepted,
            ssm_state, st_block_stride, st_head_stride,
            (const __mt_bfloat16*)output_gate, og_tok_stride, og_head_stride,
            norm_weight, nw_fp32,
            (__mt_bfloat16*)out, out_tok_stride, out_head_stride,
            (__mt_bfloat16*)conv_state, cs_block_stride, cs_dim_stride, cs_tok_stride,
            (const __mt_bfloat16*)conv_weight,
            num_k_heads_local, num_requests, scale, norm_eps, activation);
    } else {
        gdn_decode_kernel<true, false><<<grid, block, 0, (musaStream_t)stream>>>(
            (const __mt_bfloat16*)mixed_qkv, mq_row_stride,
            (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, ab_tok_stride,
            A_log, a_log_fp32, dt_bias, dt_fp32,
            (const int*)state_indices, si_row_stride,
            (const int*)cu_seqlens, (const int*)num_accepted,
            ssm_state, st_block_stride, st_head_stride,
            (const __mt_bfloat16*)output_gate, og_tok_stride, og_head_stride,
            norm_weight, nw_fp32,
            (__mt_bfloat16*)out, out_tok_stride, out_head_stride,
            (__mt_bfloat16*)conv_state, cs_block_stride, cs_dim_stride, cs_tok_stride,
            (const __mt_bfloat16*)conv_weight,
            num_k_heads_local, num_requests, scale, norm_eps, activation);
    }
    return 0;
}

extern "C" int gdn_fused_decode_mtp_post_conv_launch(
    const void* mixed_qkv, int64_t mq_row_stride,
    const void* a, const void* b, int64_t ab_tok_stride,
    const void* A_log, int a_log_fp32,
    const void* dt_bias, int dt_fp32,
    const void* state_indices, int64_t si_row_stride,
    const void* cu_seqlens,
    const void* num_accepted,
    void* ssm_state, int64_t st_block_stride, int64_t st_head_stride, int st_fp32,
    const void* output_gate, int64_t og_tok_stride, int64_t og_head_stride,
    const void* norm_weight, int nw_fp32,
    void* out, int64_t out_tok_stride, int64_t out_head_stride,
    int num_k_heads_local, int num_v_heads_local,
    int num_requests, int qmax,
    float scale, float norm_eps, int activation,
    void* stream)
{
    if (num_v_heads_local != num_k_heads_local * G) return -1;
    if (qmax > MAX_T) return -2;
    if (st_fp32) {
        if ((st_block_stride % 4) != 0 || (st_head_stride % 4) != 0) return -4;
    } else {
        if ((st_block_stride % 8) != 0 || (st_head_stride % 8) != 0) return -4;
    }
    dim3 grid(num_requests * num_k_heads_local, 1, 1);
    dim3 block(THREADS, 1, 1);
    if (st_fp32) {
        gdn_decode_kernel<false, true><<<grid, block, 0, (musaStream_t)stream>>>(
            (const __mt_bfloat16*)mixed_qkv, mq_row_stride,
            (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, ab_tok_stride,
            A_log, a_log_fp32, dt_bias, dt_fp32,
            (const int*)state_indices, si_row_stride,
            (const int*)cu_seqlens, (const int*)num_accepted,
            ssm_state, st_block_stride, st_head_stride,
            (const __mt_bfloat16*)output_gate, og_tok_stride, og_head_stride,
            norm_weight, nw_fp32,
            (__mt_bfloat16*)out, out_tok_stride, out_head_stride,
            nullptr, 0, 0, 0, nullptr,
            num_k_heads_local, num_requests, scale, norm_eps, activation);
    } else {
        gdn_decode_kernel<false, false><<<grid, block, 0, (musaStream_t)stream>>>(
            (const __mt_bfloat16*)mixed_qkv, mq_row_stride,
            (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, ab_tok_stride,
            A_log, a_log_fp32, dt_bias, dt_fp32,
            (const int*)state_indices, si_row_stride,
            (const int*)cu_seqlens, (const int*)num_accepted,
            ssm_state, st_block_stride, st_head_stride,
            (const __mt_bfloat16*)output_gate, og_tok_stride, og_head_stride,
            norm_weight, nw_fp32,
            (__mt_bfloat16*)out, out_tok_stride, out_head_stride,
            nullptr, 0, 0, 0, nullptr,
            num_k_heads_local, num_requests, scale, norm_eps, activation);
    }
    return 0;
}

extern "C" int gdn_state_bf16_supported(void) { return 1; }
