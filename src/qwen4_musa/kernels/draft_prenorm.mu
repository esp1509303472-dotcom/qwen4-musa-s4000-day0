// draft prenorm: fused MTP draft pre-layer Gemma-RMSNorm (embedding + hidden streams).
// One launch computes both:
//   out_emb[t,h] = bf16( fp32(x_emb[t,h]) * inv_rms_emb(t) * (w_emb[h]+1) )
//   out_hid[t,d] = bf16( fp32(x_hid[t,d]) * inv_rms_hid(t) * (w_hid[d]+1) )
// inv_rms_hid uses variance over the full hc_count*H hidden row (flattened
// pre_fc_norm_hidden semantics, hc_per_branch_norm=False for MTP).
// Reduction order: 8 elems/thread sequential -> warp shfl tree (16..1) ->
// 8 warps sequential (same fp32 order as retiled HC combine_norm).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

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

__global__ void __launch_bounds__(256) draft_prenorm_kernel(
    const __mt_bfloat16* __restrict__ x_emb,
    const float* __restrict__ w_emb,
    __mt_bfloat16* __restrict__ out_emb,
    const __mt_bfloat16* __restrict__ x_hid,
    const float* __restrict__ w_hid,
    __mt_bfloat16* __restrict__ out_hid,
    int T, int hid_dim, int H, float eps)
{
    __shared__ float s_red[8];
    __shared__ float s_rrms;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const bool is_hid = (bid >= T);
    const int row = is_hid ? (bid - T) : bid;
    const __mt_bfloat16* xr = is_hid ? (x_hid + (int64_t)row * hid_dim)
                                     : (x_emb + (int64_t)row * H);
    const float* wr = is_hid ? w_hid : w_emb;
    __mt_bfloat16* yr = is_hid ? (out_hid + (int64_t)row * hid_dim)
                               : (out_emb + (int64_t)row * H);
    const int dim = is_hid ? hid_dim : H;
    // dim is a multiple of 2048 (256 threads * 8 elems).
    float local_sq = 0.0f;
    for (int off = tid * 8; off < dim; off += 2048) {
        uint4 v = *reinterpret_cast<const uint4*>(xr + off);
        float f[8];
        f[0] = bits_to_float((v.x & 0xFFFFu) << 16);
        f[1] = bits_to_float(v.x & 0xFFFF0000u);
        f[2] = bits_to_float((v.y & 0xFFFFu) << 16);
        f[3] = bits_to_float(v.y & 0xFFFF0000u);
        f[4] = bits_to_float((v.z & 0xFFFFu) << 16);
        f[5] = bits_to_float(v.z & 0xFFFF0000u);
        f[6] = bits_to_float((v.w & 0xFFFFu) << 16);
        f[7] = bits_to_float(v.w & 0xFFFF0000u);
        #pragma unroll
        for (int q = 0; q < 8; ++q) local_sq += f[q] * f[q];
    }
    float ws = warp_sum32(local_sq);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_rrms = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float rrms = s_rrms;
    for (int off = tid * 8; off < dim; off += 2048) {
        uint4 v = *reinterpret_cast<const uint4*>(xr + off);
        float f[8];
        f[0] = bits_to_float((v.x & 0xFFFFu) << 16);
        f[1] = bits_to_float(v.x & 0xFFFF0000u);
        f[2] = bits_to_float((v.y & 0xFFFFu) << 16);
        f[3] = bits_to_float(v.y & 0xFFFF0000u);
        f[4] = bits_to_float((v.z & 0xFFFFu) << 16);
        f[5] = bits_to_float(v.z & 0xFFFF0000u);
        f[6] = bits_to_float((v.w & 0xFFFFu) << 16);
        f[7] = bits_to_float(v.w & 0xFFFF0000u);
        float wf[8];
        const float* wp = wr + off;
        wf[0] = wp[0]; wf[1] = wp[1]; wf[2] = wp[2]; wf[3] = wp[3];
        wf[4] = wp[4]; wf[5] = wp[5]; wf[6] = wp[6]; wf[7] = wp[7];
        __mt_bfloat16 yo[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            float y = f[q] * rrms;
            y += y * wf[q];
            yo[q] = f2bf(y);
        }
        *reinterpret_cast<uint4*>(yr + off) = *reinterpret_cast<const uint4*>(yo);
    }
}

extern "C" int draft_prenorm_launch(
    const void* x_emb, const void* w_emb, void* out_emb,
    const void* x_hid, const void* w_hid, void* out_hid,
    int T, int hid_dim, int H, float eps, void* stream_ptr)
{
    if (T <= 0) return 0;
    if (x_emb == nullptr || w_emb == nullptr || out_emb == nullptr) return -80;
    if (x_hid == nullptr || w_hid == nullptr || out_hid == nullptr) return -81;
    if (H % 2048 != 0 || hid_dim % 2048 != 0 || hid_dim < H) return -82;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(2 * T);
    draft_prenorm_kernel<<<grid, 256, 0, st>>>(
        (const __mt_bfloat16*)x_emb, (const float*)w_emb,
        (__mt_bfloat16*)out_emb, (const __mt_bfloat16*)x_hid,
        (const float*)w_hid, (__mt_bfloat16*)out_hid,
        T, hid_dim, H, eps);
    return (int)musaGetLastError();
}
