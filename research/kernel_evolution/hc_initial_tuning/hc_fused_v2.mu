// HC/QSA v2: low-register, high-occupancy fused MUSA HyperConnection kernels.
// Site = 3 kernel launches:
//   1) combine_norm / grouped_gemma_rmsnorm (low-reg vectorized)
//   2) down/inject GEMM + hc_silu (one block per output row, 8 warps split K,
//      weights read once for all M tokens)
//   3) up GEMM + hc_gate_mix (one warp per (stream, h) row, H_TILE=4/block)
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mp_ext_30_intrinsics.h>
#include <math.h>
#include <stdint.h>

#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256
#define MAX_M 8
#define CN_THREADS 256
#define DS_WARPS 8
#define DS_THREADS 256
#define UP_H_TILE 4
#define UP_THREADS 512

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
__device__ __forceinline__ void unpack_u4(uint4 v, float f[8]) {
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t ww = w[q];
        f[q * 2 + 0] = bits_to_float((ww & 0xFFFFu) << 16);
        f[q * 2 + 1] = bits_to_float(ww & 0xFFFF0000u);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: combine_norm (is_mix=0) or grouped_gemma_rmsnorm (is_mix=1)
// Grid: (HC, M), block 256 threads, each thread handles 8 contiguous elems
// of a 2048-wide stream.  Vectorized 16B reads/writes.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(CN_THREADS) hc_combine_norm_kernel(
    const __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,
    int M, int is_mix, float eps)
{
    __shared__ float s_red[CN_THREADS / 32];
    __shared__ float s_inj;
    __shared__ float s_rrms;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stream = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int h0 = tid * 8;
    const int64_t dbase = (int64_t)m * HYPER_D + stream * HIDDEN_N + h0;
    const int64_t hbase = (int64_t)m * HIDDEN_N + h0;

    if (!is_mix) {
        if (tid == 0) {
            float v = 1.0f;
            if (inject_in != nullptr) {
                float x = bf2f(inject_in[(int64_t)m * HC_N + stream]);
                v = 2.0f / (1.0f + expf(-x / (float)HC_N));
            }
            s_inj = v;
        }
        __syncthreads();
    }
    uint4 rv = *reinterpret_cast<const uint4*>(residual + dbase);
    float rf[8];
    unpack_u4(rv, rf);
    float ox[8];
    float local_sq = 0.0f;
    if (is_mix) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) { ox[q] = rf[q]; local_sq += rf[q] * rf[q]; }
    } else {
        uint4 bv = *reinterpret_cast<const uint4*>(block_output + hbase);
        float bf[8];
        unpack_u4(bv, bf);
        float inj = s_inj;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            float o = rf[q] + bf[q] * inj;
            __mt_bfloat16 ob = f2bf(o);
            float of = bf2f(ob);
            ox[q] = of;
            local_sq += of * of;
        }
    }
    float ws = warp_sum32(local_sq);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < CN_THREADS / 32; ++w) tot += s_red[w];
        s_rrms = rsqrtf(tot / (float)HIDDEN_N + eps);
    }
    __syncthreads();
    float rrms = s_rrms;
    uint4 wv = *reinterpret_cast<const uint4*>(norm_weight + stream * HIDDEN_N + h0);
    float wf[8];
    unpack_u4(wv, wf);
    __mt_bfloat16 yout[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float y = ox[q] * rrms;
        y += y * wf[q];
        yout[q] = f2bf(y);
    }
    *reinterpret_cast<uint4*>(xn_out + dbase) = *reinterpret_cast<const uint4*>(yout);
    if (!is_mix) {
        __mt_bfloat16 hout[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) hout[q] = f2bf(ox[q]);
        *reinterpret_cast<uint4*>(hidden_out + dbase) = *reinterpret_cast<const uint4*>(hout);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: down/inject GEMM + hc_silu.  One block per output row, 8 warps
// split K=8192 into 8x1024; each warp lane reads 4x8 bf16 (4 uint4) of weight
// and the same of xn per token.  Weight row read once for all M tokens.
// ---------------------------------------------------------------------------
template<int M_T>
__global__ void __launch_bounds__(DS_THREADS) hc_down_silu_kernel(
    const __mt_bfloat16* __restrict__ xn,
    const __mt_bfloat16* __restrict__ down_weight,
    __mt_bfloat16* __restrict__ lora_out,
    __mt_bfloat16* __restrict__ inject_out,
    int n_down_rows, int use_combine_out)
{
    __shared__ float s_red[DS_WARPS][M_T];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __mt_bfloat16* wrow = down_weight + (int64_t)row * HYPER_D + warp * 1024;
    float acc[M_T];
    #pragma unroll
    for (int m = 0; m < M_T; ++m) acc[m] = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int off = it * 256 + lane * 8;
        uint4 wv = *reinterpret_cast<const uint4*>(wrow + off);
        float wf[8];
        unpack_u4(wv, wf);
        #pragma unroll
        for (int m = 0; m < M_T; ++m) {
            uint4 xv = *reinterpret_cast<const uint4*>(
                xn + (int64_t)m * HYPER_D + warp * 1024 + off);
            float xf[8];
            unpack_u4(xv, xf);
            float a = acc[m];
            #pragma unroll
            for (int q = 0; q < 8; ++q) a = fmaf(wf[q], xf[q], a);
            acc[m] = a;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_T; ++m) {
        float ws = warp_sum32(acc[m]);
        if (lane == 0) s_red[warp][m] = ws;
    }
    __syncthreads();
    if (tid < M_T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < DS_WARPS; ++w) tot += s_red[w][tid];
        if (row < LORA_N) {
            float v = bf2f(f2bf(tot));
            float x = v / (float)HC_N;
            float y = x / (1.0f + expf(-x));
            lora_out[(int64_t)tid * LORA_N + row] = f2bf(y);
        } else if (use_combine_out) {
            int idx = row - LORA_N;
            if (idx < HC_N) inject_out[(int64_t)tid * HC_N + idx] = f2bf(tot);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: up GEMM + hc_gate_mix.  Block = 512 threads = 16 logical warps,
// covering UP_H_TILE=4 hidden indices x 4 streams (one warp per row).
// Weight row read once per (stream,h) for all M tokens.
// ---------------------------------------------------------------------------
template<int M_T>
__global__ void __launch_bounds__(UP_THREADS) hc_up_gate_mix_kernel(
    const __mt_bfloat16* __restrict__ lora_in,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input)
{
    __shared__ __mt_bfloat16 s_lora[M_T][LORA_N];
    __shared__ float s_contrib[M_T][UP_H_TILE][HC_N];
    const int tid = threadIdx.x;
    {
        int i = tid;
        while (i < M_T * LORA_N) {
            s_lora[i >> 8][i & 255] = lora_in[i];
            i += UP_THREADS;
        }
    }
    __syncthreads();
    const int g = tid >> 5;
    const int lane = tid & 31;
    const int h_local = g & (UP_H_TILE - 1);
    const int stream = g >> 2;
    const int h = blockIdx.x * UP_H_TILE + h_local;
    const int out_idx = stream * HIDDEN_N + h;
    const int k0 = lane * 8;
    uint4 wv = *reinterpret_cast<const uint4*>(
        up_weight + (int64_t)out_idx * LORA_N + k0);
    float wf[8];
    unpack_u4(wv, wf);
    #pragma unroll
    for (int m = 0; m < M_T; ++m) {
        float a = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q)
            a = fmaf(wf[q], bf2f(s_lora[m][k0 + q]), a);
        float dot = warp_sum32(a);
        if (lane == 0) {
            float gate = bf2f(f2bf(dot));
            float sig = 1.0f / (1.0f + expf(-gate));
            float xv = bf2f(xn[(int64_t)m * HYPER_D + out_idx]);
            s_contrib[m][h_local][stream] = sig * xv;
        }
    }
    __syncthreads();
    if (tid < UP_H_TILE) {
        int hh = blockIdx.x * UP_H_TILE + tid;
        #pragma unroll
        for (int m = 0; m < M_T; ++m) {
            float sum = s_contrib[m][tid][0] + s_contrib[m][tid][1]
                      + s_contrib[m][tid][2] + s_contrib[m][tid][3];
            block_input[(int64_t)m * HIDDEN_N + hh] = f2bf(sum * 0.25f);
        }
    }
}

// ---------------------------------------------------------------------------
// Extern C launches
// ---------------------------------------------------------------------------
extern "C" int hc_combine_norm_launch(
    const void* residual, const void* block_output, const void* inject_in,
    const void* norm_weight, void* hidden_out, void* xn_out,
    int M, int is_mix, float eps, void* stream_ptr)
{
    if (M < 0 || M > MAX_M) return -30;
    if (M == 0) return 0;
    if (residual == nullptr || norm_weight == nullptr || xn_out == nullptr) return -31;
    if (!is_mix && block_output == nullptr) return -32;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(HC_N, M);
    hc_combine_norm_kernel<<<grid, CN_THREADS, 0, st>>>(
        (const __mt_bfloat16*)residual,
        (const __mt_bfloat16*)block_output,
        (const __mt_bfloat16*)inject_in,
        (const __mt_bfloat16*)norm_weight,
        (__mt_bfloat16*)hidden_out,
        (__mt_bfloat16*)xn_out,
        M, is_mix, eps);
    return (int)musaGetLastError();
}

extern "C" int hc_down_silu_launch(
    const void* xn, const void* down_weight, void* lora_out, void* inject_out,
    int M, int n_down_rows, int use_combine_out, void* stream_ptr)
{
    if (M <= 0 || M > MAX_M) return (M == 0) ? 0 : -40;
    if (xn == nullptr || down_weight == nullptr || lora_out == nullptr) return -41;
    if (use_combine_out && inject_out == nullptr) return -42;
    if (n_down_rows < LORA_N) return -43;
    musaStream_t st = (musaStream_t)stream_ptr;
    void* io = inject_out;
    #define LAUNCH_DS(MT) hc_down_silu_kernel<MT><<<n_down_rows, DS_THREADS, 0, st>>>( \
        (const __mt_bfloat16*)xn, (const __mt_bfloat16*)down_weight, \
        (__mt_bfloat16*)lora_out, (__mt_bfloat16*)io, n_down_rows, use_combine_out)
    switch (M) {
        case 1: LAUNCH_DS(1); break;
        case 2: LAUNCH_DS(2); break;
        case 3: LAUNCH_DS(3); break;
        case 4: LAUNCH_DS(4); break;
        case 5: LAUNCH_DS(5); break;
        case 6: LAUNCH_DS(6); break;
        case 7: LAUNCH_DS(7); break;
        case 8: LAUNCH_DS(8); break;
        default: return -44;
    }
    #undef LAUNCH_DS
    return (int)musaGetLastError();
}

extern "C" int hc_up_gate_mix_launch_v2(
    const void* lora_in, const void* up_weight, const void* xn,
    void* block_input, int M, void* stream_ptr)
{
    if (M <= 0 || M > MAX_M) return (M == 0) ? 0 : -50;
    if (lora_in == nullptr || up_weight == nullptr || xn == nullptr
        || block_input == nullptr) return -51;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(HIDDEN_N / UP_H_TILE);
    #define LAUNCH_UP(MT) hc_up_gate_mix_kernel<MT><<<grid, UP_THREADS, 0, st>>>( \
        (const __mt_bfloat16*)lora_in, (const __mt_bfloat16*)up_weight, \
        (const __mt_bfloat16*)xn, (__mt_bfloat16*)block_input)
    switch (M) {
        case 1: LAUNCH_UP(1); break;
        case 2: LAUNCH_UP(2); break;
        case 3: LAUNCH_UP(3); break;
        case 4: LAUNCH_UP(4); break;
        case 5: LAUNCH_UP(5); break;
        case 6: LAUNCH_UP(6); break;
        case 7: LAUNCH_UP(7); break;
        case 8: LAUNCH_UP(8); break;
        default: return -52;
    }
    #undef LAUNCH_UP
    return (int)musaGetLastError();
}

extern "C" int hc_fused_site_launch_v2(
    const void* residual, const void* block_output, const void* inject_in,
    const void* norm_weight, const void* down_weight, const void* up_weight,
    void* hidden_out, void* xn_out, void* lora_out, void* inject_out,
    void* block_input, int M, int is_mix, int use_combine_out,
    int n_down_rows, float eps, void* stream_ptr)
{
    int rc = hc_combine_norm_launch(residual, block_output, inject_in, norm_weight,
                                    hidden_out, xn_out, M, is_mix, eps, stream_ptr);
    if (rc != 0) return rc;
    rc = hc_down_silu_launch(xn_out, down_weight, lora_out, inject_out,
                             M, n_down_rows, use_combine_out, stream_ptr);
    if (rc != 0) return rc;
    return hc_up_gate_mix_launch_v2(lora_out, up_weight, xn_out, block_input,
                                    M, stream_ptr);
}
