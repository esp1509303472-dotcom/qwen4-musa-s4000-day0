// shared-expert: fused router-gate + shared-expert BF16 small kernels (MUSA).
//
// Layout contract for post_gemm_kernel:
//   fused_out: bf16 [M, fused_stride], where columns are
//       [0, router_n)                        router gate logits
//       [router_n, router_n + inter_n)       shared gate_proj (local TP shard)
//       [router_n + inter_n, router_n + 2*inter_n) shared up_proj (local shard)
//       [router_n + 2*inter_n]               shared_expert_gate logit
//       remaining columns ignored padding
//   router_out: bf16 [M, router_n] contiguous
//   act_out:    bf16 [M, inter_n]  contiguous (SwiGLU output)
//   gate_out:   bf16 [M]           contiguous
//
// Numerics match vLLM's native BF16 path on MUSA:
//   F.linear bf16 outputs are bit-identical for row slices vs separate calls.
//   SiluAndMul (forward_native) == F.silu(g) * u where
//     F.silu(g) on bf16 == bf16(g * bf16(sigmoid_fp32(g)))
//   shared_out = bf16(bf16(sigmoid_fp32(gate)) * down_out)
//   result     = bf16(routed_out + shared_out)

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

__global__ void post_gemm_kernel(
    const uint16_t* __restrict__ fused,
    uint16_t* __restrict__ router_out,
    uint16_t* __restrict__ act_out,
    uint16_t* __restrict__ gate_out,
    int M, int router_n, int inter_n, int stride,
    int rvecs, int ivecs)
{
#ifdef MUSA_BARRIER_ALIGN
    // Keep adjacent kernels in the mp_22 barrier scheduling class (~19 us/switch).
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
    int row = (int)blockIdx.x;
    if (row >= M) return;
    int tid = (int)threadIdx.x;
    const uint16_t* rowp = fused + (size_t)row * (size_t)stride;

    if (tid < rvecs) {
        int col = tid * 8;
        uint4 v = *reinterpret_cast<const uint4*>(rowp + col);
        *reinterpret_cast<uint4*>(router_out + (size_t)row * (size_t)router_n + col) = v;
    } else if (tid < rvecs + ivecs) {
        int c = (tid - rvecs) * 8;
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
    } else if (tid == rvecs + ivecs) {
        gate_out[row] = rowp[router_n + 2 * inter_n];
    }
}

__device__ __forceinline__ uint16_t epi_one(uint16_t rb, uint16_t db, float s) {
    float dv = bf2f_bits(db);
    uint16_t tb = f2bf_bits(s * dv);
    float outv = bf2f_bits(rb) + bf2f_bits(tb);
    return f2bf_bits(outv);
}
__device__ __forceinline__ uint32_t epi_pair(uint32_t rp, uint32_t dp, float s) {
    return pack2(epi_one((uint16_t)(rp & 0xFFFFu), (uint16_t)(dp & 0xFFFFu), s),
                 epi_one((uint16_t)(rp >> 16), (uint16_t)(dp >> 16), s));
}

__global__ void epilogue_kernel(
    uint16_t* __restrict__ routed,
    const uint16_t* __restrict__ shared_down,
    const uint16_t* __restrict__ gate,
    int M, int H, int hvecs)
{
    int row = (int)blockIdx.x;
    if (row >= M) return;
    __shared__ float s_val;
    if (threadIdx.x == 0) {
        float gf = bf2f_bits(gate[row]);
        float sig = 1.0f / (1.0f + expf(-gf));
        uint16_t sb = f2bf_bits(sig);
        s_val = bf2f_bits(sb);
    }
    __syncthreads();
    float s = s_val;
    size_t base = (size_t)row * (size_t)H;
    for (int v = (int)threadIdx.x; v < hvecs; v += (int)blockDim.x) {
        size_t off = base + (size_t)v * 8;
        uint4 rv = *reinterpret_cast<uint4*>(routed + off);
        uint4 dv = *reinterpret_cast<const uint4*>(shared_down + off);
        uint4 ov;
        ov.x = epi_pair(rv.x, dv.x, s);
        ov.y = epi_pair(rv.y, dv.y, s);
        ov.z = epi_pair(rv.z, dv.z, s);
        ov.w = epi_pair(rv.w, dv.w, s);
        *reinterpret_cast<uint4*>(routed + off) = ov;
    }
}

extern "C" int qwen4_track_i_post_gemm_launch(
    const void* fused,
    void* router_out,
    void* act_out,
    void* gate_out,
    int M, int router_n, int inter_n, int stride,
    void* stream_ptr)
{
    if (M < 0) return -10;
    if (M == 0) return 0;
    if (!fused || !router_out || !act_out || !gate_out) return -11;
    if (router_n <= 0 || inter_n <= 0 || stride <= 0) return -12;
    if ((router_n & 7) || (inter_n & 7) || (stride & 7)) return -13;
    if (stride < router_n + 2 * inter_n + 1) return -14;
    int rvecs = router_n >> 3;
    int ivecs = inter_n >> 3;
    int threads = rvecs + ivecs + 1;
    if (threads > 1024) return -15;
    int block = (threads + 31) & ~31;
    musaStream_t stream = (musaStream_t)stream_ptr;
    post_gemm_kernel<<<M, block, 0, stream>>>(
        (const uint16_t*)fused,
        (uint16_t*)router_out,
        (uint16_t*)act_out,
        (uint16_t*)gate_out,
        M, router_n, inter_n, stride, rvecs, ivecs);
    return (int)musaGetLastError();
}

extern "C" int qwen4_track_i_epilogue_launch(
    void* routed,
    const void* shared_down,
    const void* gate,
    int M, int H,
    void* stream_ptr)
{
    if (M < 0) return -20;
    if (M == 0) return 0;
    if (!routed || !shared_down || !gate) return -21;
    if (H <= 0 || (H & 7)) return -22;
    int hvecs = H >> 3;
    int block = hvecs < 256 ? hvecs : 256;
    if (block < 32) block = 32;
    block = (block + 31) & ~31;
    musaStream_t stream = (musaStream_t)stream_ptr;
    epilogue_kernel<<<M, block, 0, stream>>>(
        (uint16_t*)routed,
        (const uint16_t*)shared_down,
        (const uint16_t*)gate,
        M, H, hvecs);
    return (int)musaGetLastError();
}

extern "C" int qwen4_track_i_small_abi(void) { return 1; }
