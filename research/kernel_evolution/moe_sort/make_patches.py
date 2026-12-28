import io, os
ROOT="/workspace/qwen4_moe_plugin"
OUT="/workspace/qwen4_moe_plugin/wave6_moe_sort"

# ---------- qwen4_fast_moe ----------
src=open(f"{ROOT}/track_a_fast_moe/qwen4_fast_moe.mu").read()

old_scan = """    int padded = 0;
    if (tid < E) {
        int c = counts[tid];
        padded = ((c + BLOCK_M - 1) / BLOCK_M) * BLOCK_M;
        scan[tid] = padded;
    } else {
        scan[tid] = 0;
    }
    __syncthreads();
    #pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    int total = scan[255];
    int start = (tid < E) ? (scan[tid] - padded) : 0;
"""
new_scan = """    // Wave6: warp-shuffle inclusive prefix scan (replaces 16-barrier Hillis-Steele).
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
"""
assert old_scan in src
src=src.replace(old_scan,new_scan,1)
# scan shared array now unused; remove to save 1KB smem? keep declaration harmless. Remove.
src=src.replace("    __shared__ int scan[256];\n","",1)

old_red = """__global__ void __launch_bounds__(RED_THREADS) reduce_kernel(
    const __mt_bfloat16* __restrict__ y_buf,
    __mt_bfloat16* __restrict__ out,
    int M, int topk, int H)
{
    int m = blockIdx.x;
    int h0 = blockIdx.y * 512 + threadIdx.x * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const __mt_bfloat16* base = y_buf + (int64_t)(m * topk) * H + h0;
    for (int k = 0; k < topk; ++k) {
        float b0, b1, b2, b3;
        load4_bf16(base + (int64_t)k * H, b0, b1, b2, b3);
        a0 += b0; a1 += b1; a2 += b2; a3 += b3;
    }
    __mt_bfloat16* dst = out + (int64_t)m * H + h0;
    dst[0] = f2bf(a0); dst[1] = f2bf(a1); dst[2] = f2bf(a2); dst[3] = f2bf(a3);
}
"""
new_red = """__device__ __forceinline__ uint16_t bf_bits(float f) {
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
"""
assert old_red in src
src=src.replace(old_red,new_red,1)

old_dbg="""    } else {
        dim3 gr(M, H / 512);
        reduce_kernel<<<gr, RED_THREADS, 0, stream>>>(
            (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);
    }"""
new_dbg="""    } else {
        reduce_kernel<<<M, 256, 0, stream>>>(
            (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);
    }"""
assert old_dbg in src
src=src.replace(old_dbg,new_dbg,1)

old_launch="""    dim3 gr(M, H / 512);
    reduce_kernel<<<gr, RED_THREADS, 0, stream>>>(
        (const __mt_bfloat16*)ws_y, (__mt_bfloat16*)out, M, topk, H);

    return (int)musaGetLastError();
}"""
new_launch="""    reduce_kernel<<<M, 256, 0, stream>>>(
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
}"""
assert old_launch in src
src=src.replace(old_launch,new_launch,1)
open(f"{OUT}/qwen4_fast_moe_wave6.mu","w").write(src)

# ---------- router fusion ----------
r=open(f"{ROOT}/track_w_router_fusion/router_fusion_kernels.mu").read()
old="""    int M, int router_n, int inter_n, int stride, int k, int renormalize)
{
    const int lane = (int)threadIdx.x;          // 0..31 within 32-lane subgroup"""
new="""    int M, int router_n, int inter_n, int stride, int k, int renormalize)
{
    // Wave6: tiny static SMEM + barrier class marker (placed before any early return).
    __shared__ volatile int _cls_smem;
    if (threadIdx.x == 0 && threadIdx.y == 0) _cls_smem = 0;
    __syncthreads();
    const int lane = (int)threadIdx.x;          // 0..31 within 32-lane subgroup"""
assert old in r
r=r.replace(old,new,1)
open(f"{OUT}/router_fusion_wave6.mu","w").write(r)

# ---------- fused small ----------
f=open(f"{ROOT}/track_i_shared_expert_1d/fused_small_kernels.mu").read()
old="""    int M, int router_n, int inter_n, int stride,
    int rvecs, int ivecs)
{
    int row = (int)blockIdx.x;"""
new="""    int M, int router_n, int inter_n, int stride,
    int rvecs, int ivecs)
{
    // Wave6: tiny static SMEM + barrier class marker (matches epilogue/MoE kernels).
    __shared__ volatile int _cls_smem;
    if (threadIdx.x == 0) _cls_smem = 0;
    __syncthreads();
    int row = (int)blockIdx.x;"""
assert old in f
f=f.replace(old,new,1)
open(f"{OUT}/fused_small_wave6.mu","w").write(f)
print("patched OK")
