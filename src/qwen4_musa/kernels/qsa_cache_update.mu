// draft prenorm: Native MUSA kernel replacing WMMA dynamic QSA indexer/J1 Triton
// `_qsa_cache_update_kernel` (QSA raw/compressed side-cache update).
// Bit-exact vs Triton for compress_ratio=4, head_dim=128, rotary_half=32,
// bf16 caches/cos-sin, GemmaRMSNorm(k_weight)+1.
// NOTE: MUSA S4000 warp_size=128; this 32-thread/row scalar-lane layout is
// bit-exact and graph-safe but SLOWER than the Triton kernel on S4000
// (~0.052ms vs ~0.019ms amortized per layer at M=192), so it is NOT wired in.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float bf2f(__mt_bfloat16 v) {
    return __bfloat162float(v);
}
__device__ __forceinline__ __mt_bfloat16 f2bf(float v) {
    return __float2bfloat16(v);
}

template <int RAW_PAGE_T, int COMP_PAGE_T>
__global__ void __launch_bounds__(32) qsa_cache_update_kernel(
    const __mt_bfloat16* __restrict__ raw_keys,
    __mt_bfloat16* __restrict__ raw_cache,
    __mt_bfloat16* __restrict__ comp_cache,
    const int64_t* __restrict__ raw_slot_ptr,
    const int64_t* __restrict__ comp_slot_ptr,
    const int64_t* __restrict__ logical_pos_ptr,
    const void* __restrict__ token_to_req_ptr,
    const void* __restrict__ query_start_loc_ptr,
    const int32_t* __restrict__ raw_bt_ptr,
    const __mt_bfloat16* __restrict__ cos_sin_cache_ptr,
    const void* __restrict__ k_weight_ptr,
    int64_t stride_raw_keys_row,
    int64_t stride_raw_block,
    int64_t stride_raw_token,
    int64_t stride_comp_block,
    int64_t stride_comp_token,
    int64_t stride_raw_bt_req,
    int64_t stride_pos,
    int64_t stride_t2r,
    int64_t stride_qsl,
    int64_t stride_raw_slot,
    int64_t stride_comp_slot,
    int64_t stride_cos_row,
    int raw_page_size,
    int comp_page_size,
    int num_raw_blocks,
    int num_comp_blocks,
    int num_reqs,
    float eps,
    int num_rows,
    int t2r_is_i64,
    int qsl_is_i64,
    int kw_is_f32)
{
    const int row = blockIdx.x;
    const int64_t row_i64 = (int64_t)row;
    const int lane = threadIdx.x;  // 0..31 == r32 column
    const int raw_page = (RAW_PAGE_T > 0) ? RAW_PAGE_T : raw_page_size;
    const int comp_page = (COMP_PAGE_T > 0) ? COMP_PAGE_T : comp_page_size;

    const int32_t pos = (int32_t)logical_pos_ptr[row_i64 * stride_pos];

    // raw key ring store
    const int64_t raw_slot = raw_slot_ptr[row_i64 * stride_raw_slot];
    if (raw_slot >= 0 && raw_slot < (int64_t)num_raw_blocks * raw_page) {
        const int64_t rblk = raw_slot / raw_page;
        const int64_t rtok = raw_slot - rblk * raw_page;
        __mt_bfloat16* dst = raw_cache + rblk * stride_raw_block + rtok * stride_raw_token;
        const __mt_bfloat16* src = raw_keys + row_i64 * stride_raw_keys_row;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int d = s * 32 + lane;
            dst[d] = src[d];
        }
    }

    // compressed group key update
    const int64_t comp_slot = comp_slot_ptr[row_i64 * stride_comp_slot];
    if (comp_slot >= 0 && comp_slot < (int64_t)num_comp_blocks * comp_page) {
        int32_t request;
        if (t2r_is_i64) {
            request = (int32_t)((const int64_t*)token_to_req_ptr)[row_i64 * stride_t2r];
        } else {
            request = ((const int32_t*)token_to_req_ptr)[row_i64 * stride_t2r];
        }
        const bool valid_req = (request >= 0) && (request < num_reqs);
        const int64_t req_i64 = (int64_t)(request > 0 ? request : 0);
        int32_t q_start = 0, query_end = 0;
        if (valid_req) {
            if (qsl_is_i64) {
                const int64_t* qsl = (const int64_t*)query_start_loc_ptr;
                q_start = (int32_t)qsl[req_i64 * stride_qsl];
                query_end = (int32_t)qsl[(req_i64 + 1) * stride_qsl];
            } else {
                const int32_t* qsl = (const int32_t*)query_start_loc_ptr;
                q_start = qsl[req_i64 * stride_qsl];
                query_end = qsl[(req_i64 + 1) * stride_qsl];
            }
        }
        const int32_t chunk_start = pos - (row - q_start);
        int32_t raw_bt = -1;
        if (valid_req) raw_bt = raw_bt_ptr[req_i64 * stride_raw_bt_req];
        const bool raw_bt_ok = valid_req && (raw_bt >= 0) && (raw_bt < num_raw_blocks);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int32_t position = pos - (4 - 1 - g);
            const bool use_raw = position >= chunk_start;
            const int32_t raw_row = q_start + position - chunk_start;
            const bool raw_row_ok = (raw_row >= q_start) && (raw_row < query_end) &&
                                    (raw_row < num_rows);
            const bool raw_load = use_raw && raw_row_ok && valid_req;
            // Match Triton signed division (trunc toward zero) for negative positions.
            const int32_t cache_pos = position - (position / raw_page) * raw_page;
            const bool cache_load = (!use_raw) && raw_bt_ok;

            const __mt_bfloat16* src_raw = raw_keys + (int64_t)raw_row * stride_raw_keys_row;
            const __mt_bfloat16* src_cache =
                raw_cache + (int64_t)raw_bt * stride_raw_block +
                (int64_t)cache_pos * stride_raw_token;

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (use_raw) {
                if (raw_load) {
                    v0 = bf2f(src_raw[0 * 32 + lane]);
                    v1 = bf2f(src_raw[1 * 32 + lane]);
                    v2 = bf2f(src_raw[2 * 32 + lane]);
                    v3 = bf2f(src_raw[3 * 32 + lane]);
                }
            } else {
                if (cache_load) {
                    v0 = bf2f(src_cache[0 * 32 + lane]);
                    v1 = bf2f(src_cache[1 * 32 + lane]);
                    v2 = bf2f(src_cache[2 * 32 + lane]);
                    v3 = bf2f(src_cache[3 * 32 + lane]);
                }
            }
            acc0 = __fadd_rn(acc0, v0);
            acc1 = __fadd_rn(acc1, v1);
            acc2 = __fadd_rn(acc2, v2);
            acc3 = __fadd_rn(acc3, v3);
        }

        float p0 = bf2f(f2bf(__fmul_rn(acc0, 0.25f)));
        float p1 = bf2f(f2bf(__fmul_rn(acc1, 0.25f)));
        float p2 = bf2f(f2bf(__fmul_rn(acc2, 0.25f)));
        float p3 = bf2f(f2bf(__fmul_rn(acc3, 0.25f)));

        float sq = __fmul_rn(p0, p0);
        sq = __fadd_rn(sq, __fmul_rn(p1, p1));
        sq = __fadd_rn(sq, __fmul_rn(p2, p2));
        sq = __fadd_rn(sq, __fmul_rn(p3, p3));
        sq += __shfl_xor_sync(0xffffffffu, sq, 16, 32);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8, 32);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4, 32);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2, 32);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1, 32);
        const float inv_rms = rsqrtf(__fadd_rn(sq / 128.0f, eps));

        float w0, w1, w2, w3;
        if (kw_is_f32) {
            const float* kw = (const float*)k_weight_ptr;
            w0 = __fadd_rn(kw[0 * 32 + lane], 1.0f);
            w1 = __fadd_rn(kw[1 * 32 + lane], 1.0f);
            w2 = __fadd_rn(kw[2 * 32 + lane], 1.0f);
            w3 = __fadd_rn(kw[3 * 32 + lane], 1.0f);
        } else {
            const __mt_bfloat16* kw = (const __mt_bfloat16*)k_weight_ptr;
            w0 = __fadd_rn(bf2f(kw[0 * 32 + lane]), 1.0f);
            w1 = __fadd_rn(bf2f(kw[1 * 32 + lane]), 1.0f);
            w2 = __fadd_rn(bf2f(kw[2 * 32 + lane]), 1.0f);
            w3 = __fadd_rn(bf2f(kw[3 * 32 + lane]), 1.0f);
        }
        __mt_bfloat16 b0 = f2bf(__fmul_rn(__fmul_rn(p0, inv_rms), w0));
        __mt_bfloat16 b1 = f2bf(__fmul_rn(__fmul_rn(p1, inv_rms), w1));
        __mt_bfloat16 b2 = f2bf(__fmul_rn(__fmul_rn(p2, inv_rms), w2));
        __mt_bfloat16 b3 = f2bf(__fmul_rn(__fmul_rn(p3, inv_rms), w3));
        const float y0 = bf2f(b0);
        const float y1 = bf2f(b1);

        const int32_t first_pos = pos - 3;
        float cs = 1.0f, sn = 0.0f;
        if (first_pos >= 0) {
            const int64_t cbase = (int64_t)first_pos * stride_cos_row;
            cs = bf2f(cos_sin_cache_ptr[cbase + lane]);
            sn = bf2f(cos_sin_cache_ptr[cbase + 32 + lane]);
        }
        __mt_bfloat16 o0 = f2bf(__fsub_rn(__fmul_rn(y0, cs), __fmul_rn(y1, sn)));
        __mt_bfloat16 o1 = f2bf(__fadd_rn(__fmul_rn(y0, sn), __fmul_rn(y1, cs)));

        const int64_t cblk = comp_slot / comp_page;
        const int64_t ctok = comp_slot - cblk * comp_page;
        __mt_bfloat16* dst =
            comp_cache + cblk * stride_comp_block + ctok * stride_comp_token;
        dst[0 * 32 + lane] = o0;
        dst[1 * 32 + lane] = o1;
        dst[2 * 32 + lane] = b2;
        dst[3 * 32 + lane] = b3;
    }
}

extern "C" int qsa_cache_update_j3_launch(
    const void* raw_keys,
    void* raw_cache,
    void* comp_cache,
    const void* raw_slot,
    const void* comp_slot,
    const void* logical_pos,
    const void* token_to_req,
    const void* query_start_loc,
    const void* raw_bt,
    const void* cos_sin_cache,
    const void* k_weight,
    int64_t stride_raw_keys_row,
    int64_t stride_raw_block,
    int64_t stride_raw_token,
    int64_t stride_comp_block,
    int64_t stride_comp_token,
    int64_t stride_raw_bt_req,
    int64_t stride_pos,
    int64_t stride_t2r,
    int64_t stride_qsl,
    int64_t stride_raw_slot,
    int64_t stride_comp_slot,
    int64_t stride_cos_row,
    int raw_page,
    int comp_page,
    int num_raw_blocks,
    int num_comp_blocks,
    int num_reqs,
    float eps,
    int num_rows,
    int t2r_is_i64,
    int qsl_is_i64,
    int kw_is_f32,
    void* stream)
{
    if (num_rows <= 0) return 0;
    musaStream_t s = (musaStream_t)stream;
    dim3 grid(num_rows);
    #define RUN(RP, CP) { \
        qsa_cache_update_kernel<RP, CP><<<grid, 32, 0, s>>>( \
            (const __mt_bfloat16*)raw_keys, (__mt_bfloat16*)raw_cache, \
            (__mt_bfloat16*)comp_cache, (const int64_t*)raw_slot, \
            (const int64_t*)comp_slot, (const int64_t*)logical_pos, \
            token_to_req, query_start_loc, (const int32_t*)raw_bt, \
            (const __mt_bfloat16*)cos_sin_cache, k_weight, \
            stride_raw_keys_row, stride_raw_block, stride_raw_token, \
            stride_comp_block, stride_comp_token, stride_raw_bt_req, \
            stride_pos, stride_t2r, stride_qsl, stride_raw_slot, \
            stride_comp_slot, stride_cos_row, raw_page, comp_page, \
            num_raw_blocks, num_comp_blocks, num_reqs, eps, num_rows, \
            t2r_is_i64, qsl_is_i64, kw_is_f32); \
        return (int)musaGetLastError(); }
    #define TRY_CP(CP) if (comp_page == CP && raw_page == 8) RUN(8, CP)
    TRY_CP(144)
    TRY_CP(288)
    TRY_CP(544)
    TRY_CP(576)
    TRY_CP(136)
    if (raw_page == 8 && comp_page > 0) RUN(8, 0)
    if (raw_page > 0 && comp_page > 0) RUN(0, 0)
    #undef TRY_CP
    #undef RUN
    return -1001;
}
