// WMMA dynamic QSA indexer: extended fast top-k WMMA paged scoring.
// Adds QLEN 1..4, compressed page sizes 136/288/544/576, and optional
// GPU-side short-row skip (logical_pos < SHORT_SEQ) for J1-compatible
// GPU-dynamic graphs. Default path (short_pos=null, SHORT_SEQ=0) is identical
// to fast top-k score_qsa_wmma.mu with NG=2, TILES=1 (256 threads).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;

template<int QLEN, int PAGE, int NG, int TILES, int SHORT_SEQ>
__global__ void __launch_bounds__(NG * 128) qsa_score_wmma_j3_kernel(
    const __mt_bfloat16* __restrict__ q,
    const __mt_bfloat16* __restrict__ k_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ visible,
    const int64_t* __restrict__ short_pos,
    float* __restrict__ logits,
    int stride_blk, int stride_tok, int stride_bt, int stride_logits)
{
    constexpr int HD = 128;
    constexpr int NQ = 16;
    constexpr int BN = 16 * NG * TILES;
    constexpr int TH = NG * 128;
    const int page = blockIdx.x;
    const int req = blockIdx.y;
    if (SHORT_SEQ > 0) {
        int64_t max_pos = -1;
        #pragma unroll
        for (int t = 0; t < QLEN; ++t) {
            int64_t p = short_pos[(int64_t)(req * QLEN + t)];
            if (p > max_pos) max_pos = p;
        }
        if (max_pos < (int64_t)SHORT_SEQ) return;
    }
    int vis_t[QLEN];
    int max_vis = 0;
    #pragma unroll
    for (int t = 0; t < QLEN; ++t) {
        int v = visible[req * QLEN + t];
        vis_t[t] = v;
        if (v > max_vis) max_vis = v;
    }
    int base_col = page * PAGE;
    if (base_col >= max_vis) return;
    int phys = block_table[(int64_t)req * stride_bt + page];
    if (phys < 0) return;

    __shared__ __mt_bfloat16 sQ[NQ][HD];
    __shared__ __mt_bfloat16 sK[BN][HD];
    __shared__ float sC[NG][TILES][16][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 7;
    const int lane = tid & 127;
    for (int idx = tid; idx < NQ * HD; idx += TH) {
        int r = idx / HD, d = idx % HD;
        int t = r / 4, h = r % 4;
        __mt_bfloat16 v = __float2bfloat16(0.0f);
        if (t < QLEN) v = q[((int64_t)(req * QLEN + t) * 4 + h) * HD + d];
        sQ[r][d] = v;
    }
    __syncthreads();
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a[TILES];
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b;
    fragment<accumulator, 16, 16, 16, float> c[TILES];
    const __mt_bfloat16* kbase = k_cache + (int64_t)phys * stride_blk;
    int n_iters = (PAGE + BN - 1) / BN;
    for (int it = 0; it < n_iters; ++it) {
        int c0 = it * BN;
        int col0 = base_col + c0;
        if (col0 >= max_vis) break;
        for (int base = tid; base < (BN * HD) / 8; base += TH) {
            int linear = base * 8;
            int r = linear / HD, d = linear % HD;
            int cl = c0 + r;
            int col = base_col + cl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (cl < PAGE && col < max_vis)
                v = *reinterpret_cast<const uint4*>(kbase + (int64_t)cl * stride_tok + d);
            *reinterpret_cast<uint4*>(&sK[r][d]) = v;
        }
        __syncthreads();
        if (lane < 32 && warp < NG) {
            #pragma unroll
            for (int qq = 0; qq < TILES; ++qq) fill_fragment(c[qq], 0.0f);
            int r0 = warp * 16 * TILES;
            #pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                load_matrix_sync(b, &sQ[0][kk], HD);
                #pragma unroll
                for (int qq = 0; qq < TILES; ++qq) {
                    load_matrix_sync(a[qq], &sK[r0 + qq * 16][kk], HD);
                    mma_sync(c[qq], a[qq], b, c[qq]);
                }
            }
            #pragma unroll
            for (int qq = 0; qq < TILES; ++qq)
                store_matrix_sync(&sC[warp][qq][0][0], c[qq], 16, mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < QLEN * BN; idx += TH) {
            int t = idx / BN, kk = idx % BN;
            int tile = kk >> 4, rr = kk & 15;
            int wg = tile / TILES, qq = tile % TILES;
            int col = base_col + c0 + kk;
            if (c0 + kk >= PAGE || col >= vis_t[t]) continue;
            float d0 = sC[wg][qq][rr][t * 4 + 0]; if (d0 < 0.f) d0 = 0.f;
            float d1 = sC[wg][qq][rr][t * 4 + 1]; if (d1 < 0.f) d1 = 0.f;
            float d2 = sC[wg][qq][rr][t * 4 + 2]; if (d2 < 0.f) d2 = 0.f;
            float d3 = sC[wg][qq][rr][t * 4 + 3]; if (d3 < 0.f) d3 = 0.f;
            logits[(int64_t)(req * QLEN + t) * stride_logits + col] = (d0 + d1) + (d2 + d3);
        }
        __syncthreads();
    }
}

extern "C" int qsa_score_wmma_j3_launch(
    int qlen, int page, int num_reqs, int table_width, int tpb, int th,
    const void* q, const void* k_cache, const void* block_table,
    const void* visible, const void* short_pos, int short_seq,
    void* logits,
    int stride_blk, int stride_tok, int stride_bt, int stride_logits,
    int columns, void* stream)
{
    (void)tpb; (void)th; (void)columns;
    musaStream_t s = (musaStream_t)stream;
    dim3 grid(table_width, num_reqs);
    #define RUN(Q,P,SS) { \
        qsa_score_wmma_j3_kernel<Q,P,2,1,SS><<<grid,256,0,s>>>( \
            (const __mt_bfloat16*)q, (const __mt_bfloat16*)k_cache, \
            (const int32_t*)block_table, (const int32_t*)visible, \
            (const int64_t*)short_pos, (float*)logits, \
            stride_blk, stride_tok, stride_bt, stride_logits); \
        return (int)musaGetLastError(); }
    #define LP(Q,P) \
        if (qlen==(Q) && page==(P)) { \
            if (short_seq == 2048) RUN(Q,P,2048) \
            else RUN(Q,P,0) \
        }
    #define LQ(Q) LP(Q,72) LP(Q,136) LP(Q,144) LP(Q,288) LP(Q,544) LP(Q,576)
    LQ(1) LQ(2) LQ(3) LQ(4)
    #undef LQ
    #undef LP
    #undef RUN
    return -1001;
}
