// fast top-k: multi-warpgroup WMMA paged scoring.
// NG MUSA warps per block (128 threads/warp); each warp's first 32 lanes
// executes one 16x16x16 WMMA tile per iteration. All threads cooperatively
// stage NG*16 keys. Grid = (table_width, num_reqs).
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;

template<int QLEN, int PAGE, int NG, int TILES>
__global__ void __launch_bounds__(NG * 128) qsa_score_wmma_ng_kernel(
    const __mt_bfloat16* __restrict__ q,
    const __mt_bfloat16* __restrict__ k_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ visible,
    float* __restrict__ logits,
    int stride_blk, int stride_tok, int stride_bt, int stride_logits)
{
    constexpr int HD = 128;
    constexpr int NQ = 16;
    constexpr int BN = 16 * NG * TILES;
    constexpr int TH = NG * 128;
    const int page = blockIdx.x;
    const int req = blockIdx.y;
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
    const int warp = tid >> 7;          // 0..NG-1 (128-thread warps)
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
            for (int q = 0; q < TILES; ++q) fill_fragment(c[q], 0.0f);
            int r0 = warp * 16 * TILES;
            #pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                load_matrix_sync(b, &sQ[0][kk], HD);
                #pragma unroll
                for (int q = 0; q < TILES; ++q) {
                    load_matrix_sync(a[q], &sK[r0 + q * 16][kk], HD);
                    mma_sync(c[q], a[q], b, c[q]);
                }
            }
            #pragma unroll
            for (int q = 0; q < TILES; ++q)
                store_matrix_sync(&sC[warp][q][0][0], c[q], 16, mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < QLEN * BN; idx += TH) {
            int t = idx / BN, kk = idx % BN;
            int tile = kk >> 4, rr = kk & 15;
            int wg = tile / TILES, q = tile % TILES;
            int col = base_col + c0 + kk;
            if (c0 + kk >= PAGE || col >= vis_t[t]) continue;
            float d0 = sC[wg][q][rr][t * 4 + 0]; if (d0 < 0.f) d0 = 0.f;
            float d1 = sC[wg][q][rr][t * 4 + 1]; if (d1 < 0.f) d1 = 0.f;
            float d2 = sC[wg][q][rr][t * 4 + 2]; if (d2 < 0.f) d2 = 0.f;
            float d3 = sC[wg][q][rr][t * 4 + 3]; if (d3 < 0.f) d3 = 0.f;
            logits[(int64_t)(req * QLEN + t) * stride_logits + col] = (d0 + d1) + (d2 + d3);
        }
        __syncthreads();
    }
}

extern "C" int qsa_score_wmma_launch(
    int qlen, int page, int num_reqs, int table_width, int tpb, int th,
    const void* q, const void* k_cache, const void* block_table,
    const void* visible, void* logits,
    int stride_blk, int stride_tok, int stride_bt, int stride_logits,
    int columns, void* stream)
{
    musaStream_t s = (musaStream_t)stream;
    dim3 grid(table_width, num_reqs);
    #define RUN(Q,P,NG,T) { \
        qsa_score_wmma_ng_kernel<Q,P,NG,T><<<grid,NG*128,0,s>>>( \
            (const __mt_bfloat16*)q, (const __mt_bfloat16*)k_cache, \
            (const int32_t*)block_table, (const int32_t*)visible, \
            (float*)logits, stride_blk, stride_tok, stride_bt, stride_logits); \
        return (int)musaGetLastError(); }
    #define LP(Q,P) \
        if (qlen==(Q) && page==(P)) { \
            if (th == 256) RUN(Q,P,2,1) \
            else if (th == 257) RUN(Q,P,2,2) \
            else if (th == 384) RUN(Q,P,3,1) \
            else if (th == 385) RUN(Q,P,3,2) \
            else if (th == 512) RUN(Q,P,4,1) \
            else RUN(Q,P,1,1) \
        }
    LP(1,544) LP(3,544) LP(4,544)
    LP(1,576) LP(3,576) LP(4,576)
    #undef LP
    #undef RUN
    return -1001;
}
