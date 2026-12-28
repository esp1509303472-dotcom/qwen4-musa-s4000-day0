// QSA WMMA: native mcc C++/MUSA WMMA sparse+dense QSA attention.
// One CTA per (req, split); 4 MUSA warp-groups (512 threads), each owns a
// 64-dim head_dim slice (4 WMMA 16x16 dim tiles). Packs req's q_len*4<=16 local
// Q heads into one 16x16 WMMA M-tile sharing one KV read. GPU-dynamic dense
// (seq_len<=2048) / sparse (topk_indices_buffer union blocks) branch, shared
// 256-entry e4m3->bf16 LUT, exact online softmax matching QSA reference.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
using namespace mtmusa::wmma;

#define HD 256
#define NQ 16
#define BN 32
#define BPB (BN/4)
#define NT (BN/16)
#define ND (HD/16)
#define NW 4
#define DPW (ND/NW)
#define THREADS (NW*128)
#define TOPK 2051
#define IDX_WIDTH 2052
#define SLOTS ((TOPK+3)/4)
#define MAX_UNION (4*SLOTS)
#define HSIZE 4096
#define HSIZE_MASK (HSIZE-1)
#define SROW (BN+1)
#define SBLK (16*SROW)

// shared-memory word layout (uint32_t)
#define LUT_OFF 0
#define Q_OFF 128
#define K_OFF (Q_OFF + ND*128)
#define V_OFF (K_OFF + NT*ND*128)
#define P_OFF (V_OFF + NT*ND*128)
#define S_OFF (P_OFF + NT*128)
#define S_WORDS (NW*SBLK)
#define UB_OFF (S_OFF + S_WORDS)
#define UB_WORDS ((MAX_UNION*2 + 3)/4)
#define UM_OFF (UB_OFF + UB_WORDS)
#define UM_WORDS UB_WORDS
#define INT_OFF (UM_OFF + UM_WORDS)
#define M_OFF (INT_OFF + 4)
#define N_OFF (M_OFF + 16)
#define A_OFF (N_OFF + 16)
#define RED_OFF (A_OFF + 16)
#define MASK_OFF (RED_OFF + 256)
#define KTOK_OFF (MASK_OFF + 64)
#define VTOK_OFF (KTOK_OFF + 128)
#define SMEM_WORDS (VTOK_OFF + 128)

// setup temp overlay over sK+sV region (8192 words available)
#define CAND_B_OFF K_OFF
#define CAND_NIB_OFF (CAND_B_OFF + UB_WORDS)
#define HASH_K_OFF (CAND_NIB_OFF + 513)
#define HASH_V_OFF (HASH_K_OFF + 2048)

__device__ __forceinline__ float bf16bits_to_float(uint16_t b){
    union { uint32_t u; float f; } x; x.u = ((uint32_t)b) << 16; return x.f;
}
__device__ __forceinline__ uint16_t float_to_bf16bits(float f){
    __mt_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<uint16_t*>(&b);
}
__device__ __forceinline__ float sigmoid_f(float x){
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ void load_frag_a(
    fragment<matrix_a,16,16,16,__mt_bfloat16,row_major>& a, const uint32_t* p){
    uint4 v = *reinterpret_cast<const uint4*>(p);
    uint32_t* f = reinterpret_cast<uint32_t*>(&a);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void load_frag_bcol(
    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major>& b, const uint32_t* p){
    uint4 v = *reinterpret_cast<const uint4*>(p);
    uint32_t* f = reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void load_frag_brow(
    fragment<matrix_b,16,16,16,__mt_bfloat16,row_major>& b, const uint32_t* p){
    uint4 v = *reinterpret_cast<const uint4*>(p);
    uint32_t* f = reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void store_lane_chunk(uint32_t* tile, int lr, const uint32_t* w){
    int hi = lr >> 3;
    int r = lr & 7;
    #pragma unroll
    for(int q=0;q<4;++q){
        int lane = r*4 + q;
        uint32_t* d = tile + lane*4 + (hi<<1);
        *reinterpret_cast<uint2*>(d) = make_uint2(w[q], w[4+q]);
    }
}
__device__ __forceinline__ void load_bf16_chunk(const __mt_bfloat16* p, uint32_t* w){
    uint4 v0 = *reinterpret_cast<const uint4*>(p);
    uint4 v1 = *reinterpret_cast<const uint4*>(p+8);
    w[0]=v0.x; w[1]=v0.y; w[2]=v0.z; w[3]=v0.w;
    w[4]=v1.x; w[5]=v1.y; w[6]=v1.z; w[7]=v1.w;
}
__device__ __forceinline__ void decode_fp8_raw(uint4 raw, const uint16_t* lut, uint32_t* w){
    uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for(int j=0;j<8;++j){
        uint32_t u = rw[j>>1] >> ((j&1)*16);
        uint16_t b0 = lut[u & 0xFFu];
        uint16_t b1 = lut[(u>>8) & 0xFFu];
        w[j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
    }
}
__device__ __forceinline__ void decode_fp8_chunk(const uint8_t* p, const uint16_t* lut, uint32_t* w){
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    decode_fp8_raw(raw, lut, w);
}
__device__ __forceinline__ void fill_e4m3_lut(uint16_t* lut, int tid){
    for(int i=tid;i<256;i+=THREADS){
        int u=i;
        int sign=(u>>7)&1, exp=(u>>3)&15, mant=u&7;
        uint16_t b;
        if(exp==0){
            if(mant==0){
                b=(uint16_t)(sign<<15);
            }else{
                int p = (mant>=4)?2:((mant>=2)?1:0);
                int bias = 118 + p;
                int frac = (mant - (1<<p)) << (7-p);
                b = (uint16_t)((sign<<15) | (bias<<7) | frac);
            }
        }else if(exp==15 && mant==7){
            b = 0x7FC0;
        }else{
            b = (uint16_t)((sign<<15) | ((exp+120)<<7) | (mant<<4));
        }
        lut[i]=b;
    }
}

__device__ __forceinline__ void atomicOr16(uint16_t* table, int idx, uint16_t val){
    uint32_t* w = reinterpret_cast<uint32_t*>(table + (idx & ~1));
    uint32_t add = ((uint32_t)val) << ((idx & 1) ? 16 : 0);
    uint32_t old = *w;
    while(true){
        uint32_t nw = old | add;
        uint32_t prev = atomicCAS(w, old, nw);
        if(prev == old) break;
        old = prev;
    }
}

template<int PAGE_T, bool IS_FP8>
__global__ void __launch_bounds__(THREADS) qsa_sparse_wmma_kernel(
    const __mt_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const __mt_bfloat16* __restrict__ output_gate,
    __mt_bfloat16* __restrict__ out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int q_len_uniform, int num_reqs, int M,
    int table_width, int num_cache_blocks, int page_size,
    int stride_q_row, int stride_q_head,
    int stride_k_block, int stride_k_token, int stride_k_head,
    int stride_v_block, int stride_v_token, int stride_v_head,
    int stride_indices_row, int stride_table_req,
    int stride_out_row, int stride_out_head,
    int stride_gate_row, int stride_gate_head,
    float softmax_scale, float output_scale, int num_splits)
{
    __shared__ __align__(16) uint32_t sw[SMEM_WORDS];
    const int tid = threadIdx.x;
    const int wid = tid >> 7;
    const int ltid = tid & 127;
    const int req = blockIdx.x;
    const int split_id = blockIdx.y;
    const int PS = (PAGE_T > 0) ? PAGE_T : page_size;

    uint16_t* e4m3_lut = reinterpret_cast<uint16_t*>(sw + LUT_OFF);
    uint32_t* sQ = sw + Q_OFF;
    uint32_t* sK = sw + K_OFF;
    uint32_t* sV = sw + V_OFF;
    uint32_t* sP = sw + P_OFF;
    float* sS = reinterpret_cast<float*>(sw + S_OFF);
    uint16_t* union_blocks = reinterpret_cast<uint16_t*>(sw + UB_OFF);
    uint16_t* union_masks  = reinterpret_cast<uint16_t*>(sw + UM_OFF);
    int* union_count_ptr = reinterpret_cast<int*>(sw + INT_OFF);
    float* sM = reinterpret_cast<float*>(sw + M_OFF);
    float* sNorm = reinterpret_cast<float*>(sw + N_OFF);
    float* sAlpha = reinterpret_cast<float*>(sw + A_OFF);
    float* sRed = reinterpret_cast<float*>(sw + RED_OFF);
    uint8_t* sMask = reinterpret_cast<uint8_t*>(sw + MASK_OFF);
    int64_t* tok_koff = reinterpret_cast<int64_t*>(sw + KTOK_OFF);
    int64_t* tok_voff = reinterpret_cast<int64_t*>(sw + VTOK_OFF);

    fill_e4m3_lut(e4m3_lut, tid);

    int row_start, req_q_len;
    if(query_start_loc != nullptr){
        row_start = query_start_loc[req];
        int re = query_start_loc[req + 1];
        req_q_len = re - row_start;
    } else {
        req_q_len = q_len_uniform;
        row_start = req * q_len_uniform;
    }
    if(req_q_len < 0) req_q_len = 0;
    if(req_q_len > 4) req_q_len = 4;
    if(row_start < 0) row_start = 0;
    if(req_q_len == 0) return;

    int seq_len = 0;
    bool dense = false;
    if(seq_lens != nullptr){
        seq_len = seq_lens[req];
        if(seq_len < 0) seq_len = 0;
        dense = (seq_len <= 2048);
    }

    const uint8_t* kbase = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* vbase = reinterpret_cast<const uint8_t*>(v_cache);

    int union_cnt = 0;
    int total_tiles = 0;
    if(dense){
        total_tiles = (seq_len + BN - 1) / BN;
    } else {
        uint16_t* cand_block = reinterpret_cast<uint16_t*>(sw + CAND_B_OFF);
        uint8_t* cand_nib = reinterpret_cast<uint8_t*>(sw + CAND_NIB_OFF);
        uint16_t* hash_key = reinterpret_cast<uint16_t*>(sw + HASH_K_OFF);
        uint16_t* hash_val = reinterpret_cast<uint16_t*>(sw + HASH_V_OFF);
        int max_blocks = (table_width * PS + 3) / 4 + 1;
        if(max_blocks > 65534) max_blocks = 65534;

        if(req_q_len == 1){
            const int32_t* ip = indices + (int64_t)row_start * stride_indices_row;
            int vc = ip[TOPK];
            if(vc < 0) vc = 0;
            if(vc > TOPK) vc = TOPK;
            int uslots = (vc + 3) / 4;
            if(uslots > SLOTS) uslots = SLOTS;
            for(int slot=tid; slot<SLOTS; slot+=THREADS){
                uint16_t b = 0xFFFF;
                uint16_t nib = 0;
                if(slot < uslots){
                    int col = slot * 4;
                    int t0 = ip[col];
                    int block = t0 >> 2;
                    int t1 = (col+1 < vc) ? ip[col+1] : -1;
                    int t2 = (col+2 < vc) ? ip[col+2] : -1;
                    int t3 = (col+3 < vc) ? ip[col+3] : -1;
                    bool m0 = (t0 >= 0) && ((t0 >> 2) == block);
                    bool m1 = (t1 >= 0) && ((t1 >> 2) == block);
                    bool m2 = (t2 >= 0) && ((t2 >> 2) == block);
                    bool m3 = (t3 >= 0) && ((t3 >> 2) == block);
                    nib = (uint16_t)((m0?1:0)|(m1?2:0)|(m2?4:0)|(m3?8:0));
                    if(!(t0 >= 0 && block >= 0 && block < max_blocks)) nib = 0;
                    else b = (uint16_t)block;
                }
                union_blocks[slot] = b;
                union_masks[slot] = nib;
            }
            if(tid == 0) *union_count_ptr = uslots;
            __syncthreads();
            union_cnt = *union_count_ptr;
        } else {
            int total_cands = req_q_len * SLOTS;
            if(max_blocks <= 20478){
                uint16_t* mtbl = reinterpret_cast<uint16_t*>(sw + Q_OFF);
                uint32_t* mtbl32 = reinterpret_cast<uint32_t*>(mtbl);
                int mwords = (max_blocks + 1) >> 1;
                for(int i=tid; i<mwords; i+=THREADS) mtbl32[i] = 0;
                __syncthreads();
                for(int c=tid; c<total_cands; c+=THREADS){
                    int r = c / SLOTS;
                    int slot = c - r * SLOTS;
                    const int32_t* ip = indices + (int64_t)(row_start + r) * stride_indices_row;
                    int vc = ip[TOPK];
                    if(vc < 0) vc = 0;
                    if(vc > TOPK) vc = TOPK;
                    int col = slot * 4;
                    if(col < vc){
                        int t0 = ip[col];
                        int block = t0 >> 2;
                        int t1 = (col+1 < vc) ? ip[col+1] : -1;
                        int t2 = (col+2 < vc) ? ip[col+2] : -1;
                        int t3 = (col+3 < vc) ? ip[col+3] : -1;
                        bool m0 = (t0 >= 0) && ((t0 >> 2) == block);
                        bool m1 = (t1 >= 0) && ((t1 >> 2) == block);
                        bool m2 = (t2 >= 0) && ((t2 >> 2) == block);
                        bool m3 = (t3 >= 0) && ((t3 >> 2) == block);
                        uint32_t nib = (uint32_t)((m0?1:0)|(m1?2:0)|(m2?4:0)|(m3?8:0));
                        if(nib != 0 && t0 >= 0 && block >= 0 && block < max_blocks){
                            atomicOr16(mtbl, block, (uint16_t)(nib << (r*4)));
                        }
                    }
                }
                __syncthreads();
                int chunk = (max_blocks + THREADS - 1) / THREADS;
                int b0 = tid * chunk;
                int b1 = b0 + chunk;
                if(b1 > max_blocks) b1 = max_blocks;
                int cnt = 0;
                for(int b=b0; b<b1; ++b) if(mtbl[b]) cnt++;
                int* scanA = reinterpret_cast<int*>(sS);
                int* scanB = scanA + THREADS;
                scanA[tid] = cnt;
                __syncthreads();
                int* src = scanA;
                int* dst = scanB;
                for(int off=1; off<THREADS; off<<=1){
                    int val = src[tid] + ((tid >= off) ? src[tid - off] : 0);
                    dst[tid] = val;
                    __syncthreads();
                    int* tmp = src; src = dst; dst = tmp;
                }
                int out = (tid == 0) ? 0 : src[tid - 1];
                for(int b=b0; b<b1; ++b){
                    uint16_t mask = mtbl[b];
                    if(mask){
                        union_blocks[out] = (uint16_t)b;
                        union_masks[out] = mask;
                        out++;
                    }
                }
                if(tid == 0) *union_count_ptr = src[THREADS - 1];
                __syncthreads();
                union_cnt = *union_count_ptr;
            } else {
                int NSORT = (req_q_len >= 4) ? 4096 : 2048;
                uint32_t* sort_arr = reinterpret_cast<uint32_t*>(sw + K_OFF);
                uint32_t* prefix = sort_arr + NSORT;
                for(int i=tid; i<NSORT; i+=THREADS) sort_arr[i] = 0xFFFFFFFFu;
                __syncthreads();
                for(int c=tid; c<total_cands; c+=THREADS){
                    int r = c / SLOTS;
                    int slot = c - r * SLOTS;
                    const int32_t* ip = indices + (int64_t)(row_start + r) * stride_indices_row;
                    int vc = ip[TOPK];
                    if(vc < 0) vc = 0;
                    if(vc > TOPK) vc = TOPK;
                    int col = slot * 4;
                    if(col < vc){
                        int t0 = ip[col];
                        int block = t0 >> 2;
                        int t1 = (col+1 < vc) ? ip[col+1] : -1;
                        int t2 = (col+2 < vc) ? ip[col+2] : -1;
                        int t3 = (col+3 < vc) ? ip[col+3] : -1;
                        bool m0 = (t0 >= 0) && ((t0 >> 2) == block);
                        bool m1 = (t1 >= 0) && ((t1 >> 2) == block);
                        bool m2 = (t2 >= 0) && ((t2 >> 2) == block);
                        bool m3 = (t3 >= 0) && ((t3 >> 2) == block);
                        uint32_t nib = (uint32_t)((m0?1:0)|(m1?2:0)|(m2?4:0)|(m3?8:0));
                        if(nib != 0 && t0 >= 0 && block >= 0 && block < max_blocks){
                            sort_arr[c] = ((uint32_t)block << 8) | ((uint32_t)r << 4) | nib;
                        }
                    }
                }
                __syncthreads();
                for(int k=2; k<=NSORT; k<<=1){
                    for(int j=k>>1; j>0; j>>=1){
                        int jm1 = j - 1;
                        for(int pp=tid; pp<(NSORT>>1); pp+=THREADS){
                            int i = ((pp & ~jm1) << 1) | (pp & jm1);
                            int ixj = i + j;
                            uint32_t a = sort_arr[i];
                            uint32_t b = sort_arr[ixj];
                            bool asc = ((i & k) == 0);
                            if(asc ? (a > b) : (a < b)){
                                sort_arr[i] = b;
                                sort_arr[ixj] = a;
                            }
                        }
                        __syncthreads();
                    }
                }
                int elems_per = NSORT / THREADS;
                int* scanA = reinterpret_cast<int*>(sS);
                int* scanB = scanA + THREADS;
                int base = tid * elems_per;
                int run = 0;
                #pragma unroll
                for(int e=0; e<elems_per; ++e){
                    int i = base + e;
                    uint32_t v = sort_arr[i];
                    int is_head = 0;
                    if(v != 0xFFFFFFFFu){
                        uint32_t blk = v >> 8;
                        uint32_t pb = (i == 0) ? 0xFFFFFFFFu : (sort_arr[i-1] >> 8);
                        is_head = (i == 0 || blk != pb) ? 1 : 0;
                    }
                    run += is_head;
                    prefix[i] = run;
                }
                scanA[tid] = run;
                __syncthreads();
                int* src = scanA;
                int* dst = scanB;
                for(int off=1; off<THREADS; off<<=1){
                    int val = src[tid] + ((tid >= off) ? src[tid - off] : 0);
                    dst[tid] = val;
                    __syncthreads();
                    int* tmp = src; src = dst; dst = tmp;
                }
                int before = (tid == 0) ? 0 : src[tid - 1];
                for(int e=0; e<elems_per; ++e) prefix[base + e] += before;
                __syncthreads();
                for(int i=tid; i<NSORT; i+=THREADS){
                    uint32_t v = sort_arr[i];
                    if(v == 0xFFFFFFFFu) continue;
                    uint32_t blk = v >> 8;
                    if(i > 0 && (sort_arr[i-1] >> 8) == blk) continue;
                    uint32_t mask = 0;
                    for(int j=i; j<NSORT; ++j){
                        uint32_t e2 = sort_arr[j];
                        if(e2 == 0xFFFFFFFFu || (e2 >> 8) != blk) break;
                        uint32_t row = (e2 >> 4) & 3u;
                        uint32_t nib2 = e2 & 15u;
                        mask |= nib2 << (row * 4);
                    }
                    int out_idx = prefix[i] - 1;
                    union_blocks[out_idx] = (uint16_t)blk;
                    union_masks[out_idx] = (uint16_t)mask;
                }
                if(tid == 0) *union_count_ptr = src[THREADS - 1];
                __syncthreads();
                union_cnt = *union_count_ptr;
            }
        }
        total_tiles = (union_cnt + BPB - 1) / BPB;
    }

    // Load Q tile into lane-packed shared layout (16 rows x 256 dims)
    for(int task=tid; task<NQ*ND; task+=THREADS){
        int m = task >> 4;
        int kc = task & 15;
        int qidx = m >> 2;
        int head = m & 3;
        uint32_t w[8];
        bool valid = (qidx < req_q_len) && ((row_start + qidx) < M);
        if(valid){
            const __mt_bfloat16* p = q
                + (int64_t)(row_start + qidx) * stride_q_row
                + (int64_t)head * stride_q_head + kc*16;
            load_bf16_chunk(p, w);
        } else {
            #pragma unroll
            for(int i=0;i<8;++i) w[i]=0;
        }
        store_lane_chunk(sQ + kc*128, m, w);
    }
    if(tid < 16){
        sM[tid] = -1.0e20f;
        sNorm[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    __syncthreads();

    fragment<accumulator,16,16,16,float> c_o[DPW];
    #pragma unroll
    for(int i=0;i<DPW;++i) fill_fragment(c_o[i], 0.0f);

    const float score_scale = softmax_scale * 1.4426950408889634f;

    auto write_meta = [&](int k, int tile_idx, int parity){
        bool ok = false;
        int64_t koff = -1, voff = -1;
        if(dense){
            int lt = tile_idx * BN + k;
            if(lt < seq_len){
                int lpage, loff;
                if(PAGE_T > 0){
                    const uint32_t d = (uint32_t)PAGE_T;
                    const uint32_t mult = (uint32_t)(((1ULL<<32) + d - 1) / d);
                    uint32_t lt2 = (uint32_t)lt;
                    uint32_t pg = (uint32_t)(((uint64_t)lt2 * mult) >> 32);
                    lpage = (int)pg;
                    loff = (int)(lt2 - pg*d);
                } else {
                    lpage = lt / PS;
                    loff = lt - lpage * PS;
                }
                if(lpage < table_width){
                    int phys = block_table[(int64_t)req * stride_table_req + lpage];
                    if(phys >= 0 && phys < num_cache_blocks){
                        ok = true;
                        koff = (int64_t)phys * stride_k_block + (int64_t)loff * stride_k_token;
                        voff = (int64_t)phys * stride_v_block + (int64_t)loff * stride_v_token;
                    }
                }
            }
            #pragma unroll
            for(int s=0;s<4;++s){
                int pos = seq_len - req_q_len + s;
                sMask[parity*128 + s*BN + k] = (s < req_q_len && ok && lt <= pos) ? 1 : 0;
            }
        } else {
            int bslot = tile_idx * BPB + (k >> 2);
            int tau = k & 3;
            uint32_t pm = 0;
            if(bslot < union_cnt){
                int b = (int)union_blocks[bslot];
                pm = (uint32_t)union_masks[bslot];
                if(b != 0xFFFF && pm != 0){
                    int lpage, loff;
                    if(PAGE_T > 0 && (PAGE_T % 4) == 0){
                        const uint32_t bpp = (uint32_t)(PAGE_T/4);
                        const uint32_t mult = (uint32_t)(((1ULL<<32) + bpp - 1) / bpp);
                        uint32_t ub = (uint32_t)b;
                        uint32_t pg = (uint32_t)(((uint64_t)ub * mult) >> 32);
                        lpage = (int)pg;
                        loff = (int)((ub - pg*bpp)*4u + (uint32_t)tau);
                    } else {
                        int lt = b*4 + tau;
                        lpage = lt / PS;
                        loff = lt - lpage * PS;
                    }
                    if(lpage < table_width){
                        int phys = block_table[(int64_t)req * stride_table_req + lpage];
                        if(phys >= 0 && phys < num_cache_blocks){
                            ok = true;
                            koff = (int64_t)phys * stride_k_block + (int64_t)loff * stride_k_token;
                            voff = (int64_t)phys * stride_v_block + (int64_t)loff * stride_v_token;
                        }
                    }
                    bool any = (((pm >> tau) & 0x1111u) != 0);
                    if(!any) ok = false;
                }
            }
            #pragma unroll
            for(int s=0;s<4;++s){
                sMask[parity*128 + s*BN + k] =
                    (ok && s < req_q_len && ((pm >> (s*4 + tau)) & 1u)) ? 1 : 0;
            }
        }
        tok_koff[parity*32 + k] = ok ? koff : -1;
        tok_voff[parity*32 + k] = ok ? voff : -1;
    };

    // Precompute metadata for first tile
    if(total_tiles > 0 && split_id < total_tiles && tid >= 32 && tid < 64){
        write_meta(tid - 32, split_id, 0);
    }
    __syncthreads();

    for(int tile_idx=split_id; tile_idx<total_tiles; tile_idx+=num_splits){
        int next_tile = tile_idx + num_splits;

        // 1) load K/V current tile into lane-packed shared layout
        if(tid < BN*ND){
            int k = tid >> 4;
            int kc = tid & 15;
            int key_tile = k >> 4;
            int64_t off = tok_koff[k];
            uint32_t w[8];
            if(off >= 0){
                if(IS_FP8) decode_fp8_chunk(kbase + off + (int64_t)kc*16, e4m3_lut, w);
                else {
                    const __mt_bfloat16* ptr = reinterpret_cast<const __mt_bfloat16*>(kbase)
                        + off + (int64_t)kc*16;
                    load_bf16_chunk(ptr, w);
                }
            } else {
                #pragma unroll
                for(int i=0;i<8;++i) w[i]=0;
            }
            store_lane_chunk(sK + (key_tile*ND + kc)*128, k & 15, w);
            off = tok_voff[k];
            if(off >= 0){
                if(IS_FP8) decode_fp8_chunk(vbase + off + (int64_t)kc*16, e4m3_lut, w);
                else {
                    const __mt_bfloat16* ptr = reinterpret_cast<const __mt_bfloat16*>(vbase)
                        + off + (int64_t)kc*16;
                    load_bf16_chunk(ptr, w);
                }
            } else {
                #pragma unroll
                for(int i=0;i<8;++i) w[i]=0;
            }
            store_lane_chunk(sV + (key_tile*ND + kc)*128, k & 15, w);
        }
        __syncthreads();

        // 2) QK^T WMMA (dim-split across 4 warpgroups) + partial scores
        if(ltid < 32){
            int lane = ltid;
            fragment<accumulator,16,16,16,float> sc[NT];
            #pragma unroll
            for(int jt=0;jt<NT;++jt) fill_fragment(sc[jt], 0.0f);
            #pragma unroll
            for(int kl=0;kl<DPW;++kl){
                int kc = wid*DPW + kl;
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> qf;
                load_frag_a(qf, sQ + kc*128 + lane*4);
                #pragma unroll
                for(int jt=0;jt<NT;++jt){
                    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> kf;
                    load_frag_bcol(kf, sK + ((jt*ND + kc)*128) + lane*4);
                    mma_sync(sc[jt], qf, kf, sc[jt]);
                }
            }
            int rowbase = lane >> 3;
            int colbase = lane & 7;
            float* dst = sS + wid*SBLK;
            #pragma unroll
            for(int jt=0;jt<NT;++jt){
                float* cf = reinterpret_cast<float*>(&sc[jt]);
                #pragma unroll
                for(int i=0;i<8;++i){
                    int rr = i >> 1;
                    int cc = i & 1;
                    int row = rowbase + rr*4;
                    int col = jt*16 + colbase + cc*8;
                    dst[row*SROW + col] = cf[i];
                }
            }
        }
        __syncthreads();

        // 3) online softmax + P bf16 lane-packed shared (16 rows x 16 pairs)
        {
            float sc0 = 0.0f, sc1 = 0.0f, alpha = 1.0f;
            int row = tid >> 4;
            int pair = tid & 15;
            int k0 = 2*pair;
            int k1 = k0 + 1;
            if(tid < 256){
                #pragma unroll
                for(int w=0; w<NW; ++w){
                    const float* wp = sS + w*SBLK + row*SROW;
                    sc0 += wp[k0];
                    sc1 += wp[k1];
                }
                sc0 *= score_scale;
                sc1 *= score_scale;
                const uint8_t* mrow = sMask + (row >> 2)*BN;
                float lmax = -1.0e20f;
                if(mrow[k0]) lmax = fmaxf(lmax, sc0);
                if(mrow[k1]) lmax = fmaxf(lmax, sc1);
                sRed[row*16 + pair] = lmax;
            }
            __syncthreads();
            if(tid < 256){
                const float4* rp = reinterpret_cast<const float4*>(sRed + row*16);
                float4 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
                float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
                float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
                float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
                float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
                float rowmax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
                float oldmax = sM[row];
                float newmax = fmaxf(oldmax, rowmax);
                if(pair == 0){
                    sM[row] = newmax;
                    alpha = exp2f(oldmax - newmax);
                    sAlpha[row] = alpha;
                }
                const uint8_t* mrow = sMask + (row >> 2)*BN;
                float p0 = mrow[k0] ? exp2f(sc0 - newmax) : 0.0f;
                float p1 = mrow[k1] ? exp2f(sc1 - newmax) : 0.0f;
                int j = pair & 7;
                int tile = pair >> 3;
                int lane_dest = (row & 7)*4 + (j & 3);
                int word_idx = ((row >> 3) << 1) + (j >> 2);
                uint16_t b0 = float_to_bf16bits(p0);
                uint16_t b1 = float_to_bf16bits(p1);
                sP[tile*128 + lane_dest*4 + word_idx] = (uint32_t)b0 | ((uint32_t)b1 << 16);
                sRed[row*16 + pair] = p0 + p1;
            }
            __syncthreads();
            if(tid < 256 && pair == 0){
                const float4* rp = reinterpret_cast<const float4*>(sRed + row*16);
                float4 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
                float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                float s3 = (v3.x + v3.y) + (v3.z + v3.w);
                float tot = (s0 + s1) + (s2 + s3);
                sNorm[row] = sNorm[row]*alpha + tot;
            }
        }

        // 4) PV WMMA + concurrently compute metadata for next tile
        if(ltid < 32){
            int lane = ltid;
            int rowbase = lane >> 3;
            float a0 = sAlpha[rowbase];
            float a1 = sAlpha[rowbase + 4];
            float a2 = sAlpha[rowbase + 8];
            float a3 = sAlpha[rowbase + 12];
            #pragma unroll
            for(int nd=0;nd<DPW;++nd){
                float* cf = reinterpret_cast<float*>(&c_o[nd]);
                cf[0]*=a0; cf[1]*=a0;
                cf[2]*=a1; cf[3]*=a1;
                cf[4]*=a2; cf[5]*=a2;
                cf[6]*=a3; cf[7]*=a3;
            }
            #pragma unroll
            for(int jt=0;jt<NT;++jt){
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> pf;
                load_frag_a(pf, sP + jt*128 + lane*4);
                #pragma unroll
                for(int ndl=0;ndl<DPW;++ndl){
                    int nd = wid*DPW + ndl;
                    fragment<matrix_b,16,16,16,__mt_bfloat16,row_major> vf;
                    load_frag_brow(vf, sV + ((jt*ND + nd)*128) + lane*4);
                    mma_sync(c_o[ndl], pf, vf, c_o[ndl]);
                }
            }
        }
        if(next_tile < total_tiles && tid >= 32 && tid < 64){
            write_meta(tid - 32, next_tile, 0);
        }
        __syncthreads();
    }
    // Epilogue: stage O accumulators to shared (overlay sK+sV, 16KB)
    __syncthreads();
    float* obuf = reinterpret_cast<float*>(sw + K_OFF);
    if(ltid < 32){
        int lane = ltid;
        int rowbase = lane >> 3;
        int colbase = lane & 7;
        #pragma unroll
        for(int ndl=0;ndl<DPW;++ndl){
            int nd = wid*DPW + ndl;
            float* cf = reinterpret_cast<float*>(&c_o[ndl]);
            #pragma unroll
            for(int rr=0;rr<4;++rr){
                int row = rowbase + rr*4;
                obuf[row*HD + nd*16 + colbase] = cf[rr*2];
                obuf[row*HD + nd*16 + colbase + 8] = cf[rr*2 + 1];
            }
        }
    }
    __syncthreads();

    int total_out = req_q_len * 4 * HD;
    for(int idx=tid; idx<total_out; idx+=THREADS){
        int row_m = idx >> 8;
        int dim = idx & 255;
        int qidx = row_m >> 2;
        int head = row_m & 3;
        int grow = row_start + qidx;
        float acc = obuf[row_m*HD + dim];
        float norm = sNorm[row_m];
        float inv = (norm > 0.0f) ? (output_scale / fmaxf(norm, 1.0e-20f)) : 0.0f;
        float nv = (norm > 0.0f) ? (acc * inv) : 0.0f;
        if(num_splits == 1){
            uint16_t nb = float_to_bf16bits(nv);
            float nbf = bf16bits_to_float(nb);
            const __mt_bfloat16* gp = output_gate
                + (int64_t)grow * stride_gate_row
                + (int64_t)head * stride_gate_head + dim;
            float g = bf16bits_to_float(*reinterpret_cast<const uint16_t*>(gp));
            float y = nbf * sigmoid_f(g);
            out[(int64_t)grow * stride_out_row + (int64_t)head * stride_out_head + dim]
                = __float2bfloat16_rn(y);
        } else {
            int64_t pidx = (((int64_t)split_id * (int64_t)M + grow) * 4 + head) * HD + dim;
            partial_out[pidx] = nv;
        }
    }
    if(num_splits > 1 && tid < req_q_len*4){
        int row_m = tid;
        int qidx = row_m >> 2;
        int head = row_m & 3;
        int grow = row_start + qidx;
        float norm = sNorm[row_m];
        float lse = (norm > 0.0f)
            ? (sM[row_m] + log2f(fmaxf(norm, 1.0e-20f)))
            : -__builtin_inff();
        partial_lse[((int64_t)split_id * (int64_t)M + grow) * 4 + head] = lse;
    }
}

__global__ void __launch_bounds__(256) qsa_merge_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const __mt_bfloat16* __restrict__ output_gate,
    __mt_bfloat16* __restrict__ out,
    int M, int num_splits,
    int stride_out_row, int stride_out_head,
    int stride_gate_row, int stride_gate_head)
{
#ifdef MUSA_BARRIER_ALIGN
    // Keep adjacent kernels in the mp_22 barrier scheduling class (~19 us/switch).
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
    int bid = blockIdx.x;
    int row = bid >> 2;
    int head = bid & 3;
    int dim = threadIdx.x;
    float lsemax = -__builtin_inff();
    for(int s=0;s<num_splits;++s){
        float l = partial_lse[((int64_t)s * M + row) * 4 + head];
        if(l > lsemax) lsemax = l;
    }
    bool has = lsemax > -__builtin_inff();
    float denom = 0.0f;
    float num = 0.0f;
    for(int s=0;s<num_splits;++s){
        float l = partial_lse[((int64_t)s * M + row) * 4 + head];
        float w = (has && l > -__builtin_inff()) ? exp2f(l - lsemax) : 0.0f;
        denom += w;
        float po = partial_out[((((int64_t)s * M + row) * 4 + head) * HD) + dim];
        num += po * w;
    }
    float merged = (has && denom > 0.0f) ? (num / denom) : 0.0f;
    float mbf = bf16bits_to_float(float_to_bf16bits(merged));
    const __mt_bfloat16* gp = output_gate
        + (int64_t)row * stride_gate_row
        + (int64_t)head * stride_gate_head + dim;
    float g = bf16bits_to_float(*reinterpret_cast<const uint16_t*>(gp));
    float y = mbf * sigmoid_f(g);
    out[(int64_t)row * stride_out_row + (int64_t)head * stride_out_head + dim]
        = __float2bfloat16_rn(y);
}

template<int PAGE_T, bool IS_FP8>
static void launch_attn(
    const void* q, const void* k_cache, const void* v_cache,
    const void* indices, const void* block_table,
    const void* seq_lens, const void* qsl,
    const void* output_gate, void* out,
    void* partial_out, void* partial_lse,
    int q_len_uniform, int num_reqs, int M,
    int table_width, int num_cache_blocks, int page_size,
    int stride_q_row, int stride_q_head,
    int stride_k_block, int stride_k_token, int stride_k_head,
    int stride_v_block, int stride_v_token, int stride_v_head,
    int stride_indices_row, int stride_table_req,
    int stride_out_row, int stride_out_head,
    int stride_gate_row, int stride_gate_head,
    float softmax_scale, float output_scale, int num_splits,
    musaStream_t st)
{
    dim3 grid(num_reqs, num_splits);
    qsa_sparse_wmma_kernel<PAGE_T, IS_FP8><<<grid, THREADS, 0, st>>>(
        (const __mt_bfloat16*)q,
        k_cache, v_cache,
        (const int32_t*)indices,
        (const int32_t*)block_table,
        (const int32_t*)seq_lens,
        (const int32_t*)qsl,
        (const __mt_bfloat16*)output_gate,
        (__mt_bfloat16*)out,
        (float*)partial_out, (float*)partial_lse,
        q_len_uniform, num_reqs, M,
        table_width, num_cache_blocks, page_size,
        stride_q_row, stride_q_head,
        stride_k_block, stride_k_token, stride_k_head,
        stride_v_block, stride_v_token, stride_v_head,
        stride_indices_row, stride_table_req,
        stride_out_row, stride_out_head,
        stride_gate_row, stride_gate_head,
        softmax_scale, output_scale, num_splits);
}

extern "C" int qsa_sparse_wmma_launch(
    const void* q, const void* k_cache, const void* v_cache,
    const void* indices, const void* block_table,
    const void* seq_lens, const void* qsl,
    const void* output_gate, void* out,
    void* partial_out, void* partial_lse,
    int q_len_uniform, int num_reqs, int M,
    int table_width, int num_cache_blocks, int page_size,
    int stride_q_row, int stride_q_head,
    int stride_k_block, int stride_k_token, int stride_k_head,
    int stride_v_block, int stride_v_token, int stride_v_head,
    int stride_indices_row, int stride_table_req,
    int stride_out_row, int stride_out_head,
    int stride_gate_row, int stride_gate_head,
    float softmax_scale, float output_scale,
    int is_fp8, int num_splits, void* stream_ptr)
{
    if(M <= 0 || num_reqs <= 0) return 0;
    if(q == nullptr || k_cache == nullptr || v_cache == nullptr ||
       indices == nullptr || block_table == nullptr ||
       output_gate == nullptr || out == nullptr) return -80;
    if(num_splits < 1 || num_splits > 16) return -81;
    if(num_splits > 1 && (partial_out == nullptr || partial_lse == nullptr)) return -82;
    musaStream_t st = (musaStream_t)stream_ptr;
    bool fp8 = (is_fp8 != 0);
    int ps = page_size;
    #define LAUNCH_ONE(P, F) launch_attn<P, F>(q,k_cache,v_cache,indices,block_table,seq_lens,qsl,output_gate,out,partial_out,partial_lse,q_len_uniform,num_reqs,M,table_width,num_cache_blocks,page_size,stride_q_row,stride_q_head,stride_k_block,stride_k_token,stride_k_head,stride_v_block,stride_v_token,stride_v_head,stride_indices_row,stride_table_req,stride_out_row,stride_out_head,stride_gate_row,stride_gate_head,softmax_scale,output_scale,num_splits,st)
    #define LAUNCH_CASE(P) \
        if(ps == (P)){ \
            if(fp8) LAUNCH_ONE(P, true); \
            else LAUNCH_ONE(P, false); \
        }
    if(ps == 288) { LAUNCH_CASE(288) }
    else if(ps == 544) { LAUNCH_CASE(544) }
    else if(ps == 576) { LAUNCH_CASE(576) }
    else {
        if(fp8) LAUNCH_ONE(0, true);
        else LAUNCH_ONE(0, false);
    }
    #undef LAUNCH_CASE
    #undef LAUNCH_ONE
    if(num_splits > 1){
        qsa_merge_kernel<<<M*4, 256, 0, st>>>(
            (const float*)partial_out, (const float*)partial_lse,
            (const __mt_bfloat16*)output_gate, (__mt_bfloat16*)out,
            M, num_splits,
            stride_out_row, stride_out_head,
            stride_gate_row, stride_gate_head);
    }
    return (int)musaGetLastError();
}
