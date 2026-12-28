// HC/QSA large-M HyperConnection WMMA GEMM kernels (MUSA mp_22, BF16->FP32).
// Shared-memory staged BF16 WMMA (16x16x16) with multiple accumulators and
// split-K for the down projection; fused up GEMM + gate-mix epilogue.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace mtmusa::wmma;

#define HC_N 4
#define HIDDEN_N 2048
#define HYPER_D 8192
#define LORA_N 256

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

// ---------------------------------------------------------------------------
// Down + inject GEMM [M,8192] x [272,8192]^T -> partial [splits,M,272] fp32.
// Tuned tile: BM=32, BN=32, BK=32, 128-thread cooperative shared loader with
// a single 32-thread WMMA warp (2x2 accumulators = 4 fragments).
// ---------------------------------------------------------------------------
template<int SPLITS>
__global__ void __launch_bounds__(128) hc_wmma_down_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N)
{
    constexpr int BM = 32, BN = 32, BK = 32, THREADS = 128;
    constexpr int K = 8192, KCH = K / SPLITS;
    constexpr int NR = 2, NC = 2, NACC = 4;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int split = blockIdx.z;
    const int k_begin = split * KCH;
    const int k_end = k_begin + KCH;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a[NR];
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b[NC];
    fragment<accumulator, 16, 16, 16, float> c[NACC];
    #pragma unroll
    for (int i = 0; i < NACC; ++i) fill_fragment(c[i], 0.0f);
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        #pragma unroll 1
        for (int base = 0; base < BM * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, cc = linear % BK;
            int row = row0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < M) v = *reinterpret_cast<const uint4*>(A + (int64_t)row * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sA[r][cc]) = v;
        }
        #pragma unroll 1
        for (int base = 0; base < BN * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, cc = linear % BK;
            int col = col0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (col < N) v = *reinterpret_cast<const uint4*>(B + (int64_t)col * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sB[r][cc]) = v;
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                #pragma unroll
                for (int i = 0; i < NR; ++i) load_matrix_sync(a[i], &sA[i * 16][kk], BK);
                #pragma unroll
                for (int j = 0; j < NC; ++j) load_matrix_sync(b[j], &sB[j * 16][kk], BK);
                #pragma unroll
                for (int i = 0; i < NR; ++i)
                    #pragma unroll
                    for (int j = 0; j < NC; ++j)
                        mma_sync(c[i * NC + j], a[i], b[j], c[i * NC + j]);
            }
        }
        __syncthreads();
    }
    if (tid < 32) {
        #pragma unroll
        for (int i = 0; i < NR; ++i)
            #pragma unroll
            for (int j = 0; j < NC; ++j)
                store_matrix_sync(&tile[i * 16][j * 16], c[i * NC + j], BN, mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        int r = idx / BN, cc = idx % BN;
        int row = row0 + r, col = col0 + cc;
        if (row < M && col < N) {
            partial[((int64_t)split * M + row) * N + col] = tile[r][cc];
        }
    }
}

template<int SPLITS>
__global__ void hc_wmma_down_epilogue(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M, int N, int use_combine)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int row = idx / N, col = idx - row * N;
    float v = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) v += partial[((int64_t)s * M + row) * N + col];
    if (col < LORA_N) {
        float bv = bf2f(f2bf(v));
        float x = bv / (float)HC_N;
        lora[(int64_t)row * LORA_N + col] = f2bf(x / (1.0f + expf(-x)));
    } else if (use_combine) {
        int ii = col - LORA_N;
        if (ii < HC_N) inj[(int64_t)row * HC_N + ii] = f2bf(v);
    }
}

// ---------------------------------------------------------------------------
// Fused up GEMM + gate_mix:
//   lora [M,256] x up_weight [8192,256]^T -> gate [M,4,2048]
//   block_input[m,h] = bf16( sum_s sigmoid(bf16(gate[m,s*2048+h])) * xn[m,s*2048+h] / 4 )
// Block computes BM=32 tokens x 16 h indices x 4 streams (=64 columns).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) hc_wmma_up_gate_kernel(
    const __mt_bfloat16* __restrict__ lora,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    constexpr int BM = 32, BH = 16, BN = 64, BK = 32;
    constexpr int K = LORA_N;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    __shared__ float tile[BM][BN];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * BM;
    const int hbase = blockIdx.y * BH;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a[2];
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b[4];
    fragment<accumulator, 16, 16, 16, float> c[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) fill_fragment(c[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll 1
        for (int base = 0; base < BM * BK / 8; base += 32) {
            int linear = (base + tid) * 8;
            int r = linear / BK, cc = linear % BK;
            int row = row0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < M) v = *reinterpret_cast<const uint4*>(lora + (int64_t)row * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sA[r][cc]) = v;
        }
        #pragma unroll 1
        for (int base = 0; base < BN * BK / 8; base += 32) {
            int linear = (base + tid) * 8;
            int r = linear / BK, cc = linear % BK;
            int stream = r >> 4;
            int jj = r & 15;
            int wrow = stream * HIDDEN_N + hbase + jj;
            uint4 v = *reinterpret_cast<const uint4*>(up_weight + (int64_t)wrow * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sB[r][cc]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            load_matrix_sync(a[0], &sA[0][kk], BK);
            load_matrix_sync(a[1], &sA[16][kk], BK);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                load_matrix_sync(b[j], &sB[j * 16][kk], BK);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            store_matrix_sync(&tile[i * 16][j * 16], c[i][j], BN, mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BH; idx += 32) {
        int r = idx / BH, hl = idx % BH;
        int row = row0 + r;
        if (row < M) {
            float acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float g = bf2f(f2bf(tile[r][s * BH + hl]));
                float x = bf2f(xn[(int64_t)row * HYPER_D + s * HIDDEN_N + hbase + hl]);
                acc += (1.0f / (1.0f + expf(-g))) * x;
            }
            block_input[(int64_t)row * HIDDEN_N + hbase + hl] = f2bf(acc * 0.25f);
        }
    }
}

extern "C" int hc_wmma_down_launch(
    const void* A, const void* B, void* partial, void* lora, void* inj,
    int M, int N, int use_combine, int splits, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (A == nullptr || B == nullptr || partial == nullptr || lora == nullptr) return -80;
    if (use_combine && inj == nullptr) return -81;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid((M + 31) / 32, (N + 31) / 32, splits);
    int total = M * N;
    #define LD_WMMA(SP) \
        hc_wmma_down_kernel<SP><<<grid, 128, 0, st>>>( \
            (const __mt_bfloat16*)A, (const __mt_bfloat16*)B, (float*)partial, M, N); \
        hc_wmma_down_epilogue<SP><<<(total + 255) / 256, 256, 0, st>>>( \
            (const float*)partial, (__mt_bfloat16*)lora, (__mt_bfloat16*)inj, M, N, use_combine)
    if (splits == 4) { LD_WMMA(4); }
    else if (splits == 8) { LD_WMMA(8); }
    else if (splits == 16) { LD_WMMA(16); }
    else if (splits == 32) { LD_WMMA(32); }
    else return -82;
    #undef LD_WMMA
    return (int)musaGetLastError();
}

extern "C" int hc_wmma_up_gate_launch(
    const void* lora, const void* up_weight, const void* xn, void* block_input,
    int M, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (lora == nullptr || up_weight == nullptr || xn == nullptr
        || block_input == nullptr) return -83;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid((M + 31) / 32, HIDDEN_N / 16);
    hc_wmma_up_gate_kernel<<<grid, 32, 0, st>>>(
        (const __mt_bfloat16*)lora, (const __mt_bfloat16*)up_weight,
        (const __mt_bfloat16*)xn, (__mt_bfloat16*)block_input, M);
    return (int)musaGetLastError();
}

extern "C" int hc_wmma_down_gemm_only(int splits,const void* A,const void* B,void* partial,int M,int N,void* stream_ptr){
    if(M<=0) return 0; musaStream_t st=(musaStream_t)stream_ptr;
    dim3 grid((M+31)/32,(N+31)/32,splits);
    #define G(SP) hc_wmma_down_kernel<SP><<<grid,128,0,st>>>((const __mt_bfloat16*)A,(const __mt_bfloat16*)B,(float*)partial,M,N)
    if(splits==4) G(4); else if(splits==8) G(8); else if(splits==16) G(16); else if(splits==32) G(32);
    #undef G
    return (int)musaGetLastError();
}
extern "C" int hc_wmma_down_epi_only(int splits,const void* partial,void* lora,void* inj,int M,int N,int uc,void* stream_ptr){
    if(M<=0) return 0; musaStream_t st=(musaStream_t)stream_ptr; int total=M*N;
    #define E(SP) hc_wmma_down_epilogue<SP><<<(total+255)/256,256,0,st>>>((const float*)partial,(__mt_bfloat16*)lora,(__mt_bfloat16*)inj,M,N,uc)
    if(splits==4) E(4); else if(splits==8) E(8); else if(splits==16) E(16); else if(splits==32) E(32);
    #undef E
    return (int)musaGetLastError();
}
