// HC/QSA v2: single-32-lane WMMA group per block (MUSA warp = 128 threads,
// WMMA fragment is 32-lane), larger tiles for weight/A reuse, split-K.
// Down: A[M,8192] x B[272,8192]^T -> partial[splits,Mpad,Npad] fp32.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace mtmusa::wmma;

#define HC_N 4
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

template<int BM, int BN, int BK, int THREADS, int SPLITS>
__global__ void __launch_bounds__(THREADS) hc_down_fast_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N, int Mpad, int Npad)
{
    constexpr int NR = BM / 16;
    constexpr int NC = BN / 16;
    constexpr int NACC = NR * NC;
    constexpr int K = HYPER_D;
    constexpr int KCH = K / SPLITS;
    constexpr int AVECS = BM * BK / 8;
    constexpr int BVECS = BN * BK / 8;
    __shared__ __mt_bfloat16 sA[BM][BK];
    __shared__ __mt_bfloat16 sB[BN][BK];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int split = blockIdx.z;
    const int k_begin = split * KCH;
    const int k_end = k_begin + KCH;

    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> a[NR];
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, col_major> b[NC];
    fragment<accumulator, 16, 16, 16, float> c[NACC];
    if (tid < 32) {
        #pragma unroll
        for (int i = 0; i < NACC; ++i) fill_fragment(c[i], 0.0f);
    }
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        #pragma unroll
        for (int vec = tid; vec < AVECS; vec += THREADS) {
            int r = vec / (BK / 8);
            int cc = (vec % (BK / 8)) * 8;
            int row = row0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < M) v = *reinterpret_cast<const uint4*>(
                A + (int64_t)row * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sA[r][cc]) = v;
        }
        #pragma unroll
        for (int vec = tid; vec < BVECS; vec += THREADS) {
            int r = vec / (BK / 8);
            int cc = (vec % (BK / 8)) * 8;
            int col = col0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (col < N) v = *reinterpret_cast<const uint4*>(
                B + (int64_t)col * K + k0 + cc);
            *reinterpret_cast<uint4*>(&sB[r][cc]) = v;
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                #pragma unroll
                for (int i = 0; i < NR; ++i)
                    load_matrix_sync(a[i], &sA[i * 16][kk], BK);
                #pragma unroll
                for (int j = 0; j < NC; ++j)
                    load_matrix_sync(b[j], &sB[j * 16][kk], BK);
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
        for (int i = 0; i < NR; ++i) {
            int row = row0 + i * 16;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                int col = col0 + j * 16;
                float* dst = partial + ((int64_t)split * Mpad + row) * Npad + col;
                store_matrix_sync(dst, c[i * NC + j], Npad, mem_row_major);
            }
        }
    }
}

// Epilogue variants: COLS_PER_THREAD, THREADS, splits.
template<int SPLITS, int CPT, int THREADS>
__global__ void __launch_bounds__(THREADS) hc_down_epi_fast_kernel(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M, int N, int Mpad, int Npad, int use_combine)
{
    const int idx = blockIdx.x * THREADS + threadIdx.x;
    const int ncols = N / CPT;
    const int total = M * ncols;
    if (idx >= total) return;
    const int row = idx / ncols;
    const int c0 = (idx - row * ncols) * CPT;
    float vs[CPT];
    #pragma unroll
    for (int q = 0; q < CPT; ++q) vs[q] = 0.f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float* p = partial + ((int64_t)s * Mpad + row) * Npad + c0;
        #pragma unroll
        for (int q = 0; q < CPT; ++q) vs[q] += p[q];
    }
    if (c0 + CPT <= LORA_N) {
        #pragma unroll
        for (int q = 0; q < CPT; ++q) {
            float bv = bf2f(f2bf(vs[q]));
            float x = bv / (float)HC_N;
            lora[(int64_t)row * LORA_N + c0 + q] = f2bf(x / (1.0f + expf(-x)));
        }
    } else if (use_combine && c0 < LORA_N + HC_N) {
        #pragma unroll
        for (int q = 0; q < CPT; ++q) {
            int col = c0 + q;
            if (col >= LORA_N && col < LORA_N + HC_N)
                inj[(int64_t)row * HC_N + (col - LORA_N)] = f2bf(vs[q]);
        }
    }
}

extern "C" int hc_down_fast_gemm_launch(
    int cfg, const void* A, const void* B, void* partial,
    int M, int N, int Mpad, int Npad, int splits, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (A == nullptr || B == nullptr || partial == nullptr) return -90;
    musaStream_t st = (musaStream_t)stream_ptr;
    #define DEF_CASE(CFG, BM_, BN_, BK_, TH_, SP_) \
        if (cfg == CFG) { \
            if (splits != SP_) return -91; \
            dim3 g((Mpad + BM_ - 1) / BM_, (Npad + BN_ - 1) / BN_, SP_); \
            hc_down_fast_kernel<BM_, BN_, BK_, TH_, SP_><<<g, TH_, 0, st>>>( \
                (const __mt_bfloat16*)A, (const __mt_bfloat16*)B, (float*)partial, \
                M, N, Mpad, Npad); \
            return (int)musaGetLastError(); \
        }
    DEF_CASE(20, 64, 64, 32, 32, 16)
    DEF_CASE(21, 64, 64, 32, 128, 16)
    DEF_CASE(22, 64, 64, 32, 128, 8)
    DEF_CASE(23, 64, 64, 32, 128, 32)
    DEF_CASE(24, 64, 64, 64, 128, 16)
    DEF_CASE(25, 64, 32, 32, 128, 16)
    DEF_CASE(26, 64, 32, 32, 128, 8)
    DEF_CASE(27, 32, 64, 32, 128, 16)
    DEF_CASE(28, 32, 32, 32, 128, 16)
    DEF_CASE(29, 64, 64, 32, 32, 8)
    DEF_CASE(30, 64, 32, 32, 32, 16)
    DEF_CASE(31, 32, 64, 32, 32, 16)
    DEF_CASE(32, 128, 32, 32, 128, 16)
    DEF_CASE(33, 32, 128, 32, 128, 16)
    DEF_CASE(34, 64, 64, 32, 256, 16)
    DEF_CASE(35, 64, 64, 32, 256, 8)
    #undef DEF_CASE
    return -92;
}

extern "C" int hc_down_fast_epi_launch(
    int epid, int splits, const void* partial, void* lora, void* inj,
    int M, int N, int Mpad, int Npad, int use_combine, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (partial == nullptr || lora == nullptr) return -93;
    if (use_combine && inj == nullptr) return -94;
    musaStream_t st = (musaStream_t)stream_ptr;
    #define EPI_LAUNCH(SP_, CPT_, TH_) { \
        int total = M * (N / CPT_); \
        int blocks = (total + TH_ - 1) / TH_; \
        hc_down_epi_fast_kernel<SP_, CPT_, TH_><<<blocks, TH_, 0, st>>>( \
            (const float*)partial, (__mt_bfloat16*)lora, (__mt_bfloat16*)inj, \
            M, N, Mpad, Npad, use_combine); \
        return (int)musaGetLastError(); }
    #define EPI_CFG(EPID, SP_, CPT_, TH_) \
        if (epid == EPID && splits == SP_) EPI_LAUNCH(SP_, CPT_, TH_)
    EPI_CFG(0, 8, 4, 256) EPI_CFG(0, 16, 4, 256) EPI_CFG(0, 32, 4, 256) EPI_CFG(0, 4, 4, 256)
    EPI_CFG(1, 8, 1, 256) EPI_CFG(1, 16, 1, 256) EPI_CFG(1, 32, 1, 256) EPI_CFG(1, 4, 1, 256)
    EPI_CFG(2, 8, 1, 128) EPI_CFG(2, 16, 1, 128) EPI_CFG(2, 32, 1, 128) EPI_CFG(2, 4, 1, 128)
    EPI_CFG(3, 8, 2, 256) EPI_CFG(3, 16, 2, 256) EPI_CFG(3, 32, 2, 256) EPI_CFG(3, 4, 2, 256)
    EPI_CFG(4, 8, 4, 128) EPI_CFG(4, 16, 4, 128) EPI_CFG(4, 32, 4, 128) EPI_CFG(4, 4, 4, 128)
    EPI_CFG(5, 8, 2, 128) EPI_CFG(5, 16, 2, 128) EPI_CFG(5, 32, 2, 128) EPI_CFG(5, 4, 2, 128)
    #undef EPI_CFG
    #undef EPI_LAUNCH
    return -95;
}

extern "C" int hc_down_fast_launch(
    int cfg, const void* A, const void* B, void* partial,
    void* lora, void* inj, int M, int N, int Mpad, int Npad,
    int use_combine, int splits, void* stream_ptr)
{
    int rc = hc_down_fast_gemm_launch(cfg, A, B, partial, M, N, Mpad, Npad, splits, stream_ptr);
    if (rc != 0) return rc;
    return hc_down_fast_epi_launch(0, splits, partial, lora, inj, M, N, Mpad, Npad, use_combine, stream_ptr);
}
