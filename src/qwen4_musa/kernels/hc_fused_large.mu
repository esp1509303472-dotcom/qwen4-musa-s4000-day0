// HC/QSA large-M HyperConnection kernels (M in ~[9, 1024]; tuned for
// Qwen4 production capture shapes M=64, M=192, M=256; TM=4, TN=4).
// Site path: combine_norm -> split-K down+silu -> up GEMM -> gate_mix.
// (Small M<=8 keeps the 3-kernel path in libhc_fused.so.)
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>
#include <mma.h>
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
// Large combine_norm / grouped_gemma_rmsnorm: grid (HC, M), 256 threads.
// Each block handles 8 contiguous elems/thread over one stream of one token.
// Optionally supports a row-strided injection tensor (original vLLM split
// returns injection with row stride 272).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) hc_combine_norm_large_kernel(
    const __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ inject_in,
    int64_t inject_row_stride,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ hidden_out,
    __mt_bfloat16* __restrict__ xn_out,
    int M, int is_mix, float eps)
{
    __shared__ float s_red[8];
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
                float x = bf2f(inject_in[(int64_t)m * inject_row_stride + stream]);
                v = 2.0f / (1.0f + expf(-x / (float)HC_N));
            }
            s_inj = v;
        }
        __syncthreads();
    }
    uint4 rv = *reinterpret_cast<const uint4*>(residual + dbase);
    float rf[8]; unpack_u4(rv, rf);
    float ox[8];
    float local_sq = 0.0f;
    if (is_mix) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) { ox[q] = rf[q]; local_sq += rf[q] * rf[q]; }
    } else {
        uint4 bv = *reinterpret_cast<const uint4*>(block_output + hbase);
        float bf[8]; unpack_u4(bv, bf);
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
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_rrms = rsqrtf(tot / (float)HIDDEN_N + eps);
    }
    __syncthreads();
    float rrms = s_rrms;
    uint4 wv = *reinterpret_cast<const uint4*>(norm_weight + stream * HIDDEN_N + h0);
    float wf[8]; unpack_u4(wv, wf);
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
// Tiled scalar BF16->FP32 GEMM with split-K, shared float tiles.
// Tile BM=64, BN=64, BK=32, 256 threads, each thread 4x4 outputs, float4
// shared loads along K, unrolled 4.
// ---------------------------------------------------------------------------
template<int BM, int BN, int BK, int THREADS, int TM, int TN, int SPLITS, int KTOT>
__global__ void __launch_bounds__(THREADS) hc_gemm_splitk_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N)
{
    constexpr int BKP = BK + 4;
    constexpr int HX = BN / TN;
    const int tid = threadIdx.x;
    const int tx = tid % HX;
    const int ty = tid / HX;
    __shared__ float sA[BM][BKP];
    __shared__ float sB[BN][BKP];
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int split = blockIdx.z;
    constexpr int KCH = KTOT / SPLITS;
    const int k_begin = split * KCH;
    const int k_end = k_begin + KCH;
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        for (int base = 0; base < BM * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, c = linear % BK;
            int row = row0 + r;
            float f[8];
            if (row < M) {
                uint4 v = *reinterpret_cast<const uint4*>(A + (int64_t)row * KTOT + k0 + c);
                unpack_u4(v, f);
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = 0.0f;
            }
            *reinterpret_cast<float4*>(&sA[r][c]) = *reinterpret_cast<float4*>(&f[0]);
            *reinterpret_cast<float4*>(&sA[r][c + 4]) = *reinterpret_cast<float4*>(&f[4]);
        }
        for (int base = 0; base < BN * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, c = linear % BK;
            int col = col0 + r;
            float f[8];
            if (col < N) {
                uint4 v = *reinterpret_cast<const uint4*>(B + (int64_t)col * KTOT + k0 + c);
                unpack_u4(v, f);
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = 0.0f;
            }
            *reinterpret_cast<float4*>(&sB[r][c]) = *reinterpret_cast<float4*>(&f[0]);
            *reinterpret_cast<float4*>(&sB[r][c + 4]) = *reinterpret_cast<float4*>(&f[4]);
        }
        __syncthreads();
        #pragma unroll 4
        for (int kk = 0; kk < BK; kk += 4) {
            float4 av[TM], bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i] = *reinterpret_cast<const float4*>(&sA[ty + i * (BM / TM)][kk]);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const float4*>(&sB[tx + j * (BN / TN)][kk]);
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = row0 + ty + i * (BM / TM);
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int col = col0 + tx + j * (BN / TN);
                if (col < N) {
                    partial[((int64_t)split * M + row) * N + col] = acc[i][j];
                }
            }
        }
    }
}

template<int SPLITS>
__global__ void hc_down_epilogue_kernel(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ lora,
    __mt_bfloat16* __restrict__ inj,
    int M, int n_out, int use_combine)
{
#ifdef MUSA_BARRIER_ALIGN
    // Keep adjacent kernels in the mp_22 barrier scheduling class (~19 us/switch).
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * n_out;
    if (idx >= total) return;
    int row = idx / n_out, col = idx - row * n_out;
    float v = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) v += partial[((int64_t)s * M + row) * n_out + col];
    if (col < LORA_N) {
        float bv = bf2f(f2bf(v));
        float x = bv / (float)HC_N;
        lora[(int64_t)row * LORA_N + col] = f2bf(x / (1.0f + expf(-x)));
    } else if (use_combine) {
        int ii = col - LORA_N;
        if (ii < HC_N) inj[(int64_t)row * HC_N + ii] = f2bf(v);
    }
}

template<int SPLITS>
__global__ void hc_up_epilogue_kernel(
    const float* __restrict__ partial,
    __mt_bfloat16* __restrict__ gate_out,
    int M, int N)
{
#ifdef MUSA_BARRIER_ALIGN
    // Keep adjacent kernels in the mp_22 barrier scheduling class (~19 us/switch).
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int row = idx / N, col = idx - row * N;
    float v = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) v += partial[((int64_t)s * M + row) * N + col];
    gate_out[idx] = f2bf(v);
}

// Simple up GEMM (no split-K: K=256, N=8192 gives ample blocks) writing BF16.
template<int BM, int BN, int BK, int THREADS, int TM, int TN, int K>
__global__ void __launch_bounds__(THREADS) hc_up_gemm_kernel(
    const __mt_bfloat16* __restrict__ A,
    const __mt_bfloat16* __restrict__ B,
    __mt_bfloat16* __restrict__ C,
    int M)
{
    constexpr int BKP = BK + 4;
    constexpr int HX = BN / TN;
    const int tid = threadIdx.x;
    const int tx = tid % HX;
    const int ty = tid / HX;
    __shared__ float sA[BM][BKP];
    __shared__ float sB[BN][BKP];
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int base = 0; base < BM * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, c = linear % BK;
            int row = row0 + r;
            float f[8];
            if (row < M) {
                uint4 v = *reinterpret_cast<const uint4*>(A + (int64_t)row * K + k0 + c);
                unpack_u4(v, f);
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = 0.0f;
            }
            *reinterpret_cast<float4*>(&sA[r][c]) = *reinterpret_cast<float4*>(&f[0]);
            *reinterpret_cast<float4*>(&sA[r][c + 4]) = *reinterpret_cast<float4*>(&f[4]);
        }
        for (int base = 0; base < BN * BK / 8; base += THREADS) {
            int linear = (base + tid) * 8;
            int r = linear / BK, c = linear % BK;
            const __mt_bfloat16* p = B + (int64_t)(col0 + r) * K + k0 + c;
            uint4 v = *reinterpret_cast<const uint4*>(p);
            float f[8]; unpack_u4(v, f);
            *reinterpret_cast<float4*>(&sB[r][c]) = *reinterpret_cast<float4*>(&f[0]);
            *reinterpret_cast<float4*>(&sB[r][c + 4]) = *reinterpret_cast<float4*>(&f[4]);
        }
        __syncthreads();
        #pragma unroll 4
        for (int kk = 0; kk < BK; kk += 4) {
            float4 av[TM], bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i] = *reinterpret_cast<const float4*>(&sA[ty + i * (BM / TM)][kk]);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const float4*>(&sB[tx + j * (BN / TN)][kk]);
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = fmaf(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = fmaf(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = fmaf(av[i].w, bv[j].w, acc[i][j]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = row0 + ty + i * (BM / TM);
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int col = col0 + tx + j * (BN / TN);
                C[(int64_t)row * (HIDDEN_N * HC_N) + col] = f2bf(acc[i][j]);
            }
        }
    }
}

// Fused gate mix: for each token and h, sum_s sigmoid(gate[s*H+h])*xn[s*H+h]/4
__global__ void __launch_bounds__(256) hc_gate_mix_large_kernel(
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    // No-sync dummy shared: keeps this kernel in MUSA shared-memory class so
    // it does not pay the ~19us zero-shared <-> shared transition penalty.
    __shared__ volatile uint32_t _sm_pad[4];
    uint32_t _pi=(uint32_t)threadIdx.x & 3u;
    _sm_pad[_pi]=(uint32_t)(threadIdx.x + blockIdx.x + 1u);
    __syncthreads();
    uint32_t _keep=_sm_pad[_pi];
    if(_keep==0xDEADBEEFu) block_input[0]=f2bf((float)_keep);
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= HIDDEN_N) return;
    int m = blockIdx.y;
    if (m >= M) return;
    const int64_t base = (int64_t)m * HYPER_D + h;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < HC_N; ++s) {
        int64_t idx = base + (int64_t)s * HIDDEN_N;
        float g = bf2f(gate[idx]);
        float x = bf2f(xn[idx]);
        acc += (1.0f / (1.0f + __expf(-g))) * x;
    }
    block_input[(int64_t)m * HIDDEN_N + h] = f2bf(acc * 0.25f);
}

// ---------------------------------------------------------------------------
// Extern C launches
// ---------------------------------------------------------------------------
extern "C" int hc_large_combine_norm_launch(
    const void* residual, const void* block_output, void* inject_in, int64_t inject_row_stride,
    const void* norm_weight, void* hidden_out, void* xn_out,
    int M, int is_mix, float eps, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (residual == nullptr || norm_weight == nullptr || xn_out == nullptr) return -70;
    if (!is_mix && block_output == nullptr) return -71;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(HC_N, M);
    hc_combine_norm_large_kernel<<<grid, 256, 0, st>>>(
        (const __mt_bfloat16*)residual,
        (const __mt_bfloat16*)block_output,
        (const __mt_bfloat16*)inject_in,
        inject_row_stride,
        (const __mt_bfloat16*)norm_weight,
        (__mt_bfloat16*)hidden_out,
        (__mt_bfloat16*)xn_out,
        M, is_mix, eps);
    return (int)musaGetLastError();
}

extern "C" int hc_large_down_launch(
    const void* xn, const void* down_weight, void* partial,
    void* lora_out, void* inject_out,
    int M, int n_down_rows, int use_combine_out, int splits, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (xn == nullptr || down_weight == nullptr || partial == nullptr
        || lora_out == nullptr) return -72;
    if (use_combine_out && inject_out == nullptr) return -73;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid((M + 63) / 64, (n_down_rows + 63) / 64, splits);
    int total = M * n_down_rows;
    #define LD_SP(SP) \
        hc_gemm_splitk_kernel<64,64,32,256,4,4,SP,8192><<<grid,256,0,st>>>( \
            (const __mt_bfloat16*)xn,(const __mt_bfloat16*)down_weight,(float*)partial,M,n_down_rows); \
        hc_down_epilogue_kernel<SP><<<(total+255)/256,256,0,st>>>( \
            (const float*)partial,(__mt_bfloat16*)lora_out,(__mt_bfloat16*)inject_out,M,n_down_rows,use_combine_out)
    if (splits == 4) { LD_SP(4); }
    else if (splits == 8) { LD_SP(8); }
    else if (splits == 16) { LD_SP(16); }
    else if (splits == 32) { LD_SP(32); }
    else return -74;
    #undef LD_SP
    return (int)musaGetLastError();
}

extern "C" int hc_large_up_launch(
    const void* lora_in, const void* up_weight, void* gate_out,
    int M, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (lora_in == nullptr || up_weight == nullptr || gate_out == nullptr) return -75;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid((M + 63) / 64, HIDDEN_N * HC_N / 64);
    hc_up_gemm_kernel<64,64,32,256,4,4,256><<<grid,256,0,st>>>(
        (const __mt_bfloat16*)lora_in, (const __mt_bfloat16*)up_weight,
        (__mt_bfloat16*)gate_out, M);
    return (int)musaGetLastError();
}

extern "C" int hc_large_gate_mix_launch(
    const void* gate, const void* xn, void* block_input, int M, void* stream_ptr)
{
    if (M <= 0) return 0;
    if (gate == nullptr || xn == nullptr || block_input == nullptr) return -76;
    musaStream_t st = (musaStream_t)stream_ptr;
    dim3 grid(HIDDEN_N / 256, M);
    hc_gate_mix_large_kernel<<<grid, 256, 0, st>>>(
        (const __mt_bfloat16*)gate, (const __mt_bfloat16*)xn,
        (__mt_bfloat16*)block_input, M);
    return (int)musaGetLastError();
}

// ---------------------------------------------------------------------------
// retiled HC fused up GEMM + gate_mix (bf16 exact vs MUDNN up + gate_mix).
// Fixed config for M<=64: BM=32, BH=16 (BN=4*BH=64), BK=64, 4 warps 2x2.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void hh_load_frag_a(fragment<matrix_a,16,16,16,__mt_bfloat16,row_major>& a,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&a);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void hh_load_frag_b(fragment<matrix_b,16,16,16,__mt_bfloat16,col_major>& b,const uint32_t* p){
    uint4 v=*reinterpret_cast<const uint4*>(p); uint32_t* f=reinterpret_cast<uint32_t*>(&b);
    f[0]=v.x; f[1]=v.y; f[2]=v.z; f[3]=v.w;
}
__device__ __forceinline__ void hh_put_chunk(uint32_t* dbase,uint4 v0,uint4 v1){
    *reinterpret_cast<uint2*>(dbase+0)=make_uint2(v0.x,v1.x);
    *reinterpret_cast<uint2*>(dbase+4)=make_uint2(v0.y,v1.y);
    *reinterpret_cast<uint2*>(dbase+8)=make_uint2(v0.z,v1.z);
    *reinterpret_cast<uint2*>(dbase+12)=make_uint2(v0.w,v1.w);
}
namespace hhup {
constexpr int BM=32, BH=16, BN=HC_N*BH, BK=64, NW=4, NWM=2, NWN=2, PAD=4;
constexpr int THREADS=NW*128, K=LORA_N, KCHUNKS=BK/16;
constexpr int NA=BM*KCHUNKS, NB=BN*KCHUNKS, NT=NA+NB;
constexpr int WTM=BM/NWM, WTN=BN/NWN, NR=WTM/16, NC=WTN/16, FSTRIDE=128+PAD;
constexpr int SA_WORDS=(BM/16)*KCHUNKS*FSTRIDE, SB_WORDS=(BN/16)*KCHUNKS*FSTRIDE;
constexpr int TILE_WORDS=BM*BN;
constexpr int SMEM_WORDS=((SA_WORDS+SB_WORDS)>TILE_WORDS)?(SA_WORDS+SB_WORDS):TILE_WORDS;
}
__global__ void __launch_bounds__(hhup::THREADS) hh_up_gate_kernel(
    const __mt_bfloat16* __restrict__ lora,
    const __mt_bfloat16* __restrict__ up_weight,
    const __mt_bfloat16* __restrict__ xn,
    __mt_bfloat16* __restrict__ block_input,
    int M)
{
    using namespace hhup;
    __shared__ __align__(32) uint32_t smem[SMEM_WORDS];
    const int tid=threadIdx.x, wid=tid>>7, ltid=tid&127;
    const int row0=blockIdx.x*BM;
    const int hbase=blockIdx.y*BH;
    const int wm=wid/NWN, wn=wid%NWN;
    const int wrow0=wm*WTM, wcol0=wn*WTN;
    const int wrowb=wrow0>>4, wcolb=wcol0>>4;
    fragment<accumulator,16,16,16,float> c[NR*NC];
    #pragma unroll
    for(int i=0;i<NR*NC;++i) fill_fragment(c[i],0.f);
    const bool inb=tid<NT;
    const bool isA=tid<NA;
    int lidx=isA?tid:(tid-NA); if(!inb) lidx=0;
    int rowlocal=lidx/KCHUNKS, kc=lidx%KCHUNKS;
    int sidx=0, hl=0;
    if(!isA){ sidx=rowlocal/BH; hl=rowlocal%BH; }
    int grow=isA?(row0+rowlocal):(sidx*HIDDEN_N+hbase+hl);
    bool valid=inb && (isA ? (grow<M) : true);
    int rowb=rowlocal>>4,lr=rowlocal&15,hi=lr>>3,r=lr&7;
    int frag_base=(rowb*KCHUNKS+kc)*FSTRIDE;
    uint32_t* dbase=smem+(isA?0:SA_WORDS)+frag_base+r*16+(hi<<1);
    const __mt_bfloat16* gbase=valid?((isA?lora:up_weight)+(int64_t)grow*K+kc*16):nullptr;
    if(inb && !valid){ uint2 z=make_uint2(0,0); *(uint2*)(dbase+0)=z; *(uint2*)(dbase+4)=z; *(uint2*)(dbase+8)=z; *(uint2*)(dbase+12)=z; }
    for(int k0=0;k0<K;k0+=BK){
        if(valid){
            uint4 v0=*reinterpret_cast<const uint4*>(gbase+k0);
            uint4 v1=*reinterpret_cast<const uint4*>(gbase+k0+8);
            hh_put_chunk(dbase,v0,v1);
        }
        __syncthreads();
        if(ltid<32){
            int lane=ltid;
            const uint32_t* sA=smem; const uint32_t* sB=smem+SA_WORDS;
            #pragma unroll
            for(int kk=0;kk<KCHUNKS;++kk){
                fragment<matrix_a,16,16,16,__mt_bfloat16,row_major> af[NR];
                #pragma unroll
                for(int i=0;i<NR;++i) hh_load_frag_a(af[i],sA+(((wrowb+i)*KCHUNKS+kk)*FSTRIDE+lane*4));
                #pragma unroll
                for(int j=0;j<NC;++j){
                    fragment<matrix_b,16,16,16,__mt_bfloat16,col_major> bf;
                    hh_load_frag_b(bf,sB+(((wcolb+j)*KCHUNKS+kk)*FSTRIDE+lane*4));
                    #pragma unroll
                    for(int i=0;i<NR;++i) mma_sync(c[i*NC+j],af[i],bf,c[i*NC+j]);
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
    float* tile=reinterpret_cast<float*>(smem);
    if(ltid<32){
        #pragma unroll
        for(int i=0;i<NR;++i)
            #pragma unroll
            for(int j=0;j<NC;++j)
                store_matrix_sync(tile+(wrow0+i*16)*BN+(wcol0+j*16),c[i*NC+j],BN,mem_row_major);
    }
    __syncthreads();
    for(int idx=tid; idx<BM*BH; idx+=THREADS){
        int rr=idx/BH, hh=idx-rr*BH;
        int row=row0+rr;
        if(row>=M) continue;
        const int64_t xbase=(int64_t)row*HYPER_D+hbase+hh;
        float acc=0.0f;
        #pragma unroll
        for(int s=0;s<HC_N;++s){
            float g=bf2f(f2bf(tile[rr*BN+s*BH+hh]));
            float x=bf2f(xn[xbase+(int64_t)s*HIDDEN_N]);
            acc+=(1.0f/(1.0f+__expf(-g)))*x;
        }
        block_input[(int64_t)row*HIDDEN_N+hbase+hh]=f2bf(acc*0.25f);
    }
}
extern "C" int hh_up_gate_launch(
    const void* lora,const void* up_weight,const void* xn,void* block_input,
    int M,void* stream_ptr)
{
    if(M<=0) return 0;
    if(lora==nullptr||up_weight==nullptr||xn==nullptr||block_input==nullptr) return -84;
    musaStream_t st=(musaStream_t)stream_ptr;
    dim3 grid((M+hhup::BM-1)/hhup::BM, HIDDEN_N/hhup::BH);
    hh_up_gate_kernel<<<grid,hhup::THREADS,0,st>>>(
        (const __mt_bfloat16*)lora,(const __mt_bfloat16*)up_weight,
        (const __mt_bfloat16*)xn,(__mt_bfloat16*)block_input,M);
    return (int)musaGetLastError();
}
