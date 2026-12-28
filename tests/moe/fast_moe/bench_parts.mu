#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float bits_to_float(uint32_t u){union{uint32_t u;float f;}x;x.u=u;return x.f;}
__device__ __forceinline__ __mt_bfloat16 f2bf(float f){return __float2bfloat16_rn(f);}
__device__ __forceinline__ void load4_bf16(const __mt_bfloat16* p, float& a, float& b, float& c, float& d){
    uint2 v=*reinterpret_cast<const uint2*>(p);
    a=bits_to_float((v.x&0xFFFFu)<<16); b=bits_to_float(v.x&0xFFFF0000u);
    c=bits_to_float((v.y&0xFFFFu)<<16); d=bits_to_float(v.y&0xFFFF0000u);
}

__device__ __forceinline__ float4 load_f4(const float* p) { return *reinterpret_cast<const float4*>(p); }

// inner loop only: shared A/B initialized cheaply, 8 tiles of compute + barriers.
__global__ void __launch_bounds__(512, 3) inner_bench(float* out, int use_barrier) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 8192; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, lrow = tid & 63;
    float t0=0.f,t1=0.f,t2=0.f,t3=0.f,t4=0.f,t5=0.f,t6=0.f,t7=0.f;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        uint4 wv = *reinterpret_cast<const uint4*>(B_s + lrow * 128 + ((part ^ (lrow & 7)) * 16));
        const float* Arow = A_s + part * 36;
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            int wi = h >> 1;
            uint32_t word = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
            uint32_t hw = (word >> ((h & 1) * 16)) & 0xFFFFu;
            int off = h * 4;
            float wf0 = (float)((int)(hw & 0xFu) - 8);
            float wf1 = (float)((int)((hw >> 4) & 0xFu) - 8);
            float wf2 = (float)((int)((hw >> 8) & 0xFu) - 8);
            float wf3 = (float)((int)((hw >> 12) & 0xFu) - 8);
            { float4 a = load_f4(Arow + 0 * 288 + off); t0 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t0)))); }
            { float4 a = load_f4(Arow + 1 * 288 + off); t1 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t1)))); }
            { float4 a = load_f4(Arow + 2 * 288 + off); t2 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t2)))); }
            { float4 a = load_f4(Arow + 3 * 288 + off); t3 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t3)))); }
            { float4 a = load_f4(Arow + 4 * 288 + off); t4 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t4)))); }
            { float4 a = load_f4(Arow + 5 * 288 + off); t5 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t5)))); }
            { float4 a = load_f4(Arow + 6 * 288 + off); t6 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t6)))); }
            { float4 a = load_f4(Arow + 7 * 288 + off); t7 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t7)))); }
        }
        if (use_barrier) __syncthreads();
    }
    float s = t0+t1+t2+t3+t4+t5+t6+t7;
    if (s == 12345.f) out[0] = s;
}

// inner loop with same structure but weights not unpacked per-nibble (constant wf) to isolate unpack cost
__global__ void __launch_bounds__(512, 3) inner_bench_nounpack(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    __syncthreads();
    int part = tid >> 6;
    float t0=0.f,t1=0.f,t2=0.f,t3=0.f,t4=0.f,t5=0.f,t6=0.f,t7=0.f;
    const float* Arow = A_s + part * 36;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            int off = h * 4;
            float wf0=0.1f,wf1=0.2f,wf2=0.3f,wf3=0.4f;
            { float4 a = load_f4(Arow + 0 * 288 + off); t0 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t0)))); }
            { float4 a = load_f4(Arow + 1 * 288 + off); t1 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t1)))); }
            { float4 a = load_f4(Arow + 2 * 288 + off); t2 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t2)))); }
            { float4 a = load_f4(Arow + 3 * 288 + off); t3 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t3)))); }
            { float4 a = load_f4(Arow + 4 * 288 + off); t4 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t4)))); }
            { float4 a = load_f4(Arow + 5 * 288 + off); t5 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t5)))); }
            { float4 a = load_f4(Arow + 6 * 288 + off); t6 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t6)))); }
            { float4 a = load_f4(Arow + 7 * 288 + off); t7 = fmaf(wf0,a.x,fmaf(wf1,a.y,fmaf(wf2,a.z,fmaf(wf3,a.w,t7)))); }
        }
    }
    float s = t0+t1+t2+t3+t4+t5+t6+t7;
    if (s == 12345.f) out[0] = s;
}

// shared load + fma only (no unpack), 8 tokens x 64 loads per tile
__global__ void __launch_bounds__(512, 3) inner_bench_noloads(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    __syncthreads();
    int part = tid >> 6, lrow = tid & 63;
    float t0=0.f,t1=0.f,t2=0.f,t3=0.f,t4=0.f,t5=0.f,t6=0.f,t7=0.f;
    float4 a0 = load_f4(A_s + part * 36 + lrow % 4);
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            float wf0=0.1f,wf1=0.2f,wf2=0.3f,wf3=0.4f;
            t0=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t0))));
            t1=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t1))));
            t2=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t2))));
            t3=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t3))));
            t4=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t4))));
            t5=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t5))));
            t6=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t6))));
            t7=fmaf(wf0,a0.x,fmaf(wf1,a0.y,fmaf(wf2,a0.z,fmaf(wf3,a0.w,t7))));
        }
    }
    float s = t0+t1+t2+t3+t4+t5+t6+t7;
    if (s == 12345.f) out[0] = s;
}

extern "C" int launch_inner(float* out, int mode, int nblocks, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (mode == 0) inner_bench<<<nblocks, 512, 17408, st>>>(out, 1);
    else if (mode == 1) inner_bench<<<nblocks, 512, 17408, st>>>(out, 0);
    else if (mode == 2) inner_bench_nounpack<<<nblocks, 512, 17408, st>>>(out);
    else inner_bench_noloads<<<nblocks, 512, 17408, st>>>(out);
    return (int)musaGetLastError();
}

__global__ void __launch_bounds__(512, 2) inner_bench_r2(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            int off = h * 4;
            float wg0=0.1f,wg1=0.2f,wg2=0.3f,wg3=0.4f;
            float wu0=0.5f,wu1=0.6f,wu2=0.7f,wu3=0.8f;
            #define DO_T(TT,GV,UV) do { \
                float4 a = load_f4(Arow + (TT)*288 + off); \
                GV = fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
                UV = fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); } while(0)
            DO_T(0,g0,u0); DO_T(1,g1,u1); DO_T(2,g2,u2); DO_T(3,g3,u3);
            DO_T(4,g4,u4); DO_T(5,g5,u5); DO_T(6,g6,u6); DO_T(7,g7,u7);
            #undef DO_T
        }
    }
    float s = g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if (s == 12345.f) out[0] = s;
}
extern "C" int launch_inner_r2(float* out, int nblocks, void* stream) {
    inner_bench_r2<<<nblocks, 512, 25600, (musaStream_t)stream>>>(out);
    return (int)musaGetLastError();
}

__global__ void __launch_bounds__(512, 2) inner_r2_unpack(const uint8_t* Bg, const __mt_bfloat16* Hg, __mt_bfloat16* out, int nblocks_dummy) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 16384; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    float tsg = 0.01f, tsu = 0.02f;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        uint4 wvg = *reinterpret_cast<const uint4*>(B_s + rg * 128 + ((part ^ (rg & 7)) * 16));
        int urow = 64 + rg;
        uint4 wvu = *reinterpret_cast<const uint4*>(B_s + urow * 128 + ((part ^ (urow & 7)) * 16));
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            int wi = h >> 1, sh = (h & 1) * 16;
            uint32_t wgword = (wi == 0) ? wvg.x : (wi == 1) ? wvg.y : (wi == 2) ? wvg.z : wvg.w;
            uint32_t wuword = (wi == 0) ? wvu.x : (wi == 1) ? wvu.y : (wi == 2) ? wvu.z : wvu.w;
            uint32_t hwg = (wgword >> sh) & 0xFFFFu;
            uint32_t hwu = (wuword >> sh) & 0xFFFFu;
            float wg0 = (float)((int)(hwg & 0xFu) - 8) * tsg;
            float wg1 = (float)((int)((hwg >> 4) & 0xFu) - 8) * tsg;
            float wg2 = (float)((int)((hwg >> 8) & 0xFu) - 8) * tsg;
            float wg3 = (float)((int)((hwg >> 12) & 0xFu) - 8) * tsg;
            float wu0 = (float)((int)(hwu & 0xFu) - 8) * tsu;
            float wu1 = (float)((int)((hwu >> 4) & 0xFu) - 8) * tsu;
            float wu2 = (float)((int)((hwu >> 8) & 0xFu) - 8) * tsu;
            float wu3 = (float)((int)((hwu >> 12) & 0xFu) - 8) * tsu;
            int off = h * 4;
            #define DO_T2(TT,GV,UV) do { \
                float4 a = load_f4(Arow + (TT)*288 + off); \
                GV = fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
                UV = fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); } while(0)
            DO_T2(0,g0,u0); DO_T2(1,g1,u1); DO_T2(2,g2,u2); DO_T2(3,g3,u3);
            DO_T2(4,g4,u4); DO_T2(5,g5,u5); DO_T2(6,g6,u6); DO_T2(7,g7,u7);
            #undef DO_T2
        }
    }
    float s = g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if (s == 12345.f) out[0] = *reinterpret_cast<__mt_bfloat16*>(&s);
}

__global__ void __launch_bounds__(512, 2) stage13_only(const __mt_bfloat16* hidden, const uint8_t* w13,
    const float* s13, const int32_t* sorted_ids, const int32_t* expert_ids,
    int H, int I, int topk, int do_scale_load) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int m_block = blockIdx.x, i_chunk = blockIdx.y;
    int tid = threadIdx.x;
    int routes = 1536;
    if (m_block >= 294) return; // actual nblocks for M=192 seed
    int expert = expert_ids[m_block];
    if (expert < 0) return;
    if (do_scale_load) {
        for (int q = 0; q < 2; ++q) {
            int cid = q * 512 + tid;
            int srow = cid >> 3, schunk = cid & 7;
            int s_nrow = (srow < 64) ? (i_chunk * 64 + srow) : (I + i_chunk * 64 + (srow - 64));
            const float* sp = s13 + ((int64_t)expert * (2 * I) + s_nrow) * (H >> 6);
            float4 sv = *reinterpret_cast<const float4*>(sp + schunk * 4);
            float* d = A_s + srow * 33 + schunk * 4;
            d[0] = sv.x; d[1] = sv.y; d[2] = sv.z; d[3] = sv.w;
        }
        __syncthreads();
    }
    int64_t w_row_stride = H >> 1;
    for (int tile = 0; tile < H / 256; ++tile) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            int cid = q * 512 + tid;
            int brow = cid >> 3, bchunk = cid & 7;
            int b_nrow = (brow < 64) ? (i_chunk * 64 + brow) : (I + i_chunk * 64 + (brow - 64));
            const uint8_t* bp = w13 + ((int64_t)expert * (2 * I) + b_nrow) * w_row_stride + (int64_t)tile * 128 + bchunk * 16;
            uint4 bv = *reinterpret_cast<const uint4*>(bp);
            int phys = bchunk ^ (brow & 7);
            *reinterpret_cast<uint4*>(B_s + brow * 128 + phys * 16) = bv;
        }
        {
            int at = tid >> 6; int k0 = (tid & 63) * 4;
            float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
            int r = sorted_ids[m_block * 8 + at];
            if (r >= 0) {
                int tok = r / topk;
                load4_bf16(hidden + (int64_t)tok * H + (int64_t)tile * 256 + k0, a0,a1,a2,a3);
            }
            int part_idx = k0 >> 5, off = k0 & 31;
            *reinterpret_cast<float4*>(A_s + at * 288 + part_idx * 36 + off) = make_float4(a0,a1,a2,a3);
        }
        __syncthreads();
    }
    if (tid == 0 && B_s[0] == 255 && A_s[0] == 123.0f) ((__mt_bfloat16*)A_s)[0] = f2bf(1.f);
}
extern "C" int launch_inner_r2_unpack(const void* Bg, const void* Hg, void* out, int nblocks, void* stream) {
    inner_r2_unpack<<<nblocks, 512, 25600, (musaStream_t)stream>>>((const uint8_t*)Bg, (const __mt_bfloat16*)Hg, (__mt_bfloat16*)out, nblocks);
    return (int)musaGetLastError();
}
extern "C" int launch_stage13(const void* hidden, const void* w13, const void* s13,
    const void* sorted_ids, const void* expert_ids, int H, int I, int topk, int do_scale, void* stream) {
    dim3 g(416, I/64);
    stage13_only<<<g, 512, 25600, (musaStream_t)stream>>>((const __mt_bfloat16*)hidden, (const uint8_t*)w13,
        (const float*)s13, (const int32_t*)sorted_ids, (const int32_t*)expert_ids, H, I, topk, do_scale);
    return (int)musaGetLastError();
}

__device__ __forceinline__ float nib_magic(uint32_t hw, int i, float scale, float bias) {
    uint32_t u = 0x4B000000u | ((hw >> (i * 4)) & 0xFu);
    return fmaf(bits_to_float(u), scale, bias);
}
__device__ __forceinline__ float nib_magic_noscale(uint32_t hw, int i) {
    uint32_t u = 0x4B000000u | ((hw >> (i * 4)) & 0xFu);
    return bits_to_float(u) - 8388616.0f;
}
template<int MODE>
__global__ void __launch_bounds__(512, 2) inner_r2_magic(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 16384; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    float tsg = 0.01f, tsu = 0.02f;
    float bg = -8388616.0f * tsg, bu = -8388616.0f * tsu;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        uint4 wvg = *reinterpret_cast<const uint4*>(B_s + rg * 128 + ((part ^ (rg & 7)) * 16));
        int urow = 64 + rg;
        uint4 wvu = *reinterpret_cast<const uint4*>(B_s + urow * 128 + ((part ^ (urow & 7)) * 16));
        #pragma unroll 1
        for (int h = 0; h < 8; ++h) {
            int wi = h >> 1, sh = (h & 1) * 16;
            uint32_t wgword = (wi == 0) ? wvg.x : (wi == 1) ? wvg.y : (wi == 2) ? wvg.z : wvg.w;
            uint32_t wuword = (wi == 0) ? wvu.x : (wi == 1) ? wvu.y : (wi == 2) ? wvu.z : wvu.w;
            uint32_t hwg = (wgword >> sh) & 0xFFFFu;
            uint32_t hwu = (wuword >> sh) & 0xFFFFu;
            float wg0,wg1,wg2,wg3,wu0,wu1,wu2,wu3;
            if (MODE == 0) {
                wg0 = nib_magic(hwg,0,tsg,bg); wg1 = nib_magic(hwg,1,tsg,bg);
                wg2 = nib_magic(hwg,2,tsg,bg); wg3 = nib_magic(hwg,3,tsg,bg);
                wu0 = nib_magic(hwu,0,tsu,bu); wu1 = nib_magic(hwu,1,tsu,bu);
                wu2 = nib_magic(hwu,2,tsu,bu); wu3 = nib_magic(hwu,3,tsu,bu);
            } else if (MODE == 1) {
                wg0 = nib_magic_noscale(hwg,0); wg1 = nib_magic_noscale(hwg,1);
                wg2 = nib_magic_noscale(hwg,2); wg3 = nib_magic_noscale(hwg,3);
                wu0 = nib_magic_noscale(hwu,0); wu1 = nib_magic_noscale(hwu,1);
                wu2 = nib_magic_noscale(hwu,2); wu3 = nib_magic_noscale(hwu,3);
            } else {
                wg0=(float)((int)(hwg&0xF)-8); wg1=(float)((int)((hwg>>4)&0xF)-8);
                wg2=(float)((int)((hwg>>8)&0xF)-8); wg3=(float)((int)((hwg>>12)&0xF)-8);
                wu0=(float)((int)(hwu&0xF)-8); wu1=(float)((int)((hwu>>4)&0xF)-8);
                wu2=(float)((int)((hwu>>8)&0xF)-8); wu3=(float)((int)((hwu>>12)&0xF)-8);
            }
            int off = h * 4;
            #define DO_T3(TT,GV,UV) do { \
                float4 a = load_f4(Arow + (TT)*288 + off); \
                GV = fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
                UV = fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); } while(0)
            DO_T3(0,g0,u0); DO_T3(1,g1,u1); DO_T3(2,g2,u2); DO_T3(3,g3,u3);
            DO_T3(4,g4,u4); DO_T3(5,g5,u5); DO_T3(6,g6,u6); DO_T3(7,g7,u7);
            #undef DO_T3
        }
    }
    float s = g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if (s == 12345.f) out[0] = s;
}
template<int MODE>
__global__ void __launch_bounds__(512, 2) inner_r2_magic_u(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 16384; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    float tsg = 0.01f, tsu = 0.02f;
    float bg = -8388616.0f * tsg, bu = -8388616.0f * tsu;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        uint4 wvg = *reinterpret_cast<const uint4*>(B_s + rg * 128 + ((part ^ (rg & 7)) * 16));
        int urow = 64 + rg;
        uint4 wvu = *reinterpret_cast<const uint4*>(B_s + urow * 128 + ((part ^ (urow & 7)) * 16));
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            int wi = h >> 1, sh = (h & 1) * 16;
            uint32_t wgword = (wi == 0) ? wvg.x : (wi == 1) ? wvg.y : (wi == 2) ? wvg.z : wvg.w;
            uint32_t wuword = (wi == 0) ? wvu.x : (wi == 1) ? wvu.y : (wi == 2) ? wvu.z : wvu.w;
            uint32_t hwg = (wgword >> sh) & 0xFFFFu;
            uint32_t hwu = (wuword >> sh) & 0xFFFFu;
            float wg0,wg1,wg2,wg3,wu0,wu1,wu2,wu3;
            if (MODE == 0) {
                wg0 = nib_magic(hwg,0,tsg,bg); wg1 = nib_magic(hwg,1,tsg,bg);
                wg2 = nib_magic(hwg,2,tsg,bg); wg3 = nib_magic(hwg,3,tsg,bg);
                wu0 = nib_magic(hwu,0,tsu,bu); wu1 = nib_magic(hwu,1,tsu,bu);
                wu2 = nib_magic(hwu,2,tsu,bu); wu3 = nib_magic(hwu,3,tsu,bu);
            } else if (MODE == 1) {
                wg0 = nib_magic_noscale(hwg,0); wg1 = nib_magic_noscale(hwg,1);
                wg2 = nib_magic_noscale(hwg,2); wg3 = nib_magic_noscale(hwg,3);
                wu0 = nib_magic_noscale(hwu,0); wu1 = nib_magic_noscale(hwu,1);
                wu2 = nib_magic_noscale(hwu,2); wu3 = nib_magic_noscale(hwu,3);
            } else {
                wg0=(float)((int)(hwg&0xF)-8); wg1=(float)((int)((hwg>>4)&0xF)-8);
                wg2=(float)((int)((hwg>>8)&0xF)-8); wg3=(float)((int)((hwg>>12)&0xF)-8);
                wu0=(float)((int)(hwu&0xF)-8); wu1=(float)((int)((hwu>>4)&0xF)-8);
                wu2=(float)((int)((hwu>>8)&0xF)-8); wu3=(float)((int)((hwu>>12)&0xF)-8);
            }
            int off = h * 4;
            #define DO_T3(TT,GV,UV) do { \
                float4 a = load_f4(Arow + (TT)*288 + off); \
                GV = fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
                UV = fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); } while(0)
            DO_T3(0,g0,u0); DO_T3(1,g1,u1); DO_T3(2,g2,u2); DO_T3(3,g3,u3);
            DO_T3(4,g4,u4); DO_T3(5,g5,u5); DO_T3(6,g6,u6); DO_T3(7,g7,u7);
            #undef DO_T3
        }
    }
    float s = g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if (s == 12345.f) out[0] = s;
}
template<int MODE>
__global__ void __launch_bounds__(512, 2) inner_r2_magic_u2(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 16384; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    float tsg = 0.01f, tsu = 0.02f;
    float bg = -8388616.0f * tsg, bu = -8388616.0f * tsu;
    #pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        uint4 wvg = *reinterpret_cast<const uint4*>(B_s + rg * 128 + ((part ^ (rg & 7)) * 16));
        int urow = 64 + rg;
        uint4 wvu = *reinterpret_cast<const uint4*>(B_s + urow * 128 + ((part ^ (urow & 7)) * 16));
        #pragma unroll 2
        for (int h = 0; h < 8; ++h) {
            int wi = h >> 1, sh = (h & 1) * 16;
            uint32_t wgword = (wi == 0) ? wvg.x : (wi == 1) ? wvg.y : (wi == 2) ? wvg.z : wvg.w;
            uint32_t wuword = (wi == 0) ? wvu.x : (wi == 1) ? wvu.y : (wi == 2) ? wvu.z : wvu.w;
            uint32_t hwg = (wgword >> sh) & 0xFFFFu;
            uint32_t hwu = (wuword >> sh) & 0xFFFFu;
            float wg0,wg1,wg2,wg3,wu0,wu1,wu2,wu3;
            if (MODE == 0) {
                wg0 = nib_magic(hwg,0,tsg,bg); wg1 = nib_magic(hwg,1,tsg,bg);
                wg2 = nib_magic(hwg,2,tsg,bg); wg3 = nib_magic(hwg,3,tsg,bg);
                wu0 = nib_magic(hwu,0,tsu,bu); wu1 = nib_magic(hwu,1,tsu,bu);
                wu2 = nib_magic(hwu,2,tsu,bu); wu3 = nib_magic(hwu,3,tsu,bu);
            } else if (MODE == 1) {
                wg0 = nib_magic_noscale(hwg,0); wg1 = nib_magic_noscale(hwg,1);
                wg2 = nib_magic_noscale(hwg,2); wg3 = nib_magic_noscale(hwg,3);
                wu0 = nib_magic_noscale(hwu,0); wu1 = nib_magic_noscale(hwu,1);
                wu2 = nib_magic_noscale(hwu,2); wu3 = nib_magic_noscale(hwu,3);
            } else {
                wg0=(float)((int)(hwg&0xF)-8); wg1=(float)((int)((hwg>>4)&0xF)-8);
                wg2=(float)((int)((hwg>>8)&0xF)-8); wg3=(float)((int)((hwg>>12)&0xF)-8);
                wu0=(float)((int)(hwu&0xF)-8); wu1=(float)((int)((hwu>>4)&0xF)-8);
                wu2=(float)((int)((hwu>>8)&0xF)-8); wu3=(float)((int)((hwu>>12)&0xF)-8);
            }
            int off = h * 4;
            #define DO_T3(TT,GV,UV) do { \
                float4 a = load_f4(Arow + (TT)*288 + off); \
                GV = fmaf(wg0,a.x,fmaf(wg1,a.y,fmaf(wg2,a.z,fmaf(wg3,a.w,GV)))); \
                UV = fmaf(wu0,a.x,fmaf(wu1,a.y,fmaf(wu2,a.z,fmaf(wu3,a.w,UV)))); } while(0)
            DO_T3(0,g0,u0); DO_T3(1,g1,u1); DO_T3(2,g2,u2); DO_T3(3,g3,u3);
            DO_T3(4,g4,u4); DO_T3(5,g5,u5); DO_T3(6,g6,u6); DO_T3(7,g7,u7);
            #undef DO_T3
        }
    }
    float s = g0+g1+g2+g3+g4+g5+g6+g7+u0+u1+u2+u3+u4+u5+u6+u7;
    if (s == 12345.f) out[0] = s;
}
template<int MODE>
__global__ void __launch_bounds__(512, 2) inner_r2_magic_u2_u(float* out) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* A_s = reinterpret_cast<float*>(smem);
    uint8_t* B_s = smem + 9216;
    int tid = threadIdx.x;
    for (int i = tid; i < 8*288; i += 512) A_s[i] = (float)(i & 7) * 0.01f;
    for (int i = tid; i < 16384; i += 512) B_s[i] = (uint8_t)(i * 37);
    __syncthreads();
    int part = tid >> 6, rg = tid & 63;
    float g0=0.f,g1=0.f,g2=0.f,g3=0.f,g4=0.f,g5=0.f,g6=0.f,g7=0.f;
    float u0=0.f,u1=0.f,u2=0.f,u3=0.f,u4=0.f,u5=0.f,u6=0.f,u7=0.f;
    const float* Arow = A_s + part * 36;
    float tsg = 0.01f, tsu = 0.02f;
    float bg = -8388616.0f * tsg, bu = -8388616.0f * tsu;
    extern "C" int launch_inner_magic_u2(float* out, int mode, int nblocks, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (mode == 0) inner_r2_magic_u2<0><<<nblocks, 512, 25600, st>>>(out);
    else if (mode == 1) inner_r2_magic_u2<1><<<nblocks, 512, 25600, st>>>(out);
    else inner_r2_magic_u2<2><<<nblocks, 512, 25600, st>>>(out);
    return (int)musaGetLastError();
}
extern "C" int launch_inner_magic_u(float* out, int mode, int nblocks, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (mode == 0) inner_r2_magic_u<0><<<nblocks, 512, 25600, st>>>(out);
    else if (mode == 1) inner_r2_magic_u<1><<<nblocks, 512, 25600, st>>>(out);
    else inner_r2_magic_u<2><<<nblocks, 512, 25600, st>>>(out);
    return (int)musaGetLastError();
}
extern "C" int launch_inner_magic(float* out, int mode, int nblocks, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (mode == 0) inner_r2_magic<0><<<nblocks, 512, 25600, st>>>(out);
    else if (mode == 1) inner_r2_magic<1><<<nblocks, 512, 25600, st>>>(out);
    else inner_r2_magic<2><<<nblocks, 512, 25600, st>>>(out);
    return (int)musaGetLastError();
}
extern "C" int launch_inner_smem(float* out, int mode, int nblocks, int smem, void* stream) {
    musaStream_t st = (musaStream_t)stream;
    if (mode == 0) inner_bench<<<nblocks, 512, smem, st>>>(out, 1);
    else if (mode == 1) inner_bench<<<nblocks, 512, smem, st>>>(out, 0);
    else if (mode == 2) inner_bench_nounpack<<<nblocks, 512, smem, st>>>(out);
    else if (mode == 3) inner_bench_noloads<<<nblocks, 512, smem, st>>>(out);
    else if (mode == 4) inner_r2_magic<0><<<nblocks, 512, smem, st>>>(out);
    else if (mode == 5) inner_r2_magic<2><<<nblocks, 512, smem, st>>>(out);
    return (int)musaGetLastError();
}
