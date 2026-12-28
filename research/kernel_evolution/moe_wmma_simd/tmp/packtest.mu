#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
typedef __bf16 bf2v __attribute__((ext_vector_type(2)));
__global__ void k(const uint32_t* in, uint32_t* out) {
    uint32_t w = in[threadIdx.x];
    bf2v a = *reinterpret_cast<bf2v*>(&w);
    bf2v b = *reinterpret_cast<bf2v*>(&w);
    bf2v c = __musa_mul_b_bst2_vv(a, b);
    out[threadIdx.x] = *reinterpret_cast<uint32_t*>(&c);
}
__global__ void k2(const uint32_t* in, uint32_t* out) {
    uint32_t w = in[threadIdx.x];
    bf2v a = *reinterpret_cast<bf2v*>(&w);
    bf2v b = *reinterpret_cast<bf2v*>(&w);
    bf2v c = __musa_add_b_bst2_vv(a, b);
    out[threadIdx.x] = *reinterpret_cast<uint32_t*>(&c);
}
extern "C" int go(const void* in, void* out, int which, void* st){
    if (which==0) k<<<1,128,0,(musaStream_t)st>>>((const uint32_t*)in,(uint32_t*)out);
    else k2<<<1,128,0,(musaStream_t)st>>>((const uint32_t*)in,(uint32_t*)out);
    return (int)musaGetLastError();
}
