#include <musa_runtime.h>
__global__ void empty_k(float* p){ if(threadIdx.x==999999) p[0]=1.f; }
extern "C" int launch_empty(int n,void* p,void* st){
    musaStream_t s=(musaStream_t)st;
    for(int i=0;i<n;++i) empty_k<<<1,32,0,s>>>((float*)p);
    return (int)musaGetLastError();
}
