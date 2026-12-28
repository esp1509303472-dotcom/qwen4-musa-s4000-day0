import torch, triton, triton.language as tl, traceback

@triton.jit
def dot_loop(a_ptr,b_ptr,c_ptr,iters,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ak=tl.arange(0,BK)
    a=tl.load(a_ptr+am[:,None]*BK+ak[None,:])
    b=tl.load(b_ptr+ak[:,None]*BN+an[None,:])
    acc=tl.zeros((BM,BN),tl.float32)
    for i in range(iters):
        acc=tl.dot(a,b,acc)
    tl.store(c_ptr+pid*BM*BN+am[:,None]*BN+an[None,:], acc.to(tl.bfloat16))

@triton.jit
def dot_loop_nostage(a_ptr,b_ptr,c_ptr,iters,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ak=tl.arange(0,BK)
    a=tl.load(a_ptr+am[:,None]*BK+ak[None,:])
    b=tl.load(b_ptr+ak[:,None]*BN+an[None,:])
    acc=tl.zeros((BM,BN),tl.float32)
    for i in range(iters):
        acc=tl.dot(a,b,acc)
    tl.store(c_ptr+pid*BM*BN+am[:,None]*BN+an[None,:], acc.to(tl.bfloat16))

def bench(fn,iters=10):
    for _ in range(2): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/iters

if __name__=='__main__':
    torch.musa.set_device(0)
    for dt in [torch.bfloat16, torch.float16]:
      for BM,BN,BK,w in [(16,32,256,8),(16,64,256,8),(32,64,256,8),(64,64,64,8),(64,128,64,8),(128,128,64,8)]:
        try:
            a=torch.randn(BM,BK,dtype=dt,device='musa')
            b=torch.randn(BK,BN,dtype=dt,device='musa')
            c=torch.empty(64,BM,BN,dtype=dt,device='musa')
            it=200
            fn=lambda: dot_loop[(64,)](a,b,c,it,BM=BM,BN=BN,BK=BK,num_warps=w,num_stages=2)
            ms=bench(fn,10)
            flops=64*it*2*BM*BN*BK
            print(f"{dt} dot {BM}x{BN}x{BK} w{w}: {ms:.3f} ms {flops/ms/1e6:.1f} GFLOPS", flush=True)
        except Exception as ex:
            print(dt,BM,BN,BK,w,'ERR',type(ex).__name__,str(ex)[:300], flush=True)
