import torch, triton, triton.language as tl

@triton.jit
def dot_loop(a_ptr,b_ptr,c_ptr,iters,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,NW:tl.constexpr):
    pid=tl.program_id(0)
    am=tl.arange(0,BM); an=tl.arange(0,BN); ak=tl.arange(0,BK)
    a=tl.load(a_ptr+am[:,None]*BK+ak[None,:])
    b=tl.load(b_ptr+ak[:,None]*BN+an[None,:])
    acc=tl.zeros((BM,BN),tl.float32)
    for i in range(iters):
        acc=tl.dot(a,b,acc)
        a = a + 1.0
    tl.store(c_ptr+pid*BM*BN+am[:,None]*BN+an[None,:], acc.to(tl.bfloat16))

@triton.jit
def attn_loop(q_ptr,k_ptr,v_ptr,o_ptr,iters,BM:tl.constexpr,BN:tl.constexpr,D:tl.constexpr):
    am=tl.arange(0,BM); an=tl.arange(0,BN); ad=tl.arange(0,D)
    q=tl.load(q_ptr+am[:,None]*D+ad[None,:])
    acc=tl.zeros((BM,D),tl.float32)
    m=tl.zeros((BM,),tl.float32)
    for i in range(iters):
        k=tl.load(k_ptr+an[:,None]*D+ad[None,:])
        v=tl.load(v_ptr+an[:,None]*D+ad[None,:])
        s=tl.dot(q,tl.trans(k))
        m2=tl.maximum(m,tl.max(s,1))
        p=tl.math.exp2(s-m2[:,None])
        acc=tl.dot(p.to(tl.bfloat16),v,acc)
        m=m2
    tl.store(o_ptr+am[:,None]*D+ad[None,:],acc.to(tl.bfloat16))

def bench(fn,iters=10):
    for _ in range(3): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/iters

if __name__=='__main__':
    torch.musa.set_device(0)
    # dot throughput test: 64 programs, each loops 1000 -> enough work
    for BM,BN,BK in [(16,32,256),(16,64,256),(64,64,64),(64,64,256),(128,64,64)]:
        a=torch.randn(BM,BK,dtype=torch.bfloat16,device='musa')
        b=torch.randn(BK,BN,dtype=torch.bfloat16,device='musa')
        c=torch.empty(64,BM,BN,dtype=torch.bfloat16,device='musa')
        it=200
        try:
            fn=lambda: dot_loop[(64,)](a,b,c,it,BM=BM,BN=BN,BK=BK,NW=8,num_warps=8,num_stages=2)
            ms=bench(fn,20)
            flops=64*it*2*BM*BN*BK
            print(f"dot {BM}x{BN}x{BK} 64cta: {ms:.3f} ms {flops/ms/1e6:.1f} GFLOPS", flush=True)
        except Exception as ex:
            print('dot err',BM,BN,BK,type(ex).__name__,str(ex)[:120], flush=True)
    # attn loop: 64 programs each loop 16 tiles (like 1024 tokens bn64) D=256
    BM=16; BN=64; D=256
    q=torch.randn(BM,D,dtype=torch.bfloat16,device='musa')
    k=torch.randn(BN,D,dtype=torch.bfloat16,device='musa')
    v=torch.randn(BN,D,dtype=torch.bfloat16,device='musa')
    o=torch.empty(64,BM,D,dtype=torch.bfloat16,device='musa')
    for it in [1,16]:
        fn=lambda: attn_loop[(64,)](q,k,v,o,it,BM=BM,BN=BN,D=D,num_warps=8,num_stages=2)
        ms=bench(fn,20)
        flops=64*it*4*BM*BN*D
        print(f"attn BM16 BN64 D256 it{it}: {ms:.4f} ms {flops/ms/1e6:.1f} GFLOPS", flush=True)
