import torch, triton, triton.language as tl, os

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
    print("ENV ENABLE_MUSA_MMA=",os.environ.get('ENABLE_MUSA_MMA'),"DISABLE_SQMMA=",os.environ.get('DISABLE_SQMMA'), flush=True)
    D=256
    for BM,BN in [(16,32),(16,64),(32,64),(64,64)]:
        q=torch.randn(BM,D,dtype=torch.bfloat16,device='musa')
        k=torch.randn(BN,D,dtype=torch.bfloat16,device='musa')
        v=torch.randn(BN,D,dtype=torch.bfloat16,device='musa')
        o=torch.empty(64,BM,D,dtype=torch.bfloat16,device='musa')
        it=8
        try:
            fn=lambda: attn_loop[(64,)](q,k,v,o,it,BM=BM,BN=BN,D=D,num_warps=8,num_stages=2)
            ms=bench(fn,10)
            flops=64*it*4*BM*BN*D
            print(f"attn BM{BM} BN{BN} 64cta it{it}: {ms:.4f} ms {flops/ms/1e6:.1f} GFLOPS", flush=True)
        except Exception as ex:
            print('attn err',BM,BN,type(ex).__name__,str(ex)[:150], flush=True)
    for BM,BN,BK in [(16,32,256),(64,64,64),(64,64,256)]:
        a=torch.randn(BM,BK,dtype=torch.bfloat16,device='musa')
        b=torch.randn(BK,BN,dtype=torch.bfloat16,device='musa')
        c=torch.empty(64,BM,BN,dtype=torch.bfloat16,device='musa')
        it=100
        try:
            fn=lambda: dot_loop[(64,)](a,b,c,it,BM=BM,BN=BN,BK=BK,num_warps=8,num_stages=2)
            ms=bench(fn,10)
            flops=64*it*2*BM*BN*BK
            print(f"dot {BM}x{BN}x{BK}: {ms:.3f} ms {flops/ms/1e6:.1f} GFLOPS", flush=True)
        except Exception as ex:
            print('dot err',BM,BN,BK,type(ex).__name__,str(ex)[:150], flush=True)
