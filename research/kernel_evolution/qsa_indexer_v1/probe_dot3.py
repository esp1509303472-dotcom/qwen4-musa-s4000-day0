import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def graph_ev(fn, n=10, warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
PAGE=136; PTW=128; NUM_COLS=PTW*PAGE; REQS=64; D=128
k=torch.randn((REQS*PTW*PAGE,D),device='musa',dtype=torch.bfloat16)
@triton.jit
def dot_k(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    phys=(req*PTW+pg).to(tl.int64)
    dims=tl.arange(0,D); nq=tl.arange(0,NQ)
    query=tl.load(q_ptr + nq[None,:]*D + dims[:,None])
    keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
    s=tl.dot(keys, query, out_dtype=tl.float32)
    tl.store(o_ptr + req*NQ*NUM_COLS + nq[None,:]*NUM_COLS + cols[:,None], s, mask=live[:,None])

for dtype in [torch.bfloat16, torch.float16]:
    for NQ in [16,32,64]:
        q=torch.randn((NQ,D),device='musa',dtype=dtype)
        o=torch.empty((REQS,NQ,NUM_COLS),device='musa',dtype=torch.float32)
        for BN in [64,128]:
            grid=(REQS,triton.cdiv(NUM_COLS,BN))
            kk=k.to(dtype) if dtype!=torch.bfloat16 else k
            def fn(): dot_k[grid](kk,q,o,PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,D=D,NQ=NQ,num_warps=4)
            try:
                ms=graph_ev(fn)
                print(f"{dtype} NQ={NQ} BN={BN}: {ms:.3f} ms -> {REQS*NUM_COLS*D*2/ms/1e6:.1f} GB/s")
            except Exception as e: print(dtype,NQ,BN,'ERR',str(e)[:100])
