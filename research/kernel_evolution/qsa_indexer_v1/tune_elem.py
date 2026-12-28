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
PAGE=136; PTW=128; NUM_COLS=PTW*PAGE; REQS=64; D=128; QLEN=3; HEADS=4; M=REQS*QLEN
k=torch.randn((REQS*PTW*PAGE,D),device='musa',dtype=torch.bfloat16)
q=torch.randn((REQS*QLEN*HEADS,D),device='musa',dtype=torch.bfloat16)
o=torch.empty((M,NUM_COLS),device='musa',dtype=torch.float32)

@triton.jit
def elem_score(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr,
               BN: tl.constexpr, D: tl.constexpr, QLEN: tl.constexpr, HEADS: tl.constexpr,
               CONVERT_ONCE: tl.constexpr, TPP: tl.constexpr):
    req=tl.program_id(0); t0=tl.program_id(1)*TPP
    dims=tl.arange(0,D)
    for it in tl.range(0,TPP):
        tile=t0+it
        cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
        pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
        phys=(req*PTW+pg).to(tl.int64)
        kb=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
        kf=kb.to(tl.float32)
        for t in tl.static_range(0, QLEN):
            acc=tl.zeros((BN,),dtype=tl.float32)
            for h in tl.static_range(0, HEADS):
                qv=tl.load(q_ptr + ((req*QLEN+t)*HEADS+h)*D + dims).to(tl.float32)
                dot=tl.sum(kf*qv[None,:],axis=1)
                acc += tl.maximum(dot,0.0)
            row=req*QLEN+t
            tl.store(o_ptr + row*NUM_COLS + cols, acc, mask=live)

# sweep
for BN in [16,32,64,128]:
  for nw in [1,2,4]:
    for TPP in [1,2,4]:
      grid=(REQS, triton.cdiv(NUM_COLS,BN*TPP))
      def fn(): elem_score[grid](k,q,o,PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,D=D,QLEN=QLEN,HEADS=HEADS,CONVERT_ONCE=True,TPP=TPP,num_warps=nw)
      try:
        ms=graph_ev(fn)
        print(f"BN={BN:3d} nw={nw} TPP={TPP}: {ms:.3f} ms -> {REQS*NUM_COLS*D*2/ms/1e6:.1f} GB/s", flush=True)
      except Exception as e:
        print(f"BN={BN} nw={nw} TPP={TPP} ERR {type(e).__name__}: {str(e)[:80]}", flush=True)
