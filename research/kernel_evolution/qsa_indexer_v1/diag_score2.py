import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def ev(fn,n=10,warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize(); g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
PAGE=136; PTW=128; COLS=PTW*PAGE; REQS=64; QLEN=3; BN=64; NW=2
k=torch.randn((REQS*PTW+4, PAGE, 1, 128),device='musa',dtype=torch.bfloat16)*0.5
bt=torch.empty((REQS,PTW),device='musa',dtype=torch.int32)
for r in range(REQS): bt[r]=torch.arange(PTW,device='musa',dtype=torch.int32)+r*PTW
qbuf=torch.randn((REQS*QLEN,4,128),device='musa',dtype=torch.bfloat16)
vis=torch.full((REQS*QLEN,),16640,device='musa',dtype=torch.int32)
pos=torch.full((REQS*QLEN,),66560,device='musa',dtype=torch.int64)
logits=torch.empty((REQS*QLEN,COLS),device='musa',dtype=torch.float32)
grid=(REQS, triton.cdiv(COLS,BN))

@triton.jit
def kv(x,q_buf_ptr,k_cache_ptr,block_table_ptr,visible_ptr,logits_ptr,PAGE:tl.constexpr,PTW:tl.constexpr,COLS:tl.constexpr,STRIDE_KB:tl.constexpr,STRIDE_KT:tl.constexpr,QLEN:tl.constexpr,HEADS:tl.constexpr,HEAD_DIM:tl.constexpr,BN:tl.constexpr,TPP:tl.constexpr,EVICT:tl.constexpr,VR:tl.constexpr):
    req=tl.program_id(0); tile_base=tl.program_id(1)*TPP
    dims=tl.arange(0,HEAD_DIM); cols_off=tl.arange(0,BN)
    for it in tl.range(0,TPP):
        cols=(tile_base+it)*BN+cols_off
        live=cols<COLS
        pg=cols//PAGE; off=cols-pg*PAGE
        phys=tl.load(block_table_ptr+req*PTW+pg,mask=live,other=-1)
        ok=live&(phys>=0)
        if EVICT:
            keys=tl.load(k_cache_ptr+phys.to(tl.int64)[:,None]*STRIDE_KB+off[:,None].to(tl.int64)*STRIDE_KT+dims[None,:],mask=ok[:,None],other=0.0,eviction_policy="evict_first").to(tl.float32)
        else:
            keys=tl.load(k_cache_ptr+phys.to(tl.int64)[:,None]*STRIDE_KB+off[:,None].to(tl.int64)*STRIDE_KT+dims[None,:],mask=ok[:,None],other=0.0).to(tl.float32)
        for t in tl.static_range(0,QLEN):
            row_t=req*QLEN+t
            v_t=16640 if VR==0 else tl.load(visible_ptr+row_t)
            q_base=q_buf_ptr+row_t.to(tl.int64)*4*HEAD_DIM
            acc01=tl.zeros((BN,),dtype=tl.float32)
            for h in tl.static_range(0,2):
                qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
                dot=tl.sum(keys*qv[None,:],axis=1)
                acc01+=tl.maximum(dot,0.0)
            acc23=tl.zeros((BN,),dtype=tl.float32)
            for h in tl.static_range(2,4):
                qv=tl.load(q_base+h*HEAD_DIM+dims).to(tl.float32)
                dot=tl.sum(keys*qv[None,:],axis=1)
                acc23+=tl.maximum(dot,0.0)
            tl.store(logits_ptr+row_t.to(tl.int64)*COLS+cols,acc01+acc23,mask=live)
configs=[
 ('base_tpp1_noload', 1, False, 0),
 ('tpp2', 2, False, 0),
 ('evict', 1, True, 0),
 ('visload', 1, False, 1),
]
for name,tpp,evict,vr in configs:
    g=(REQS, triton.cdiv(COLS,BN*tpp))
    def fn(): kv[g](0,qbuf,k,bt,vis,logits,PAGE=PAGE,PTW=PTW,COLS=COLS,STRIDE_KB=PAGE*128,STRIDE_KT=128,QLEN=QLEN,HEADS=4,HEAD_DIM=128,BN=BN,TPP=tpp,EVICT=evict,VR=vr,num_warps=NW)
    try: print(name, f"{ev(fn):.3f} ms")
    except Exception as e: print(name,'ERR',type(e).__name__,str(e)[:200])
