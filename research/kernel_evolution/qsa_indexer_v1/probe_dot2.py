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

PAGE=136; PTW=128; NUM_COLS=PTW*PAGE
REQS=64; BN=64; NQ=16; D=128
k=torch.randn((REQS*PTW*PAGE,D),device='musa',dtype=torch.bfloat16)
q=torch.randn((NQ,D),device='musa',dtype=torch.bfloat16)
o=torch.empty((REQS,NQ,NUM_COLS),device='musa',dtype=torch.float32)
grid=(REQS, triton.cdiv(NUM_COLS,BN))

@triton.jit
def load_only(k_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    phys=(req*PTW+pg).to(tl.int64)
    dims=tl.arange(0,D)
    keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
    s=tl.sum(keys.to(tl.float32),axis=1)
    tl.store(o_ptr + req*NUM_COLS + cols, s, mask=live)

@triton.jit
def dot_cur(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    phys=(req*PTW+pg).to(tl.int64)
    dims=tl.arange(0,D); nq=tl.arange(0,NQ)
    query=tl.load(q_ptr + nq[None,:]*D + dims[:,None])
    keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
    s=tl.dot(keys, query, out_dtype=tl.float32)
    tl.store(o_ptr + req*NQ*NUM_COLS + nq[None,:]*NUM_COLS + cols[:,None], s, mask=live[:,None])

@triton.jit
def dot_trans(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    phys=(req*PTW+pg).to(tl.int64)
    dims=tl.arange(0,D); nq=tl.arange(0,NQ)
    query=tl.load(q_ptr + nq[:,None]*D + dims[None,:])
    keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
    s=tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
    tl.store(o_ptr + req*NQ*NUM_COLS + nq[:,None]*NUM_COLS + cols[None,:], s, mask=live[None,:])

@triton.jit
def elem_k(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    phys=(req*PTW+pg).to(tl.int64)
    dims=tl.arange(0,D)
    keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0).to(tl.float32)
    for j in tl.static_range(0, NQ):
        qv=tl.load(q_ptr + j*D + dims).to(tl.float32)
        s=tl.sum(keys*qv[None,:], axis=1)
        tl.store(o_ptr + req*NQ*NUM_COLS + j*NUM_COLS + cols, s, mask=live)

for label,kern,nw in [('load_only',load_only,4),('dot_cur',dot_cur,4),('dot_trans',dot_trans,4),('elem',elem_k,4),('elem',elem_k,2),('elem',elem_k,8)]:
    def fn():
        if label=='load_only':
            kern[grid](k,o,PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,D=D,num_warps=nw)
        else:
            kern[grid](k,q,o,PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,D=D,NQ=NQ,num_warps=nw)
    try:
        ms=graph_ev(fn)
        print(f"{label} nw={nw}: {ms:.3f} ms -> {REQS*NUM_COLS*D*2/ms/1e6:.1f} GB/s")
    except Exception as e: print(label,nw,'ERR',type(e).__name__,str(e)[:200])

# tile loop over multiple tiles per program (same as TPP) to see if grid overhead
@triton.jit
def dot_cur_loop(k_ptr, q_ptr, o_ptr, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, NQ: tl.constexpr, TPP: tl.constexpr):
    req=tl.program_id(0); t0=tl.program_id(1)*TPP
    dims=tl.arange(0,D); nq=tl.arange(0,NQ)
    query=tl.load(q_ptr + nq[None,:]*D + dims[:,None])
    for it in tl.range(0,TPP):
        tile=t0+it
        cols=tile*BN+tl.arange(0,BN); live=cols<NUM_COLS
        pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
        phys=(req*PTW+pg).to(tl.int64)
        keys=tl.load(k_ptr + phys[:,None]*(PAGE_SIZE*D) + off[:,None]*D + dims[None,:], mask=live[:,None], other=0.0)
        s=tl.dot(keys, query, out_dtype=tl.float32)
        tl.store(o_ptr + req*NQ*NUM_COLS + nq[None,:]*NUM_COLS + cols[:,None], s, mask=live[:,None])
for TPP,BN in [(4,64),(8,64),(4,128),(8,32)]:
    g=(REQS, triton.cdiv(NUM_COLS,BN*TPP))
    def fn():
        dot_cur_loop[g](k,q,o,PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,D=D,NQ=NQ,TPP=TPP,num_warps=4)
    try:
        ms=graph_ev(fn); print(f"dot_loop BN={BN} TPP={TPP} grid={g}: {ms:.3f} ms -> {REQS*NUM_COLS*D*2/ms/1e6:.1f} GB/s")
    except Exception as e: print("loop err",BN,TPP,str(e)[:100])
