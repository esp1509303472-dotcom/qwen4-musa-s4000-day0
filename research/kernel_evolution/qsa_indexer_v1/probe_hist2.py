import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def graph_ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit
def atom_hist_k(x_ptr, hist_ptr, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,BLOCK)
    for c in tl.range(0, tl.cdiv(K,BLOCK)):
        cols=c*BLOCK+offs
        x=tl.load(x_ptr+row*K+cols, mask=cols<K, other=0)
        tl.atomic_add(hist_ptr+row*256+x, 1, mask=cols<K)

@triton.jit
def cmp_hist_k(x_ptr, hist_ptr, K, BLOCK: tl.constexpr, NBINS: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,BLOCK)
    bins=tl.arange(0,NBINS)
    h=tl.zeros((NBINS,),dtype=tl.int32)
    for c in tl.range(0, tl.cdiv(K,BLOCK)):
        cols=c*BLOCK+offs
        m=cols<K
        x=tl.load(x_ptr+row*K+cols, mask=m, other=0)
        h += tl.sum((x[:,None]==bins[None,:]).to(tl.int32), axis=0)
    tl.store(hist_ptr+row*NBINS+bins, h)

M=192; K=17408
torch.manual_seed(0)
x=torch.randint(0,256,(M,K),device='musa',dtype=torch.int32)
hist=torch.zeros((M,256),device='musa',dtype=torch.int32)
def fn_atom():
    hist.zero_()
    atom_hist_k[(M,)](x,hist,K,BLOCK=1024,num_warps=4)
fn_atom(); torch.musa.synchronize()
print("atom sum", hist.sum().item(), "expect", M*K, "max", hist.max().item())
print("atom_hist time:", graph_ev(fn_atom))
for BLOCK in [512,1024,2048]:
  for nw in [1,2,4]:
    def fn(): cmp_hist_k[(M,)](x,hist,K,BLOCK=BLOCK,NBINS=16,num_warps=nw)
    try:
        fn(); torch.musa.synchronize()
        print(f"cmp16 BLOCK={BLOCK} nw={nw}: {graph_ev(fn):.4f} ms")
    except Exception as e: print("err",BLOCK,nw,str(e)[:100])
for NB,BLOCK,nw in [(32,1024,4),(64,1024,4),(256,1024,4)]:
    def fn(): cmp_hist_k[(M,)](x,hist,K,BLOCK=BLOCK,NBINS=NB,num_warps=nw)
    try:
        fn(); torch.musa.synchronize(); print(f"cmp{NB} nw={nw}: {graph_ev(fn):.4f} ms")
    except Exception as e: print("err",NB,e,str(e)[:100])
