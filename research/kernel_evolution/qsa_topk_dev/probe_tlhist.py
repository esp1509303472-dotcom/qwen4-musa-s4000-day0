import os, torch, triton, triton.language as tl
os.environ["MUSA_VISIBLE_DEVICES"]="1"
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)

def graph_ev(fn, n=30, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit(do_not_specialize=["K","stride"])
def hist_kernel(logits_ptr, visible_ptr, hist_ptr, stride, K,
                NBINS: tl.constexpr, BLOCK: tl.constexpr, BITS: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row)
    nvalid=tl.minimum(K, visible)
    offs=tl.arange(0,BLOCK)
    hist=tl.zeros((NBINS,),dtype=tl.int32)
    num_chunks=tl.cdiv(nvalid, BLOCK)
    for c in tl.range(0,num_chunks):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=0.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
        if BITS == 32:
            b=(key>>24).to(tl.int32)
        else:
            b=(key>>(32-BITS)).to(tl.int32)
        b=tl.where(valid,b,0)
        hist += tl.histogram(b, NBINS)
        # subtract invalid padded count from bin0? not important bench
    tl.store(hist_ptr+row*NBINS+tl.arange(0,NBINS), hist)

@triton.jit(do_not_specialize=["K","stride"])
def max_kernel(logits_ptr, visible_ptr, out_ptr, stride, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK); mx=-1e30
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        s=tl.load(logits_ptr+row*stride+cols, mask=cols<nvalid, other=-1e30)
        mx=tl.maximum(mx, tl.max(s,axis=0))
    tl.store(out_ptr+row,mx)

M,K=192,17408
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
print("max scan:", graph_ev(lambda: max_kernel[(M,)](logits,vis,torch.empty((M,),device='musa'),logits.stride(0),K,BLOCK=1024,num_warps=4)))
histbuf=torch.empty((M,8192),device='musa',dtype=torch.int32)
for bits in [8,9,10,11,12,13]:
    nb=1<<bits
    for nw in [4,8]:
      for bc in [256,512,1024]:
        try:
            def fn():
                hist_kernel[(M,)](logits,vis,histbuf,logits.stride(0),K,NBINS=nb,BLOCK=bc,BITS=bits,num_warps=nw)
            t=graph_ev(fn)
            print(f"tl.histogram bits={bits} bins={nb} blk={bc} nw={nw}: {t:.4f} ms")
        except Exception as ex:
            print(f"FAIL bits={bits} bins={nb} blk={bc} nw={nw}: {type(ex).__name__} {str(ex)[:120]}")
