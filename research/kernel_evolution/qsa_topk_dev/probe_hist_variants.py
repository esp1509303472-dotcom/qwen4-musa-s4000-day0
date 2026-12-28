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
def max_kernel(logits_ptr, visible_ptr, out_ptr, stride, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK); mx=-1e30
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        s=tl.load(logits_ptr+row*stride+cols, mask=cols<nvalid, other=-1e30)
        mx=tl.maximum(mx, tl.max(s,axis=0))
    tl.store(out_ptr+row,mx)

@triton.jit(do_not_specialize=["K","stride"])
def count_k(logits_ptr, visible_ptr, thr_ptr, out_ptr, stride, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK); cnt=0
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        s=tl.load(logits_ptr+row*stride+cols, mask=cols<nvalid, other=-1.0)
        cnt += tl.sum((s>thr).to(tl.int32), axis=0)
    tl.store(out_ptr+row,cnt)

@triton.jit(do_not_specialize=["K","stride"])
def hist_matrix(logits_ptr, visible_ptr, hist_ptr, stride, K,
                NBINS: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK)
    bins=tl.arange(0,NBINS)
    hist=tl.zeros((NBINS,),dtype=tl.int32)
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=0.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        b=((key>>(32-BITS))&(NBINS-1)).to(tl.int32)
        hist += tl.sum((valid[:,None] & (b[:,None]==bins[None,:])).to(tl.int32), axis=0)
    tl.store(hist_ptr+row*NBINS+tl.arange(0,NBINS), hist)

@triton.jit(do_not_specialize=["K","stride"])
def hist_static(logits_ptr, visible_ptr, hist_ptr, stride, K,
                NBINS: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK)
    hi=tl.arange(0,NBINS)
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=0.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        b=((key>>(32-BITS))&(NBINS-1)).to(tl.int32)
        # accumulate over whole row across chunks by storing? We'll sum per chunk then update global via atomic? Instead one program K row; do all chunks and per chunk sum static bins
        for j in tl.static_range(0,NBINS):
            pass

@triton.jit(do_not_specialize=["K","stride"])
def hist_bitpack(logits_ptr, visible_ptr, hist_ptr, stride, K,
                 BITS: tl.constexpr, BLOCK: tl.constexpr):
    # supports NBINS=32 (5 bits): 8 uint64 accumulators, 4 16-bit lanes each
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK)
    a0=tl.zeros((),dtype=tl.uint64); a1=tl.zeros((),dtype=tl.uint64)
    a2=tl.zeros((),dtype=tl.uint64); a3=tl.zeros((),dtype=tl.uint64)
    a4=tl.zeros((),dtype=tl.uint64); a5=tl.zeros((),dtype=tl.uint64)
    a6=tl.zeros((),dtype=tl.uint64); a7=tl.zeros((),dtype=tl.uint64)
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=0.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        b=((key>>(32-BITS))&31).to(tl.int64)
        v=valid.to(tl.int64)
        # group = b>>2, lane=b&3
        sh=((b&3)*16).to(tl.uint64)
        one=(tl.full((BLOCK,),1,dtype=tl.uint64)<<sh)*v.to(tl.uint64)
        g=b>>2
        a0 += tl.sum(tl.where(g==0,one,0),axis=0)
        a1 += tl.sum(tl.where(g==1,one,0),axis=0)
        a2 += tl.sum(tl.where(g==2,one,0),axis=0)
        a3 += tl.sum(tl.where(g==3,one,0),axis=0)
        a4 += tl.sum(tl.where(g==4,one,0),axis=0)
        a5 += tl.sum(tl.where(g==5,one,0),axis=0)
        a6 += tl.sum(tl.where(g==6,one,0),axis=0)
        a7 += tl.sum(tl.where(g==7,one,0),axis=0)
    # store unpacked 32 bins (locally just store 8 accs for timing)
    tl.store(hist_ptr+row*8+0,a0.to(tl.int32))

M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
thr=torch.full((M,),10.0,device='musa',dtype=torch.float32)
out=torch.empty((M,),device='musa',dtype=torch.float32)
out2=torch.empty((M,),device='musa',dtype=torch.int32)
histbuf=torch.empty((M,1024),device='musa',dtype=torch.int32)
for blk in [512,1024,2048]:
  for nw in [2,4,8]:
    print(f"max blk={blk} nw={nw}: {graph_ev(lambda: max_kernel[(M,)](logits,vis,out,logits.stride(0),K,BLOCK=blk,num_warps=nw)):.4f}")
for blk in [512,1024,2048]:
  for nw in [2,4,8]:
    print(f"count blk={blk} nw={nw}: {graph_ev(lambda: count_k[(M,)](logits,vis,thr,out2,logits.stride(0),K,BLOCK=blk,num_warps=nw)):.4f}")
for bits in [4,5,6]:
  nb=1<<bits
  for blk in [256,512,1024]:
    for nw in [2,4,8]:
      try:
        t=graph_ev(lambda: hist_matrix[(M,)](logits,vis,histbuf,logits.stride(0),K,NBINS=nb,BITS=bits,BLOCK=blk,num_warps=nw))
        print(f"hist_matrix bits={bits} bins={nb} blk={blk} nw={nw}: {t:.4f}")
      except Exception as ex:
        print("FAIL",bits,blk,nw,type(ex).__name__,str(ex)[:80])
for bits in [5]:
  for blk in [256,512,1024]:
    for nw in [2,4,8]:
      try:
        t=graph_ev(lambda: hist_bitpack[(M,)](logits,vis,histbuf,logits.stride(0),K,BITS=bits,BLOCK=blk,num_warps=nw))
        print(f"hist_bitpack bits={bits} blk={blk} nw={nw}: {t:.4f}")
      except Exception as ex:
        print("FAIL bitpack",bits,blk,nw,type(ex).__name__,str(ex)[:100])
