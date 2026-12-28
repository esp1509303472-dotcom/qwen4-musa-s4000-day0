import os, torch, triton, triton.language as tl, struct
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
def collect_k(logits_ptr, visible_ptr, thr_ptr, cand_ptr, cnt_ptr, stride, K,
              CAP: tl.constexpr, BLOCK: tl.constexpr, PACK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK)
    out_pos=0
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs; valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=thr)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        if PACK:
            low=0xFFFFFFFF-cols.to(tl.int64)
            centered=key.to(tl.int64)-0x80000000
            val=(centered<<32)|low
            tl.store(cand_ptr+row*CAP+target, val, mask=match&(target<CAP))
        else:
            tl.store(cand_ptr+row*CAP+target, cols.to(tl.int64), mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    tl.store(cnt_ptr+row,out_pos)

@triton.jit(do_not_specialize=["K","stride"])
def collect_atomic_k(logits_ptr, visible_ptr, thr_ptr, cand_ptr, cnt_ptr, stride, K,
                     CAP: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK)
    z=tl.zeros((BLOCK,),dtype=tl.int32)
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs; valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=thr)
        pos=tl.atomic_add(cnt_ptr+row+z, match.to(tl.int32), mask=match)
        low=0xFFFFFFFF-cols.to(tl.int64)
        centered=key.to(tl.int64)-0x80000000
        val=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+pos, val, mask=match&(pos<CAP))

@triton.jit
def sort_k(cand_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr):
    row=tl.program_id(0)
    co=tl.arange(0,CAP)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    tl.store(out_ptr+row*TOPK+co, srt.to(tl.int32), mask=co<TOPK)

@triton.jit
def select512_k(cand_ptr, tmp_ptr, n_ptr, BITS: tl.constexpr, CAP: tl.constexpr, TOPK: tl.constexpr):
    # candidate-level bitwise select: find threshold among packed cand keys; simplistic timing proxy
    row=tl.program_id(0)
    co=tl.arange(0,CAP)
    keys=tl.load(cand_ptr+row*CAP+co)
    krem=TOPK
    prefix=tl.zeros((),dtype=tl.int64)
    for b in tl.static_range(0,BITS):
        sh=64-BITS+b
        cnt=tl.sum((((keys>>sh)==prefix)).to(tl.int32),axis=0) # dummy dependent reduction
        prefix=prefix|((cnt.to(tl.int64)&1)<<sh)
    tl.store(tmp_ptr+row,prefix)

@triton.jit(do_not_specialize=["K","stride"])
def collect_sort_fused(logits_ptr, visible_ptr, thr_ptr, cand_ptr, cnt_ptr, out_ptr, stride, K,
                       CAP: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK)
    out_pos=0
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs; valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=thr)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        low=0xFFFFFFFF-cols.to(tl.int64)
        centered=key.to(tl.int64)-0x80000000
        val=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+target, val, mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    tl.store(cnt_ptr+row,out_pos)
    tl.debug_barrier()
    co=tl.arange(0,CAP)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    tl.store(out_ptr+row*TOPK+co, srt.to(tl.int32), mask=co<TOPK)

@triton.jit(do_not_specialize=["K","stride"])
def sample_hist_k(logits_ptr, visible_ptr, hist_ptr, stride, K,
                  SAMPLE: tl.constexpr, STRIDE: tl.constexpr, NBINS: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    offs=tl.arange(0,BLOCK); bins=tl.arange(0,NBINS)
    # sample every STRIDE-th element; gather with strided cols
    sidx=tl.arange(0,SAMPLE)
    cols=sidx*STRIDE
    valid=cols<nvalid
    score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=0.0).to(tl.float32)
    # linear bins relative to fixed range [-16,16]? dummy for timing
    b=tl.maximum(tl.minimum(((score+16.0)*(NBINS/32.0)).to(tl.int32),NBINS-1),0)
    hist=tl.sum((valid[:,None]&(b[:,None]==bins[None,:])).to(tl.int32),axis=0)
    tl.store(hist_ptr+row*NBINS+bins,hist)

M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
thr=torch.full((M,),0,device='musa',dtype=torch.uint32)
u=struct.unpack('I',struct.pack('f',7.5))[0]; thr.fill_(u|0x80000000)
cand=torch.empty((M,1024),device='musa',dtype=torch.int64)
cnt=torch.zeros((M,),device='musa',dtype=torch.int32)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
tmp=torch.empty((M,),device='musa',dtype=torch.int64)
hist=torch.empty((M,64),device='musa',dtype=torch.int32)
for blk in [1024,2048,4096]:
 for nw in [2,4,8]:
  for pack in [True,False]:
    try:
      t=graph_ev(lambda: collect_k[(M,)](logits,vis,thr,cand,cnt,logits.stride(0),K,CAP=1024,BLOCK=blk,PACK=pack,num_warps=nw))
      print(f"collect blk={blk} nw={nw} pack={pack}: {t:.4f}")
    except Exception as ex: print("FAIL collect",blk,nw,pack,type(ex).__name__,str(ex)[:80])
for blk in [512,1024]:
 for nw in [2,4,8]:
    try:
      cnt.zero_()
      def fn():
          collect_atomic_k[(M,)](logits,vis,thr,cand,cnt,logits.stride(0),K,CAP=1024,BLOCK=blk,num_warps=nw)
      # need zero cnt each iteration in graph; include memset? skip timing zero
      t=graph_ev(fn)
      print(f"collect_atomic blk={blk} nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL atomic",blk,nw,type(ex).__name__,str(ex)[:100])
for cap in [1024]:
  for nw in [4,8]:
    print(f"sort cap={cap} nw={nw}: {graph_ev(lambda: sort_k[(M,)](cand,out,CAP=cap,TOPK=512,num_warps=nw)):.4f}")
for bits in [12,16,32]:
  for nw in [2,4]:
    print(f"selectproxy bits={bits} nw={nw}: {graph_ev(lambda: select512_k[(M,)](cand,tmp,cnt,BITS=bits,CAP=1024,TOPK=512,num_warps=nw)):.4f}")
print("fused collect+sort blk1024 nw4:", graph_ev(lambda: collect_sort_fused[(M,)](logits,vis,thr,cand,cnt,out,logits.stride(0),K,CAP=1024,TOPK=512,BLOCK=1024,num_warps=4)))
for sample,stride,blk,nw in [(512,32,512,4),(1024,16,1024,4),(1024,16,1024,4),(2048,8,2048,4)]:
  try:
    t=graph_ev(lambda: sample_hist_k[(M,)](logits,vis,hist,logits.stride(0),K,SAMPLE=sample,STRIDE=stride,NBINS=32,BLOCK=blk,num_warps=nw))
    print(f"sample_hist sample={sample} stride={stride} nw={nw}: {t:.4f}")
  except Exception as ex: print("FAIL sample",sample,stride,type(ex).__name__,str(ex)[:80])
