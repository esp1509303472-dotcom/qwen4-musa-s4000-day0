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

def eager_ev(fn, n=30, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit
def copy_k(x, y, N, stride, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    pid=tl.program_id(1)
    offs=pid*BLOCK+tl.arange(0,BLOCK)
    m=offs<N
    v=tl.load(x+row*stride+offs, mask=m)
    tl.store(y+row*stride+offs, v, mask=m)

@triton.jit(do_not_specialize=["K","stride"])
def radix_pass(logits_ptr, visible_ptr, prefix_ptr, krem_ptr, stride, K,
               SHIFT: tl.constexpr, TOPK: tl.constexpr, BLOCK_COLS: tl.constexpr,
               FIRST: tl.constexpr, NBINS: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row)
    if FIRST:
        k_rem=TOPK; prefix=tl.zeros((),dtype=tl.int64)
    else:
        k_rem=tl.load(krem_ptr+row); prefix=tl.load(prefix_ptr+row)
    ch_offs=tl.arange(0,BLOCK_COLS)
    bins=tl.arange(0,NBINS)
    hist=tl.zeros((NBINS,),dtype=tl.int32)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    for chunk in tl.range(0,num_chunks):
        cols=chunk*BLOCK_COLS+ch_offs
        valid=(cols<K)&(cols<visible)
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
        if FIRST:
            incl=valid
        else:
            incl=valid & ((key>>(SHIFT+4))==(prefix.to(tl.uint32)>>(SHIFT+4)))
        nib=((key>>SHIFT)&0xF).to(tl.int32)
        hist += tl.sum((incl[:,None] & (nib[:,None]==bins[None,:])).to(tl.int32), axis=0)
    total=tl.sum(hist,axis=0); cs=tl.cumsum(hist,axis=0); desc=total-cs+hist
    cond=(desc>=k_rem)&(hist>0)
    bucket=tl.max(tl.where(cond,bins,0),axis=0)
    above=tl.sum(tl.where(bins>bucket,hist,0),axis=0)
    k_rem=k_rem-above
    prefix=prefix|(bucket.to(tl.int64)<<SHIFT)
    tl.store(prefix_ptr+row,prefix); tl.store(krem_ptr+row,k_rem)

@triton.jit(do_not_specialize=["K","stride"])
def collect_sort(logits_ptr, visible_ptr, prefix_ptr, cand_ptr, out_ptr, stride, K,
                 TOPK: tl.constexpr, CAP: tl.constexpr, BLOCK_COLS: tl.constexpr,
                 DO_SORT: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row)
    threshold=tl.load(prefix_ptr+row).to(tl.uint32)
    sentinel=-9223372036854775808
    co=tl.arange(0,CAP)
    tl.store(cand_ptr+row*CAP+co, tl.full((CAP,),sentinel,dtype=tl.int64))
    tl.debug_barrier()
    ch_offs=tl.arange(0,BLOCK_COLS)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    out_pos=0
    for chunk in tl.range(0,num_chunks):
        cols=chunk*BLOCK_COLS+ch_offs
        valid=(cols<K)&(cols<visible)
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1.0).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=threshold)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        low=0xFFFFFFFF-cols.to(tl.int64)
        centered=key.to(tl.int64)-0x80000000
        packed=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+target, packed, mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    tl.debug_barrier()
    cand=tl.load(cand_ptr+row*CAP+co)
    if DO_SORT:
        srt=tl.sort(cand,descending=True)
    else:
        srt=cand
    low_s=srt&0xFFFFFFFF
    idx=0xFFFFFFFF-low_s
    centered_s=srt>>32
    key_s=centered_s+0x80000000
    finite=(key_s>0x007FFFFF)&(key_s<0xFF800000)
    ok=(srt!=sentinel)&(idx>=0)&(idx<visible.to(tl.int64))&finite
    tl.store(out_ptr+row*TOPK+co, tl.where(ok,idx.to(tl.int32),-1), mask=co<TOPK)

@triton.jit(do_not_specialize=["K","stride"])
def sort_only(cand_ptr, out_ptr, stride, K, TOPK: tl.constexpr, CAP: tl.constexpr):
    row=tl.program_id(0)
    co=tl.arange(0,CAP)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    tl.store(out_ptr+row*TOPK+co, srt.to(tl.int32), mask=co<TOPK)

M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
prefix=torch.zeros((M,),device='musa',dtype=torch.int64)
krem=torch.zeros((M,),device='musa',dtype=torch.int32)
cand=torch.empty((M,1024),device='musa',dtype=torch.int64)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
logits_c=torch.empty_like(logits)

print("copy 1 read+write graph:", graph_ev(lambda: copy_k[(M, triton.cdiv(K,1024))](logits,logits_c,K,logits.stride(0),BLOCK=1024,num_warps=4)))
for nw in [4,8]:
  for bc in [512,1024,2048]:
    def p1():
        radix_pass[(M,)](logits,vis,prefix,krem,logits.stride(0),K,SHIFT=28,TOPK=512,BLOCK_COLS=bc,FIRST=True,NBINS=16,num_warps=nw)
    print(f"radix FIRST nw={nw} bc={bc}: graph {graph_ev(p1):.4f} eager {eager_ev(p1):.4f}")
for thr_idx in [1,2,3]:
    def pn():
        radix_pass[(M,)](logits,vis,prefix,krem,logits.stride(0),K,SHIFT=28-4*thr_idx,TOPK=512,BLOCK_COLS=1024,FIRST=False,NBINS=16,num_warps=4)
    print(f"radix pass{thr_idx} nw=4 bc=1024: {graph_ev(pn):.4f}")
for do_sort in [False,True]:
    def cs():
        collect_sort[(M,)](logits,vis,prefix,cand,out,logits.stride(0),K,TOPK=512,CAP=1024,BLOCK_COLS=1024,DO_SORT=do_sort,num_warps=4)
    print(f"collect_sort sort={do_sort}: {graph_ev(cs):.4f}")
print("sort_only cap1024->512:", graph_ev(lambda: sort_only[(M,)](cand,out,0,K,TOPK=512,CAP=1024,num_warps=4)))
for nw in [2,4,8]:
  def cs2():
    collect_sort[(M,)](logits,vis,prefix,cand,out,logits.stride(0),K,TOPK=512,CAP=1024,BLOCK_COLS=1024,DO_SORT=True,num_warps=nw)
  print(f"collect_sort nw={nw}: {graph_ev(cs2):.4f}")
