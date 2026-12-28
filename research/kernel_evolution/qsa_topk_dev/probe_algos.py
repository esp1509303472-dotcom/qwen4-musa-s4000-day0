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
def collect_atomic(logits_ptr, visible_ptr, thr_ptr, cand_ptr, cnt_ptr, stride, K,
                   CAP: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK)
    cntptr=cnt_ptr+row
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=thr)
        pos=tl.atomic_add(cntptr, match.to(tl.int32), mask=match)
        low=0xFFFFFFFF-cols.to(tl.int64)
        centered=key.to(tl.int64)-0x80000000
        packed=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+pos, packed, mask=match&(pos<CAP))

@triton.jit(do_not_specialize=["K","stride"])
def collect_countonly(logits_ptr, visible_ptr, thr_ptr, cnt_ptr, stride, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK); cnt=0
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs; valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        cnt += tl.sum((valid&(key>=thr)).to(tl.int32),axis=0)
    tl.store(cnt_ptr+row,cnt)

@triton.jit
def rank_sort_k(cand_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr):
    row=tl.program_id(0)
    co=tl.arange(0,TOPK)
    keys=tl.load(cand_ptr+row*CAP+co)
    rank=tl.zeros((TOPK,),dtype=tl.int32)
    # compare each key against chunks of 64 other keys
    for s in tl.static_range(0, TOPK//64):
        other=tl.load(cand_ptr+row*CAP+s*64+tl.arange(0,64))
        # count other strictly greater, plus equal-with-larger-low? packed keys unique mostly
        rank += tl.sum((other[None,:]>keys[:,None]).to(tl.int32),axis=1)
    # store rank positions
    tl.store(out_ptr+row*TOPK+rank, co.to(tl.int32)+s*0, mask=rank<TOPK) # dummy

@triton.jit
def sort_tile_k(cand_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr):
    row=tl.program_id(0)
    co=tl.arange(0,CAP)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    tl.store(out_ptr+row*TOPK+co, srt.to(tl.int32), mask=co<TOPK)

@triton.jit(do_not_specialize=["K","stride"])
def bigblock_scan(logits_ptr, visible_ptr, out_ptr, stride, K,
                  BITS: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,BLOCK)
    score=tl.load(logits_ptr+row*stride+offs, mask=offs<K, other=-1.0).to(tl.float32)
    u=score.to(tl.uint32, bitcast=True)
    key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
    acc=0
    # 12 sequential bit-count style reductions over registers
    prefix=tl.zeros((),dtype=tl.uint32)
    for b in tl.static_range(0,BITS):
        sh=31-b
        m=(key>>sh)>prefix
        # silly dependency but keeps all bits
        acc += tl.sum(m.to(tl.int32),axis=0)
        prefix = prefix | (tl.sum(m.to(tl.int32),axis=0).to(tl.uint32)&0)
    tl.store(out_ptr+row,acc)

M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
thr=torch.full((M,),0,device='musa',dtype=torch.uint32)
u=struct.unpack('I',struct.pack('f',7.5))[0]; thr.fill_(u|0x80000000)
cand=torch.empty((M,1024),device='musa',dtype=torch.int64)
cnt=torch.zeros((M,),device='musa',dtype=torch.int32)
out32=torch.empty((M,1024),device='musa',dtype=torch.int32)
for blk in [512,1024,2048]:
  for nw in [2,4,8]:
    try:
      t=graph_ev(lambda: collect_atomic[(M,)](logits,vis,thr,cand,cnt,logits.stride(0),K,CAP=1024,BLOCK=blk,num_warps=nw))
      print(f"collect_atomic blk={blk} nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL atomic",blk,nw,type(ex).__name__,str(ex)[:100])
print("collect_countonly blk1024 nw4:", graph_ev(lambda: collect_countonly[(M,)](logits,vis,thr,cnt,logits.stride(0),K,BLOCK=1024,num_warps=4)))
# fill candidates with random keys for sorting tests
cand.copy_(torch.randint(0,1<<40,(M,1024),device='musa',dtype=torch.int64))
# rank sort: needs payload full 512 not padded; use cand first512
for nw in [2,4]:
    try:
      t=graph_ev(lambda: rank_sort_k[(M,)](cand,out32,CAP=1024,TOPK=512,num_warps=nw), n=10)
      print(f"rank_sort nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL rank",nw,type(ex).__name__,str(ex)[:100])
for nw in [4]:
    t=graph_ev(lambda: sort_tile_k[(M,)](cand,out32,CAP=512,TOPK=512,num_warps=nw))
    print(f"sort_tile cap512 nw4: {t:.4f}")
# big block scan
outb=torch.empty((M,),device='musa',dtype=torch.int32)
for nw in [4,8,16]:
  try:
    t=graph_ev(lambda: bigblock_scan[(M,)](logits,vis,outb,logits.stride(0),K,BITS=12,BLOCK=16384,num_warps=nw), n=10)
    print(f"bigblock_scan 16384 nw={nw}: {t:.4f}")
  except Exception as ex: print("FAIL bigblock",nw,type(ex).__name__,str(ex)[:150])
