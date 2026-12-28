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
def hist_bitpack(logits_ptr, visible_ptr, hist_ptr, stride, K,
                 BITS: tl.constexpr, BLOCK: tl.constexpr):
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
    base=hist_ptr+row*8
    tl.store(base+0,a0); tl.store(base+1,a1); tl.store(base+2,a2); tl.store(base+3,a3)
    tl.store(base+4,a4); tl.store(base+5,a5); tl.store(base+6,a6); tl.store(base+7,a7)

@triton.jit(do_not_specialize=["K","stride"])
def collect_k(logits_ptr, visible_ptr, thr_ptr, cand_ptr, cnt_ptr, stride, K,
              CAP: tl.constexpr, BLOCK: tl.constexpr, PACK64: tl.constexpr):
    row=tl.program_id(0)
    visible=tl.load(visible_ptr+row); nvalid=tl.minimum(K,visible)
    thr=tl.load(thr_ptr+row)
    offs=tl.arange(0,BLOCK)
    out_pos=0
    for c in tl.range(0,tl.cdiv(nvalid,BLOCK)):
        cols=c*BLOCK+offs
        valid=cols<nvalid
        score=tl.load(logits_ptr+row*stride+cols, mask=valid, other=-1e30).to(tl.float32)
        u=score.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        match=valid&(key>=thr)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        low=0xFFFFFFFF-cols.to(tl.int64)
        centered=key.to(tl.int64)-0x80000000
        packed=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+target, packed, mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    tl.store(cnt_ptr+row,out_pos)

@triton.jit
def sort_k(cand_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr):
    row=tl.program_id(0)
    co=tl.arange(0,CAP)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    tl.store(out_ptr+row*TOPK+co, srt.to(tl.int32), mask=co<TOPK)

M,K=192,17408
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),16640,device='musa',dtype=torch.int32)
histbuf=torch.empty((M,8),device='musa',dtype=torch.uint64)
for blk in [512,1024,2048]:
  for nw in [2,4,8]:
    t=graph_ev(lambda: hist_bitpack[(M,)](logits,vis,histbuf,logits.stride(0),K,BITS=11,BLOCK=blk,num_warps=nw))
    print(f"bitpack_full blk={blk} nw={nw}: {t:.4f}")
thr=torch.full((M,),0,device='musa',dtype=torch.uint32)
# threshold corresponding to value ~7.5
import struct
val=7.5
u=struct.unpack('I',struct.pack('f',val))[0]
thr.fill_(u|0x80000000)
cand=torch.empty((M,1024),device='musa',dtype=torch.int64)
cnt=torch.empty((M,),device='musa',dtype=torch.int32)
for blk in [128,256,512,1024]:
  for nw in [1,2,4]:
    try:
      t=graph_ev(lambda: collect_k[(M,)](logits,vis,thr,cand,cnt,logits.stride(0),K,CAP=1024,BLOCK=blk,PACK64=True,num_warps=nw))
      print(f"collect blk={blk} nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL collect",blk,nw,type(ex).__name__,str(ex)[:80])
cand2=torch.empty((M,1024),device='musa',dtype=torch.int64)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
for cap in [512,1024]:
  for nw in [1,2,4,8]:
    try:
      t=graph_ev(lambda: sort_k[(M,)](cand2,out,CAP=cap,TOPK=512,num_warps=nw))
      print(f"sort cap={cap} nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL sort",cap,nw,type(ex).__name__,str(ex)[:80])
