import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=192; K=17408; VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
@triton.jit
def _hist_pass(logits_ptr, row, stride_row, visible, K, prefix, shift, k_rem, BLOCK_COLS: tl.constexpr, BINS: tl.constexpr, FIRST: tl.constexpr):
    ch_offs=tl.arange(0,BLOCK_COLS)
    bins=tl.arange(0,BINS)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    hist=tl.zeros((BINS,),dtype=tl.int32)
    for chunk in tl.range(0,num_chunks):
        cols=chunk*BLOCK_COLS+ch_offs
        valid=(cols<K)&(cols<visible)
        score=tl.load(logits_ptr+row*stride_row+cols,mask=valid,other=-1.0).to(tl.float32)
        u=score.to(tl.uint32,bitcast=True)
        key=tl.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
        if FIRST:
            incl=valid
        else:
            incl=valid&((key>>(shift+4))==(prefix.to(tl.uint32)>>(shift+4)))
        nib=((key>>shift)&0xF).to(tl.int32)
        hist+=tl.sum((incl[:,None]&(nib[:,None]==bins[None,:])).to(tl.int32),axis=0)
    total=tl.sum(hist,axis=0)
    cs=tl.cumsum(hist,axis=0)
    desc=total-cs+hist
    cond=(desc>=k_rem)&(hist>0)
    bucket=tl.max(tl.where(cond,bins,0),axis=0)
    above=tl.sum(tl.where(bins>bucket,hist,0),axis=0)
    return total, bucket, above

@triton.jit
def kernel(logits_ptr, out_ptr, dbg_ptr, stride_row, visible, K, BLOCK_COLS: tl.constexpr):
    row=tl.program_id(0)
    k_rem=512
    p=0
    t,b,a=_hist_pass(logits_ptr,row,stride_row,visible,K,p,28,k_rem,BLOCK_COLS=BLOCK_COLS,BINS=16,FIRST=True)
    p=p|(b.to(tl.int64)<<28); k_rem=k_rem-a
    if row==0:
        tl.store(dbg_ptr+0,t); tl.store(dbg_ptr+1,b); tl.store(dbg_ptr+2,a); tl.store(dbg_ptr+3,k_rem)
    t,b,a=_hist_pass(logits_ptr,row,stride_row,visible,K,p,24,k_rem,BLOCK_COLS=BLOCK_COLS,BINS=16,FIRST=False)
    p=p|(b.to(tl.int64)<<24); k_rem=k_rem-a
    if row==0:
        tl.store(dbg_ptr+4,t); tl.store(dbg_ptr+5,b); tl.store(dbg_ptr+6,a); tl.store(dbg_ptr+7,k_rem)
    t,b,a=_hist_pass(logits_ptr,row,stride_row,visible,K,p,20,k_rem,BLOCK_COLS=BLOCK_COLS,BINS=16,FIRST=False)
    p=p|(b.to(tl.int64)<<20); k_rem=k_rem-a
    if row==0:
        tl.store(dbg_ptr+8,t); tl.store(dbg_ptr+9,b); tl.store(dbg_ptr+10,a); tl.store(dbg_ptr+11,k_rem)
    if row==0:
        tl.store(dbg_ptr+17,p)
        tl.store(dbg_ptr+18,(p.to(tl.uint32)>>20).to(tl.int64))
    t,b,a=_hist_pass(logits_ptr,row,stride_row,visible,K,p,16,k_rem,BLOCK_COLS=BLOCK_COLS,BINS=16,FIRST=False)
    p=p|(b.to(tl.int64)<<16); k_rem=k_rem-a
    if row==0:
        tl.store(dbg_ptr+12,t); tl.store(dbg_ptr+13,b); tl.store(dbg_ptr+14,a); tl.store(dbg_ptr+15,k_rem)
        tl.store(dbg_ptr+16,p)
dbg=torch.zeros((20,),device='musa',dtype=torch.int64)
out=torch.zeros((4,),device='musa',dtype=torch.int32)
kernel[(M,)](logits,out,dbg,logits.stride(0),VIS,K,BLOCK_COLS=1024,num_warps=4)
torch.musa.synchronize()
print("dbg", dbg[:19].tolist(), "p_before_pass3", hex(int(dbg[17])), "want", int(dbg[18]))
print("pass3 total expected 223")
