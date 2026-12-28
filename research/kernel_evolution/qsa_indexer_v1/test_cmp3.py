import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
@triton.jit
def _hist_pass(logits_ptr, row, stride_row, visible, K, prefix, shift, k_rem, BLOCK_COLS: tl.constexpr, BINS: tl.constexpr, FIRST: tl.constexpr):
    ch_offs=tl.arange(0,BLOCK_COLS)
    bins=tl.arange(0,BINS)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    hist=tl.zeros((BINS,),dtype=tl.int32)
    cnt=tl.zeros((),dtype=tl.int32)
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
        cnt+=tl.sum(incl.to(tl.int32),axis=0)
    total=tl.sum(hist,axis=0)
    cs=tl.cumsum(hist,axis=0)
    desc=total-cs+hist
    cond=(desc>=k_rem)&(hist>0)
    bucket=tl.max(tl.where(cond,bins,0),axis=0)
    above=tl.sum(tl.where(bins>bucket,hist,0),axis=0)
    return total,bucket,above,cnt
@triton.jit
def ker(x_ptr,out_ptr,stride_row,visible,K,prefix,BLOCK_COLS:tl.constexpr):
    row=tl.program_id(0)
    t,b,a,c=_hist_pass(x_ptr,row,stride_row,visible,K,prefix,16,139,BLOCK_COLS=BLOCK_COLS,BINS=16,FIRST=False)
    if row==0:
        tl.store(out_ptr+0,t); tl.store(out_ptr+1,b); tl.store(out_ptr+2,a); tl.store(out_ptr+3,c)
out=torch.zeros((4,),device='musa',dtype=torch.int32)
ker[(M,)](logits,out,logits.stride(0),VIS,K,0xC1900000,BLOCK_COLS=1024,num_warps=4)
torch.musa.synchronize()
print("helper single call out:",out.tolist(),"expected total223")
