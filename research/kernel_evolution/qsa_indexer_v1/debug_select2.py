import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=192; K=17408; VIS=16640; CAP=1024
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
pos=torch.full((M,),66560,device='musa',dtype=torch.int64)
vis=torch.full((M,),VIS,device='musa',dtype=torch.int32)
cand=torch.zeros((M,CAP),device='musa',dtype=torch.int64)
out=torch.zeros((M,CAP),device='musa',dtype=torch.int32)
@triton.jit(do_not_specialize=["K"])
def sel_dbg(logits_ptr, pos_ptr, visible_ptr, cand_ptr, out_ptr, dbg_ptr, stride_logits_row,
            K, TOPK: tl.constexpr, CAP: tl.constexpr, BLOCK_COLS: tl.constexpr, SHORT_SEQ: tl.constexpr):
    row=tl.program_id(0)
    pos=tl.load(pos_ptr+row)
    if pos<SHORT_SEQ: return
    visible=tl.load(visible_ptr+row)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    ch_offs=tl.arange(0,BLOCK_COLS)
    bins=tl.arange(0,16)
    k_rem=tl.zeros((),dtype=tl.int32)+TOPK; prefix=tl.zeros((),dtype=tl.int64)
    for s in tl.static_range(0,4):
        shift=28-4*s
        hist=tl.zeros((16,),dtype=tl.int32)
        cnt_incl=tl.zeros((),dtype=tl.int32)
        for chunk in tl.range(0,num_chunks):
            cols=chunk*BLOCK_COLS+ch_offs
            valid=(cols<K)&(cols<visible)
            score=tl.load(logits_ptr+row*stride_logits_row+cols,mask=valid,other=-1.0).to(tl.float32)
            u=score.to(tl.uint32,bitcast=True)
            key=tl.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
            if s==0:
                incl=valid
            else:
                incl=valid&((key.to(tl.int64)>>(shift+4))==(prefix>>(shift+4)))
            nib=((key>>shift)&0xF).to(tl.int32)
            eq=incl[:,None]&(nib[:,None]==bins[None,:])
            hist+=tl.sum(eq.to(tl.int32),axis=0)
            cnt_incl+=tl.sum(incl.to(tl.int32),axis=0)
        total=tl.sum(hist,axis=0)
        cs=tl.cumsum(hist,axis=0)
        desc=total-cs+hist
        cond=(desc>=k_rem)&(hist>0)
        bucket=tl.max(tl.where(cond,bins,0),axis=0)
        above=tl.sum(tl.where(bins>bucket,hist,0),axis=0)
        k_rem=k_rem-above
        prefix=prefix|(bucket.to(tl.int64)<<shift)
        if row==0:
            tl.store(dbg_ptr+s*4+0,total)
            tl.store(dbg_ptr+s*4+1,bucket)
            tl.store(dbg_ptr+s*4+2,above)
            tl.store(dbg_ptr+s*4+3,k_rem)
            tl.store(dbg_ptr+24+s,prefix)
            tl.store(dbg_ptr+28+s,(prefix>>(shift+4)) if s>0 else -1)
            tl.store(dbg_ptr+32+s,cnt_incl)
    prefix16=(prefix>>16).to(tl.uint32)
    co=tl.arange(0,CAP)
    tl.store(cand_ptr+row*CAP+co,tl.full((CAP,),-9223372036854775808,dtype=tl.int64))
    out_pos=0
    for chunk in tl.range(0,num_chunks):
        cols=chunk*BLOCK_COLS+ch_offs
        valid=(cols<K)&(cols<visible)
        score=tl.load(logits_ptr+row*stride_logits_row+cols,mask=valid,other=-1.0).to(tl.float32)
        u=score.to(tl.uint32,bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        top16=key>>16
        match=valid&(top16>=prefix16)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        low=(0xFFFFFFFF-cols.to(tl.int64))
        centered=key.to(tl.int64)-0x80000000
        packed=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+target,packed,mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    if row==0:
        tl.store(dbg_ptr+16,prefix)
        tl.store(dbg_ptr+17,out_pos)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    low_s=srt&0xFFFFFFFF
    idx=0xFFFFFFFF-low_s
    centered_s=srt>>32
    key_s=centered_s+0x80000000
    finite=(key_s>0x007FFFFF)&(key_s<0xFF800000)
    ok=(srt!=-9223372036854775808)&(idx>=0)&(idx<visible.to(tl.int64))&finite
    tl.store(out_ptr+row*CAP+co, tl.where(ok, idx.to(tl.int32), -1))

dbg=torch.zeros((40,),device='musa',dtype=torch.int64)
sel_dbg[(M,)](logits,pos,vis,cand,out,dbg,logits.stride(0),K,TOPK=512,CAP=CAP,BLOCK_COLS=1024,SHORT_SEQ=2048,num_warps=4)
torch.musa.synchronize()
print("dbg:", dbg[:16].tolist())
print("incl_counts:", [int(dbg[32+s]) for s in range(4)])
print("prefixes:", [hex(int(dbg[24+s])) for s in range(4)], "shifted:", [int(dbg[28+s]) for s in range(4)], "out_pos", int(dbg[17]))
# expected threshold prefix via float topk
vals,idx=torch.topk(logits[0,:VIS],512,largest=True,sorted=True)
thr=vals[-1]
u=thr.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
print("expected thr", float(thr), hex(int(key)), "top16", hex(int(key>>16)), "top5 idx", idx[:5].tolist())
print("ours top5", out[0,:5].tolist(), "scores", logits[0,out[0,:5]].tolist())
print("cand count nonzero", int((cand[0]!=(-9223372036854775808)).sum()))
# check out vs torch topk on row0
ref_idx=torch.topk(logits[0,:VIS],512,largest=True,sorted=True)[1]
print("row0 exact:", torch.equal(out[0,:512], ref_idx.to(torch.int32)))
print("valid counts per row min/max:", (out>=-1).sum(dim=1).min().item(), (out>=0).sum(dim=1).min().item(), (out>=0).sum(dim=1).max().item())
