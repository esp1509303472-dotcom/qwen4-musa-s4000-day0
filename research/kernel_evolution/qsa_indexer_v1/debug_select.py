import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=2; K=2048
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
pos=torch.full((M,),5000,device='musa',dtype=torch.int64)
vis=torch.full((M,),K,device='musa',dtype=torch.int32)
CAP=1024
cand=torch.zeros((M,CAP),device='musa',dtype=torch.int64)
out=torch.zeros((M,CAP),device='musa',dtype=torch.int32)
@triton.jit(do_not_specialize=["K"])
def sel_dbg(logits_ptr, pos_ptr, visible_ptr, cand_ptr, out_ptr, dbg_ptr, stride_logits_row,
            K, TOPK: tl.constexpr, CAP: tl.constexpr, BLOCK_COLS: tl.constexpr, SHORT_SEQ: tl.constexpr):
    row=tl.program_id(0)
    pos=tl.load(pos_ptr+row)
    if pos < SHORT_SEQ: return
    visible=tl.load(visible_ptr+row)
    num_chunks=tl.cdiv(K,BLOCK_COLS)
    ch_offs=tl.arange(0,BLOCK_COLS)
    bins=tl.arange(0,16)
    k_rem=TOPK; prefix=0
    for s in tl.static_range(0,4):
        shift=28-4*s
        hist=tl.zeros((16,),dtype=tl.int32)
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
        total=tl.sum(hist,axis=0)
        cs=tl.cumsum(hist,axis=0)
        desc=total-cs+hist
        cond=(desc>=k_rem)&(hist>0)
        bucket=tl.max(tl.where(cond,bins,0),axis=0)
        above=tl.sum(tl.where(bins>bucket,hist,0),axis=0)
        k_rem=k_rem-above
        prefix=prefix|(bucket.to(tl.int64)<<shift)
        if row==0:
            tl.store(dbg_ptr+s*4+0, total)
            tl.store(dbg_ptr+s*4+1, bucket)
            tl.store(dbg_ptr+s*4+2, above)
            tl.store(dbg_ptr+s*4+3, k_rem)
            tl.store(dbg_ptr+24+s, prefix)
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
        top16=(key>>16).to(tl.uint32)
        match=valid&(top16>=prefix16)
        local_rank=tl.cumsum(match.to(tl.int32),axis=0)-1
        target=out_pos+local_rank
        low=(0xFFFFFFFF-cols.to(tl.int64))
        centered=key.to(tl.int64)-0x80000000
        packed=(centered<<32)|low
        tl.store(cand_ptr+row*CAP+target,packed,mask=match&(target<CAP))
        out_pos=out_pos+tl.sum(match.to(tl.int32),axis=0)
    if row==0:
        tl.store(dbg_ptr+16, prefix)
        tl.store(dbg_ptr+17, out_pos)
    cand=tl.load(cand_ptr+row*CAP+co)
    srt=tl.sort(cand,descending=True)
    low_s=srt&0xFFFFFFFF
    idx=0xFFFFFFFF-low_s
    centered_s=srt>>32
    key_s=centered_s+0x80000000
    finite=(key_s>0x007FFFFF)&(key_s<0xFF800000)
    ok=(srt!=-9223372036854775808)&(idx>=0)&(idx<visible.to(tl.int64))&finite
    tl.store(out_ptr+row*CAP+co, tl.where(ok, idx.to(tl.int32), -1))

dbg=torch.zeros((32,),device='musa',dtype=torch.int64)
sel_dbg[(M,)](logits,pos,vis,cand,out,dbg,logits.stride(0),K,TOPK=512,CAP=CAP,BLOCK_COLS=1024,SHORT_SEQ=2048,num_warps=4)
torch.musa.synchronize()
print("dbg totals/bucket/above/krem:", dbg[:16].tolist())
print("prefix", hex(int(dbg[16])), "out_pos", int(dbg[17]))
print("prefixes", [hex(int(dbg[24+s])) for s in range(4)])
# expected
u=logits[0].view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
srtk=torch.sort(key,descending=True).values
print("expected kth", hex(int(srtk[511])), "top16", hex(int((srtk[511]>>16)&0xFFFF)))
print("cand first 10 raw", cand[0,:10].tolist())
c=cand[0,:5].cpu()
for v in c.tolist():
    iv = int(v) & 0xFFFFFFFFFFFFFFFF
    low = iv & 0xFFFFFFFF
    idx = 0xFFFFFFFF - low
    centered = (iv >> 32)
    if centered >= 2**31: centered -= 2**32
    keyv = centered + 0x80000000
    print("v",v,"idx",idx,"key",hex(keyv))
print("out first10", out[0,:10].tolist(), "out row1", out[1,:10].tolist(), "n nonneg", int((out>=0).sum()))
