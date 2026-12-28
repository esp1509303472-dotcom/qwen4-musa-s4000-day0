import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=2;K=2048
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
@triton.jit
def k_probe(x_ptr, out_ptr, dbg_ptr, K, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,BLOCK)
    c_id=tl.zeros((),dtype=tl.int32)
    c_i64=tl.zeros((),dtype=tl.int32)
    for chunk in tl.range(0, tl.cdiv(K,BLOCK)):
        cols=chunk*BLOCK+offs
        valid=cols<K
        s=tl.load(x_ptr+row*K+cols,mask=valid,other=-1.0).to(tl.float32)
        u=s.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
        m=valid & ((key>>20)==tl.full((),0xC0C,dtype=tl.uint32))
        c_id += tl.sum(m.to(tl.int32),axis=0)
        m2=valid & ((key.to(tl.int64)>>20)==tl.full((),0xC0C,dtype=tl.int64))
        c_i64 += tl.sum(m2.to(tl.int32),axis=0)
    if row==0:
        tl.store(out_ptr+0,c_id)
        tl.store(out_ptr+1,c_i64)
out=torch.zeros((2,),device='musa',dtype=torch.int32)
dbg=torch.zeros((16,),device='musa',dtype=torch.uint32)
k_probe[(M,)](logits,out,dbg,K,BLOCK=1024,num_warps=4)
torch.musa.synchronize()
print("counts uint32, int64:", out.tolist())
# expected
u=logits[0].view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
print("expected", int((key>>20==0xC0C).sum()), hex(int(key[0])))
# exact topk float ref
vals,idx=torch.topk(logits[0],512,largest=True,sorted=True)
print("ref top5 idx",idx[:5].tolist())
