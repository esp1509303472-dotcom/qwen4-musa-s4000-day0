import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
@triton.jit
def k1(x_ptr,out_ptr,visible,K,want,BLOCK:tl.constexpr):
    row=tl.program_id(0); offs=tl.arange(0,BLOCK); c=tl.zeros((),dtype=tl.int32)
    for ch in tl.range(0,tl.cdiv(K,BLOCK)):
        cols=ch*BLOCK+offs; valid=(cols<K)&(cols<visible)
        s=tl.load(x_ptr+row*K+cols,mask=valid,other=-1.0)
        u=s.to(tl.uint32,bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        m=valid&((key>>20)==want)
        c+=tl.sum(m.to(tl.int32),axis=0)
    tl.store(out_ptr+row,c)
out=torch.zeros((M,),device='musa',dtype=torch.int32)
k1[(M,)](logits,out,VIS,K,3097,BLOCK=1024,num_warps=4)
torch.musa.synchronize()
print("k1 row0",int(out[0]),"mean",float(out.float().mean()))
# with literal visible
@triton.jit
def k2(x_ptr,out_ptr,K,want,BLOCK:tl.constexpr):
    row=tl.program_id(0); offs=tl.arange(0,BLOCK); c=tl.zeros((),dtype=tl.int32)
    for ch in tl.range(0,tl.cdiv(K,BLOCK)):
        cols=ch*BLOCK+offs; valid=(cols<K)&(cols<16640)
        s=tl.load(x_ptr+row*K+cols,mask=valid,other=-1.0)
        u=s.to(tl.uint32,bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        m=valid&((key>>20)==want)
        c+=tl.sum(m.to(tl.int32),axis=0)
    tl.store(out_ptr+row,c)
k2[(M,)](logits,out,K,3097,BLOCK=1024,num_warps=4)
torch.musa.synchronize()
print("k2 row0",int(out[0]),"mean",float(out.float().mean()))
# compute expected per row using torch quick
u=logits.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
mask=torch.zeros((M,K),device='musa',dtype=torch.bool); mask[:,:VIS]=True
exp=(((key>>20)==3097)&mask).sum(dim=1)
print("expected row0",int(exp[0]),"mean",float(exp.float().mean()), "max", int(exp.max()), "min", int(exp.min()))
