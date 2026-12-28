import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=2; K=17408; VIS=16640
torch.manual_seed(0)
logits=torch.randn((192,K),device='musa',dtype=torch.float32)*10
@triton.jit
def k_probe(x_ptr, out_ptr, K, prefix, shift, BLOCK: tl.constexpr):
    row=tl.program_id(0); offs=tl.arange(0,BLOCK)
    c=0
    for chunk in tl.range(0, tl.cdiv(K,BLOCK)):
        cols=chunk*BLOCK+offs
        valid=(cols<K)&(cols<16640)
        s=tl.load(x_ptr+row*K+cols,mask=valid,other=-1.0).to(tl.float32)
        u=s.to(tl.uint32, bitcast=True)
        key=tl.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
        m=valid & ((key.to(tl.int64)>>shift)==(prefix>>shift))
        c+=tl.sum(m.to(tl.int32),axis=0)
    tl.store(out_ptr+row*2+0,c)
out=torch.zeros((4,),device='misplaced',dtype=torch.int32) if False else torch.zeros((4,),device='musa',dtype=torch.int32)
for p in [0xC1900000, 0xC1000000, 0xC0000000]:
    for sh in [16+4]:
        k_probe[(2,)](logits,out,K,p,sh,BLOCK=1024,num_warps=4)
        torch.musa.synchronize()
        print(hex(p), "shift",sh,"count row0/1", out.tolist())
# expected counts quickly via torch on GPU
for bits in [4,8,12]:
    shift=32-bits
    row=logits[0,:VIS]
    u=row.view(torch.int32).to(torch.int64)&0xFFFFFFFF
    key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
    tp=int(0xc196ba4b)>>shift
    print("bits",bits,"expected count row0", int(((key>>shift)==tp).sum()))
