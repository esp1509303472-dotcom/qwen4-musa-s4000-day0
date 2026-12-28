import torch
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
row=logits[0,:VIS]
u=row.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
thr=torch.topk(row,512).values[-1]
ut=thr.view(torch.int32).to(torch.int64)&0xFFFFFFFF
kt=torch.where((ut>>31)!=0,ut^0xFFFFFFFF,ut|0x80000000)
print("thr",float(thr),hex(int(kt)))
for bits in [4,8,12,16]:
    pref=key>>(32-bits); tp=int(kt)>>(32-bits)
    print(bits, "tp",hex(tp), "count>",int((pref>tp).sum()), "count==",int((pref==tp).sum()), "count>=",int((pref>=tp).sum()))
# nibble distribution for top12 C19
p12=key>>20; mask=(p12==0xC19)
nib=(key>>16)&0xF
print("top12 C19 count",int(mask.sum()))
for b in range(16):
    c=int(((nib==b)&mask).sum())
    if c: print("nib",b,"count",c)
