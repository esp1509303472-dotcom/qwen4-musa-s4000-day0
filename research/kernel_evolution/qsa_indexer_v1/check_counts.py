import torch
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
row=logits[0,:VIS]
u=row.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
p=0xC1900000
for sh in [28,24,20,16]:
    print("shift",sh,"equal count", int(((key>>sh)==(p>>sh)).sum()))
# if 64-bit sign issue? high bit key set; key.to(int64) if sign-ext? emulate sign extend int32->int64
u32=key.to(torch.int32)
se=u32.to(torch.int64)  # sign extends?
print("signext sample", hex(int(se[0]) & 0xFFFFFFFFFFFFFFFF))
for sh in [20]:
    print("signed shift equal", int((((u32.to(torch.int64))>>sh)==(p>>sh)).sum()))
# maybe key computed with signed int? 
