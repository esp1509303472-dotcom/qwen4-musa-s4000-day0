import torch
torch.manual_seed(0)
M=2;K=2048
x=torch.randn((M,K),device='musa',dtype=torch.float32)*10
row=x[0]
u=row.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0, u^0xFFFFFFFF, u|0x80000000)
for bits in [4,8,12,16]:
    pref=key>>(32-bits)
    vals=torch.sort(pref,descending=True).values
    print("bits",bits,"kth prefix",hex(int(vals[511])),"count>=kth",int((pref>=vals[511]).sum()), "count > kth", int((pref>vals[511]).sum()))
print("top key kth", hex(int(torch.sort(key,descending=True).values[511])))
