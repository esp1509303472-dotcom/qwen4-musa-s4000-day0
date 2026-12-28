import torch
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
row=logits[0,:VIS]
u=row.view(torch.int32).to(torch.int64)&0xFFFFFFFF
key=torch.where((u>>31)!=0,u^0xFFFFFFFF,u|0x80000000)
for p in [0xC19,0xC10,0xC0,0xC1,0xC1A,0xC18]:
    print(hex(p), int(((key>>20)==p).sum()))
