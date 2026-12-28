import torch
torch.manual_seed(0)
M=192; K=17408; visible=16640
x=torch.randn((M,K))*10
u=x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
key=torch.where((u>>31)!=0, u ^ 0xFFFFFFFF, u | 0x80000000)
sub=key[:,:visible]
top=torch.topk(sub,512,dim=-1).values
thr=top[:,-1]
print("thr", hex(int(thr[0])))
for bits in [1,2,3,4,5,6,7,8]:
    shift=32-bits
    thr_b=thr>>shift
    cnt=(sub>>shift >= thr_b.unsqueeze(1)).sum(dim=1)
    eq=((sub>>shift)==thr_b.unsqueeze(1)).sum(dim=1)
    print(f"bits={bits} >=thr counts mean={cnt.float().mean():.0f} maxv={int(cnt.max())} eq mean={eq.float().mean():.0f} maxeq={int(eq.max())}")
