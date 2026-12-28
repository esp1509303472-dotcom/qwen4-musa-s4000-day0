import torch
torch.manual_seed(0)
for M,K,vis in [(192,17408,16640),(192,8704,8320),(64,17408,16640)]:
  x=torch.randn((M,K))*10
  u=x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  key=torch.where((u>>31)!=0, u ^ 0xFFFFFFFF, u | 0x80000000)
  sub=key[:,:vis]
  thr=torch.topk(sub,512,dim=-1).values[:,-1]
  print("M,K,vis",M,K,vis,"thr",hex(int(thr[0])))
  for bits in [8,10,12,14,16,18,20,24]:
    shift=32-bits
    thr_b=thr>>shift
    cnt=(sub>>shift >= thr_b.unsqueeze(1)).sum(dim=1)  # >= bucket incl equals
    eq=((sub>>shift)==thr_b.unsqueeze(1)).sum(dim=1)
    print(f"  bits={bits:2d} >= mean={cnt.float().mean():.0f} max={int(cnt.max())} eq mean={eq.float().mean():.0f} max={int(eq.max())}")
