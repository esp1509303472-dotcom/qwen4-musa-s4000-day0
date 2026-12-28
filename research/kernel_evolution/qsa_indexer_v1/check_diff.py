import os, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
M=192;K=17408;VIS=16640
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10
for r,(a,b) in [(48,(6414,9050)),(59,(10086,14957)),(165,(7413,13051))]:
    va=float(logits[r,a]); vb=float(logits[r,b])
    print(r,a,b,va,vb,"eq",va==vb,"diff",va-vb)
