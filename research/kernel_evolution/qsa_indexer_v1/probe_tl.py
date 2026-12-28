import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
print([a for a in dir(tl) if any(k in a.lower() for k in ('hist','sort','topk','scan','gather','atomic'))])
# topk tie behavior test
torch.musa.set_device(0)
for M,K in [(1,4096),(2,1024)]:
    x=torch.ones((M,K),device='musa',dtype=torch.float32)
    v,i=torch.topk(x,512,dim=-1,largest=True,sorted=True)
    print("ties first20", i[0,:20].tolist(), "last5", i[0,-5:].tolist(), "monotonic", bool((i[0,1:]>i[0,:-1]).all()))
    x2=torch.arange(K,device='musa',dtype=torch.float32).unsqueeze(0).repeat(M,1)
    v2,i2=torch.topk(x2,512,dim=-1,largest=True,sorted=True)
    print("desc check", i2[0,:5].tolist(), i2[0,-3:].tolist())
# topk small K timing
def bench(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
for M in [64,192,256]:
    for K in [512,1024,2048,4096]:
        x=torch.randn((M,K),device='musa',dtype=torch.float32)
        print(f"M={M} K={K} topk512 sorted: {bench(lambda: torch.topk(x,512,dim=-1,largest=True,sorted=True)):.4f} ms")
