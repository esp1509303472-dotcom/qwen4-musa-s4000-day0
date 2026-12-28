import os, torch, time
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def bench(fn, n=10, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/n
for M,K in [(64,17408),(192,17408),(256,17408),(192,4608),(192,8704),(192,16384)]:
    torch.manual_seed(0)
    x=torch.randn((M,K),device='musa',dtype=torch.float32)
    for label, fn in [
        ('topk sorted=True', lambda: torch.topk(x,512,dim=-1,largest=True,sorted=True)),
        ('topk sorted=False', lambda: torch.topk(x,512,dim=-1,largest=True,sorted=False)),
    ]:
        try: print(f"M={M} K={K} {label}: {bench(fn):.4f} ms")
        except Exception as e: print(label,'ERR',e)
    # chunked: split into chunks
    for nch in [2,4,8,16]:
        if K % nch: continue
        cw=K//nch
        chunks=x.view(M,nch,cw)  # contiguous
        def chunked():
            v,i=torch.topk(chunks,512,dim=-1,largest=True,sorted=True)
            idx=i.view(M,nch,512)
            vals=v.view(M,nch*512)
            ii=idx.view(M,nch*512)
            return torch.topk(vals,512,dim=-1,largest=True,sorted=True)
        print(f"M={M} K={K} chunked nch={nch} w={cw}: {bench(chunked):.4f} ms")
    # sort? no
