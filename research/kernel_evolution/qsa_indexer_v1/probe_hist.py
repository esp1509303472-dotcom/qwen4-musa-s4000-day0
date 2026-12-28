import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
@triton.jit
def hist_k(x_ptr, o_ptr, BLOCK: tl.constexpr):
    o=tl.arange(0,BLOCK)
    x=tl.load(x_ptr+o)
    h=tl.histogram(x, 256)
    tl.store(o_ptr+tl.arange(0,256), h)
x=torch.randint(0,256,(1024,),device='musa',dtype=torch.int32)
o=torch.empty((256,),device='musa',dtype=torch.int32)
for nw in [1,2,4,8]:
    try:
        hist_k[(1,)](x,o,BLOCK=1024,num_warps=nw)
        torch.musa.synchronize()
        print("nw",nw,"ok sum",o.sum().item(), "max",o.max().item())
    except Exception as e:
        print("nw",nw,"ERR",type(e).__name__,str(e)[:200])
