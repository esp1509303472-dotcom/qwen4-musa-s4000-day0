import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
def graph_ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit
def sort_k(x_ptr, o_ptr, M, N: tl.constexpr, DESC: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,N)
    x=tl.load(x_ptr+row*N+offs)
    y=tl.sort(x, descending=DESC)
    tl.store(o_ptr+row*N+offs, y)

for N in [512,1024]:
  for dtype in [torch.int64, torch.float32, torch.int32]:
    M=192
    torch.manual_seed(0)
    if dtype==torch.float32:
        x=torch.randn((M,N),device='musa',dtype=dtype)
    else:
        x=torch.randint(-1000000,1000000,(M,N),device='musa',dtype=dtype)
    o=torch.empty_like(x)
    try:
        sort_k[(M,)](x,o,M,N=N,DESC=True,num_warps=4)
        torch.musa.synchronize()
        ref=torch.sort(x,dim=-1,descending=True).values
        print(f"N={N} dtype={dtype} correct={torch.equal(o,ref)} first={o[0,:5].tolist()} time={graph_ev(lambda: sort_k[(M,)](x,o,M,N=N,DESC=True,num_warps=4)):.4f} ms")
    except Exception as ex:
        print(f"N={N} dtype={dtype} ERR {type(ex).__name__}: {str(ex)[:200]}")
# sort with N=512 num_warps variations
N=512; M=192; x=torch.randn((M,N),device='musa',dtype=torch.float32); o=torch.empty_like(x)
for nw in [1,2,4,8]:
    try:
        sort_k[(M,)](x,o,M,N=N,DESC=True,num_warps=nw)
        torch.musa.synchronize()
        print(f"nw={nw}: {graph_ev(lambda: sort_k[(M,)](x,o,M,N=N,DESC=True,num_warps=nw)):.4f} ms")
    except Exception as e: print('nw err',nw,str(e)[:100])
