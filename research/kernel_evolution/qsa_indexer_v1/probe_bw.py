import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)

def graph_ev(fn, n=10, warm=2):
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
def copy_k(src, dst, n, BLOCK: tl.constexpr):
    pid=tl.program_id(0); o=pid*BLOCK+tl.arange(0,BLOCK); m=o<n
    tl.store(dst+o, tl.load(src+o,mask=m), mask=m)

@triton.jit
def sum_k(src, out, n, BLOCK: tl.constexpr):
    pid=tl.program_id(0); o=pid*BLOCK+tl.arange(0,BLOCK); m=o<n
    x=tl.load(src+o,mask=m,other=0.0).to(tl.float32)
    tl.store(out+pid, tl.sum(x,axis=0))

@triton.jit
def read_score_k(k_ptr, q_ptr, o_ptr, stride_k_block, stride_k_token, PAGE_SIZE: tl.constexpr, PTW: tl.constexpr, NUM_COLS: tl.constexpr, BN: tl.constexpr, NQ: tl.constexpr, BLOCK_D: tl.constexpr, EVICT: tl.constexpr):
    req=tl.program_id(0); tile=tl.program_id(1)
    dims=tl.arange(0,BLOCK_D)
    # query [BLOCK_D, NQ]
    nq=tl.arange(0,NQ)
    q=tl.load(q_ptr + nq[None,:]*128 + dims[:,None])
    cols=tile*BN+tl.arange(0,BN)
    live=cols<NUM_COLS
    pg=cols//PAGE_SIZE; off=cols%PAGE_SIZE
    # single request table assumed block=req*PTW+pg
    phys=req*PTW+pg
    if EVICT:
        keys=tl.load(k_ptr + phys[:,None].to(tl.int64)*stride_k_block + off[:,None]*stride_k_token + dims[None,:], mask=live[:,None], other=0.0, eviction_policy="evict_first")
    else:
        keys=tl.load(k_ptr + phys[:,None].to(tl.int64)*stride_k_block + off[:,None]*stride_k_token + dims[None,:], mask=live[:,None], other=0.0)
    s=tl.dot(keys, q, out_dtype=tl.float32)
    s=tl.reshape(s,(BN, NQ))
    row_sum=tl.sum(s,axis=1)
    tl.store(o_ptr + req*NUM_COLS + cols, row_sum, mask=live)

# raw bw
n=64*16640*128
src=torch.randn(n,device='musa',dtype=torch.bfloat16)
dst=torch.empty_like(src)
ms=graph_ev(lambda: copy_k[(triton.cdiv(n,1024),)](src,dst,n,BLOCK=1024,num_warps=4))
print(f"copy {n*2/1e6:.1f}MB read+write: {ms:.3f} ms -> {n*4/ms/1e6:.1f} GB/s")
out2=torch.empty((triton.cdiv(n,2048),),device='musa',dtype=torch.float32)
ms=graph_ev(lambda: sum_k[(triton.cdiv(n,2048),)](src,out2,n,BLOCK=2048,num_warps=4))
print(f"sum {n*2/1e6:.1f}MB read: {ms:.3f} ms -> {n*2/ms/1e6:.1f} GB/s")

PAGE=136; PTW=128; NUM_COLS=PTW*PAGE
blocks=PTW*4
# Need each req own physical blocks for this probe: req*PTW+pg up to 64*128 -> allocate 8192*136 blocks too big (~285MB*? actually 8192*136*128*2=285MB)
# use blocks mapping per req unique: 64*128=8192 pages -> 285MB, acceptable
k=torch.randn((8192*PAGE,128),device='musa',dtype=torch.bfloat16)
q=torch.randn((16,128),device='musa',dtype=torch.bfloat16) # NQ=16
o=torch.empty((64,NUM_COLS),device='musa',dtype=torch.float32)
for BN in [32,64,128]:
    grid=(64, triton.cdiv(NUM_COLS,BN))
    def fn():
        read_score_k[grid](k,q,o,k.stride(0),k.stride(1),PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,NQ=16,BLOCK_D=128,EVICT=False,num_warps=4)
    try:
        ms=graph_ev(fn)
        print(f"read_score BN={BN}: {ms:.3f} ms  bytes={64*NUM_COLS*128*2/1e6:.1f}MB -> {64*NUM_COLS*128*2/ms/1e6:.1f} GB/s")
    except Exception as e: print("err",BN,e)
# evict
BN=64
grid=(64, triton.cdiv(NUM_COLS,BN))
for EV in [False, True]:
    def fn():
        read_score_k[grid](k,q,o,k.stride(0),k.stride(1),PAGE_SIZE=PAGE,PTW=PTW,NUM_COLS=NUM_COLS,BN=BN,NQ=16,BLOCK_D=128,EVICT=EV,num_warps=4)
    ms=graph_ev(fn); print(f"evict={EV}: {ms:.3f} ms")
