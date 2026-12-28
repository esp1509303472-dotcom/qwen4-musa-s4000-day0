import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)
def graph_ev(fn, n=10, warm=3):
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
def dot_flat_k(k_ptr, q_ptr, out_ptr, stride_k_req, stride_k_row, stride_q_req,
               BN: tl.constexpr, HEAD_DIM: tl.constexpr, NQ: tl.constexpr, STORE: tl.constexpr):
    tile = tl.program_id(0)
    req = tl.program_id(1)
    dims = tl.arange(0,HEAD_DIM)
    ncols = tl.arange(0,NQ)
    # q stored [NQ, HEAD_DIM] contiguous per req; load transposed to [HEAD_DIM, NQ]
    q = tl.load(q_ptr + req.to(tl.int64)*stride_q_req + ncols[None,:].to(tl.int64)*HEAD_DIM + dims[:,None])
    keys = tl.load(k_ptr + req.to(tl.int64)*stride_k_req + (tile*BN+tl.arange(0,BN))[:,None].to(tl.int64)*stride_k_row + dims[None,:])
    s = tl.dot(keys, q, out_dtype=tl.float32)
    if STORE:
        tl.store(out_ptr + req.to(tl.int64)*stride_k_req + (tile*BN+tl.arange(0,BN))[:,None].to(tl.int64)*NQ + ncols[None,:], s)
    else:
        tl.store(out_ptr + req*64+tile, tl.sum(tl.sum(s,axis=1),axis=0))

num_reqs=64; visible=16384; max_vis=visible
torch.manual_seed(0)
for dtype in [torch.bfloat16, torch.float16]:
  flat_k=torch.randn((num_reqs*visible,128),device='musa',dtype=dtype)*0.5
  for NQ in [16,32,64]:
    q=torch.randn((num_reqs,NQ,128),device='musa',dtype=dtype)*0.3
    out=torch.empty((num_reqs,visible,NQ),device='musa',dtype=torch.float32)
    out_s=torch.empty((num_reqs*64,),device='musa',dtype=torch.float32)
    for BN in [64,128]:
      for nw in [2,4,8]:
        with torch.no_grad():
          try:
            grid=(visible//BN, num_reqs)
            def fn():
                dot_flat_k[grid](flat_k,q,out_s,0,128,0,BN=BN,HEAD_DIM=128,NQ=NQ,STORE=False,num_warps=nw)
            t=graph_ev(fn,n=5)
            print(f"dot_compute_only dtype={dtype} BN={BN} nw={nw} NQ={NQ}: {t:.4f} ms", flush=True)
          except Exception as ex:
            print(f"FAIL compute {dtype} BN{BN} nw{nw} NQ{NQ}: {type(ex).__name__} {str(ex)[:100]}", flush=True)
  del flat_k,q,out,out_s; torch.musa.empty_cache()
