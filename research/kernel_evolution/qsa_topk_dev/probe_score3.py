import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)
def graph_ev(fn, n=15, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit(do_not_specialize=["page_size","table_width","stride_blk","stride_tok","stride_bt"])
def load_only_order_k(k_ptr, bt_ptr, out_ptr, stride_blk, stride_tok, stride_bt,
                page_size, table_width, max_vis,
                BN: tl.constexpr, HEAD_DIM: tl.constexpr, ORDER: tl.constexpr):
    if ORDER == 0:
        req = tl.program_id(0); tile = tl.program_id(1); page = tl.program_id(2)
    elif ORDER == 1:
        idx = tl.program_id(0); req = tl.program_id(1)
        ntiles = tl.cdiv(page_size, BN)
        page = idx // ntiles; tile = idx % ntiles
    else:
        idx = tl.program_id(0)
        ntiles = tl.cdiv(page_size, BN)
        per_req = table_width * ntiles
        req = idx // per_req; rem = idx % per_req
        page = rem // ntiles; tile = rem % ntiles
    base_col = page*page_size
    if base_col >= max_vis:
        return
    physical = tl.load(bt_ptr + req.to(tl.int64)*stride_bt + page)
    cols_local = tile*BN + tl.arange(0,BN)
    cols = base_col + cols_local
    dims = tl.arange(0,HEAD_DIM)
    live = (cols_local < page_size) & (cols < max_vis)
    keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk + cols_local[:,None].to(tl.int64)*stride_tok + dims[None,:],
                   mask=live[:,None], other=0.0, eviction_policy="evict_first")
    s = tl.sum(tl.sum(keys.to(tl.float32),axis=1),axis=0)
    tl.store(out_ptr + ((req*64+tile) % out_ptr.numel()) + tl.program_id(0)*0, s)

@triton.jit
def load_only_req_k(k_ptr, bt_ptr, out_ptr, stride_blk, stride_tok, stride_bt,
                    page_size, table_width, max_vis,
                    BN: tl.constexpr, HEAD_DIM: tl.constexpr):
    req = tl.program_id(0)
    dims = tl.arange(0,HEAD_DIM)
    acc = 0.0
    for page in tl.range(0, table_width):
        if page*page_size < max_vis:
            physical = tl.load(bt_ptr + req.to(tl.int64)*stride_bt + page)
            for tile in tl.range(0, tl.cdiv(page_size,BN)):
                cols_local = tile*BN + tl.arange(0,BN)
                cols = page*page_size + cols_local
                live = (cols_local < page_size) & (cols < max_vis)
                keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk + cols_local[:,None].to(tl.int64)*stride_tok + dims[None,:],
                               mask=live[:,None], other=0.0, eviction_policy="evict_first")
                acc += tl.sum(tl.sum(keys.to(tl.float32),axis=1),axis=0)
    tl.store(out_ptr+req, acc)

@triton.jit
def dot_flat_k(k_ptr, q_ptr, out_ptr, stride_k_req, stride_k_row,
               BN: tl.constexpr, HEAD_DIM: tl.constexpr, NQ: tl.constexpr):
    pid = tl.program_id(0)
    req = tl.program_id(1)
    dims = tl.arange(0,HEAD_DIM)
    ncols = tl.arange(0,NQ)
    q = tl.load(q_ptr + req.to(tl.int64)*NQ*HEAD_DIM + ncols[:,None].to(tl.int64)*HEAD_DIM + dims[None,:])
    keys = tl.load(k_ptr + req.to(tl.int64)*stride_k_req + (pid*BN+tl.arange(0,BN))[:,None].to(tl.int64)*stride_k_row + dims[None,:])
    s = tl.dot(keys, q, out_dtype=tl.float32)
    tl.store(out_ptr + req.to(tl.int64)*stride_k_req + (pid*BN+tl.arange(0,BN))[:,None].to(tl.int64)*NQ + ncols[None,:], s)

num_reqs=64; page_size=544; tw=32; visible=16384; max_vis=visible
blocks=num_reqs*tw
torch.manual_seed(0)
k_cache=torch.randn((blocks,page_size,1,128),device='musa',dtype=torch.bfloat16)*0.5
bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
out=torch.empty((num_reqs,64),device='musa',dtype=torch.float32)
outbig=torch.empty((num_reqs,),device='musa',dtype=torch.float32)
for BN in [64,128]:
  ntiles=triton.cdiv(page_size,BN)
  for order in [0,1,2]:
    for nw in [4,8]:
      try:
        if order==0: grid=(num_reqs,ntiles,tw)
        elif order==1: grid=(tw*ntiles,num_reqs)
        else: grid=(num_reqs*tw*ntiles,)
        def fn():
          load_only_order_k[grid](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,max_vis,BN=BN,HEAD_DIM=128,ORDER=order,num_warps=nw)
        t=graph_ev(fn)
        print(f"load_only order={order} BN={BN} nw={nw}: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s)")
      except Exception as ex: print(f"FAIL order{order} BN{BN} nw{nw}: {type(ex).__name__} {str(ex)[:100]}")
for nw in [4,8]:
  try:
    t=graph_ev(lambda: load_only_req_k[(num_reqs,)](k_cache,bt,outbig,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,max_vis,BN=128,HEAD_DIM=128,num_warps=nw))
    print(f"load_only_req nw={nw}: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s)")
  except Exception as ex: print("FAIL req",nw,type(ex).__name__,str(ex)[:100])

# dot flat tests
flat_k = k_cache[:, :, 0, :].reshape(-1,128)[:num_reqs*visible].contiguous()
# per request contiguous view stride_req=visible*128
qbase = torch.randn((num_reqs,3,4,128),device='musa',dtype=torch.bfloat16)
for NQ in [16,32,64]:
    qpad=torch.zeros((num_reqs,NQ,128),device='musa',dtype=torch.bfloat16)
    qpad[:,:12,:]=qbase.reshape(num_reqs,12,128)
    outd=torch.empty((num_reqs,visible,NQ),device='musa',dtype=torch.float32)
    for BN in [32,64,128]:
      for nw in [2,4,8]:
        try:
          grid=(visible//BN, num_reqs)
          def fn():
            dot_flat_k[grid](flat_k,qpad,outd,visible*128,128,BN=BN,HEAD_DIM=128,NQ=NQ,num_warps=nw)
          t=graph_ev(fn,n=8)
          print(f"dot_flat BN={BN} nw={nw} NQ={NQ}: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s, {2*num_reqs*visible*16*128/1e9/t:.2f} TF/s)")
        except Exception as ex: print(f"FAIL dot BN{BN} nw{nw} NQ{NQ}: {type(ex).__name__} {str(ex)[:130]}")
