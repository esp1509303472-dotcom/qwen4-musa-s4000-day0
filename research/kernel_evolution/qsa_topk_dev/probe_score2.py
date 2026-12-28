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

# load-only paged kernel, same grid as tile
@triton.jit(do_not_specialize=["page_size","table_width","stride_blk","stride_tok","stride_bt"])
def load_only_k(k_ptr, bt_ptr, out_ptr, stride_blk, stride_tok, stride_bt,
                page_size, table_width, visible, max_vis,
                BN: tl.constexpr, HEAD_DIM: tl.constexpr):
    req = tl.program_id(0)
    tile = tl.program_id(1)
    page = tl.program_id(2)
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
    tl.store(out_ptr + req*64 + tile, s)

# load + dot kernel with NQ param, no paging (contiguous keys per req) for dot efficiency
@triton.jit(do_not_specialize=["stride_blk","stride_tok","K"])
def dot_flat_k(k_ptr, q_ptr, out_ptr, stride_blk, stride_tok, K,
               BN: tl.constexpr, HEAD_DIM: tl.constexpr, NQ: tl.constexpr):
    pid = tl.program_id(0)
    req = tl.program_id(1)
    base = pid*BN
    dims = tl.arange(0,HEAD_DIM)
    ncols = tl.arange(0,NQ)
    q = tl.load(q_ptr + req*16*HEAD_DIM + (ncols % 16)[:,None]*0 + dims[None,:] + ncols[:,None]*HEAD_DIM, mask=ncols[:,None] < 16, other=0.0)
    keys = tl.load(k_ptr + req.to(tl.int64)*stride_blk + (base+tl.arange(0,BN))[:,None].to(tl.int64)*stride_tok + dims[None,:])
    s = tl.dot(keys, q, out_dtype=tl.float32)
    tl.store(out_ptr + req*16*BN + tl.arange(0,BN)[:,None]*0 + ncols[None,:], s, mask=tl.arange(0,BN)[:,None]<BN)

num_reqs=64; page_size=544; tw=32; visible=16384
blocks=num_reqs*tw
torch.manual_seed(0)
k_cache=torch.randn((blocks,page_size,1,128),device='musa',dtype=torch.bfloat16)*0.5
q=torch.randn((num_reqs*3,4,128),device='musa',dtype=torch.bfloat16)*0.3
bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
out=torch.empty((num_reqs,64),device='musa',dtype=torch.float32)
for BN in [64,128]:
  tiles=triton.cdiv(page_size,BN)
  grid=(num_reqs,tiles,tw)
  try:
    t=graph_ev(lambda: load_only_k[grid](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,visible,torch.tensor(visible).item() if False else 16384,BN=BN,HEAD_DIM=128,num_warps=4))
    print(f"load_only BN={BN} nw=4: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s)")
  except Exception as ex: print("FAIL load",BN,type(ex).__name__,str(ex)[:100])
for nw in [2,4,8]:
    t=graph_ev(lambda: load_only_k[grid](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,visible,16384,BN=128,HEAD_DIM=128,num_warps=nw))
    print(f"load_only BN=128 nw={nw}: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s)")

# dot efficiency on contiguous keys (reuse same request keys contiguous layout)
# build flat keys [num_reqs*visible, 128]
flat_k = k_cache[:, :, 0, :].reshape(-1,128)[:num_reqs*visible].contiguous()
qflat = q.view(num_reqs, 3,4,128).permute(0,2,1,3).reshape(num_reqs,12,128)
qpad = torch.zeros((num_reqs,16,128),device='musa',dtype=torch.bfloat16)
qpad[:,:12,:] = qflat.reshape(num_reqs,12,128)
outd = torch.empty((num_reqs, 128*16),device='musa',dtype=torch.float32)
for BN in [64,128]:
  for nw in [2,4,8]:
    for NQ in [16,32,64]:
      try:
        grid=(visible//BN, num_reqs)
        def fn():
            dot_flat_k[grid](flat_k, qpad, outd, visible*128, 128, visible, BN=BN, HEAD_DIM=128, NQ=NQ, num_warps=nw)
        t=graph_ev(fn, n=10)
        print(f"dot_flat BN={BN} nw={nw} NQ={NQ}: {t:.4f} ms ({num_reqs*visible*128*2/1e6/t:.1f} GB/s, {2*num_reqs*visible*16*128/1e9/t:.2f} TFLOP/s)")
      except Exception as ex:
        print(f"dot_flat BN={BN} nw={nw} NQ={NQ}: FAIL {type(ex).__name__} {str(ex)[:80]}")
