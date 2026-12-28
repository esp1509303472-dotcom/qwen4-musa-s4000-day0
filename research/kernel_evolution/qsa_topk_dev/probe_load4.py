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

@triton.jit
def flat_read_k(x_ptr, out_ptr, n_per_prog, total_n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64)*n_per_prog + tl.arange(0,BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < total_n, other=0.0)
    tl.store(out_ptr + pid, tl.sum(v.to(tl.float32), axis=0))

@triton.jit
def page_flat_read_k(k_ptr, bt_ptr, out_ptr, stride_blk, stride_tok, stride_bt,
                     page_size, table_width, max_vis, nbytes_elems,
                     BN: tl.constexpr, HEAD_DIM: tl.constexpr, DO_RESHAPE: tl.constexpr):
    idx = tl.program_id(0); req = tl.program_id(1)
    ntiles = tl.cdiv(page_size, BN)
    page = idx // ntiles; tile = idx % ntiles
    base_col = page*page_size
    if base_col >= max_vis:
        return
    physical = tl.load(bt_ptr + req.to(tl.int64)*stride_bt + page)
    cols_local = tile*BN + tl.arange(0,BN)
    cols = base_col + cols_local
    dims = tl.arange(0,HEAD_DIM)
    live = (cols_local < page_size) & (cols < max_vis)
    if DO_RESHAPE:
        offs = cols_local[:,None].to(tl.int64)*stride_tok + dims[None,:]
        keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk + offs, mask=live[:,None], other=0.0)
        s = tl.sum(tl.sum(keys.to(tl.float32),axis=1),axis=0)
    else:
        flat = tl.arange(0, BN*HEAD_DIM)
        row = flat // HEAD_DIM; col = flat % HEAD_DIM
        cl = tile*BN + row
        live_f = (cl < page_size) & (base_col + cl < max_vis)
        offs = cl.to(tl.int64)*HEAD_DIM + col
        keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk + offs, mask=live_f, other=0.0)
        s = tl.sum(keys.to(tl.float32), axis=0)
    tl.store(out_ptr + (req*64+tl.minimum(tile,63)), s)

@triton.jit
def page_loop_req_k(k_ptr, bt_ptr, out_ptr, stride_blk, stride_tok, stride_bt,
                    page_size, table_width, max_vis, BN: tl.constexpr, HEAD_DIM: tl.constexpr):
    req = tl.program_id(0)
    dims = tl.arange(0,HEAD_DIM)
    flat = tl.arange(0, BN*HEAD_DIM)
    row = flat // HEAD_DIM; col = flat % HEAD_DIM
    acc = 0.0
    for page in tl.range(0, table_width):
        if page*page_size < max_vis:
            physical = tl.load(bt_ptr + req.to(tl.int64)*stride_bt + page)
            for tile in tl.range(0, tl.cdiv(page_size,BN)):
                cl = tile*BN + row
                live_f = (cl < page_size) & (page*page_size + cl < max_vis)
                offs = cl.to(tl.int64)*HEAD_DIM + col
                keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk + offs, mask=live_f, other=0.0)
                acc += tl.sum(keys.to(tl.float32), axis=0)
    tl.store(out_ptr+req, acc)

num_reqs=64; page_size=544; tw=32; visible=16384; max_vis=visible
blocks=num_reqs*tw
torch.manual_seed(0)
k_cache=torch.randn((blocks,page_size,1,128),device='musa',dtype=torch.bfloat16)*0.5
bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
out=torch.empty((num_reqs*64,),device='musa',dtype=torch.float32)
nbytes=num_reqs*visible*128*2/1e6
# flat read baseline on same kcache buffer size 285MB
flat=k_cache.view(-1)
nprog=triton.cdiv(flat.numel(), 8192)
t=graph_ev(lambda: flat_read_k[(nprog,)](flat,out,8192,flat.numel(),BLOCK=8192,num_warps=4), n=8)
print(f"flat read all {flat.numel()*2/1e6:.1f}MB: {t:.4f} ms ({flat.numel()*2/1e6/t:.1f} GB/s)", flush=True)
for BN in [64,128]:
  for order in [0,1]:
    for nw in [4,8]:
      ntiles=triton.cdiv(page_size,BN)
      if order==0:
        grid=(tw*ntiles,num_reqs)
      else:
        grid=(num_reqs*tw*ntiles,)
      for reshape in [True,False]:
        try:
          def fn():
            if order==0:
              page_flat_read_k[grid](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,max_vis,0,BN=BN,HEAD_DIM=128,DO_RESHAPE=reshape,num_warps=nw)
            else:
              # no req split version not available; skip
              page_flat_read_k[(tw*ntiles,num_reqs)](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,max_vis,0,BN=BN,HEAD_DIM=128,DO_RESHAPE=reshape,num_warps=nw)
          t=graph_ev(fn,n=8)
          print(f"paged order={order} BN={BN} nw={nw} 2D={reshape}: {t:.4f} ms ({nbytes/t:.1f} GB/s)", flush=True)
        except Exception as ex: print("FAIL paged",order,BN,nw,reshape,type(ex).__name__,str(ex)[:120], flush=True)
for BN in [64,128,256]:
  for nw in [4,8]:
    try:
      t=graph_ev(lambda: page_loop_req_k[(num_reqs,)](k_cache,bt,out,k_cache.stride(0),k_cache.stride(1),bt.stride(0),page_size,tw,max_vis,BN=BN,HEAD_DIM=128,num_warps=nw), n=8)
      print(f"page_loop_req BN={BN} nw={nw}: {t:.4f} ms ({nbytes/t:.1f} GB/s)", flush=True)
    except Exception as ex: print("FAIL reqloop",BN,nw,type(ex).__name__,str(ex)[:120], flush=True)
