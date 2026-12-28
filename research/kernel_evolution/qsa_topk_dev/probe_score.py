import os, torch, triton, triton.language as tl, time
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)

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

@triton.jit(do_not_specialize=["page_size","table_width","num_cache_blocks",
                               "stride_q_row","stride_q_head","stride_blk","stride_tok",
                               "stride_bt","stride_logits_row","stride_vis"])
def score_page_kernel(q_ptr, k_ptr, bt_ptr, vis_ptr, logits_ptr,
                      stride_q_row, stride_q_head,
                      stride_blk, stride_tok, stride_bt, stride_logits_row, stride_vis,
                      page_size, table_width, num_cache_blocks,
                      QLEN: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                      BN: tl.constexpr, TILE_T: tl.constexpr, NQ: tl.constexpr):
    req = tl.program_id(0)
    page = tl.program_id(1)
    tile_in_page = tl.program_id(2)
    tslots = tl.arange(0, TILE_T)
    vis = tl.load(vis_ptr + (req * QLEN + tslots) * stride_vis,
                  mask=tslots < QLEN, other=0)
    max_vis = tl.max(vis, axis=0)
    base_col = page * page_size
    if base_col >= max_vis:
        return
    physical = tl.load(bt_ptr + req.to(tl.int64) * stride_bt + page)
    if physical < 0:
        return
    dims = tl.arange(0, HEAD_DIM)
    ncols = tl.arange(0, NQ)
    t_idx = ncols // HEADS
    h_idx = ncols % HEADS
    valid_q = (t_idx < QLEN) & (t_idx < TILE_T)
    q = tl.load(
        q_ptr + (req * QLEN + t_idx)[None, :].to(tl.int64) * stride_q_row
        + h_idx[None, :] * stride_q_head + dims[:, None],
        mask=valid_q[None, :], other=0.0)
    cols_local = tile_in_page * BN + tl.arange(0, BN)
    cols = base_col + cols_local
    live = (cols_local < page_size) & (cols < max_vis)
    keys = tl.load(
        k_ptr + physical.to(tl.int64) * stride_blk
        + cols_local[:, None].to(tl.int64) * stride_tok + dims[None, :],
        mask=live[:, None], other=0.0, eviction_policy="evict_first")
    s = tl.dot(keys, q, out_dtype=tl.float32)
    s = tl.where(valid_q[None, :], tl.maximum(s, 0.0), 0.0)
    s = tl.reshape(s, (BN, TILE_T, HEADS))
    score = tl.sum(s, axis=2)
    rows = req * QLEN + tslots
    store_mask = (live[:, None] & (cols[:, None] < vis[None, :])
                  & (tslots[None, :] < QLEN))
    tl.store(logits_ptr + rows[None, :].to(tl.int64) * stride_logits_row + cols[:, None],
             score, mask=store_mask)

@triton.jit(do_not_specialize=["page_size","table_width","num_cache_blocks",
                               "stride_q_row","stride_q_head","stride_blk","stride_tok",
                               "stride_bt","stride_logits_row","stride_vis"])
def score_page_loop_kernel(q_ptr, k_ptr, bt_ptr, vis_ptr, logits_ptr,
                      stride_q_row, stride_q_head,
                      stride_blk, stride_tok, stride_bt, stride_logits_row, stride_vis,
                      page_size, table_width, num_cache_blocks,
                      QLEN: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                      BN: tl.constexpr, TILE_T: tl.constexpr, NQ: tl.constexpr):
    req = tl.program_id(0)
    page = tl.program_id(1)
    tslots = tl.arange(0, TILE_T)
    vis = tl.load(vis_ptr + (req * QLEN + tslots) * stride_vis,
                  mask=tslots < QLEN, other=0)
    max_vis = tl.max(vis, axis=0)
    base_col = page * page_size
    if base_col >= max_vis:
        return
    physical = tl.load(bt_ptr + req.to(tl.int64) * stride_bt + page)
    if physical < 0:
        return
    dims = tl.arange(0, HEAD_DIM)
    ncols = tl.arange(0, NQ)
    t_idx = ncols // HEADS
    h_idx = ncols % HEADS
    valid_q = (t_idx < QLEN) & (t_idx < TILE_T)
    q = tl.load(
        q_ptr + (req * QLEN + t_idx)[None, :].to(tl.int64) * stride_q_row
        + h_idx[None, :] * stride_q_head + dims[:, None],
        mask=valid_q[None, :], other=0.0)
    rows = req * QLEN + tslots
    n_local_tiles = tl.cdiv(page_size, BN)
    for ti in tl.range(0, n_local_tiles):
        cols_local = ti * BN + tl.arange(0, BN)
        cols = base_col + cols_local
        live = (cols_local < page_size) & (cols < max_vis)
        keys = tl.load(
            k_ptr + physical.to(tl.int64) * stride_blk
            + cols_local[:, None].to(tl.int64) * stride_tok + dims[None, :],
            mask=live[:, None], other=0.0, eviction_policy="evict_first")
        s = tl.dot(keys, q, out_dtype=tl.float32)
        s = tl.where(valid_q[None, :], tl.maximum(s, 0.0), 0.0)
        s = tl.reshape(s, (BN, TILE_T, HEADS))
        score = tl.sum(s, axis=2)
        store_mask = (live[:, None] & (cols[:, None] < vis[None, :])
                      & (tslots[None, :] < QLEN))
        tl.store(logits_ptr + rows[None, :].to(tl.int64) * stride_logits_row + cols[:, None],
                 score, mask=store_mask)

@triton.jit
def read_bw_k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    tl.store(out_ptr + pid, tl.sum(v, axis=0))

def make_case(num_reqs, q_len, page_size, table_width, visible, seed=0):
    dev='musa'
    torch.manual_seed(seed)
    blocks = num_reqs * table_width
    k_cache = torch.randn((blocks, page_size, 1, 128), device=dev, dtype=torch.bfloat16) * 0.5
    q = torch.randn((num_reqs*q_len, 4, 128), device=dev, dtype=torch.bfloat16) * 0.3
    bt = torch.arange(blocks, device=dev, dtype=torch.int32).view(num_reqs, table_width)
    vis = torch.full((num_reqs*q_len,), visible, device=dev, dtype=torch.int32)
    M = num_reqs*q_len
    columns = table_width*page_size
    logits = torch.full((M, columns), -7.0, device=dev, dtype=torch.float32)
    return q,k_cache,bt,vis,logits,columns

# HBM read bandwidth floor test
N = 64*1024*1024  # 256MB fp32
xb = torch.empty(N, device='musa', dtype=torch.float32)
ob = torch.empty(N//4096, device='musa', dtype=torch.float32)
t_read = graph_ev(lambda: read_bw_k[(triton.cdiv(N,4096),)](xb, ob, N, BLOCK=4096, num_warps=8), n=10)
print(f"read_bw 256MB: {t_read:.4f} ms -> {N*4/1e6/t_read:.1f} GB/s", flush=True)
del xb, ob; torch.musa.empty_cache()

for (num_reqs,q_len,page_size,tw,visible) in [(64,3,544,32,16384),(64,3,576,32,16384)]:
    q,k,bt,vis,logits,columns = make_case(num_reqs,q_len,page_size,tw,visible)
    M=num_reqs*q_len
    print(f"\nCASE reqs={num_reqs} qlen={q_len} page={page_size} tw={tw} cols={columns} vis={visible} M={M} key_bytes={num_reqs*visible*128*2/1e6:.1f}MB", flush=True)
    # reference correctness via torch on small slice? Use existing kernel if available
    try:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_mqa_paged_uniform_kernel, _decode_tiles_per_program, _qsa_mqa_padded_consts
        logits_ref = torch.full_like(logits, -7.0)
        tpp = _decode_tiles_per_program(num_reqs, columns)
        dqp,nhp,bd = _qsa_mqa_padded_consts(q_len,4,128)
        grid=(num_reqs, triton.cdiv(columns, 64*tpp))
        def ref_fn():
            _qsa_mqa_paged_uniform_kernel[grid](q,k,bt,vis,logits_ref,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],*logits_ref.stride()[:-1],
                PAGE_SIZE=page_size,PAGE_TABLE_WIDTH=tw,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=q_len,
                BLOCK_N=64,TILES_PER_PROG=tpp,STAGES=2,NUM_COLUMNS=columns,
                DECODE_QUERY_LEN_PADDED=dqp,NUM_HEADS_PADDED=nhp,BLOCK_D=bd,num_warps=2)
        ref_fn(); torch.musa.synchronize()
        t_ref=graph_ev(ref_fn)
        print(f"existing uniform kernel: {t_ref:.4f} ms ({num_reqs*visible*128*2/1e6/t_ref:.1f} GB/s)", flush=True)
    except Exception as ex:
        print("existing ref unavailable", type(ex).__name__, ex, flush=True); logits_ref=None
    for variant in ["tile","loop"]:
      for BN in [64,128,256]:
        if BN > 256: continue
        for nw in [2,4,8]:
          for ns in [1,2]:
            try:
                logits.fill_(-7.0)
                tpp_page = triton.cdiv(page_size, BN)
                if variant=="tile":
                    grid=(num_reqs, tw, tpp_page)
                    kern=score_page_kernel
                else:
                    grid=(num_reqs, tw)
                    kern=score_page_loop_kernel
                def fn():
                    kern[grid](q,k,bt,vis,logits,
                        *q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],logits.stride(0),vis.stride(0),
                        page_size, tw, k.shape[0],
                        QLEN=q_len,HEADS=4,HEAD_DIM=128,BN=BN,TILE_T=4,NQ=16,
                        num_warps=nw,num_stages=ns)
                fn(); torch.musa.synchronize()
                eq = True; maxdiff=0.0
                if logits_ref is not None:
                    # Compare only valid region; ref fills -inf? check
                    m = vis[:,None] > torch.arange(columns,device='musa').unsqueeze(0)
                    diff=(logits-logits_ref).abs()
                    maxdiff = diff[m].max().item() if m.any() else 0.0
                    eq = (diff[m].max().item() == 0.0) if m.any() else True
                t=graph_ev(fn, n=10)
                bw = num_reqs*visible*128*2/1e6/t
                print(f"{variant} BN={BN} nw={nw} ns={ns}: {t:.4f} ms ({bw:.1f} GB/s) maxdiff={maxdiff:.2e} exact={eq}", flush=True)
            except Exception as ex:
                print(f"{variant} BN={BN} nw={nw} ns={ns}: FAIL {type(ex).__name__} {str(ex)[:100]}", flush=True)
    del q,k,bt,vis,logits
    if 'logits_ref' in locals(): del logits_ref
    torch.musa.empty_cache()
