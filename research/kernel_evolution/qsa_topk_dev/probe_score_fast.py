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

# Page-aligned scalar scoring kernel, grid=(page*tiles + tile, req)
# MODE 0: J1 style sum(keys*q,axis=1) [BN,D]
# MODE 1: transposed keys [D,BN], sum(axis=0)
@triton.jit(do_not_specialize=["page_size","table_width"])
def score_scalar_k(q_ptr, k_ptr, bt_ptr, vis_ptr, logits_ptr,
                   stride_q_row, stride_q_head, stride_blk, stride_tok,
                   stride_bt, stride_logits_row, stride_vis,
                   page_size, table_width,
                   QLEN: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                   BN: tl.constexpr, MODE: tl.constexpr, QHOIST: tl.constexpr):
    idx = tl.program_id(0)
    req = tl.program_id(1)
    ntiles = (page_size + BN - 1) // BN
    page = idx // ntiles
    tile = idx - page * ntiles
    base_col = page * page_size
    tslots = tl.arange(0, 4)
    vis = tl.load(vis_ptr + (req * QLEN + tslots) * stride_vis,
                  mask=tslots < QLEN, other=0)
    max_vis = tl.max(vis, axis=0)
    if base_col >= max_vis:
        return
    physical = tl.load(bt_ptr + req.to(tl.int64) * stride_bt + page)
    if physical < 0:
        return
    dims = tl.arange(0, HEAD_DIM)
    cols_local = tile * BN + tl.arange(0, BN)
    cols = base_col + cols_local
    live = (cols_local < page_size) & (cols < max_vis)
    if MODE == 0:
        keys = tl.load(
            k_ptr + physical.to(tl.int64) * stride_blk
            + cols_local[:, None].to(tl.int64) * stride_tok + dims[None, :],
            mask=live[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        keys_t = tl.load(
            k_ptr + physical.to(tl.int64) * stride_blk
            + dims[:, None] * stride_tok + 0 * cols_local[None, :]
            + cols_local[None, :].to(tl.int64) * stride_tok,
            mask=live[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
    rows = req * QLEN + tslots
    for t in tl.static_range(0, QLEN):
        row_t = req * QLEN + t
        q_base = q_ptr + row_t.to(tl.int64) * stride_q_row
        acc01 = tl.zeros((BN,), dtype=tl.float32)
        acc23 = tl.zeros((BN,), dtype=tl.float32)
        for h in tl.static_range(0, 4):
            qv = tl.load(q_base + h * stride_q_head + dims).to(tl.float32)
            if MODE == 0:
                dot = tl.sum(keys * qv[None, :], axis=1)
            else:
                dot = tl.sum(keys_t * qv[:, None], axis=0)
            if h < 2:
                acc01 += tl.maximum(dot, 0.0)
            else:
                acc23 += tl.maximum(dot, 0.0)
        acc = acc01 + acc23
        v_t = tl.load(vis_ptr + row_t * stride_vis)
        tl.store(logits_ptr + row_t.to(tl.int64) * stride_logits_row + cols,
                 acc, mask=live & (cols < v_t))

# Hoist q: one CTA per page loops tiles, loads q once per token/head? Keep simple q load in registers outside tile loop
@triton.jit(do_not_specialize=["page_size","table_width"])
def score_page_loop_k(q_ptr, k_ptr, bt_ptr, vis_ptr, logits_ptr,
                   stride_q_row, stride_q_head, stride_blk, stride_tok,
                   stride_bt, stride_logits_row, stride_vis,
                   page_size, table_width,
                   QLEN: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                   BN: tl.constexpr):
    req = tl.program_id(0)
    page = tl.program_id(1)
    tslots = tl.arange(0, 4)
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
    ntiles = (page_size + BN - 1) // BN
    for tile in tl.range(0, ntiles):
        cols_local = tile * BN + tl.arange(0, BN)
        cols = base_col + cols_local
        live = (cols_local < page_size) & (cols < max_vis)
        keys = tl.load(
            k_ptr + physical.to(tl.int64) * stride_blk
            + cols_local[:, None].to(tl.int64) * stride_tok + dims[None, :],
            mask=live[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            q_base = q_ptr + row_t.to(tl.int64) * stride_q_row
            acc01 = tl.zeros((BN,), dtype=tl.float32)
            acc23 = tl.zeros((BN,), dtype=tl.float32)
            for h in tl.static_range(0, 4):
                qv = tl.load(q_base + h * stride_q_head + dims).to(tl.float32)
                dot = tl.sum(keys * qv[None, :], axis=1)
                if h < 2:
                    acc01 += tl.maximum(dot, 0.0)
                else:
                    acc23 += tl.maximum(dot, 0.0)
            acc = acc01 + acc23
            v_t = tl.load(vis_ptr + row_t * stride_vis)
            tl.store(logits_ptr + row_t.to(tl.int64) * stride_logits_row + cols,
                     acc, mask=live & (cols < v_t))

def make_case(num_reqs, q_len, page_size, table_width, visible, seed=0, shared=False):
    dev='musa'; torch.manual_seed(seed)
    blocks = 1 if shared else num_reqs*table_width
    torch.manual_seed(seed)
    k_cache = torch.randn((blocks, page_size, 1, 128), device=dev, dtype=torch.bfloat16) * 0.5
    q = torch.randn((num_reqs*q_len,4,128), device=dev, dtype=torch.bfloat16) * 0.3
    if shared:
        bt = torch.zeros((num_reqs, table_width), device=dev, dtype=torch.int32)
    else:
        bt = torch.arange(blocks, device=dev, dtype=torch.int32).view(num_reqs, table_width)
    vis = torch.full((num_reqs*q_len,), visible, device=dev, dtype=torch.int32)
    M=num_reqs*q_len; columns=table_width*page_size
    logits = torch.full((M, columns), -7.0, device=dev, dtype=torch.float32)
    return q,k_cache,bt,vis,logits,columns

# correctness reference via vllm kernel
try:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_mqa_paged_uniform_kernel, _decode_tiles_per_program, _qsa_mqa_padded_consts
    HAVE_REF=True
except Exception as e:
    print("no vllm ref", e); HAVE_REF=False

for (page_size,tw,visible,q_len) in [(544,32,16384,3),(576,32,16384,3),(544,32,16384,1),(544,32,16384,4)]:
    num_reqs=64 if q_len<4 else 64
    q,k,bt,vis,logits,columns=make_case(num_reqs,q_len,page_size,tw,visible)
    M=num_reqs*q_len
    nbytes=num_reqs*visible*128*2/1e6
    print(f"\nCASE q={q_len} page={page_size} tw={tw} cols={columns} vis={visible} keyMB={nbytes:.1f}", flush=True)
    logits_ref=None
    if HAVE_REF:
        logits_ref=torch.full_like(logits,-7.0)
        tpp=_decode_tiles_per_program(num_reqs,columns); dqp,nhp,bd=_qsa_mqa_padded_consts(q_len,4,128)
        gridref=(num_reqs,triton.cdiv(columns,64*tpp))
        def ref_fn():
            _qsa_mqa_paged_uniform_kernel[gridref](q,k,bt,vis,logits_ref,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],*logits_ref.stride()[:-1],
                PAGE_SIZE=page_size,PAGE_TABLE_WIDTH=tw,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=q_len,
                BLOCK_N=64,TILES_PER_PROG=tpp,STAGES=2,NUM_COLUMNS=columns,
                DECODE_QUERY_LEN_PADDED=dqp,NUM_HEADS_PADDED=nhp,BLOCK_D=bd,num_warps=2)
        ref_fn(); torch.musa.synchronize()
    # shared cache variant to isolate compute
    qs,ks,bts,viss,logitss,_=make_case(num_reqs,q_len,page_size,tw,visible,shared=True)
    for MODE in [0,1]:
      for BN in [32,64,128]:
        for nw in [1,2,4]:
          for shared,label in [(False,"real"),(True,"L2")]:
            if shared:
                qq,kk,bb,vv,ll = qs,ks,bts,viss,logitss
            else:
                qq,kk,bb,vv,ll = q,k,bt,vis,logits
            ntiles=(page_size+BN-1)//BN
            grid=(tw*ntiles, num_reqs)
            try:
                ll.fill_(-7.0)
                def fn():
                    score_scalar_k[grid](qq,kk,bb,vv,ll,*qq.stride()[:-1],*kk.stride()[:2],*bb.stride()[:-1],ll.stride(0),vv.stride(0),
                        page_size,tw,QLEN=q_len,HEADS=4,HEAD_DIM=128,BN=BN,MODE=MODE,QHOIST=0,num_warps=nw)
                fn(); torch.musa.synchronize()
                md=0.0
                if not shared and logits_ref is not None:
                    m = vv[:,None] > torch.arange(columns,device='musa').unsqueeze(0)
                    md = (ll-logits_ref).abs()[m].max().item() if m.any() else 0.0
                t=graph_ev(fn,n=6)
                print(f"scalar MODE={MODE} BN={BN} nw={nw} {label}: {t:.4f} ms ({nbytes/t:.0f} GB/s) maxdiff={md:.2e}", flush=True)
            except Exception as ex:
                print(f"scalar MODE={MODE} BN={BN} nw={nw} {label}: FAIL {type(ex).__name__} {str(ex)[:90]}", flush=True)
    # page loop best config
    for BN in [64,128]:
      for nw in [2,4]:
        try:
            grid=(num_reqs,tw)
            logits.fill_(-7.0)
            def fn2():
                score_page_loop_k[grid](q,k,bt,vis,logits,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],logits.stride(0),vis.stride(0),
                    page_size,tw,QLEN=q_len,HEADS=4,HEAD_DIM=128,BN=BN,num_warps=nw)
            t=graph_ev(fn2,n=6)
            print(f"page_loop BN={BN} nw={nw}: {t:.4f} ms ({nbytes/t:.0f} GB/s)", flush=True)
        except Exception as ex:
            print(f"page_loop BN={BN} nw={nw}: FAIL {type(ex).__name__} {str(ex)[:90]}", flush=True)
    del q,k,bt,vis,logits,qs,ks,bts,viss,logitss
    if logits_ref is not None: del logits_ref
    torch.musa.empty_cache()
