import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)
def graph_ev(fn, n=8, warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

@triton.jit(do_not_specialize=["page_size","table_width"])
def score_opt_k(q_ptr, k_ptr, bt_ptr, vis_ptr, logits_ptr,
                stride_q_row, stride_q_head, stride_blk, stride_tok,
                stride_bt, stride_logits_row, stride_vis,
                page_size, table_width,
                QLEN: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                BN: tl.constexpr, MODE: tl.constexpr):
    idx = tl.program_id(0); req = tl.program_id(1)
    ntiles = (page_size + BN - 1) // BN
    page = idx // ntiles; tile = idx - page * ntiles
    base_col = page * page_size
    tslots = tl.arange(0, 4)
    vis = tl.load(vis_ptr + (req * QLEN + tslots) * stride_vis, mask=tslots < QLEN, other=0)
    max_vis = tl.max(vis, axis=0)
    if base_col >= max_vis: return
    physical = tl.load(bt_ptr + req.to(tl.int64) * stride_bt + page)
    if physical < 0: return
    dims = tl.arange(0, HEAD_DIM)
    cols_local = tile * BN + tl.arange(0, BN)
    cols = base_col + cols_local
    live = (cols_local < page_size) & (cols < max_vis)
    keys = tl.load(k_ptr + physical.to(tl.int64)*stride_blk
                   + cols_local[:, None].to(tl.int64)*stride_tok + dims[None, :],
                   mask=live[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
    if MODE == 0:  # base sequential per head
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            q_base = q_ptr + row_t.to(tl.int64) * stride_q_row
            acc01 = tl.zeros((BN,), dtype=tl.float32)
            acc23 = tl.zeros((BN,), dtype=tl.float32)
            for h in tl.static_range(0, 4):
                qv = tl.load(q_base + h * stride_q_head + dims).to(tl.float32)
                dot = tl.sum(keys * qv[None, :], axis=1)
                if h < 2: acc01 += tl.maximum(dot, 0.0)
                else: acc23 += tl.maximum(dot, 0.0)
            acc = acc01 + acc23
            v_t = tl.load(vis_ptr + row_t * stride_vis)
            tl.store(logits_ptr + row_t.to(tl.int64)*stride_logits_row + cols, acc, mask=live & (cols < v_t))
    elif MODE == 1:  # batched 4 heads per token
        hh = tl.arange(0, 4)
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            q_base = q_ptr + row_t.to(tl.int64) * stride_q_row
            # qmat [D,4]
            qmat = tl.load(q_base + hh[None, :] * stride_q_head + dims[:, None]).to(tl.float32)
            prod = keys[:, :, None] * qmat[None, :, :]
            dots = tl.sum(prod, axis=1)  # [BN,4]
            dots = tl.maximum(dots, 0.0)
            # pairwise tree (0+1)+(2+3)
            # split via masks sums
            h0 = tl.sum(tl.where(hh[None,:] == 0, dots, 0.0), axis=1)
            h1 = tl.sum(tl.where(hh[None,:] == 1, dots, 0.0), axis=1)
            h2 = tl.sum(tl.where(hh[None,:] == 2, dots, 0.0), axis=1)
            h3 = tl.sum(tl.where(hh[None,:] == 3, dots, 0.0), axis=1)
            acc = (h0 + h1) + (h2 + h3)
            v_t = tl.load(vis_ptr + row_t * stride_vis)
            tl.store(logits_ptr + row_t.to(tl.int64)*stride_logits_row + cols, acc, mask=live & (cols < v_t))
    elif MODE == 2:  # trans after load, reduce axis0
        kt = tl.trans(keys)
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            q_base = q_ptr + row_t.to(tl.int64) * stride_q_row
            acc01 = tl.zeros((BN,), dtype=tl.float32)
            acc23 = tl.zeros((BN,), dtype=tl.float32)
            for h in tl.static_range(0, 4):
                qv = tl.load(q_base + h * stride_q_head + dims).to(tl.float32)
                dot = tl.sum(kt * qv[:, None], axis=0)
                if h < 2: acc01 += tl.maximum(dot, 0.0)
                else: acc23 += tl.maximum(dot, 0.0)
            acc = acc01 + acc23
            v_t = tl.load(vis_ptr + row_t * stride_vis)
            tl.store(logits_ptr + row_t.to(tl.int64)*stride_logits_row + cols, acc, mask=live & (cols < v_t))
    else:  # MODE 3: batched all NQ=QLEN*4 rows via 3D reduce, mask power2 NQ
        NQ: tl.constexpr = 4 if QLEN <= 1 else (8 if QLEN <= 2 else 16)
        nq = tl.arange(0, NQ)
        t_idx = nq // 4
        h_idx = nq % 4
        valid_q = (t_idx < QLEN) & (h_idx < 4)
        # qmat [D,NQ]
        qmat = tl.load(q_ptr + (req*QLEN + t_idx)[None,:].to(tl.int64)*stride_q_row
                       + h_idx[None,:]*stride_q_head + dims[:,None],
                       mask=valid_q[None,:], other=0.0).to(tl.float32)
        prod = keys[:, :, None] * qmat[None, :, :]  # [BN,D,NQ]
        dots = tl.sum(prod, axis=1)  # [BN,NQ]
        dots = tl.maximum(dots, 0.0)
        # sum over heads within each token: reshape [BN, NQ//4, 4] -> sum axis2
        d3 = tl.reshape(dots, (BN, NQ//4, 4))
        score = tl.sum(d3, axis=2)  # [BN,NQ//4]
        row_s = tl.arange(0, NQ//4)
        rows = req*QLEN + row_s
        vis_row = tl.load(vis_ptr + rows*stride_vis, mask=row_s < QLEN, other=0)
        mask2 = live[:,None] & (cols[:,None] < vis_row[None,:]) & (row_s[None,:] < QLEN)
        tl.store(logits_ptr + rows[None,:].to(tl.int64)*stride_logits_row + cols[:,None], score, mask=mask2)

def make_case(num_reqs, q_len, page_size, table_width, visible, shared=False):
    dev='musa'; torch.manual_seed(0)
    blocks = 1 if shared else num_reqs*table_width
    torch.manual_seed(0)
    k_cache = torch.randn((blocks, page_size, 1, 128), device=dev, dtype=torch.bfloat16) * 0.5
    q = torch.randn((num_reqs*q_len,4,128), device=dev, dtype=torch.bfloat16) * 0.3
    bt = torch.zeros((num_reqs, table_width), device=dev, dtype=torch.int32) if shared else torch.arange(blocks, device=dev, dtype=torch.int32).view(num_reqs, table_width)
    vis = torch.full((num_reqs*q_len,), visible, device=dev, dtype=torch.int32)
    M=num_reqs*q_len; columns=table_width*page_size
    logits = torch.full((M, columns), -7.0, device=dev, dtype=torch.float32)
    return q,k_cache,bt,vis,logits,columns

page_size=544; tw=32; visible=16384; num_reqs=64
q_len=3
q,k,bt,vis,logits,columns=make_case(num_reqs,q_len,page_size,tw,visible)
M=num_reqs*q_len; nbytes=num_reqs*visible*128*2/1e6
# reference via scalar base MODE0 BN64 nw2 for correctness
for MODE,BNs,nws in [(0,[64],[2]),(1,[8,16,32,64],[1,2,4]),(2,[16,32,64],[2,4]),(3,[4,8,16,32],[1,2,4])]:
  for BN in BNs:
    for nw in nws:
      try:
        ntiles=(page_size+BN-1)//BN
        grid=(tw*ntiles, num_reqs)
        def fn():
            score_opt_k[grid](q,k,bt,vis,logits,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],logits.stride(0),vis.stride(0),
                page_size,tw,QLEN=q_len,HEADS=4,HEAD_DIM=128,BN=BN,MODE=MODE,num_warps=nw)
        fn(); torch.musa.synchronize()
        t=graph_ev(fn,n=6)
        print(f"MODE={MODE} BN={BN} nw={nw} real q3: {t:.4f} ms ({nbytes/t:.0f} GB/s)", flush=True)
      except Exception as ex:
        print(f"MODE={MODE} BN={BN} nw={nw}: FAIL {type(ex).__name__} {str(ex)[:100]}", flush=True)
