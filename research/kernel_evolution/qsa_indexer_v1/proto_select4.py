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

@triton.jit(do_not_specialize=["K", "stride_logits_row", "stride_pos"])
def radix_pass_k(
    logits_ptr, pos_ptr, visible_ptr, prefix_ptr, krem_ptr,
    stride_logits_row, stride_pos, K,
    SHIFT: tl.constexpr, TOPK: tl.constexpr, BLOCK_COLS: tl.constexpr, SHORT_SEQ: tl.constexpr, FIRST: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(pos_ptr + row * stride_pos)
    if pos < SHORT_SEQ:
        return
    visible = tl.load(visible_ptr + row)
    if FIRST:
        k_rem = TOPK
        prefix = tl.zeros((), dtype=tl.int64)
    else:
        k_rem = tl.load(krem_ptr + row)
        prefix = tl.load(prefix_ptr + row)
    ch_offs = tl.arange(0, BLOCK_COLS)
    bins = tl.arange(0, 16)
    hist = tl.zeros((16,), dtype=tl.int32)
    num_chunks = tl.cdiv(K, BLOCK_COLS)
    for chunk in tl.range(0, num_chunks):
        cols = chunk * BLOCK_COLS + ch_offs
        valid = (cols < K) & (cols < visible)
        score = tl.load(logits_ptr + row * stride_logits_row + cols, mask=valid, other=-1.0).to(tl.float32)
        u = score.to(tl.uint32, bitcast=True)
        key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
        if FIRST:
            incl = valid
        else:
            incl = valid & ((key >> (SHIFT + 4)) == (prefix.to(tl.uint32) >> (SHIFT + 4)))
        nib = ((key >> SHIFT) & 0xF).to(tl.int32)
        hist += tl.sum((incl[:, None] & (nib[:, None] == bins[None, :])).to(tl.int32), axis=0)
    total = tl.sum(hist, axis=0)
    cs = tl.cumsum(hist, axis=0)
    desc = total - cs + hist
    cond = (desc >= k_rem) & (hist > 0)
    bucket = tl.max(tl.where(cond, bins, 0), axis=0)
    above = tl.sum(tl.where(bins > bucket, hist, 0), axis=0)
    k_rem = k_rem - above
    prefix = prefix | (bucket.to(tl.int64) << SHIFT)
    tl.store(prefix_ptr + row, prefix)
    tl.store(krem_ptr + row, k_rem)

@triton.jit(do_not_specialize=["K", "stride_logits_row", "stride_pos"])
def collect_sort_k(
    logits_ptr, pos_ptr, visible_ptr, prefix_ptr, cand_ptr, out_blocks_ptr,
    stride_logits_row, stride_pos, K,
    TOPK: tl.constexpr, CAP: tl.constexpr, BLOCK_COLS: tl.constexpr, SHORT_SEQ: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(pos_ptr + row * stride_pos)
    if pos < SHORT_SEQ:
        # leave output untouched (expand short path ignores block_indices)
        return
    visible = tl.load(visible_ptr + row)
    threshold = tl.load(prefix_ptr + row).to(tl.uint32)
    ch_offs = tl.arange(0, BLOCK_COLS)
    co = tl.arange(0, CAP)
    sentinel = -9223372036854775808
    tl.store(cand_ptr + row * CAP + co, tl.full((CAP,), sentinel, dtype=tl.int64))
    tl.debug_barrier()
    num_chunks = tl.cdiv(K, BLOCK_COLS)
    out_pos = 0
    for chunk in tl.range(0, num_chunks):
        cols = chunk * BLOCK_COLS + ch_offs
        valid = (cols < K) & (cols < visible)
        score = tl.load(logits_ptr + row * stride_logits_row + cols, mask=valid, other=-1.0).to(tl.float32)
        u = score.to(tl.uint32, bitcast=True)
        key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
        match = valid & (key >= threshold)
        local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
        target = out_pos + local_rank
        low = 0xFFFFFFFF - cols.to(tl.int64)
        centered = key.to(tl.int64) - 0x80000000
        packed = (centered << 32) | low
        tl.store(cand_ptr + row * CAP + target, packed, mask=match & (target < CAP))
        out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)
    tl.debug_barrier()
    cand = tl.load(cand_ptr + row * CAP + co)
    srt = tl.sort(cand, descending=True)
    low_s = srt & 0xFFFFFFFF
    idx = 0xFFFFFFFF - low_s
    centered_s = srt >> 32
    key_s = centered_s + 0x80000000
    finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
    ok = (srt != sentinel) & (idx >= 0) & (idx < visible.to(tl.int64)) & finite
    tl.store(out_blocks_ptr + row * TOPK + co, tl.where(ok, idx.to(tl.int32), -1), mask=co < TOPK)

def run(M=192, K=17408, visible_list=None, pos_val=66560):
    torch.manual_seed(0)
    logits = torch.randn((M, K), device='musa', dtype=torch.float32) * 10.0
    pos = torch.full((M,), pos_val, device='musa', dtype=torch.int64)
    if visible_list is None:
        vis = torch.full((M,), 16640, device='musa', dtype=torch.int32)
    else:
        vis = torch.tensor(visible_list, device='musa', dtype=torch.int32)
    CAP=1024
    prefix = torch.zeros((M,), device='musa', dtype=torch.int64)
    krem = torch.zeros((M,), device='musa', dtype=torch.int32)
    cand = torch.empty((M, CAP), device='musa', dtype=torch.int64)
    blocks = torch.full((M, 512), -7, device='musa', dtype=torch.int32)
    def fn():
        radix_pass_k[(M,)](logits,pos,vis,prefix,krem,logits.stride(0),pos.stride(0),K,SHIFT=28,TOPK=512,BLOCK_COLS=1024,SHORT_SEQ=2048,FIRST=True,num_warps=4)
        radix_pass_k[(M,)](logits,pos,vis,prefix,krem,logits.stride(0),pos.stride(0),K,SHIFT=24,TOPK=512,BLOCK_COLS=1024,SHORT_SEQ=2048,FIRST=False,num_warps=4)
        radix_pass_k[(M,)](logits,pos,vis,prefix,krem,logits.stride(0),pos.stride(0),K,SHIFT=20,TOPK=512,BLOCK_COLS=1024,SHORT_SEQ=2048,FIRST=False,num_warps=4)
        radix_pass_k[(M,)](logits,pos,vis,prefix,krem,logits.stride(0),pos.stride(0),K,SHIFT=16,TOPK=512,BLOCK_COLS=1024,SHORT_SEQ=2048,FIRST=False,num_warps=4)
        collect_sort_k[(M,)](logits,pos,vis,prefix,cand,blocks,logits.stride(0),pos.stride(0),K,TOPK=512,CAP=CAP,BLOCK_COLS=1024,SHORT_SEQ=2048,num_warps=4)
    fn(); torch.musa.synchronize()
    # reference torch.topk per row on valid slice
    vis_cpu = vis.cpu().tolist()
    ref = torch.full((M,512), -1, device='musa', dtype=torch.int32)
    for r in range(M):
        vv=vis_cpu[r]
        if vv<=0: continue
        k=min(512,vv)
        vals, idx = torch.topk(logits[r,:vv], k, largest=True, sorted=True)
        ref[r,:k]=idx.to(torch.int32)
    eq = torch.equal(blocks, ref)
    print(f"M={M} K={K} vis0={vis_cpu[0]} exact={eq} diffcount={int((blocks!=ref).sum())}")
    if not eq:
        d=(blocks!=ref).nonzero()[:5].tolist()
        print(" first diffs", d, "ours/ref", [(blocks[r,c].item(),ref[r,c].item()) for r,c in d])
        print(" ours top5", blocks[0,:5].tolist(), logits[0,blocks[0,:5]].tolist() if (blocks[0,:5]>=0).all() else None)
        print(" ref top5", ref[0,:5].tolist())
    print("time ms:", graph_ev(fn))

if __name__=='__main__':
    run()
