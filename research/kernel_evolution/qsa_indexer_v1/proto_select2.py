import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
torch.musa.set_device(0)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_topk_musa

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

SENTINEL = -9223372036854775808

@triton.jit(do_not_specialize=["K"])
def select_kernel(
    logits_ptr, pos_ptr, visible_ptr, cand_ptr, out_blocks_ptr,
    stride_logits_row, stride_pos,
    K,
    TOPK: tl.constexpr, BLOCK_COLS: tl.constexpr, SHORT_SEQ: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(pos_ptr + row * stride_pos)
    if pos < SHORT_SEQ:
        return
    visible = tl.load(visible_ptr + row)
    num_chunks = tl.cdiv(K, BLOCK_COLS)
    ch_offs = tl.arange(0, BLOCK_COLS)
    bins = tl.arange(0, 256)
    k_rem = TOPK
    prefix = 0
    for s in tl.static_range(0, 4):
        shift = 24 - 8 * s
        hist = tl.zeros((256,), dtype=tl.int32)
        for chunk in tl.range(0, num_chunks):
            cols = chunk * BLOCK_COLS + ch_offs
            inb = cols < K
            valid = inb & (cols < visible)
            score = tl.load(logits_ptr + row * stride_logits_row + cols, mask=valid, other=-1.0).to(tl.float32)
            u = score.to(tl.uint32, bitcast=True)
            key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
            if s == 0:
                incl = valid
            else:
                incl = valid & ((key >> (shift + 8)) == prefix.to(tl.uint32))
            byte = ((key >> shift) & 0xFF).to(tl.int32)
            byte_in = tl.where(incl, byte, 0)
            h = tl.histogram(byte_in, 256)
            excluded = tl.sum((1 - incl.to(tl.int32)), axis=0)
            hist += h - tl.where(bins == 0, excluded, 0)
        total = tl.sum(hist, axis=0)
        cs = tl.cumsum(hist, axis=0)
        desc = total - cs + hist
        cond = (desc >= k_rem) & (hist > 0)
        bucket = tl.max(tl.where(cond, bins, 0), axis=0)
        above = tl.sum(tl.where(bins > bucket, hist, 0), axis=0)
        k_rem = k_rem - above
        prefix = prefix | (bucket << shift)

    threshold = prefix.to(tl.uint32)
    # init candidates to sentinel
    co = tl.arange(0, TOPK)
    tl.store(cand_ptr + row * TOPK + co, tl.full((TOPK,), -9223372036854775808, dtype=tl.int64))
    out_pos = 0
    tie_rem = k_rem
    for chunk in tl.range(0, num_chunks):
        cols = chunk * BLOCK_COLS + ch_offs
        inb = cols < K
        valid = inb & (cols < visible)
        score = tl.load(logits_ptr + row * stride_logits_row + cols, mask=valid, other=-1.0).to(tl.float32)
        u = score.to(tl.uint32, bitcast=True)
        key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
        is_above = valid & (key > threshold)
        is_eq = valid & (key == threshold)
        eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        take_eq = is_eq & (eq_rank < tie_rem)
        tie_rem = tie_rem - tl.sum(take_eq.to(tl.int32), axis=0)
        match = is_above | take_eq
        local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
        target = out_pos + local_rank
        low = (0xFFFFFFFF - cols.to(tl.int64))
        centered = key.to(tl.int64) - 0x80000000
        packed = (centered << 32) | low
        tl.store(cand_ptr + row * TOPK + target, packed, mask=match & (target < TOPK))
        out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)

    cand = tl.load(cand_ptr + row * TOPK + co)
    srt = tl.sort(cand, descending=True)
    low_s = srt & 0xFFFFFFFF
    idx = 0xFFFFFFFF - low_s
    centered_s = srt >> 32
    key_s = centered_s + 0x80000000
    finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
    ok = (srt != -9223372036854775808) & (idx >= 0) & (idx < visible.to(tl.int64)) & finite
    tl.store(out_blocks_ptr + row * TOPK + co, tl.where(ok, idx.to(tl.int32), -1))

def run(M=192, K=17408, visible_val=16640, pos_val=66560):
    torch.manual_seed(0)
    logits = torch.randn((M, K), device='musa', dtype=torch.float32) * 3.0
    pos = torch.full((M,), pos_val, device='musa', dtype=torch.int64)
    vis = torch.full((M,), visible_val, device='musa', dtype=torch.int32)
    cand = torch.empty((M, 512), device='musa', dtype=torch.int64)
    out = torch.full((M, 512), -7, device='musa', dtype=torch.int32)
    def fn():
        select_kernel[(M,)](logits, pos, vis, cand, out, logits.stride(0), pos.stride(0), K,
                            TOPK=512, BLOCK_COLS=1024, SHORT_SEQ=2048, num_warps=4)
    fn(); torch.musa.synchronize()
    print("out first", out[0,:8].tolist(), "last", out[0,-4:].tolist(), "n_nonnneg", int((out>=0).sum()))
    # reference using _qsa_topk_musa
    blocks = torch.empty((M, 512), device='musa', dtype=torch.int32)
    masked = torch.empty((M, K), device='musa', dtype=torch.float32)
    scores = torch.empty((M, 512), device='musa', dtype=torch.float32)
    inds = torch.empty((M, 512), device='musa', dtype=torch.int64)
    _qsa_topk_musa(logits, vis, blocks, K, masked, scores, inds)
    torch.musa.synchronize()
    eq = torch.equal(out, blocks)
    print("exact match:", eq, "max diff", (out.float()-blocks.float()).abs().max().item() if not eq else 0)
    if not eq:
        diff = (out != blocks).nonzero()
        print("diff count", diff.shape[0], "first", diff[:5].tolist())
        r,c = diff[0].tolist()
        print("row",r,"col",c,"ours",out[r,c].item(),"ref",blocks[r,c].item(),"score ours/ref",logits[r,out[r,c]].item() if out[r,c]>=0 else None, logits[r,blocks[r,c]].item() if blocks[r,c]>=0 else None)
    print("time:", graph_ev(fn), "ms")

if __name__ == '__main__':
    run()
