import os, sys, time, math, gc
import torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention as qsa_native
import qsa_kv8bit as kv8

PAGE = 576
D = 256
HQ = 4
TOPK = 2051
OUT_WIDTH = TOPK

B_BF16_BLOCK_ELEMS = 3446784 // 2   # 1723392 bf16 elems = bytes_per_block bf16 (11 layers+side)
B_FP8_BLOCK_BYTES = 3649536         # bytes_per_block fp8_e4m3


def cdiv(a,b): return (a+b-1)//b


def build_case(name, q_len, seq_lens, page=PAGE, block_stride_bf16=None, block_stride_fp8=None,
               num_blocks=None, seed=7, k_std=1.0, v_std=1.0, topk=TOPK):
    torch.manual_seed(seed)
    reqs = len(seq_lens)
    M = q_len * reqs
    max_pages = max(cdiv(s, page) for s in seq_lens)
    table_width = max(max_pages, 1)
    if num_blocks is None:
        num_blocks = sum(cdiv(s, page) for s in seq_lens)
    if block_stride_bf16 is None:
        block_stride_bf16 = page * 512
    if block_stride_fp8 is None:
        block_stride_fp8 = page * 512
    # CPU metadata
    bt_cpu = torch.full((reqs, table_width), -1, dtype=torch.int32)
    next_blk = 0
    for r, s in enumerate(seq_lens):
        npages = cdiv(s, page)
        for p in range(npages):
            assert next_blk < num_blocks, (name, next_blk, num_blocks)
            bt_cpu[r, p] = next_blk
            next_blk += 1
    logical_positions = torch.empty(M, dtype=torch.int64)
    token_to_req = torch.empty(M, dtype=torch.int32)
    idx = torch.full((M, topk + 1), -1, dtype=torch.int32)
    for r, s in enumerate(seq_lens):
        for t in range(q_len):
            row = r * q_len + t
            pos = s - q_len + t
            logical_positions[row] = pos
            token_to_req[row] = r
            start = max(0, pos + 1 - topk)
            cnt = pos + 1 - start
            if cnt > 0:
                idx[row, :cnt] = torch.arange(start, pos + 1, dtype=torch.int32)
            idx[row, topk] = cnt
    # fill slot mapping for all logical tokens of each request, concatenated
    slots_list = []
    offsets = []
    off = 0
    for r, s in enumerate(seq_lens):
        offsets.append(off)
        for pos in range(s):
            blk = int(bt_cpu[r, pos // page])
            slots_list.append(blk * page + (pos % page))
        off += s
    slots = torch.tensor(slots_list, dtype=torch.int64, device='musa')
    total_tokens = off
    # K/V values (bf16) for all logical tokens concatenated
    key_vals = torch.randn(total_tokens, 1, D, dtype=torch.bfloat16, device='musa') * k_std
    val_vals = torch.randn(total_tokens, 1, D, dtype=torch.bfloat16, device='musa') * v_std
    # caches
    need_bf16 = (num_blocks - 1) * block_stride_bf16 + page * 512
    need_fp8 = (num_blocks - 1) * block_stride_fp8 + page * 512
    storage_bf16 = torch.zeros(need_bf16, dtype=torch.bfloat16, device='musa')
    storage_fp8 = torch.zeros(need_fp8, dtype=torch.uint8, device='musa')
    kv_bf16 = torch.as_strided(storage_bf16, size=(num_blocks, 1, page, 512),
                               stride=(block_stride_bf16, 512, 512, 1))
    kv_fp8 = torch.as_strided(storage_fp8, size=(num_blocks, 1, page, 512),
                              stride=(block_stride_fp8, 512, 512, 1))
    kc_b, vc_b = kv_bf16.transpose(1, 2).split(D, dim=-1)
    kc_f, vc_f = kv_fp8.transpose(1, 2).split(D, dim=-1)
    ks_b = torch.ones((), dtype=torch.float32, device='musa')
    vs_b = torch.ones((), dtype=torch.float32, device='musa')
    ops.reshape_and_cache_flash(key_vals, val_vals, kc_b, vc_b, slots, 'auto', ks_b, vs_b)
    kv8.qsa8_reshape_and_cache(key_vals, val_vals, kc_f, vc_f, slots, k_scale=1.0, v_scale=1.0)
    bt = bt_cpu.to('musa')
    lp = logical_positions.to('musa')
    t2r = token_to_req.to('musa')
    logical_indices = idx.to('musa')
    q = torch.randn(M, HQ, D, dtype=torch.bfloat16, device='musa')
    gate = torch.randn(M, HQ, D, dtype=torch.bfloat16, device='musa')
    torch.musa.synchronize()
    return dict(name=name, q=q, gate=gate, bt=bt, lp=lp, t2r=t2r, li=logical_indices,
                kc_b=kc_b, vc_b=vc_b, kc_f=kc_f, vc_f=vc_f,
                key_vals=key_vals, val_vals=val_vals, offsets=offsets, seq_lens=seq_lens,
                q_len=q_len, reqs=reqs, M=M, total_tokens=total_tokens,
                storage_bf16=storage_bf16, storage_fp8=storage_fp8)


def metrics(got, ref):
    gf = got.float(); rf = ref.float()
    d = gf - rf
    rel = (d.pow(2).sum().sqrt() / rf.pow(2).sum().sqrt().clamp_min(1e-30)).item()
    cos = (torch.sum(gf * rf) / (gf.norm() * rf.norm()).clamp_min(1e-30)).item()
    return rel, cos, d.abs().max().item(), bool(torch.isnan(gf).any().item())


def fp32_row_ref(c, row):
    seqs = c['seq_lens']; offsets = c['offsets']
    req = int(c['t2r'][row].item())
    cnt = int(c['li'][row, TOPK].item())
    toks = c['li'][row, :cnt].long()
    flat = toks + offsets[req]
    ks = c['key_vals'][flat, 0, :].float()
    vs = c['val_vals'][flat, 0, :].float()
    qr = c['q'][row].float()
    scores = (qr @ ks.T) * (D ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    out = probs @ vs
    out = out.to(torch.bfloat16).float() * torch.sigmoid(c['gate'][row].float())
    return out.to(torch.bfloat16)


def timed(fn, iters=20, warmup=5):
    for _ in range(warmup): fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e) / iters


PEAKS=[]
def run_case(name, **kw):
    global PEAKS
    gc.collect()
    torch.musa.empty_cache()
    try:
        torch.musa.reset_peak_memory_stats()
    except Exception:
        pass
    base_mem = torch.musa.memory_allocated()
    c = build_case(name, **kw)
    q, gate = c['q'], c['gate']
    M = c['M']
    ref = torch.empty_like(q)
    qsa_native(q, c['kc_b'], c['vc_b'], c['li'], c['bt'], c['t2r'], False, ref, output_gate=gate)
    out8 = torch.empty_like(q)
    kv8.qsa8_sparse_paged_attention(q, c['kc_f'], c['vc_f'], c['li'], c['bt'], c['t2r'],
                                    False, out8, k_scale=1.0, v_scale=1.0, output_gate=gate)
    torch.musa.synchronize()
    rel, cos, max_abs, nan = metrics(out8, ref)
    print(f"[{name}] M={M} reqs={c['reqs']} q_len={c['q_len']} seqs={c['seq_lens'][:4]}{'...' if len(c['seq_lens'])>4 else ''} "
          f"tokens={c['total_tokens']} topk={TOPK}", flush=True)
    print(f"  8bit vs bf16: rel_l2={rel:.6e} cos={cos:.8f} max_abs={max_abs:.4e} nan={nan}", flush=True)
    # fp32 reference on a few rows
    rows = sorted(set([0, M//2, M-1]))
    for r in rows:
        r32 = fp32_row_ref(c, r)
        rb = ref[r].float(); r8 = out8[r].float(); r32f = r32.float()
        rel8 = ((r8-r32f).pow(2).sum().sqrt()/r32f.pow(2).sum().sqrt().clamp_min(1e-30)).item()
        cos8 = (torch.sum(r8*r32f)/(r8.norm()*r32f.norm()).clamp_min(1e-30)).item()
        relb = ((rb-r32f).pow(2).sum().sqrt()/r32f.pow(2).sum().sqrt().clamp_min(1e-30)).item()
        print(f"   row{r:3d} vs fp32: 8bit rel_l2={rel8:.6e} cos={cos8:.8f} | bf16 rel_l2={relb:.6e}", flush=True)
    # timings
    def fn_bf16():
        qsa_native(q, c['kc_b'], c['vc_b'], c['li'], c['bt'], c['t2r'], False, ref, output_gate=gate)
    def fn_8bit():
        kv8.qsa8_sparse_paged_attention(q, c['kc_f'], c['vc_f'], c['li'], c['bt'], c['t2r'],
                                        False, out8, k_scale=1.0, v_scale=1.0, output_gate=gate)
    try:
        t_b = timed(fn_bf16, iters=10, warmup=3)
        t_8 = timed(fn_8bit, iters=10, warmup=3)
        print(f"  speed: bf16={t_b:.4f} ms/layer  8bit={t_8:.4f} ms/layer  ratio={t_8/t_b:.3f}", flush=True)
    except Exception as e:
        print("  speed timing failed:", type(e).__name__, e, flush=True)
    peak = torch.musa.max_memory_allocated()
    PEAKS.append(peak)
    print(f"  mem peak={peak/1e6:.1f}MB base={base_mem/1e6:.1f}MB alloc_now={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)
    # cleanup
    del c, q, gate, ref, out8
    gc.collect(); torch.musa.empty_cache()
    return rel, cos


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    res = []
    if which in ('all', 'short'):
        seqs64 = [128 + (i * 37) % 900 for i in range(64)]
        res.append(run_case('short64_q1', q_len=1, seq_lens=seqs64, seed=11))
        res.append(run_case('short64_q3', q_len=3, seq_lens=seqs64[:64], seed=12))
        res.append(run_case('short4_realstride', q_len=1, seq_lens=[700, 1024, 300, 544],
                            block_stride_bf16=B_BF16_BLOCK_ELEMS, block_stride_fp8=B_FP8_BLOCK_BYTES,
                            num_blocks=8, seed=13))
    if which in ('all', 'long'):
        res.append(run_case('long68k_q1', q_len=1, seq_lens=[69632], seed=14))
        res.append(run_case('long68k_q3', q_len=3, seq_lens=[69632], seed=15))
    print(f"PEAK_OVERALL={max(PEAKS)/1e6 if PEAKS else 0:.1f}MB", flush=True)
    print("SUMMARY", res, flush=True)

if __name__ == '__main__':
    main()
