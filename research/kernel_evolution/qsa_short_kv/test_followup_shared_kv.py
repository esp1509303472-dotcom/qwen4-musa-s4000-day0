import sys, time, types, torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
import qsa_shared_kv as skv
from qsa_shared_kv import (
    qsa_shared_kv_attention, warmup_qsa_shared_kv, is_qsa_shared_kv_ready,
    set_active_page_size, get_active_page_size, _WARMED, _WORKSPACE,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

OUT_WIDTH = 2051

def make_inputs(q_len, num_reqs, seq_lens, page_size, block_stride=None, seed=1, num_blocks=None):
    M = q_len * num_reqs
    max_seq = max(seq_lens)
    max_pages = (max_seq + page_size - 1) // page_size
    if num_blocks is None:
        num_blocks = num_reqs * max_pages + 4
    if block_stride is None:
        block_stride = page_size * 512
    needed = (num_blocks - 1) * block_stride + page_size * 512
    torch.manual_seed(seed)
    storage = torch.randn(needed, dtype=torch.bfloat16, device='musa')
    view = torch.as_strided(storage, size=(num_blocks, 1, page_size, 512),
                            stride=(block_stride, page_size * 512, 512, 1))
    kv = view.transpose(1, 2)
    k, v = kv.split(256, dim=-1)
    table_width = 76 if page_size == 544 else 143
    bt = torch.full((num_reqs, table_width), -1, dtype=torch.int32, device='musa')
    nxt = 0
    for r in range(num_reqs):
        npages = (seq_lens[r] + page_size - 1) // page_size
        for p in range(npages):
            bt[r, p] = nxt
            nxt += 1
    lp = torch.empty(M, dtype=torch.int64, device='musa')
    t2r = torch.empty(M, dtype=torch.int32, device='musa')
    for r in range(num_reqs):
        base = seq_lens[r] - q_len
        for t in range(q_len):
            row = r * q_len + t
            lp[row] = base + t
            t2r[row] = r
    torch.manual_seed(seed + 100)
    q = torch.randn(M, 4, 256, dtype=torch.bfloat16, device='musa')
    gate = torch.randn(M, 4, 256, dtype=torch.bfloat16, device='musa')
    idx = torch.full((M, OUT_WIDTH + 1), -1, dtype=torch.int32, device='cpu')
    lp_cpu = lp.cpu()
    for row in range(M):
        cnt = min(max(int(lp_cpu[row]) + 1, 0), OUT_WIDTH)
        if cnt > 0:
            idx[row, :cnt] = torch.arange(cnt, dtype=torch.int32)
        idx[row, OUT_WIDTH] = cnt
    li = idx.to('musa')
    return q, k, v, bt, lp, t2r, gate, li, storage

def run_case(name, q_len, num_reqs, seq_lens, page_size, block_stride=None, num_blocks=None, graph=False):
    q, k, v, bt, lp, t2r, gate, li, storage = make_inputs(q_len, num_reqs, seq_lens, page_size, block_stride, seed=hash(name)&0xffff, num_blocks=num_blocks)
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, ref, output_gate=gate)
    out = torch.empty_like(q)
    def fast():
        qsa_shared_kv_attention(q, k, v, bt, lp, gate, out, q_len=q_len,
                                num_splits=8, block_n=32, num_warps=2,
                                num_stages=2, en_wmma=True)
    for _ in range(3): fast()
    torch.musa.synchronize()
    d = (out.float() - ref.float()).abs()
    print(f"[{name}] q={q_len} reqs={num_reqs} M={q.shape[0]} page={page_size} max_abs={d.max().item():.4e} mean_abs={d.mean().item():.4e} rel_l2={(d.pow(2).sum().sqrt()/ref.float().pow(2).sum().sqrt()).item():.4e} nan={torch.isnan(out).any().item()}", flush=True)
    if graph:
        eager = out.clone(); torch.musa.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            fast()
        torch.musa.synchronize()
        out.zero_(); torch.musa.synchronize()
        for _ in range(50): g.replay()
        torch.musa.synchronize()
        print(f"  [{name}] graph 50 replays diff_vs_eager={(out.float()-eager.float()).abs().max().item():.4e}", flush=True)
        s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(50): g.replay()
        e.record(); torch.musa.synchronize()
        print(f"  [{name}] graph replay ms/layer={s.elapsed_time(e)/50:.4f} x10={s.elapsed_time(e)/5:.3f}", flush=True)
    return d.max().item()

def main():
    torch.musa.set_device(0)
    mx = 0.0
    seqs64 = [256 + (i * 12) % 769 for i in range(64)]
    # dynamic page sizes 544 and 288; q_len 1..5
    mx = max(mx, run_case('p544_q1_large', 1, 64, seqs64, 544, graph=True))
    mx = max(mx, run_case('p544_q3', 3, 64, seqs64, 544))
    mx = max(mx, run_case('p544_q4', 4, 64, seqs64, 544))
    mx = max(mx, run_case('p544_q5', 5, 32, seqs64[:32], 544))
    mx = max(mx, run_case('p288_q1_large', 1, 64, [1024]*64, 288, graph=True))
    mx = max(mx, run_case('p288_q3_1024', 3, 64, [1024]*64, 288))
    mx = max(mx, run_case('p288_q4_1024', 4, 64, [1024]*64, 288))
    mx = max(mx, run_case('p288_q1_edges', 1, 12, [1,2,3,4,255,256,287,288,289,543,544,1024], 288))
    # real large block stride for page=288 (8 blocks -> ~28MB)
    mx = max(mx, run_case('p288_q1_bigstride', 1, 4, [700, 1024, 300, 544], 288, block_stride=1723392, num_blocks=8, graph=True))
    # warmup API with page_size
    _WARMED.clear(); _WORKSPACE.clear()
    warmup_qsa_shared_kv(1, 64, 4, 256, device='musa:0', num_splits=8, block_n=32,
                         num_warps=2, num_stages=2, en_wmma=True, page_size=288)
    print("warm ready q1 m64 p288:", is_qsa_shared_kv_ready(1, 64, 4, 256, device='musa:0',
          num_splits=8, block_n=32, num_warps=2, num_stages=2, en_wmma=True, page_size=288),
          "p544:", is_qsa_shared_kv_ready(1, 64, 4, 256, device='musa:0',
          num_splits=8, block_n=32, num_warps=2, num_stages=2, en_wmma=True, page_size=544), flush=True)
    print(f"ALL MAX_ABS={mx:.4e} mem={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)

if __name__ == '__main__':
    main()
