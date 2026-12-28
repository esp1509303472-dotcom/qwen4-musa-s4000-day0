import sys, time, torch
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_b_fast_qsa')
from test_correct import make_inputs
from qsa_shared_kv import (qsa_shared_kv_attention, _WORKSPACE, _WARMED,
                           warmup_qsa_shared_kv, is_qsa_shared_kv_ready)
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

def sync(): torch.musa.synchronize()

def run_case(q_len, reqs, seqs, label):
    q, k, v, bt, lp, t2r, gate, li = make_inputs(q_len, reqs, seqs, seed=11, num_blocks=reqs*2+4)
    M = q.shape[0]
    out = torch.empty_like(q)
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, ref, output_gate=gate)
    def fast():
        qsa_shared_kv_attention(q, k, v, bt, lp, gate, out, q_len=q_len,
                                num_splits=8, block_n=32, num_warps=2,
                                num_stages=2, en_wmma=True)
    # warmup (compiles/allocates workspace; identical to production pre-capture warmup)
    for _ in range(3):
        fast()
    sync()
    print(f"[{label}] warmed ready={is_qsa_shared_kv_ready(q_len, M, 4, 256, device=str(q.device), num_splits=8, block_n=32, num_warps=2, num_stages=2, en_wmma=True)}", flush=True)
    eager0 = out.clone(); sync()
    d = (out.float() - ref.float()).abs().max().item()
    print(f"[{label}] eager vs baseline max_abs={d:.6e}", flush=True)

    # capture graph
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        fast()
    sync()
    out.zero_(); sync()
    g.replay(); sync()
    print(f"[{label}] capture+1 replay max_diff_vs_eager={(out.float()-eager0.float()).abs().max().item():.6e}", flush=True)

    # 50 replays without changing inputs
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(50):
        g.replay()
    e.record(); sync()
    print(f"[{label}] 50 replays ok replay_ms={s.elapsed_time(e)/50:.4f} x10={s.elapsed_time(e)/5:.4f}", flush=True)
    out_50 = out.clone(); sync()
    print(f"[{label}] 50 replays max_diff_vs_eager={(out_50.float()-eager0.float()).abs().max().item():.6e}", flush=True)

    # modify all device input buffers in-place (points remain same), then compare replay vs eager
    torch.manual_seed(123)
    q.copy_(torch.randn_like(q))
    gate.copy_(torch.randn_like(gate))
    new_seqs = [512 + (i * 7) % 513 for i in range(reqs)]
    for r in range(reqs):
        base = new_seqs[r] - q_len
        for t in range(q_len):
            lp[r*q_len + t] = base + t
    # swap the two logical pages in the block table to verify replay reads current table
    col0 = bt[:, 0].clone()
    bt[:, 0] = bt[:, 1]
    bt[:, 1] = col0
    sync()
    # build matching baseline selection buffer for new positions
    idx = torch.full((M, 2052), -1, dtype=torch.int32, device='cpu')
    lp_cpu = lp.cpu()
    for row in range(M):
        cnt = min(int(lp_cpu[row]) + 1, 2051)
        if cnt > 0:
            idx[row, :cnt] = torch.arange(cnt, dtype=torch.int32)
        idx[row, 2051] = cnt
    li.copy_(idx.to('musa'))
    qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, ref, output_gate=gate)
    fast(); sync()
    eager_new = out.clone(); sync()
    out.zero_(); sync()
    g.replay(); sync()
    graph_new = out.clone(); sync()
    print(f"[{label}] data-change eager vs baseline max_abs={(eager_new.float()-ref.float()).abs().max().item():.6e}", flush=True)
    print(f"[{label}] data-change graph vs eager max_diff={(graph_new.float()-eager_new.float()).abs().max().item():.6e}", flush=True)
    del q,k,v,bt,lp,t2r,gate,li,out,ref

if __name__ == '__main__':
    torch.musa.set_device(0)
    # explicit warmup helper test (fresh key)
    _WARMED.clear(); _WORKSPACE.clear()
    warmup_qsa_shared_kv(3, 3, 4, 256, device='musa:0', num_splits=8, block_n=32, num_warps=2, num_stages=2, en_wmma=True)
    print("warmup helper ready(3,3):", is_qsa_shared_kv_ready(3, 3, 4, 256, device='musa:0', num_splits=8, block_n=32, num_warps=2, num_stages=2, en_wmma=True), flush=True)
    run_case(3, 64, [1024]*64, 'q3_64x1024')
    run_case(4, 64, [1024]*64, 'q4_64x1024')
