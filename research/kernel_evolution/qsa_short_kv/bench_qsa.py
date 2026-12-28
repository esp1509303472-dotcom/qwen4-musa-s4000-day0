import os, sys, time, argparse, gc
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
from qsa_shared_kv import qsa_shared_kv_attention, _WORKSPACE
from test_correct import make_inputs
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention


def sync(): torch.musa.synchronize()


def timed(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    sync()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    sync()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', type=int, default=3)
    ap.add_argument('--reqs', type=int, default=64)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--layout', choices=['compact', 'realstride'], default='compact')
    ap.add_argument('--splits', type=int, default=8)
    ap.add_argument('--block-n', type=int, default=32)
    ap.add_argument('--warps', type=int, default=2)
    ap.add_argument('--stages', type=int, default=2)
    ap.add_argument('--seq-mode', choices=['mix', '1024', '512'], default='mix')
    ap.add_argument('--phys-blocks', type=int, default=None)
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--graph', action='store_true')
    args = ap.parse_args()

    torch.musa.set_device(0)
    if args.seq_mode == 'mix':
        seqs = [256 + (i * 12) % (1024 - 256 + 1) for i in range(args.reqs)]
    elif args.seq_mode == '1024':
        seqs = [1024] * args.reqs
    else:
        seqs = [512] * args.reqs
    if args.layout == 'compact':
        num_blocks = args.phys_blocks or (args.reqs * 2 + 4)
        block_stride = None
    else:
        # actual runtime per-layer block stride (6,510,592 bytes / 2)
        num_blocks = args.phys_blocks or 48
        block_stride = 3255296
    q, k, v, bt, lp, t2r, gate, li = make_inputs(args.q, args.reqs, seqs, block_stride=block_stride, num_blocks=num_blocks)
    # if fewer physical pages than logical pages, cycle block ids (shared pages)
    if num_blocks < 2 * args.reqs:
        bt.clamp_min_(0).remainder_(num_blocks)
    M = q.shape[0]
    print(f"config q={args.q} reqs={args.reqs} M={M} layout={args.layout} blocks={num_blocks} stride={k.stride(0)} mem_alloc={torch.musa.memory_allocated()/1e6:.1f}MB res={torch.musa.memory_reserved()/1e6:.1f}MB", flush=True)
    out = torch.empty_like(q)
    if args.baseline:
        fn = lambda: qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, out, output_gate=gate)
        ms = timed(fn, args.iters, 5)
        print(f"[baseline] per-layer {ms:.4f} ms  x10 {ms*10:.4f} ms", flush=True)
    # correctness quick check vs baseline
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, ref, output_gate=gate)
    delta = gated = None
    def run_fast():
        qsa_shared_kv_attention(q, k, v, bt, lp, gate, out, q_len=args.q, num_splits=args.splits, block_n=args.block_n, num_warps=args.warps, num_stages=args.stages)
    run_fast(); sync()
    D = (out.float()-ref.float()).abs()
    print(f"[fast] max_abs={D.max().item():.6e} mean_abs={D.mean().item():.6e} rel_l2={(D.pow(2).sum().sqrt()/ref.float().pow(2).sum().sqrt()).item():.6e}", flush=True)
    ms = timed(run_fast, args.iters, 10)
    print(f"[fast s{args.splits} bn{args.block_n} w{args.warps} st{args.stages}] per-layer {ms:.4f} ms x10 {ms*10:.4f} ms", flush=True)
    if args.graph:
        # warm, capture, replay 50x, verify output matches and timing
        run_fast(); sync()
        ref_out = out.clone(); sync()
        import time as _time
        g = None
        last_exc = None
        for attempt in range(6):
            try:
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g):
                    run_fast()
                sync()
                break
            except Exception as ex:
                last_exc = ex
                g = None
                try: sync()
                except Exception: pass
                _time.sleep(0.5)
        if g is None:
            raise last_exc
        out.zero_(); sync()
        for i in range(50):
            g.replay()
        sync()
        D2 = (out.float()-ref_out.float()).abs()
        print(f"[graph] 50 replays ok max_diff_vs_eager={D2.max().item():.6e}", flush=True)
        s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(50):
            g.replay()
        e.record(); sync()
        print(f"[graph] replay avg {s.elapsed_time(e)/50:.4f} ms per-layer x10 {s.elapsed_time(e)/50*10:.4f} ms", flush=True)
    print(f"mem_alloc_end={torch.musa.memory_allocated()/1e6:.1f}MB res={torch.musa.memory_reserved()/1e6:.1f}MB", flush=True)


if __name__ == '__main__':
    main()
