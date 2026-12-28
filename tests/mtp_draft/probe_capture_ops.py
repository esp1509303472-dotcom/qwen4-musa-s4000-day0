"""Probe which torch ops are MUSA graph-capture safe. One op per process."""
import sys, os, warnings
import torch
import torch_musa  # noqa

def run(op):
    dev = "musa:0"
    t = torch.arange(16, dtype=torch.int32, device=dev)
    out = torch.empty_like(t)
    t64 = torch.arange(16, dtype=torch.int64, device=dev)
    a = torch.ones(8, dtype=torch.int32, device=dev)
    b = torch.zeros(8, dtype=torch.int32, device=dev)
    g = torch.musa.MUSAGraph()
    # warmup outside capture for ops needing kernels
    if op == "setitem_scalar":
        def f(): t[0] = 0
    elif op == "fill_scalar":
        def f(): t.fill_(0)
    elif op == "copy_cpu_scalar":
        def f(): t.copy_(torch.tensor(0, dtype=torch.int32))
    elif op == "copy_cpu_pinned":
        z = torch.tensor(0, dtype=torch.int32, pin_memory=True)
        def f(): t.copy_(z)
    elif op == "searchsorted":
        def f(): out[:] = torch.searchsorted(a, t64, right=True).to(torch.int32)
    elif op == "arange":
        def f(): out[:] = torch.arange(16, device=dev, dtype=torch.int32)
    elif op == "diff":
        def f(): out[:] = (t[1:] - t[:-1])
    elif op == "where":
        def f(): out[:] = torch.where(t > 3, t, -1)
    elif op == "index_select":
        idx = torch.zeros(16, dtype=torch.int64, device=dev)
        def f(): out[:] = t.index_select(0, idx)
    elif op == "minimum_clamp":
        def f(): out[:] = torch.minimum(t, t).clamp_min_(0).to(torch.int32)
    elif op == "masked_fill":
        mask = t < 3
        def f(): out.masked_fill_(mask, -1)
    elif op == "cumsum_out":
        def f():
            out[0] = 0
            torch.cumsum(t[:8], 0, out=out[1:9])
    elif op == "new_empty":
        def f():
            x = torch.empty(16, dtype=torch.int32, device=dev)
            x.copy_(t)
    elif op == "torch_int_list_idx":
        idx = torch.tensor([0,1,2], dtype=torch.int64, device=dev)
        def f(): out[:3] = t[idx]
    elif op == "clamp_only":
        def f(): out[:] = a.clamp(0, 1)
    else:
        raise SystemExit("unknown op")
    print(f"[{op}] warmup...", flush=True)
    try:
        f()
        torch.musa.synchronize()
    except Exception as e:
        print(f"[{op}] warmup exception: {type(e).__name__}: {e}", flush=True)
        return 2
    print(f"[{op}] capture begin", flush=True)
    try:
        with torch.musa.graph(g):
            f()
        print(f"[{op}] CAPTURE OK", flush=True)
        g.replay()
        torch.musa.synchronize()
        print(f"[{op}] REPLAY OK", flush=True)
        return 0
    except Exception as e:
        print(f"[{op}] CAPTURE FAIL: {type(e).__name__}: {e}", flush=True)
        return 1

if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
