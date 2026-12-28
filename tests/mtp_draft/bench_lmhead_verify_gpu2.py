"""GPU2 microbench: lm_head local GEMM (rows=32768, scaled to TP4 62080) and
greedy verification gather/compare ops."""
from __future__ import annotations

import torch

DEV = torch.device("musa:0")


def bench(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) / iters


def main():
    rows = 32768  # 134MB bf16 (<200MB budget); actual local shard 62080 rows
    w = torch.randn(rows, 2048, dtype=torch.bfloat16, device=DEV) * 0.02
    print(f"lm_head weight rows={rows} bytes={w.numel()*2/1e6:.1f}MB")
    for M in (64, 192):
        x = torch.randn(M, 2048, dtype=torch.bfloat16, device=DEV) * 0.02
        ms = bench(lambda: torch.nn.functional.linear(x, w), warmup=3, iters=15)
        scale = 62080 / rows
        print(f"  M={M}: rows={rows} {ms:.3f} ms -> scaled 62080 rows ~{ms*scale:.2f} ms")
        # also time combined max + tiny all_gather-sized pair stack (local ops)
        ms2 = bench(lambda: torch.nn.functional.linear(x, w).max(dim=-1), warmup=3, iters=15)
        print(f"  M={M}: linear+max {ms2:.3f} ms")
        del x
    del w
    torch.musa.empty_cache()

    # Verification small ops: _greedy_verify-style loop (num_reqs=64, max_draft=2)
    R = 64
    L = 192
    target_argmax = torch.randint(0, 248320, (L,), dtype=torch.int64, device=DEV)
    draft_sampled = torch.randint(0, 248320, (L,), dtype=torch.int64, device=DEV)
    cu = torch.arange(0, R * 3 + 1, 3, dtype=torch.int32, device=DEV)
    starts = cu[:-1].to(torch.int64)
    ends = cu[1:].to(torch.int64)
    def verify_step():
        still = torch.ones(R, dtype=torch.bool, device=DEV)
        acc = torch.zeros(R, dtype=torch.int64, device=DEV)
        last = L - 1
        for i in range(2):
            rows_i = starts + i
            valid = (rows_i + 1) < ends
            row_idx = rows_i.clamp(0, last)
            next_idx = (rows_i + 1).clamp(0, last)
            t = target_argmax[row_idx]
            d = draft_sampled[next_idx]
            ok = still & valid & (d == t)
            acc = acc + ok.to(torch.int64)
            still = still & ok
        cols = []
        for i in range(3):
            t = target_argmax[(starts + i).clamp(0, last)]
            d = draft_sampled[(starts + i + 1).clamp(0, last)]
            cols.append(torch.where(i < acc, d, torch.where(i == acc, t, torch.zeros_like(t))))
        return torch.stack(cols, dim=1), acc + 1
    ms_v = bench(verify_step, warmup=5, iters=50)
    print(f"greedy verification small ops (R={R}, k=2): {ms_v:.3f} ms")


if __name__ == "__main__":
    main()
