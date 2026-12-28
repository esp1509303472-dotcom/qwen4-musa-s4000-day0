"""Correctness + graph tests for generalized large-M HC kernels (GPU3)."""
import os, sys, argparse
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    grouped_gemma_rmsnorm, hc_silu, hc_gate_mix, hc_combine_norm,
)

def sync(): torch.musa.synchronize()

def ref_site(residual, block_output, injection, norm_w, down_w, up_w, eps,
             mode_combine, use_combine):
    if mode_combine:
        h, xn = hc_combine_norm(residual, block_output, injection, norm_w, eps, 4)
    else:
        h = residual
        xn = grouped_gemma_rmsnorm(residual, norm_w, eps, 4)
    down = torch.nn.functional.linear(xn, down_w)
    if use_combine:
        lora = down[:, :256].contiguous()
        inj = down[:, 256:260].contiguous()
    else:
        lora = down[:, :256].contiguous()
        inj = None
    lora_s = hc_silu(lora, 4)
    gate = torch.nn.functional.linear(lora_s, up_w)
    block = hc_gate_mix(xn, gate, 4)
    return h, xn, lora_s, inj, block

def stats(name, a, b):
    if a is None or b is None:
        assert a is None and b is None
        return True
    d = (a.float() - b.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0).item() if a.numel() else 1.0
    exact = (a == b).float().mean().item() if a.numel() else 1.0
    rel_l2 = (d.pow(2).sum().sqrt() / b.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
    ok = (cos > 0.9999)
    print(f"  {name}: max_abs={d.max().item():.3e} mean_abs={d.mean().item():.3e} "
          f"rel_l2={rel_l2:.3e} cos={cos:.7f} exact_bf16={exact:.4f} ok={ok}")
    return ok

def make_weights(seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    norm_w = (torch.randn(8192, generator=g) * 0.05).to(torch.bfloat16).musa()
    down_w = (torch.randn(272, 8192, generator=g) * 0.02).to(torch.bfloat16).musa()
    up_w = (torch.randn(8192, 256, generator=g) * 0.02).to(torch.bfloat16).musa()
    down_wo = down_w[:256].contiguous()
    return norm_w, down_w, up_w, down_wo

def make_inputs(M, mode_combine=True, inj_none=False, strided_inj=False, seed=1):
    g = torch.Generator(device='cpu').manual_seed(seed + M)
    residual = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
    block = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
    inj = None
    if mode_combine and not inj_none:
        if strided_inj:
            buf = torch.randn(M, 272, generator=g).to(torch.bfloat16).musa()
            inj = buf[:, 256:260]  # non-contiguous row stride 272
        else:
            inj = (torch.randn(M, 4, generator=g) * 0.5).to(torch.bfloat16).musa()
    return residual, block, inj

def run_correctness(cases):
    norm_w, down_w, up_w, down_wo = make_weights(0)
    all_ok = True
    for M, mode_combine, use_combine, inj_none, strided in cases:
        residual, block, inj = make_inputs(M, mode_combine, inj_none, strided)
        dw = down_w if use_combine else down_wo
        ref = ref_site(residual, block if mode_combine else None, inj,
                       norm_w, dw, up_w, 1e-6, mode_combine, use_combine)
        out = hc_fused.hc_fused_site(
            residual, block if mode_combine else None, inj,
            norm_w, dw, up_w, mode_combine=mode_combine, use_combine=use_combine)
        sync()
        print(f"M={M} mode_combine={mode_combine} use_combine={use_combine} "
              f"inj_none={inj_none} strided_inj={strided}")
        names = ["hidden", "xn", "lora", "inj", "block"]
        for n, a, b in zip(names, out, ref):
            if n == "hidden" and not mode_combine:
                continue
            if n == "inj" and not use_combine:
                continue
            all_ok = stats(n, a, b) and all_ok
    print("LARGE_CORRECTNESS_ALL_OK" if all_ok else "LARGE_CORRECTNESS_DEVIATION")
    return all_ok

def graph_test(M, seed=0):
    norm_w, down_w, up_w, _ = make_weights(0)
    residual, block, inj = make_inputs(M, True, False, False)
    # warm/workspace allocate
    outs = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                  mode_combine=True, use_combine=True)
    sync()
    refs = tuple(x.clone() if x is not None else None for x in outs)
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        g_out = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                       mode_combine=True, use_combine=True)
    sync()
    for x in g_out:
        if x is not None: x.zero_()
    for _ in range(50): g.replay()
    sync()
    md = max((a.float() - b.float()).abs().max().item()
             for a, b in zip(g_out, refs) if a is not None and b is not None)
    print(f"GRAPH M={M}: capture + 50 replays maxdiff_vs_eager={md:.3e}")
    # changed input check
    residual.mul_(0.9); sync()
    eager_ch = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                      mode_combine=True, use_combine=True)
    sync()
    for _ in range(50): g.replay()
    sync()
    md2 = max((a.float() - b.float()).abs().max().item()
              for a, b in zip(g_out, eager_ch) if a is not None and b is not None)
    print(f"GRAPH M={M}: 50 replays changed-input maxdiff_vs_eager={md2:.3e}")
    residual.div_(0.9); sync()
    return md, md2

if __name__ == '__main__':
    torch.musa.set_device(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='correct')
    args = ap.parse_args()
    if args.mode == 'correct':
        cases = [
            (64, True, True, False, False),
            (192, True, True, False, False),
            (256, True, True, False, False),
            (64, True, True, True, False),
            (192, True, True, False, True),   # strided injection
            (256, True, False, False, False),
            (64, False, False, False, False),
            (192, False, False, False, False),
            (3, True, True, False, False),
            (8, False, False, False, False),
        ]
        run_correctness(cases)
    elif args.mode == 'graph':
        for M in (64, 192, 256):
            graph_test(M)
    elif args.mode == 'bench':
        import bench_hc_large
        bench_hc_large.run([int(x) for x in sys.argv[2:]] or [64, 192, 256])
