"""Verify hc_fused_site_cached equality/numerics/graph and small-M path."""
import sys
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
    lora = down[:, :256].contiguous()
    inj = down[:, 256:260].contiguous() if use_combine else None
    lora_s = hc_silu(lora, 4)
    gate = torch.nn.functional.linear(lora_s, up_w)
    block = hc_gate_mix(xn, gate, 4)
    return h, xn, lora_s, inj, block

def stats(name, a, b):
    if a is None or b is None:
        assert a is None and b is None
        return True
    d = (a.float()-b.float()).abs()
    cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
    exact = (a == b).float().mean().item()
    rel = (d.pow(2).sum().sqrt()/b.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
    ok = cos > 0.9999
    print(f"  {name}: max_abs={d.max().item():.3e} rel_l2={rel:.3e} cos={cos:.7f} exact_bf16={exact:.4f} ok={ok}")
    return ok

def main():
    torch.musa.set_device(0)
    g = torch.Generator(device='cpu').manual_seed(0)
    nw = (torch.randn(8192, generator=g)*0.05).to(torch.bfloat16).musa()
    dw = (torch.randn(272, 8192, generator=g)*0.02).to(torch.bfloat16).musa()
    uw = (torch.randn(8192, 256, generator=g)*0.02).to(torch.bfloat16).musa()
    all_ok = True
    for M in (3, 8, 64, 192, 256):
        gi = torch.Generator(device='cpu').manual_seed(M+1)
        res = torch.randn(M, 8192, generator=gi).to(torch.bfloat16).musa()
        blk = torch.randn(M, 2048, generator=gi).to(torch.bfloat16).musa()
        inj = (torch.randn(M, 4, generator=gi)*0.5).to(torch.bfloat16).musa()
        for mode_combine, use_combine in ((True, True), (False, False)):
            ref = ref_site(res, blk if mode_combine else None, inj if mode_combine else None,
                           nw, dw, uw, 1e-6, mode_combine, use_combine)
            out = hc_fused.hc_fused_site_cached(
                res, blk if mode_combine else None, inj if mode_combine else None,
                nw, dw, uw, mode_combine=mode_combine, use_combine=use_combine)
            out2 = hc_fused.hc_fused_site(
                res, blk if mode_combine else None, inj if mode_combine else None,
                nw, dw, uw, mode_combine=mode_combine, use_combine=use_combine)
            sync()
            print(f"M={M} mode_combine={mode_combine} use_combine={use_combine}")
            for i, nm in enumerate(("hidden", "xn", "lora", "inj", "block")):
                if nm == "hidden" and not mode_combine:
                    continue
                if nm == "inj" and not use_combine:
                    continue
                all_ok &= stats(nm + "_vs_ref", out[i], ref[i])
                if out[i] is not None and out2[i] is not None:
                    assert torch.equal(out[i], out2[i]), f"cached != uncached {M} {nm}"
        # graph capture + 50 replays + changed input for cached path
        if M > 8:
            outs = hc_fused.hc_fused_site_cached(res, blk, inj, nw, dw, uw,
                                                 mode_combine=True, use_combine=True)
            sync()
            refs = tuple(x.clone() if x is not None else None for x in outs)
            gp = torch.musa.MUSAGraph()
            with torch.musa.graph(gp):
                g_out = hc_fused.hc_fused_site_cached(res, blk, inj, nw, dw, uw,
                                                      mode_combine=True, use_combine=True)
            sync()
            for x in g_out:
                if x is not None: x.zero_()
            for _ in range(50): gp.replay()
            sync()
            md = max((a.float()-b.float()).abs().max().item()
                     for a, b in zip(g_out, refs) if a is not None and b is not None)
            res.mul_(0.9); sync()
            eager_ch = hc_fused.hc_fused_site_cached(res, blk, inj, nw, dw, uw,
                                                     mode_combine=True, use_combine=True)
            sync()
            for _ in range(50): gp.replay()
            sync()
            md2 = max((a.float()-b.float()).abs().max().item()
                      for a, b in zip(g_out, eager_ch) if a is not None and b is not None)
            res.div_(0.9); sync()
            print(f"GRAPH M={M}: capture+50 replays maxdiff_vs_eager={md:.3e} changed_input={md2:.3e}")
            all_ok &= (md == 0.0 and md2 == 0.0)
        del res, blk, inj; torch.musa.empty_cache()
    # memory footprint of caches
    print(f"internal_bytes(M192)={hc_fused.internal_bytes(192)} workspace_bytes(M192)={hc_fused.workspace_bytes(192)}")
    print("HC_CACHED_ALL_OK" if all_ok else "HC_CACHED_DEVIATION")
    return 0 if all_ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
