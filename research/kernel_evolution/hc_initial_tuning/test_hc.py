import os, sys, math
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
        assert a is None and b is None, f"{name}: None mismatch"
        return True
    d = (a.float() - b.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0).item() if a.numel() else 1.0
    exact = (a == b).float().mean().item() if a.numel() else 1.0
    rel_l2 = (d.pow(2).sum().sqrt() / b.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
    ok = (d.max().item() < 1e-3) or (cos > 0.9999)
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

def make_inputs(M, combine, inj_none=False, seed=1):
    g = torch.Generator(device='cpu').manual_seed(seed + M)
    residual = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
    block = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
    inj = None if (inj_none or not combine) else (torch.randn(M, 4, generator=g) * 0.5).to(torch.bfloat16).musa()
    return residual, block, inj

def run_correctness(Ms=(1, 2, 3, 4, 5, 6, 7, 8)):
    norm_w, down_w, up_w, down_wo = make_weights(0)
    all_ok = True
    for M in Ms:
        for mode_combine in (True, False):
            for use_combine in ((True, False) if mode_combine else (False,)):
                for inj_none in ((False, True) if mode_combine else (False,)):
                    if not use_combine and inj_none:
                        continue
                    residual, block, inj = make_inputs(M, mode_combine, inj_none)
                    dw = down_w if use_combine else down_wo
                    ref = ref_site(residual, block if mode_combine else None, inj,
                                   norm_w, dw, up_w, 1e-6, mode_combine, use_combine)
                    out = hc_fused.hc_fused_site(
                        residual, block if mode_combine else None, inj,
                        norm_w, dw, up_w, mode_combine=mode_combine, use_combine=use_combine)
                    sync()
                    print(f"M={M} mode_combine={mode_combine} use_combine={use_combine} inj_none={inj_none}")
                    names = ["hidden", "xn", "lora", "inj", "block"]
                    for n, a, b in zip(names, out, ref):
                        if n == "hidden" and not mode_combine:
                            continue
                        if n == "inj" and not use_combine:
                            continue
                        ok = stats(n, a, b)
                        all_ok = all_ok and ok
    print("CORRECTNESS_ALL_OK" if all_ok else "CORRECTNESS_HAS_DEVIATION")
    return all_ok

def gpu_us(fn, reps=50):
    for _ in range(3): fn()
    sync()
    s = torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(gp):
            for _ in range(reps): fn()
    torch.musa.current_stream().wait_stream(s); sync()
    ts = []
    for _ in range(3):
        e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1) * 1000 / reps)
    return min(ts)

def bench(M=3, iters=300):
    norm_w, down_w, up_w, down_wo = make_weights(0)
    residual, block, inj = make_inputs(M, True, False)
    def ref_fn():
        return ref_site(residual, block, inj, norm_w, down_w, up_w, 1e-6, True, True)
    def fus_fn():
        return hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                      mode_combine=True, use_combine=True)
    out = fus_fn(); sync()
    for _ in range(5): ref_fn()
    sync()
    h, xn = hc_combine_norm(residual, block, inj, norm_w, 1e-6, 4)
    down = torch.nn.functional.linear(xn, down_w)
    lora = down[:, :256].contiguous()
    lora_s = hc_silu(lora, 4)
    gate = torch.nn.functional.linear(lora_s, up_w)
    def orig_combine(): return hc_combine_norm(residual, block, inj, norm_w, 1e-6, 4)
    def orig_down(): return torch.nn.functional.linear(xn, down_w)
    def orig_silu(): return hc_silu(lora, 4)
    def orig_up(): return torch.nn.functional.linear(lora_s, up_w)
    def orig_gate(): return hc_gate_mix(xn, gate, 4)
    print(f"=== bench M={M} (repeated-inside-graph GPU time per call) ===")
    for label, fn, reps in [
        ("orig_combine_norm", orig_combine, 100), ("orig_down_linear", orig_down, 30),
        ("orig_silu", orig_silu, 100), ("orig_up_linear", orig_up, 50),
        ("orig_gate_mix", orig_gate, 100), ("orig_full_site", ref_fn, 20),
        ("fused_full_site", fus_fn, 50),
    ]:
        ms = gpu_us(fn, reps)
        print(f"{label}: {ms:.2f} us/site  x80={ms*80/1000:.3f} ms  x81={ms*81/1000:.3f} ms")
    # individual fused kernels with preallocated buffers
    hidden = torch.empty_like(residual); xn2 = torch.empty_like(residual)
    lora2 = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    inj2 = torch.empty_like(inj); bi = torch.empty(M, 2048, dtype=torch.bfloat16, device='musa')
    lib = hc_fused._get_lib()
    def k_cn():
        rc = lib.hc_combine_norm_launch(residual.data_ptr(), block.data_ptr(), inj.data_ptr(),
            norm_w.data_ptr(), hidden.data_ptr(), xn2.data_ptr(), M, 0, 1e-6, hc_fused._stream_ptr())
        assert rc == 0
    def k_ds():
        rc = lib.hc_down_silu_launch(xn2.data_ptr(), down_w.data_ptr(), lora2.data_ptr(),
            inj2.data_ptr(), M, 272, 1, hc_fused._stream_ptr())
        assert rc == 0
    def k_up():
        rc = lib.hc_up_gate_mix_launch(lora2.data_ptr(), up_w.data_ptr(), xn2.data_ptr(),
            bi.data_ptr(), M, hc_fused._stream_ptr())
        assert rc == 0
    def k_site():
        rc = lib.hc_fused_site_launch(residual.data_ptr(), block.data_ptr(), inj.data_ptr(),
            norm_w.data_ptr(), down_w.data_ptr(), up_w.data_ptr(), hidden.data_ptr(),
            xn2.data_ptr(), lora2.data_ptr(), inj2.data_ptr(), bi.data_ptr(), M, 0, 1, 272,
            1e-6, hc_fused._stream_ptr())
        assert rc == 0
    for label, fn in [("fused_k1_combine_norm", k_cn), ("fused_k2_down_silu", k_ds),
                      ("fused_k3_up_gate_mix", k_up), ("fused_site_prealloc", k_site)]:
        ms = gpu_us(fn, 50)
        print(f"{label}: {ms:.2f} us/site  x80={ms*80/1000:.3f} ms")
    # Graph capture + 50 replays with allocation inside capture (vLLM-style)
    outs = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                  mode_combine=True, use_combine=True)
    sync()
    ref_tensors = tuple(x.clone() for x in outs)
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        g_out = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                       mode_combine=True, use_combine=True)
    sync()
    for x in g_out: x.zero_()
    for _ in range(50): g.replay()
    sync()
    maxdiff = max((a.float() - b.float()).abs().max().item() for a, b in zip(g_out, ref_tensors))
    print(f"GRAPH alloc-inside-capture: captured + 50 replays ok max_diff_vs_eager={maxdiff:.3e}")
    # Also verify graph actually executes on changed inputs
    residual.mul_(0.9); sync()
    eager_changed = hc_fused.hc_fused_site(residual, block, inj, norm_w, down_w, up_w,
                                           mode_combine=True, use_combine=True)
    sync()
    for _ in range(50): g.replay()
    sync()
    maxdiff2 = max((a.float() - b.float()).abs().max().item() for a, b in zip(g_out, eager_changed))
    print(f"GRAPH 50 replays on changed input max_diff_vs_eager={maxdiff2:.3e}")
    residual.div_(0.9); sync()
    # preallocated graph timing
    g2 = torch.musa.MUSAGraph()
    with torch.musa.graph(g2):
        k_site()
    sync()
    for _ in range(3): g2.replay()
    sync()
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(50): g2.replay()
    e.record(); sync()
    print(f"GRAPH prealloc replay avg: {s.elapsed_time(e)/50*1000:.2f} us/site x80={s.elapsed_time(e)/50*80:.3f} ms")
    # original full site single-graph replay comparison
    for _ in range(3): ref_fn()
    sync()
    g3 = torch.musa.MUSAGraph()
    with torch.musa.graph(g3):
        ref_fn()
    sync()
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(50): g3.replay()
    e.record(); sync()
    print(f"GRAPH original full site replay avg: {s.elapsed_time(e)/50*1000:.2f} us/site x80={s.elapsed_time(e)/50*80:.3f} ms")
    print(f"MEM alloc={torch.musa.memory_allocated()/1e6:.1f}MB reserved={torch.musa.memory_reserved()/1e6:.1f}MB")

if __name__ == '__main__':
    torch.musa.set_device(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'bench':
        bench(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        run_correctness()
        bench(3)
