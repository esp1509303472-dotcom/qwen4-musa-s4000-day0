"""Benchmark baseline vs generalized large-M HC path on GPU3 (100 iters)."""
import os, sys, time
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    grouped_gemma_rmsnorm, hc_silu, hc_gate_mix, hc_combine_norm,
)

def sync(): torch.musa.synchronize()

def copy_us():
    x = torch.randn(16 * 1024 * 1024, dtype=torch.bfloat16, device='musa')
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    sync()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        y.copy_(x)
    e1.record(); sync()
    return e0.elapsed_time(e1) * 1000 / 10

def wait_idle(max_s=240):
    t0 = time.time()
    good = 0
    while time.time() - t0 < max_s:
        u = copy_us()
        if u < 108.0:
            good += 1
            if good >= 3:
                print(f"IDLE_CONFIRMED copy={u:.1f}us after {time.time()-t0:.1f}s", flush=True)
                return True
        else:
            good = 0
        time.sleep(1.0)
    print("NO_IDLE_WINDOW", flush=True)
    return False

def ref_site(residual, block_output, injection, norm_w, down_w, up_w, eps=1e-6):
    h, xn = hc_combine_norm(residual, block_output, injection, norm_w, eps, 4)
    down = torch.nn.functional.linear(xn, down_w)
    lora = down[:, :256].contiguous()
    lora_s = hc_silu(lora, 4)
    gate = torch.nn.functional.linear(lora_s, up_w)
    block = hc_gate_mix(xn, gate, 4)
    return h, xn, lora_s, down[:, 256:260].contiguous(), block

def make_weights(seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    norm_w = (torch.randn(8192, generator=g) * 0.05).to(torch.bfloat16).musa()
    down_w = (torch.randn(272, 8192, generator=g) * 0.02).to(torch.bfloat16).musa()
    up_w = (torch.randn(8192, 256, generator=g) * 0.02).to(torch.bfloat16).musa()
    return norm_w, down_w, up_w

def make_inputs(M, seed=1):
    g = torch.Generator(device='cpu').manual_seed(seed + M)
    residual = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
    block = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
    inj = (torch.randn(M, 4, generator=g) * 0.5).to(torch.bfloat16).musa()
    return residual, block, inj

def eager_us(fn, iters=100, warmup=5):
    for _ in range(warmup): fn()
    sync()
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); sync()
    return s.elapsed_time(e) * 1000 / iters

def repeated_in_graph_us(fn, reps=100, tries=3):
    for _ in range(3): fn()
    sync()
    st = torch.musa.Stream(); st.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
    with torch.musa.stream(st):
        with torch.musa.graph(gp):
            for _ in range(reps): fn()
    torch.musa.current_stream().wait_stream(st); sync()
    ts = []
    for _ in range(tries):
        e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1) * 1000 / reps)
    return min(ts)

def single_graph_replay_us(fn, replays=100):
    for _ in range(3): fn()
    sync()
    gp = torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        fn()
    sync()
    # warm replay
    for _ in range(3): gp.replay()
    sync()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(replays): gp.replay()
    e1.record(); sync()
    return e0.elapsed_time(e1) * 1000 / replays

def bench_M(M, with_base_components=True):
    norm_w, down_w, up_w = make_weights(0)
    residual, block, inj = make_inputs(M)
    # workspace/outputs for fused prealloc
    hidden = torch.empty_like(residual); xn = torch.empty_like(residual)
    lora = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    inj_o = torch.empty_like(inj); bi = torch.empty_like(block)
    ws = hc_fused._get_workspaces(M, residual.device)
    c0 = copy_us()
    def fused_into():
        hc_fused.hc_fused_site_into(
            residual, block, inj, norm_w, down_w, up_w,
            hidden, xn, lora, inj_o, bi,
            mode_combine=True, use_combine=True,
            partial=ws['partial'], splits=ws['splits'])
    def fused_alloc():
        return hc_fused.hc_fused_site(
            residual, block, inj, norm_w, down_w, up_w,
            mode_combine=True, use_combine=True)
    def base():
        return ref_site(residual, block, inj, norm_w, down_w, up_w)
    fused_into(); sync()
    print(f"=== M={M} (splits={ws['splits']}, ws={hc_fused.workspace_bytes(M)/1e6:.2f}MB) ===")
    fus_eager = eager_us(fused_into, 100, 5)
    fus_graph = single_graph_replay_us(fused_into, 100)
    fus_repeat = repeated_in_graph_us(fused_into, 100)
    fuse_alloc_us = eager_us(fused_alloc, 100, 5)
    base_eager = eager_us(base, 100, 5)
    base_graph = single_graph_replay_us(base, 100)
    print(f"baseline_eager_100: {base_eager:.2f} us/site x80={base_eager*80/1000:.3f} ms")
    print(f"baseline_graph_100replay: {base_graph:.2f} us/site x80={base_graph*80/1000:.3f} ms")
    print(f"fused_into_eager_100: {fus_eager:.2f} us/site x80={fus_eager*80/1000:.3f} ms")
    print(f"fused_into_graph_100replay: {fus_graph:.2f} us/site x80={fus_graph*80/1000:.3f} ms")
    print(f"fused_into_repeated_graph_100: {fus_repeat:.2f} us/site x80={fus_repeat*80/1000:.3f} ms")
    print(f"fused_alloc_eager_100: {fuse_alloc_us:.2f} us/site x80={fuse_alloc_us*80/1000:.3f} ms")
    print(f"SAVING(eager): {base_eager-fus_eager:.2f} us/site x80={(base_eager-fus_eager)*80/1000:.3f} ms")
    print(f"SAVING(graph100): {base_graph-fus_graph:.2f} us/site x80={(base_graph-fus_graph)*80/1000:.3f} ms")
    if with_base_components:
        h, xn2 = hc_combine_norm(residual, block, inj, norm_w, 1e-6, 4)
        down = torch.nn.functional.linear(xn2, down_w)
        lora2 = down[:, :256].contiguous()
        lora_s = hc_silu(lora2, 4)
        gate = torch.nn.functional.linear(lora_s, up_w)
        def b_cn(): return hc_combine_norm(residual, block, inj, norm_w, 1e-6, 4)
        def b_dl(): return torch.nn.functional.linear(xn2, down_w)
        def b_silu(): return hc_silu(lora2, 4)
        def b_up(): return torch.nn.functional.linear(lora_s, up_w)
        def b_gm(): return hc_gate_mix(xn2, gate, 4)
        for nm, fn, reps in [("base_combine_norm", b_cn, 20), ("base_down_linear", b_dl, 10),
                             ("base_silu", b_silu, 20), ("base_up_linear", b_up, 20),
                             ("base_gate_mix", b_gm, 20)]:
            print(f"  {nm}: {repeated_in_graph_us(fn, reps):.2f} us")
    c1 = copy_us()
    print(f"  calibration copy before={c0:.1f}us after={c1:.1f}us (idle ~102us)")
    print(f"  mem alloc={torch.musa.memory_allocated()/1e6:.1f}MB reserved={torch.musa.memory_reserved()/1e6:.1f}MB")

def run(ms):
    torch.musa.set_device(0)
    for M in ms:
        bench_M(M)
        torch.musa.empty_cache()

if __name__ == '__main__':
    torch.musa.set_device(0)
    if not wait_idle():
        raise SystemExit(3)
    ms = [int(x) for x in sys.argv[1:]] or [64, 192, 256]
    for M in ms:
        bench_M(M)
        torch.musa.empty_cache()
