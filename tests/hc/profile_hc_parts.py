"""Profile per-kernel breakdown of HC/QSA large-M HC site on GPU3."""
import os, sys, time
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused

def sync(): torch.musa.synchronize()

def copy_us():
    x = torch.randn(16 * 1024 * 1024, dtype=torch.bfloat16, device='musa')
    y = torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync()
    return e0.elapsed_time(e1) * 1000 / 10

def wait_idle(max_s=60):
    t0=time.time()
    while time.time()-t0 < max_s:
        u=copy_us()
        if u < 115.0:
            print(f"IDLE copy={u:.1f}us after {time.time()-t0:.1f}s", flush=True)
            return True
        time.sleep(1.0)
    print(f"NO_IDLE copy={copy_us():.1f}us", flush=True)
    return False

def repeated_in_graph_us(fn, reps=100, tries=3):
    for _ in range(3): fn()
    sync()
    st = torch.musa.Stream(); st.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
    with torch.musa.stream(st):
        with torch.musa.graph(gp):
            for _ in range(reps): fn()
    torch.musa.current_stream().wait_stream(st); sync()
    ts=[]
    for _ in range(tries):
        e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1)*1000/reps)
    return min(ts)

def eager_us(fn, iters=200):
    for _ in range(10): fn()
    sync()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): fn()
    e1.record(); sync()
    return e0.elapsed_time(e1)*1000/iters

def single_launch_us(fn, reps=100):
    # Time each call inside a graph sequentially with event? Just repeated graph.
    return repeated_in_graph_us(fn, 1, tries=5)

def main():
    torch.musa.set_device(0)
    if not wait_idle():
        print("WARN: GPU not clearly idle", flush=True)
    g = torch.Generator(device='cpu').manual_seed(0)
    norm_w = (torch.randn(8192, generator=g)*0.05).to(torch.bfloat16).musa()
    down_w = (torch.randn(272, 8192, generator=g)*0.02).to(torch.bfloat16).musa()
    up_w = (torch.randn(8192, 256, generator=g)*0.02).to(torch.bfloat16).musa()
    lib_large = hc_fused._get_lib_large()
    lib_wmma = hc_fused._get_lib_wmma()
    for M in (64, 192, 256):
        residual = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
        block = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
        inj = (torch.randn(M, 4, generator=g)*0.5).to(torch.bfloat16).musa()
        hidden = torch.empty_like(residual); xn = torch.empty_like(residual)
        lora = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
        inj_o = torch.empty_like(inj); bi = torch.empty_like(block)
        ws = hc_fused._get_workspaces(M, residual.device)
        partial = ws['partial']; splits = ws['splits']
        rp = residual.data_ptr(); bp = block.data_ptr(); ip = inj.data_ptr()
        nwp = norm_w.data_ptr(); dwp = down_w.data_ptr(); uwp = up_w.data_ptr()
        hp = hidden.data_ptr(); xp = xn.data_ptr(); lp = lora.data_ptr()
        iop = inj_o.data_ptr(); bip = bi.data_ptr(); partp = partial.data_ptr()
        def k_combine():
            st = hc_fused._stream_ptr(None)
            rc = lib_large.hc_large_combine_norm_launch(rp,bp,ip,4,nwp,hp,xp,M,0,1e-6,st)
            assert rc==0, rc
        def k_down_epi():
            st = hc_fused._stream_ptr(None)
            rc = lib_wmma.hc_wmma_down_launch(xp,dwp,partp,lp,iop,M,272,1,splits,st)
            assert rc==0, rc
        def k_up_linear():
            return torch.nn.functional.linear(lora, up_w)
        gate = torch.nn.functional.linear(lora, up_w).contiguous()
        def k_up_linear_into():
            # use addmm out? check if F.linear supports out
            torch.matmul(lora, up_w.t())
        def k_gate_mix():
            st = hc_fused._stream_ptr(None)
            rc = lib_large.hc_large_gate_mix_launch(gate.data_ptr(),xp,bip,M,st)
            assert rc==0, rc
        def k_gate_mix_pre():
            gp_ = gate.data_ptr()
            rc = lib_large.hc_large_gate_mix_launch(gp_,xp,bip,M,st)
            assert rc==0, rc
        def full_into():
            hc_fused.hc_fused_site_into(
                residual, block, inj, norm_w, down_w, up_w,
                hidden, xn, lora, inj_o, bi,
                mode_combine=True, use_combine=True,
                partial=partial, splits=splits)
        def sum_into():
            k_combine(); k_down_epi()
            gate2 = torch.nn.functional.linear(lora, up_w)
            st2 = hc_fused._stream_ptr(None)
            rc = lib_large.hc_large_gate_mix_launch(gate2.data_ptr(),xp,bip,M,st2)
            assert rc==0, rc
        def full_alloc():
            return hc_fused.hc_fused_site(
                residual, block, inj, norm_w, down_w, up_w,
                mode_combine=True, use_combine=True)
        # warm and correctness gate
        full_into(); sync()
        print(f"=== M={M} splits={splits} ws={partial.numel()*4/1e6:.2f}MB ===", flush=True)
        parts = [
            ("combine_norm", k_combine),
            ("down_wmma+epi", k_down_epi),
            ("up_linear(F.linear)", k_up_linear),
            ("gate_mix", k_gate_mix),
            ("sum_into(py)", sum_into),
            ("full_into", full_into),
            ("full_alloc", full_alloc),
        ]
        for name, fn in parts:
            rg = repeated_in_graph_us(fn, 100 if name.startswith('full') else 50)
            eg = eager_us(fn, 200 if name.startswith('full') else 100)
            print(f"  {name:22s} graph={rg:8.2f} us  eager={eg:8.2f} us", flush=True)
        # sum of parts
        print(f"  sum_components: graph={repeated_in_graph_us(k_combine,50)+repeated_in_graph_us(k_down_epi,50)+repeated_in_graph_us(k_up_linear,50)+repeated_in_graph_us(k_gate_mix,50):.2f} us", flush=True)
        # idle check at end
        del residual, block, inj, hidden, xn, lora, inj_o, bi, gate
        torch.musa.empty_cache()
    print(f"END copy={copy_us():.1f}us", flush=True)

if __name__ == '__main__':
    main()
