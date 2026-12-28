"""Final HC/QSA HC site breakdown + full-site benchmark (GPU3)."""
import ctypes, sys, time
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused

def sync(): torch.musa.synchronize()
def stream(): return int(torch.musa.current_stream().musa_stream)
def copy_us():
    x = torch.randn(16*1024*1024, dtype=torch.bfloat16, device='musa')
    y = torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    sync()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): y.copy_(x)
    e1.record(); sync()
    return e0.elapsed_time(e1) * 1000 / 10

def wait_idle(max_s=60):
    t0 = time.time()
    while time.time() - t0 < max_s:
        if copy_us() < 108.0: return True
        time.sleep(0.5)
    return False

def gus(fn, reps=20, tries=4, nrep=2):
    for _ in range(3): fn()
    sync()
    gp = torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        for _ in range(reps): fn()
    sync()
    ts = []
    for _ in range(tries):
        e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(nrep): gp.replay()
        e1.record(); sync()
        ts.append(e0.elapsed_time(e1) * 1000 / (reps * nrep))
    return min(ts)

def main():
    torch.musa.set_device(0)
    g = torch.Generator(device='cpu').manual_seed(0)
    norm_w = (torch.randn(8192, generator=g)*0.05).to(torch.bfloat16).musa()
    down_w = (torch.randn(272, 8192, generator=g)*0.02).to(torch.bfloat16).musa()
    up_w = (torch.randn(8192, 256, generator=g)*0.02).to(torch.bfloat16).musa()
    lib_large = hc_fused._get_lib_large()
    lib_wmma = hc_fused._get_lib_wmma()
    for M in (64, 192, 256):
        wait_idle()
        res = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
        blk = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
        inj = (torch.randn(M, 4, generator=g)*0.5).to(torch.bfloat16).musa()
        hidden = torch.empty_like(res); xn = torch.empty_like(res)
        lora = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
        inj_o = torch.empty_like(inj); bi = torch.empty_like(blk)
        ws = hc_fused._get_workspaces(M, res.device)
        part = ws['partial']; splits = ws['splits']
        gate = torch.empty(M, 8192, dtype=torch.bfloat16, device='musa')
        def k_combine():
            st = stream()
            rc = lib_large.hc_large_combine_norm_launch(
                res.data_ptr(), blk.data_ptr(), inj.data_ptr(), 4,
                norm_w.data_ptr(), hidden.data_ptr(), xn.data_ptr(), M, 0, 1e-6, st)
            assert rc == 0, rc
        def k_down():
            st = stream()
            rc = lib_wmma.hc_wmma_down_launch(
                xn.data_ptr(), down_w.data_ptr(), part.data_ptr(),
                lora.data_ptr(), inj_o.data_ptr(), M, 272, 1, splits, st)
            assert rc == 0, rc
        def k_up():
            torch.mm(lora, up_w.t(), out=gate)
        def k_gate():
            st = stream()
            rc = lib_large.hc_large_gate_mix_launch(
                gate.data_ptr(), xn.data_ptr(), bi.data_ptr(), M, st)
            assert rc == 0, rc
        def site_into():
            hc_fused.hc_fused_site_into(
                res, blk, inj, norm_w, down_w, up_w,
                hidden, xn, lora, inj_o, bi,
                mode_combine=True, use_combine=True,
                partial=part, splits=splits, gate_ws=gate)
        def site_alloc():
            return hc_fused.hc_fused_site(
                res, blk, inj, norm_w, down_w, up_w,
                mode_combine=True, use_combine=True)
        def site_cached():
            return hc_fused.hc_fused_site_cached(
                res, blk, inj, norm_w, down_w, up_w,
                mode_combine=True, use_combine=True)
        def sum_parts():
            k_combine(); k_down(); k_up(); k_gate()
        site_into(); site_cached(); sync()
        print(f"=== M={M} splits={splits} ws={hc_fused.workspace_bytes(M)/1e6:.2f}MB "
              f"internal={hc_fused.internal_bytes(M)/1e6:.2f}MB copy={copy_us():.1f}us ===", flush=True)
        for nm, fn in [("combine_norm", k_combine), ("down_wmma+epi", k_down),
                       ("up_linear(MUDNN)", k_up), ("gate_mix", k_gate),
                       ("sum_kernels_seq", sum_parts),
                       ("full_site_into", site_into),
                       ("full_site_alloc", site_alloc),
                       ("full_site_cached", site_cached)]:
            us = gus(fn, 20)
            print(f"  {nm:18s} graph={us:7.2f} us  x80={us*80/1000:6.2f} ms", flush=True)
        # verify cached == alloc bitwise
        a = site_alloc(); b = site_cached(); sync()
        md = max((x.float()-y.float()).abs().max().item()
                 for x, y in zip(a, b) if x is not None and y is not None)
        print(f"  cached_vs_alloc_maxdiff={md:.3e}", flush=True)
        del res, blk, inj, hidden, xn, lora, inj_o, bi, gate
        torch.musa.empty_cache()
    print(f"END copy={copy_us():.1f}us", flush=True)

if __name__ == '__main__':
    main()
