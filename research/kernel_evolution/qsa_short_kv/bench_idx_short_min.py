import os, sys, time, importlib.util, torch
HERE='/workspace/qwen4_moe_plugin/track_b_fast_qsa'
PLUG='/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl'
sys.path.insert(0, HERE)
os.environ.setdefault('QWEN4_QSA_SHORT_FAST', '1')
import profile_indexer as pi
import qsa_idx_short_min as sm
sm._guard_get = lambda: 1024
from vllm.config import set_current_vllm_config

def graph_time(fn, repeats=20, iters=20):
    for _ in range(3): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(repeats): fn()
    torch.musa.synchronize()
    g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/(iters*repeats)

def host_enqueue(fn, iters=20):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0=time.perf_counter()
    for _ in range(iters): fn()
    t1=time.perf_counter()
    torch.musa.synchronize()
    return (t1-t0)*1000/iters

def event_series(fn, n=10, iters=10):
    # profiler-like: start/end events around each of n calls, summed
    for _ in range(3): fn()
    torch.musa.synchronize()
    total=0.0
    for _ in range(iters):
        evs=[]
        for _ in range(n):
            s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
            s.record(); fn(); e.record(); evs.append((s,e))
        torch.musa.synchronize()
        total += sum(s.elapsed_time(e) for s,e in evs)
    return total/(iters*n)

def main():
    torch.musa.set_device(0)
    if os.environ.get('QWEN4_FUSED_GEMMA_NORM') == '1':
        sp=importlib.util.spec_from_file_location('ple_norm_b', f'{PLUG}/patch_ple_norm.py')
        pn=importlib.util.module_from_spec(sp); sp.loader.exec_module(pn); pn.install()
    with set_current_vllm_config(pi.get_harness_config()):
        # compact unique-block setup, two modes for original: fast-fill metadata vs sparse-select
        for mode, max_seq in [('fast_fill', 768), ('sparse_select', 40960)]:
            s=pi.make_setup(3,64,'mix',max_seq,seed=3,num_phys_blocks=64,side_block_stride=None)
            # pre-fill caches with random history
            torch.manual_seed(1)
            s['raw_kv'].copy_(torch.randn_like(s['raw_kv'])*0.3)
            s['comp_kv'].copy_(torch.randn_like(s['comp_kv'])*0.3)
            fs=s['fakeself']
            orig_fn=lambda: pi.qf._qsa_indexer_forward_short_fast(
                fs, s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
            args=sm.short_min_eligible(fs, s['attn'], fs._raw_meta, fs._comp_meta, s['projected_qk'], s['out'])
            assert args is not None
            min_fn=lambda: sm.launch_short_min(args)
            g_orig=graph_time(orig_fn, 20, 10)
            h_orig=host_enqueue(orig_fn, 20)
            ev_orig=event_series(orig_fn, 10, 5)
            g_min=graph_time(min_fn, 20, 10)
            h_min=host_enqueue(min_fn, 20)
            ev_min=event_series(min_fn, 10, 5)
            print(f"[{mode}] orig: graph_gpu={g_orig:.4f} ms/ch host={h_orig:.4f} event_series={ev_orig:.4f} | min: graph_gpu={g_min:.4f} host={h_min:.4f} event_series={ev_min:.4f} | GPU save x10={(g_orig-g_min)*10:.3f}ms host save x10={(h_orig-h_min)*10:.3f}ms", flush=True)
            print(f"  mem_alloc={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)
        # Graph capture test of minimal path with data changes
        s=pi.make_setup(3,64,'mix',768,seed=5,num_phys_blocks=64,side_block_stride=None)
        torch.manual_seed(2)
        s['raw_kv'].copy_(torch.randn_like(s['raw_kv'])*0.3)
        s['comp_kv'].copy_(torch.randn_like(s['comp_kv'])*0.3)
        args=sm.short_min_eligible(s['fakeself'], s['attn'], s['fakeself']._raw_meta, s['fakeself']._comp_meta, s['projected_qk'], s['out'])
        assert args is not None
        fn=lambda: sm.launch_short_min(args)
        for _ in range(3): fn()
        torch.musa.synchronize()
        out0=s['out'].clone(); raw0=s['raw_kv'].clone(); comp0=s['comp_kv'].clone()
        g=torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            fn()
        torch.musa.synchronize()
        s['out'].zero_(); torch.musa.synchronize()
        for _ in range(50): g.replay()
        torch.musa.synchronize()
        print("graph 50 replays: out_diff", (s['out'].float()-out0.float()).abs().max().item(),
              "raw_diff", (s['raw_kv'].float()-raw0.float()).abs().max().item(),
              "comp_diff", (s['comp_kv'].float()-comp0.float()).abs().max().item(), flush=True)
        # data change: update logical pos, slots and raw keys in place, compare replay vs eager
        import types
        from vllm.models.qwen4_exp.common.qsa_cache import circular_qsa_slot_mapping, compressed_qsa_slot_mapping
        lp = s['logical_pos'] + 5
        for meta in (s['fakeself']._raw_meta, s['fakeself']._comp_meta):
            meta.logical_positions.copy_(lp)
        s['positions'].copy_(lp)
        raw_slot = circular_qsa_slot_mapping(s['raw_meta'].block_table, s['token_to_req'], lp, 8, query_start_loc=s['query_start_loc'])
        comp_slot = compressed_qsa_slot_mapping(s['comp_meta'].block_table, s['token_to_req'], lp, 136, 4)
        s['raw_meta'].slot_mapping.copy_(raw_slot); s['comp_meta'].slot_mapping.copy_(comp_slot)
        s['projected_qk'].copy_(torch.randn_like(s['projected_qk'])*0.2)
        torch.musa.synchronize()
        fn(); torch.musa.synchronize()
        out_e=s['out'].clone(); raw_e=s['raw_kv'].clone(); comp_e=s['comp_kv'].clone()
        s['out'].zero_(); torch.musa.synchronize()
        g.replay(); torch.musa.synchronize()
        print("data-change graph vs eager: out_diff", (s['out'].float()-out_e.float()).abs().max().item(),
              "raw_diff", (s['raw_kv'].float()-raw_e.float()).abs().max().item(),
              "comp_diff", (s['comp_kv'].float()-comp_e.float()).abs().max().item(), flush=True)

if __name__=='__main__':
    main()
