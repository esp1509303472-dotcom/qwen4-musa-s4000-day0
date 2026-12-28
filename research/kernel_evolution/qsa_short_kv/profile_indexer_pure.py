import os, sys, time, argparse, importlib.util, torch
HERE='/workspace/qwen4_moe_plugin/track_b_fast_qsa'; PLUG='/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl'
sys.path.insert(0,HERE)
import profile_indexer as pi
from profile_indexer import (
    qf, make_setup, full_forward, _gemma_rmsnorm, apply_qsa_rope,
    qsa_compress_groups_with_ratio, qsa_store_cache_rows,
    qsa_select_paged_decode, expand_qsa_block_indices,
)

def graph_time(fn, repeats=20, iters=20):
    # warm
    for _ in range(3): fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(repeats):
            fn()
    torch.musa.synchronize()
    # verify replay works
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    g.replay(); torch.musa.synchronize()
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/(iters*repeats)

def host_enqueue_time(fn, iters=20):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0=time.perf_counter()
    for _ in range(iters): fn()
    t1=time.perf_counter()
    torch.musa.synchronize()
    return (t1-t0)*1000/iters

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--src-seq', default='mix')
    ap.add_argument('--max-seq-meta', type=int, default=768)
    ap.add_argument('--fused-gemma', action='store_true')
    ap.add_argument('--repeats', type=int, default=20)
    args=ap.parse_args()
    torch.musa.set_device(0)
    if args.fused_gemma:
        os.environ['QWEN4_FUSED_GEMMA_NORM']='1'
        sp=importlib.util.spec_from_file_location('ple_norm_harness', f'{PLUG}/patch_ple_norm.py')
        pn=importlib.util.module_from_spec(sp); sp.loader.exec_module(pn); pn.install()
    cfg=pi.get_harness_config()
    from vllm.config import set_current_vllm_config
    with set_current_vllm_config(cfg):
        setup=make_setup(3,64,args.src_seq,args.max_seq_meta,seed=1)
        torch.musa.synchronize()
        print(f"mem={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)
        try:
            ms_graph=graph_time(lambda: full_forward(setup), args.repeats, 10)
            print(f"[graph full max_seq_meta={args.max_seq_meta}] per-layer GPU ms={ms_graph:.4f} x10={ms_graph*10:.3f}", flush=True)
        except Exception as ex:
            print("graph full failed", type(ex).__name__, str(ex)[:300], flush=True)
        ms_host=host_enqueue_time(lambda: full_forward(setup), 20)
        print(f"[host enqueue full] per-layer ms={ms_host:.4f}", flush=True)
        # components pure GPU via graph
        fs=setup['fakeself']; raw_meta, comp_meta = fs._raw_meta, fs._comp_meta
        M=setup['M']
        projected_q, raw_keys = setup['projected_qk'].split((4*128,128), dim=-1)
        q=projected_q.reshape(-1,4,128); positions=setup['positions']
        raw_kv, comp_kv, out = setup['raw_kv'], setup['comp_kv'], setup['out']
        position_rows=raw_meta.logical_positions.view(-1,1,1).expand(-1,1,3)
        pooled, first_positions = qsa_compress_groups_with_ratio(
            raw_keys.reshape(-1,1,128), position_rows, raw_kv,
            raw_meta.block_table, raw_meta.token_to_req,
            raw_meta.query_start_loc, raw_meta.logical_positions,
            comp_meta.slot_mapping, 4, None)
        ck=_gemma_rmsnorm(pooled.reshape(-1,128), fs.k_layernorm).reshape(-1,1,128)
        ck=apply_qsa_rope(fs.rotary_emb, first_positions[:,0], ck)
        qn=_gemma_rmsnorm(q.reshape(-1,128), fs.q_layernorm).reshape_as(q)
        qr=apply_qsa_rope(fs.rotary_emb, positions, qn)
        block_indices=torch.empty(M,512,dtype=torch.int32,device='musa')
        fns={
          'q_norm': lambda: _gemma_rmsnorm(q.reshape(-1,128), fs.q_layernorm).reshape_as(q),
          'q_rope': lambda: apply_qsa_rope(fs.rotary_emb, positions, qn),
          'compress': lambda: qsa_compress_groups_with_ratio(raw_keys.reshape(-1,1,128), position_rows, raw_kv, raw_meta.block_table, raw_meta.token_to_req, raw_meta.query_start_loc, raw_meta.logical_positions, comp_meta.slot_mapping, 4, None),
          'k_norm': lambda: _gemma_rmsnorm(pooled.reshape(-1,128), fs.k_layernorm).reshape(-1,1,128),
          'k_rope': lambda: apply_qsa_rope(fs.rotary_emb, first_positions[:,0], ck),
          'stores': lambda: (qsa_store_cache_rows(comp_kv, comp_meta.slot_mapping, ck), qsa_store_cache_rows(raw_kv, raw_meta.slot_mapping, raw_keys)),
          'fill': lambda: qf._launch_short_fill(comp_meta.logical_positions[:M], out, fs.output_width),
          'decode_select': lambda: qsa_select_paged_decode(qr[:M], comp_kv, comp_meta.block_table[:64], comp_meta.visible_blocks[:M], 2048, 4, 3, block_indices),
          'expand': lambda: expand_qsa_block_indices(block_indices, comp_meta.logical_positions[:M], comp_meta.visible_blocks[:M], 4, 2048, out),
        }
        for name, fn in fns.items():
            try:
                g=graph_time(fn, args.repeats, 10)
                h=host_enqueue_time(fn, 20)
                print(f"comp {name}: graph_gpu_ms={g:.4f} host_ms={h:.4f}", flush=True)
            except Exception as ex:
                print(f"comp {name}: ERR {type(ex).__name__} {str(ex)[:200]}", flush=True)

if __name__=='__main__':
    main()
