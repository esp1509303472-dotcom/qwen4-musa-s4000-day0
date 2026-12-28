import os, sys, time, torch, triton
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "0")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig

MUSA = torch.musa
def ev_graph(fn, n=30, warm=3):
    for _ in range(warm): fn()
    MUSA.synchronize()
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        fn()
    MUSA.synchronize(); g.replay(); MUSA.synchronize()
    s = MUSA.Event(enable_timing=True); e = MUSA.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); MUSA.synchronize()
    return s.elapsed_time(e) / n

def time_case(name, q_len, num_reqs, seq_lens, seed=11):
    s = T.make_setup(q_len, num_reqs, seq_lens, seed=seed)
    fs = s['fake']; attn = s['attn']; pqk = s['projected_qk']; pos = s['positions']; out = s['out']
    def fn():
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    # eager warm
    for _ in range(2): fn()
    MUSA.synchronize()
    per_layer = ev_graph(fn, n=30, warm=2)
    # 10-layer captured graph
    g10 = MUSA.MUSAGraph()
    for _ in range(2): fn()
    MUSA.synchronize()
    with MUSA.graph(g10):
        for _ in range(10): fn()
    MUSA.synchronize(); g10.replay(); MUSA.synchronize()
    s_ev = MUSA.Event(enable_timing=True); e_ev = MUSA.Event(enable_timing=True)
    s_ev.record()
    for _ in range(20): g10.replay()
    e_ev.record(); MUSA.synchronize()
    ten_layer = s_ev.elapsed_time(e_ev) / 20
    print(f"[{name}] M={s['M']} q_len={q_len} reqs={num_reqs} seq0={seq_lens[0]} "
          f"per_layer={per_layer:.4f} ms  10L_captured={ten_layer:.3f} ms "
          f"ws={max(v['bytes'] for v in qdi._WORKSPACES.values())/1e6:.1f}MB", flush=True)
    return s, per_layer, ten_layer

def components(s, label):
    fs = s['fake']; attn = s['attn']
    args = qdi._eligible(fs, attn, s['raw_meta'], s['comp_meta'], s['projected_qk'], s['positions'], s['out'])
    assert args is not None
    M = args['M']; num_reqs = args['num_reqs']; q_len = args['q_len']; columns = args['columns']
    ws = args['ws']; q_buf = ws['q_buf']; logits = ws['logits']; prefix = ws['prefix']; krem = ws['krem']; cand = ws['cand']; bi = ws['block_indices']
    def cache_update():
        qdi._qsa_cache_update_kernel[(M,)](
            args['raw_keys'], args['raw_cache'], args['comp_cache'], args['raw_slot'], args['comp_slot'],
            args['raw_pos'], args['token_to_req'], args['query_start_loc'], args['raw_bt'], args['cos_sin_cache'], args['k_weight'],
            args['raw_keys'].stride(0), args['raw_cache'].stride(0), args['raw_cache'].stride(1),
            args['comp_cache'].stride(0), args['comp_cache'].stride(1), args['raw_bt'].stride(0),
            args['raw_pos'].stride(0), args['token_to_req'].stride(0), args['query_start_loc'].stride(0),
            args['raw_slot'].stride(0), args['comp_slot'].stride(0), args['cos_sin_cache'].stride(0),
            args['raw_page'], args['comp_page'], args['raw_cache'].shape[0], args['comp_cache'].shape[0],
            num_reqs, args['k_eps'], M, COMPRESS_RATIO=4, HEAD_DIM=128, ROTARY_HALF=32, num_warps=1, num_stages=1)
    def qprep():
        qdi._qsa_q_prepare_kernel[(M,)](
            args['projected_qk'], args['comp_pos'], args['positions'], args['cos_sin_cache'], args['q_weight'], q_buf,
            args['projected_qk'].stride(0), args['comp_pos'].stride(0), args['positions'].stride(0),
            q_buf.stride(0), args['cos_sin_cache'].stride(0), args['cache_rows'], args['q_eps'],
            HEADS=4, HEAD_DIM=128, SHORT_SEQ=2048, num_warps=2, num_stages=1)
    def score():
        qdi._qsa_score_kernel[(num_reqs, triton.cdiv(columns, qdi._SELECT_BN*qdi._SELECT_TPP))](
            q_buf, args['comp_cache'], args['comp_bt'], args['visible'], args['comp_pos'], logits,
            q_buf.stride(0), args['comp_cache'].stride(0), args['comp_cache'].stride(1), args['comp_bt'].stride(0),
            logits.stride(0), args['visible'].stride(0), args['comp_pos'].stride(0),
            K=columns, page_size=args['comp_page'], table_width=int(args['comp_bt'].shape[1]), num_cache_blocks=int(args['comp_cache'].shape[0]),
            QLEN=q_len, HEADS=4, HEAD_DIM=128, BN=qdi._SELECT_BN, TPP=qdi._SELECT_TPP, SHORT_SEQ=2048,
            num_warps=qdi._SELECT_WARPS, num_stages=1)
    def select():
        for i, sh in enumerate((28,24,20,16)):
            qdi._qsa_radix_pass_kernel[(M,)](
                logits, args['comp_pos'], args['visible'], prefix, krem,
                logits.stride(0), args['comp_pos'].stride(0), args['visible'].stride(0),
                K=columns, SHIFT=sh, TOPK=512, BLOCK_COLS=qdi._RADIX_BLOCK_COLS, SHORT_SEQ=2048, FIRST=(i==0),
                num_warps=4, num_stages=1)
        qdi._qsa_collect_sort_kernel[(M,)](
            logits, args['comp_pos'], args['visible'], prefix, cand, bi,
            logits.stride(0), args['comp_pos'].stride(0), args['visible'].stride(0),
            K=columns, TOPK=512, CAP=qdi._RADIX_CAP, BLOCK_COLS=qdi._RADIX_BLOCK_COLS, SHORT_SEQ=2048,
            num_warps=4, num_stages=1)
    def expand():
        qdi._qsa_expand_dynamic_kernel[(M, triton.cdiv(2051, qdi._EXPAND_COL_BLOCK))](
            bi, args['comp_pos'], args['visible'], args['out'],
            bi.stride(0), bi.stride(1), args['comp_pos'].stride(0), args['out'].stride(0), args['out'].stride(1),
            BLOCK_TOPK=512, COMPRESS_RATIO=4, COLUMN_BLOCK=qdi._EXPAND_COL_BLOCK, SHORT_SEQ=2048,
            num_warps=4, num_stages=1)
    res = {}
    for nm, fn in [('cache', cache_update), ('qprep', qprep), ('score', score), ('select', select), ('expand', expand)]:
        res[nm] = ev_graph(fn, n=20, warm=2)
    print(f"[{label} components ms/layer] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()) +
          f" sum={sum(res.values()):.4f}", flush=True)
    return res

def main():
    torch.musa.set_device(0)
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560)) for r in range(64)]
    cases = [
        ("M192_short1500", 3, 64, [1500]*64),
        ("M192_8k", 3, 64, [8192]*64),
        ("M192_32k", 3, 64, [32768]*64),
        ("M192_64k", 3, 64, [66560]*64),
        ("M192_mixed", 3, 64, mix),
        ("M64_short1500", 1, 64, [1500]*64),
        ("M64_32k", 1, 64, [32768]*64),
        ("M64_64k", 1, 64, [66560]*64),
        ("M64_mixed", 1, 64, mix),
    ]
    for name, q, reqs, seqs in cases:
        s, per, ten = time_case(name, q, reqs, seqs)
        if name in ("M192_short1500", "M192_32k", "M192_64k", "M64_64k"):
            components(s, name)
        del s
        torch.musa.empty_cache()

if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
