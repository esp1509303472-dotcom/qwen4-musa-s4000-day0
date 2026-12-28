import sys, types, torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
import patch_qsa_shared_kv as pskv
from test_correct import make_inputs
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

class DummySelf:
    alibi_slopes = None
    sinks = None
    sliding_window = (-1, -1)
    dcp_world_size = 1
    kv_cache_dtype = 'auto'
    head_size = 256
    num_kv_heads = 1

class DummyLayer:
    pass

def build(q_len=3, reqs=4):
    seqs = [384 + (i * 17) % 500 for i in range(reqs)]
    q, k, v, bt, lp, t2r, gate, li = make_inputs(q_len, reqs, seqs, seed=5, num_blocks=reqs*2+4)
    M = q.shape[0]
    # build real per-layer kv_cache view [B,1,544,512] stride (block_stride,512,512,1)
    B = k.shape[0]
    block_stride = k.stride(0)
    storage = torch.empty((B - 1) * block_stride + 544 * 512, dtype=torch.bfloat16, device='musa')
    kv = torch.as_strided(storage, size=(B, 1, 544, 512), stride=(block_stride, 512, 512, 1))
    # copy k/v data into kv interleaved layout
    kf = kv.transpose(1,2).split(256, dim=-1)[0]
    vf = kv.transpose(1,2).split(256, dim=-1)[1]
    # k/v from make_inputs are views with stride token 512; copy flat valid region
    for b in range(B):
        kf[b, :, 0, :] = k[b, :, 0, :]
        vf[b, :, 0, :] = v[b, :, 0, :]
    md = types.SimpleNamespace(num_actual_tokens=M, block_table=bt)
    side = types.SimpleNamespace(
        num_actual_tokens=M, num_prefills=0, num_decode_tokens=M,
        decode_query_len=q_len, num_decodes=reqs, max_seq_len=max(seqs),
        logical_positions=lp,
    )
    pskv._get_side_metadata = lambda layer: side
    return q, kv, md, bt, lp, gate, li, t2r, M, storage

def run():
    q_len, reqs = 3, 4
    q, kv, md, bt, lp, gate, li, t2r, M, storage = build(q_len, reqs)
    out = torch.empty_like(q)
    ref = torch.empty_like(q)
    kk, vv = kv.transpose(1,2).split(256, dim=-1)
    qsa_sparse_paged_attention(q, kk, vv, li, bt, t2r, False, ref, output_gate=gate)
    res = pskv._try_fast_path(DummySelf(), DummyLayer(), q, None, None, kv, md, out, t2r, False, gate, None, None)
    torch.musa.synchronize()
    assert res is out
    print("integration guard fast path max_abs", (out.float()-ref.float()).abs().max().item(), flush=True)
    # fallback conditions
    cases = []
    # fp8 dtype
    s = DummySelf(); s.kv_cache_dtype = 'fp8'; cases.append(('fp8', s, None))
    # nonuniform prefills
    pskv._get_side_metadata = lambda layer: types.SimpleNamespace(
        num_actual_tokens=M, num_prefills=1, num_decode_tokens=M,
        decode_query_len=3, num_decodes=reqs, max_seq_len=700, logical_positions=lp)
    cases.append(('prefill', DummySelf(), None))
    # long context >2048: guard_get host bound now drives fallback
    try:
        from qwen4_moe_plugin_impl import patch_qsa_fast as _qf
        _qf._guard_set(2049)
    except Exception:
        _qf = None
    pskv._get_side_metadata = lambda layer: types.SimpleNamespace(
        num_actual_tokens=M, num_prefills=0, num_decode_tokens=M,
        decode_query_len=3, num_decodes=reqs, max_seq_len=40960, logical_positions=lp)
    cases.append(('long', DummySelf(), None))
    # q_len 1
    pskv._get_side_metadata = lambda layer: types.SimpleNamespace(
        num_actual_tokens=M, num_prefills=0, num_decode_tokens=M,
        decode_query_len=1, num_decodes=M, max_seq_len=700, logical_positions=lp)
    cases.append(('q1', DummySelf(), None))
    for name, s, _ in cases:
        r = pskv._try_fast_path(s, DummyLayer(), q, None, None, kv, md, out, t2r, False, gate, None, None)
        assert r is None, name
        print("fallback ok:", name, flush=True)
    try:
        if _qf is not None:
            _qf._guard_set(None)
    except Exception:
        pass

if __name__ == '__main__':
    torch.musa.set_device(0)
    run()
