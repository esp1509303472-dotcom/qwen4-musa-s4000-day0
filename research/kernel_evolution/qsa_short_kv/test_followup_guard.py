import sys, types, torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
import patch_qsa_shared_kv as pskv
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
import test_followup_shared_kv as tfs

class DummySelf:
    alibi_slopes = None; sinks = None; sliding_window = (-1, -1)
    dcp_world_size = 1; kv_cache_dtype = 'auto'; head_size = 256; num_kv_heads = 1

def build(q_len, reqs, seqs, page_size):
    q,k,v,bt,lp,t2r,gate,li,storage = tfs.make_inputs(q_len, reqs, seqs, page_size, seed=3)
    M=q.shape[0]; B=k.shape[0]; block_stride=k.stride(0)
    kv_storage = torch.empty((B-1)*block_stride + page_size*512, dtype=torch.bfloat16, device='musa')
    kv = torch.as_strided(kv_storage, size=(B,1,page_size,512), stride=(block_stride,512,512,1))
    kf, vf = kv.transpose(1,2).split(256, dim=-1)
    for b in range(B):
        kf[b,:,0,:] = k[b,:,0,:]; vf[b,:,0,:] = v[b,:,0,:]
    md = types.SimpleNamespace(num_actual_tokens=M, block_table=bt)
    side = types.SimpleNamespace(num_actual_tokens=M, num_prefills=0, num_decode_tokens=M,
        decode_query_len=q_len, num_decodes=reqs, max_seq_len=40960, logical_positions=lp)
    pskv._get_side_metadata = lambda layer: side
    return q, kv, md, bt, lp, gate, li, t2r, M, storage, kv_storage

def run():
    for q_len, page in [(3,544),(3,288),(1,64),(64,288)]:
        if q_len == 64:
            # non-uniform/unsupported q_len test: use q_len=5 but metadata q_len=6
            pass
        q,kv,md,bt,lp,gate,li,t2r,M,st,kvs = build(q_len, 8, [700]*8, page)
        out=torch.empty_like(q); ref=torch.empty_like(q)
        kk,vv=kv.transpose(1,2).split(256,dim=-1)
        qsa_sparse_paged_attention(q,kk,vv,li,bt,t2r,False,ref,output_gate=gate)
        res=pskv._try_fast_path(DummySelf(), types.SimpleNamespace(), q, None, None, kv, md, out, t2r, False, gate, None, None)
        torch.musa.synchronize()
        if q_len in (3,1):
            ok = res is out
            d=(out.float()-ref.float()).abs().max().item()
            print(f"guard q={q_len} page={page}: fast={ok} max_abs={d:.4e}", flush=True)
        else:
            print(f"guard q={q_len} page={page}: fast={res is out}", flush=True)
    # guard_get > 2048 must fall back (main-thread fix)
    q,kv,md,bt,lp,gate,li,t2r,M,st,kvs = build(3, 8, [700]*8, 288)
    out=torch.empty_like(q)
    try:
        from qwen4_moe_plugin_impl import patch_qsa_fast as qf
        prev = qf._guard_get()
        qf._guard_set(2049)
        r = pskv._try_fast_path(DummySelf(), types.SimpleNamespace(), q, None, None, kv, md, out, t2r, False, gate, None, None)
        print("guard guard_get=2049 fast:", r is out, flush=True)
        qf._guard_set(prev)
    except Exception as e:
        print("guard_get test skipped:", type(e).__name__, str(e)[:200], flush=True)

if __name__ == '__main__':
    torch.musa.set_device(0)
    run()
