import os, sys, time, types
os.environ["QWEN4_QSA_SPARSE_KV"]="1"
import torch
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
from test_correct import make_inputs, metrics, make_sparse_indices, OUTPUT_WIDTH
import patch_qsa_sparse as patch
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

torch.musa.set_device(0)
def sync(): torch.musa.synchronize()

class FakeSelf:
    head_size=256; num_kv_heads=1; alibi_slopes=None; sinks=None
    sliding_window=(-1,-1); dcp_world_size=1; kv_cache_dtype="auto"

def make_kv_cache(meta, q, page):
    k=meta["k_cache"]; storage=meta["storage"]
    nb=k.shape[0]; bs=k.stride(0)
    return torch.as_strided(storage,size=(nb,1,page,512),
        stride=(bs,page*512,512,1))

def check(name, qlens, seqs, page, mode="correlated", corr=0.8, fp8=False):
    seqs=[max(max(qlens),int(x)) for x in seqs]
    q,k,v,bt,t2r,gate,idx,meta=make_inputs(qlens,seqs,page,seed=55,mode=mode,corr=corr,return_cpu_meta=True)
    M=q.shape[0]
    kv_cache=make_kv_cache(meta,q,page)
    layer=types.SimpleNamespace(topk_indices_buffer=idx)
    amd=types.SimpleNamespace(num_actual_tokens=M, block_table=bt)
    out=torch.empty_like(q)
    uniform = len(set(qlens))==1
    qlen=qlens[0] if uniform else 0
    if uniform and all(qlens):
        side=types.SimpleNamespace(num_actual_tokens=M,num_prefills=0,num_decode_tokens=M,decode_query_len=qlen,num_decodes=len(seqs))
        use_prefill=False
    else:
        side=types.SimpleNamespace(num_actual_tokens=M,num_prefills=1,num_decode_tokens=0,decode_query_len=0,num_decodes=0)
        use_prefill=True
    patch._get_side_metadata=lambda lyr, s=side: s
    res=patch._try_fast_path(FakeSelf(),layer,q,None,None,kv_cache,amd,out,t2r,use_prefill,gate,None,None)
    assert res is out, "fast path did not trigger"
    sync()
    ref=torch.empty_like(q); qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,use_prefill,ref,output_gate=gate); sync()
    m=metrics(out,ref)
    ok=(not m['nan']) and m['cos']>=0.999
    print(f"[{'PASS' if ok else 'FAIL'}] integration {name} M={M} qlens={qlens[:2]} seqs={seqs[:2]} p{page}: max={m['max_abs']:.3e} rel={m['rel_l2']:.3e} cos={m['cos']:.6f}",flush=True)
    return ok, q,k,v,bt,t2r,gate,idx,out,layer,amd,side

def main():
    ok=True
    # decode q3 packed
    r=check("decode_q3_packed",[3]*8,[3072,1500,700,40,3,1,2048,512],544)
    ok=ok and r[0]
    # decode q4 packed page288
    r=check("decode_q4_packed",[4]*8,[3072,1500,700,40,4,1,2048,512],288)
    ok=ok and r[0]
    # decode q1 per-row
    r=check("decode_q1_perrow",[1]*8,[3072,1500,700,40,3,1,2048,512],544)
    ok=ok and r[0]
    # prefill mixed
    r=check("prefill_mixed",[512,512],[32768,3072],544)
    ok=ok and r[0]
    # graph capture via integration with warmup_shapes
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*64,[3072]*64,544,seed=66,mode="correlated",corr=0.8,return_cpu_meta=True)
    M=q.shape[0]; kv_cache=make_kv_cache(meta,q,544); out=torch.empty_like(q)
    layer=types.SimpleNamespace(topk_indices_buffer=idx)
    amd=types.SimpleNamespace(num_actual_tokens=M,block_table=bt)
    side=types.SimpleNamespace(num_actual_tokens=M,num_prefills=0,num_decode_tokens=M,decode_query_len=3,num_decodes=64)
    patch._get_side_metadata=lambda lyr: side
    patch.warmup_shapes(device="musa:0", decode_shapes=((3,M),), page_sizes=(544,), is_fp8=False, prefill_rows=(512,))
    def call():
        return patch._try_fast_path(FakeSelf(),layer,q,None,None,kv_cache,amd,out,t2r,False,gate,None,None)
    call(); sync(); e0=out.clone(); sync()
    g=None
    for a in range(3):
      try:
        g=torch.musa.MUSAGraph()
        with torch.musa.graph(g): call()
        sync(); break
      except Exception as ex:
        print("capture fail",type(ex).__name__,str(ex)[:120],flush=True); g=None; sync(); time.sleep(.2)
    assert g is not None, "graph capture failed"
    out.zero_(); sync(); g.replay(); sync()
    diff=(out.float()-e0.float()).abs().max().item()
    print(f"[{'PASS' if diff==0 else 'FAIL'}] integration graph capture+replay diff={diff:.3e}",flush=True)
    ok=ok and diff==0
    # install check
    wrapped=patch.install()
    ok=ok and bool(wrapped)
    print(f"install()={wrapped} wrapped={getattr(qsa_sparse_paged_attention,'__name__','')}",flush=True)
    print(f"INTEGRATION_OK={ok}",flush=True)

if __name__=="__main__": main()
