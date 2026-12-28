"""Test whether temporaries allocated during MUSA graph capture of QSA update
get returned to the general allocator and overwritten on replay."""
from __future__ import annotations
import sys, types
import torch
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import patch_qsa_draft_metadata as patch
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MLAAttentionSpec, CircularBufferSpec
DEV = torch.device("musa:0")
def cfg():
    return types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=64),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=2, parallel_drafting=False),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )
def main():
    assert patch.install() is True
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    spec = MLAAttentionSpec(block_size=32,num_kv_heads=1,head_size=128,dtype=torch.bfloat16,tokens_per_state=4)
    builder = qc.QSAMetadataBuilder(spec, ["l"], cfg(), DEV)
    R=64
    qsl_cpu=torch.arange(R+1,dtype=torch.int32); qsl_gpu=qsl_cpu.to(DEV)
    seq=torch.full((R,),824,dtype=torch.int32,device=DEV)
    bt=(torch.arange(R*1280,dtype=torch.int32,device=DEV).reshape(R,1280)%100000+7)
    ms=torch.full((R,),-1,dtype=torch.int64,device=DEV); ms[:]=100000+torch.arange(R,device=DEV)
    cm=CommonAttentionMetadata(query_start_loc=qsl_gpu,query_start_loc_cpu=qsl_cpu,seq_lens=seq,
        num_reqs=R,num_actual_tokens=R,max_query_len=1,max_seq_len=40960,block_table_tensor=bt,slot_mapping=ms)
    md=builder.build(0,cm,False)
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        builder.update_draft_decode_metadata(md)
    torch.musa.synchronize()
    # allocate persistent tensors AFTER capture, of various sizes to catch aliasing
    before = torch.musa.memory_allocated()
    sentinel = []
    for sz in (1024, 4096, 16384, 65536, 262144):
        t = torch.arange(sz, dtype=torch.int64, device=DEV) + 777
        sentinel.append((sz, t, t.clone()))
    # also allocate bf16 random and zero
    big = torch.ones(1<<22, dtype=torch.float32, device=DEV)
    big_ref = big.clone()
    torch.musa.synchronize()
    bad=0
    for i in range(200):
        seq.add_(1)
        g.replay()
        if i % 20 == 0:
            torch.musa.synchronize()
            for sz,t,ref in sentinel:
                if not torch.equal(t, ref):
                    print("CORRUPT sentinel", sz, "iter", i, "idx", (t!=ref).nonzero()[:5].flatten().tolist())
                    bad+=1
                    break
            if not torch.equal(big, big_ref):
                print("CORRUPT big", i, (big!=big_ref).sum().item())
                bad+=1
            if bad: break
    if not bad:
        print("NO corruption observed in post-capture persistent tensors")
    else:
        print("CORRUPTION DETECTED")
if __name__=="__main__":
    main()
