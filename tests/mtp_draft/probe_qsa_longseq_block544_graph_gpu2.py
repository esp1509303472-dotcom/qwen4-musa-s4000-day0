"""Graph-captured QSA metadata update at long seq_lens (512..2048)."""
from __future__ import annotations
import sys, types, warnings
import torch
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import patch_qsa_draft_metadata as patch
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

DEV = torch.device("musa:0")

def cfg():
    return types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=4096, max_num_seqs=64),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=2, parallel_drafting=False),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )

def make_cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R):
    return CommonAttentionMetadata(
        query_start_loc=qsl_gpu, query_start_loc_cpu=qsl_cpu, seq_lens=seq,
        num_reqs=R, num_actual_tokens=R, max_query_len=1, max_seq_len=40960,
        block_table_tensor=bt, slot_mapping=main_slot,
    )

def run_case(name, spec, R, active, base_seq, steps=40):
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    builder = qc.QSAMetadataBuilder(spec, ["l"], cfg(), DEV)
    ref = qc.QSAMetadataBuilder(spec, ["l"], cfg(), DEV)
    W = 128
    qsl_cpu = torch.arange(R+1, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(DEV)
    seq = torch.tensor([base_seq+i for i in range(active)]+[0]*(R-active), dtype=torch.int32, device=DEV)
    bt = (torch.arange(R*W, dtype=torch.int32, device=DEV).reshape(R,W) % 100000 + 7)
    main_slot = torch.full((R,), -1, dtype=torch.int64, device=DEV)
    main_slot[:active] = 100000 + torch.arange(active, dtype=torch.int64, device=DEV)
    md = builder.build(0, make_cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R), False)
    assert patch._is_uniform_q1(md, R)
    _ = ref.build(0, make_cm(qsl_cpu.clone(), qsl_gpu, seq, bt, main_slot, R), False)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    caught=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.musa.graph(g):
            builder.update_draft_decode_metadata(md)
        torch.musa.synchronize()
    bad=[str(w.message) for w in caught if "c10_retrieve" in str(w.message) or "not permitted" in str(w.message)]
    assert not bad, bad
    ok=True
    for step in range(steps):
        # vary seq_lens around long values, including multiples of 4/8/32
        newseq = torch.tensor(
            [max(1, base_seq + step * 7 + i * 13) for i in range(active)] + [0]*(R-active),
            dtype=torch.int32, device=DEV)
        seq.copy_(newseq)
        if active < R:
            v = torch.tensor(list(range(active+1))+[active]*(R-active), dtype=torch.int32, device=DEV)
            qsl_gpu.copy_(v); qsl_cpu.copy_(v.cpu())
        ms = torch.full((R,), -1, dtype=torch.int64, device=DEV)
        ms[:active] = 100000 + torch.arange(active, dtype=torch.int64, device=DEV) * 31 + step
        main_slot.copy_(ms)
        # sometimes mutate block table entries (simulate new blocks allocated)
        if step % 7 == 0:
            bt.add_(1 + step)
        g.replay()
        torch.musa.synchronize()
        exp = ref.build(0, make_cm(qsl_cpu.clone(), qsl_gpu, seq, bt, main_slot, R), False)
        for field in ("token_to_req","logical_positions","visible_blocks","slot_mapping","k_work_metadata"):
            a=getattr(md,field); b=getattr(exp,field)
            if not torch.equal(a,b):
                print(f"MISMATCH {name} R={R} active={active} step={step} field={field}")
                print(" seq", seq[:active].tolist())
                print(" got", a[:min(len(a),16)].tolist())
                print(" exp", b[:min(len(b),16)].tolist())
                ok=False
                break
        if not ok: break
    print(("PASS " if ok else "FAIL ")+f"{name} R={R} active={active} base={base_seq} steps={steps} graph longseq")
    return ok

def main():
    assert patch.install() is True
    circ = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=128, head_size_v=0, dtype=torch.bfloat16)
    mla = MLAAttentionSpec(block_size=544, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    ok=True
    for name,spec in (("circular",circ),("compressed",mla)):
        for R, active, base in ((3,1,535), (3,1,543), (3,1,544), (3,1,545), (3,1,780), (3,1,824), (3,1,1024), (3,3,800), (64,64,512), (64,64,824), (64,64,1088), (64,5,1500), (64,1,2048)):
            ok &= run_case(name, spec, R, active, base, steps=20)
    print("ALL OK" if ok else "FAILURES")

if __name__ == "__main__":
    main()
