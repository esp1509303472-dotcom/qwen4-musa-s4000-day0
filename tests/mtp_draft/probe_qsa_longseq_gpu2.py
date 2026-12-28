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

def cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R):
    return CommonAttentionMetadata(
        query_start_loc=qsl_gpu, query_start_loc_cpu=qsl_cpu, seq_lens=seq,
        num_reqs=R, num_actual_tokens=R, max_query_len=1, max_seq_len=40960,
        block_table_tensor=bt, slot_mapping=main_slot,
    )

def check(name, spec, R, active, seq_vals, steps):
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    builder = qc.QSAMetadataBuilder(spec, ["l"], cfg(), DEV)
    ref = qc.QSAMetadataBuilder(spec, ["l"], cfg(), DEV)
    qsl_cpu = torch.arange(R+1, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(DEV)
    seq = torch.tensor(seq_vals[:active]+[0]*(R-active), dtype=torch.int32, device=DEV)
    W = 1280
    bt = (torch.arange(R*W, dtype=torch.int32, device=DEV).reshape(R,W) % 100000 + 7)
    main_slot = (torch.arange(R, dtype=torch.int64, device=DEV)+100)
    md = builder.build(0, cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R), False)
    assert patch._is_uniform_q1(md, R)
    _ = ref.build(0, cm(qsl_cpu.clone(), qsl_gpu, seq, bt, main_slot, R), False)
    for step in range(steps):
        # runtime state: active requests update every step (seq_lens +1, block table may shift/add)
        new_seq = torch.tensor([seq_vals[i]+step for i in range(active)]+[0]*(R-active), dtype=torch.int32, device=DEV)
        seq.copy_(new_seq)
        # main slot mapping: active rows positive varying like real compute_slot_mappings
        # compute main slot from a main block table (block_size 32)
        pos = seq[:active].long()
        new_main = torch.full((R,), -1, dtype=torch.int64, device=DEV)
        # use block_table row 0's first entries? simulate positive slots
        new_main[:active] = 100000 + torch.arange(active, dtype=torch.int64, device=DEV) * 33 + step
        main_slot.copy_(new_main)
        # qsl for padded graph
        if active < R:
            v = torch.tensor(list(range(active+1))+[active]*(R-active), dtype=torch.int32, device=DEV)
            qsl_gpu.copy_(v); qsl_cpu.copy_(v.cpu())
        builder.update_draft_decode_metadata(md)
        exp = ref.build(0, cm(qsl_cpu.clone(), qsl_gpu, seq, bt, main_slot, R), False)
        # compare fields
        for field in ("token_to_req","logical_positions","visible_blocks","slot_mapping","k_work_metadata"):
            a=getattr(md,field); b=getattr(exp,field)
            if not torch.equal(a,b):
                print(f"MISMATCH {name} R={R} active={active} step={step} seqvals={seq_vals} field={field}")
                print(" got", a[:min(len(a),20)].tolist())
                print(" exp", b[:min(len(b),20)].tolist())
                print(" max seq", seq[:active].max().item())
                return False
    print(f"OK {name} R={R} active={active} seqvals={seq_vals} steps={steps}")
    return True

def main():
    assert patch.install() is True
    circ = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=128, head_size_v=0, dtype=torch.bfloat16)
    mla = MLAAttentionSpec(block_size=32, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    ok=True
    for name, spec in (("circular",circ),("compressed",mla)):
        ok &= check(name, spec, R=3, active=1, seq_vals=[824,0,0], steps=4)
        ok &= check(name, spec, R=64, active=64, seq_vals=[824]*64, steps=2)
        empty = [0]*64
        ok &= check(name, spec, R=64, active=5, seq_vals=[512,823,824,1024,2048]+[0]*59, steps=2)
        ok &= check(name, spec, R=3, active=3, seq_vals=[512,823,824], steps=3)
    print("ALL OK" if ok else "FAILURES")

if __name__ == "__main__":
    main()
