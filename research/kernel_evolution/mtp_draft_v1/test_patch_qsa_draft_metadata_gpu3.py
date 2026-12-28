"""Tiny GPU3 integration test: actual MUSA QSAMetadataBuilder build + in-place
update compared against a fresh build at each draft step.
"""
from __future__ import annotations

import sys
import types

import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d_mtp_fast")


def run():
    import patch_qsa_draft_metadata as patch
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

    assert patch.install() is True
    device = torch.device("musa")
    sched = types.SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=16)
    spec_cfg = types.SimpleNamespace(num_speculative_tokens=2, parallel_drafting=False)
    vcfg = types.SimpleNamespace(
        scheduler_config=sched,
        speculative_config=spec_cfg,
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )

    for name, spec in (
        (
            "circular",
            CircularBufferSpec(
                block_size=8, num_kv_heads=1, head_size=64, head_size_v=0,
                dtype=torch.bfloat16,
            ),
        ),
        (
            "compressed",
            MLAAttentionSpec(
                block_size=32, num_kv_heads=1, head_size=64,
                dtype=torch.bfloat16, tokens_per_state=4,
            ),
        ),
    ):
        builder = qc.QSAMetadataBuilder(spec, ["l"], vcfg, device)
        ref_builder = qc.QSAMetadataBuilder(spec, ["l"], vcfg, device)
        num_reqs, num_padded, num_tokens = 6, 8, 8
        qsl_cpu = torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32
        )
        qsl_gpu = qsl_cpu.to(device)
        seq_lens = torch.tensor(
            [15, 17, 20, 21, 25, 28, 0, 0], dtype=torch.int32, device=device
        )
        block_table = (
            torch.arange(num_padded * 4, dtype=torch.int32, device=device).reshape(
                num_padded, 4
            )
            + 1
        )
        slot_mapping = torch.arange(100, 100 + num_tokens, dtype=torch.int64, device=device)
        slot_mapping[num_reqs:] = -1

        def make_cm():
            return CommonAttentionMetadata(
                query_start_loc=qsl_gpu,
                query_start_loc_cpu=qsl_cpu,
                seq_lens=seq_lens,
                num_reqs=num_padded,
                num_actual_tokens=num_tokens,
                max_query_len=1,
                max_seq_len=64,
                block_table_tensor=block_table,
                slot_mapping=slot_mapping,
            )

        md = builder.build(0, make_cm(), False)
        for step in range(2):
            seq_lens[:num_reqs] += 1
            slot_mapping[:num_reqs] = 200 + step * 10 + torch.arange(
                num_reqs, device=device
            )
            slot_mapping[num_reqs:] = -1
            builder.update_draft_decode_metadata(md)
            exp = ref_builder.build(0, make_cm(), False)
            for field in (
                "slot_mapping", "logical_positions", "visible_blocks",
                "token_to_req", "k_work_metadata",
            ):
                a, b = getattr(md, field), getattr(exp, field)
                assert torch.equal(a, b), f"{name} step={step} {field}: {a} != {b}"
        print(f"PASS QSA in-place metadata GPU3 {name}")


if __name__ == "__main__":
    run()
    print("QSA GPU3 METADATA TEST PASSED")
