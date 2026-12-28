"""CPU reference check for the fused QSA uniform-q=1 update kernel formula.

Mirrors ``_qsa_update_uniform_q1_kernel`` row-by-row in torch CPU and compares
all written fields with a fresh ``QSAMetadataBuilder.build`` for service-like
shapes: circular ring block_size=8 and compressed block_size=544,
tokens_per_state=4 (storage_block_size=136), padded FULL-graph replay, and
long sequence lengths.
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import test_patch_qsa_draft_metadata_cpu as t  # noqa: E402


def _kernel_reference(metadata, compress_ratio, is_circular):
    torch = t.torch
    qsl = metadata.query_start_loc
    seq_lens = metadata.seq_lens
    bt = metadata.block_table
    num_tokens = int(metadata.num_actual_tokens)
    num_reqs = int(qsl.shape[0] - 1)
    qsl_last = int(qsl[num_reqs].item())
    bt_rows, bt_cols = int(bt.shape[0]), int(bt.shape[1])
    mode = 1 if is_circular else (2 if compress_ratio != 1 else 0)
    circular_size = int(
        getattr(metadata, "_qsa_circular_buffer_size", metadata.storage_block_size)
    )
    storage_block_size = int(metadata.storage_block_size)
    main_slot = getattr(metadata, "_qsa_main_slot_mapping", None)

    for row in range(num_tokens):
        mapped = row < qsl_last
        req = row if mapped else 0
        logical = int(seq_lens[row].item()) - 1 if mapped else -1
        row_seq = int(seq_lens[req].item())
        vis = min((logical + 1) // compress_ratio, row_seq // compress_ratio)
        vis = max(vis, 0)
        metadata.token_to_req[row] = req
        metadata.logical_positions[row] = logical
        metadata.visible_blocks[row] = vis
        if mode == 0:
            continue
        if mode == 1:
            valid = mapped and logical >= 0 and 0 <= req < bt_rows
            safe_req_bt = min(max(req, 0), max(bt_rows - 1, 0))
            phys = int(bt[safe_req_bt, 0].item()) if valid else 0
            valid = valid and phys > 0
            safe_req_q = min(max(req, 0), max(num_reqs - 1, 0))
            request_end = int(qsl[safe_req_q + 1].item())
            keep = 0 <= req < num_reqs and (row + circular_size) >= request_end
            valid = valid and keep
            pos_safe = logical if valid else 0
            slot = phys * circular_size + pos_safe % circular_size
            metadata.slot_mapping[row] = slot if valid else -1
        else:
            cpos = max(logical, 0) // compress_ratio
            lblk = cpos // storage_block_size
            valid = (
                mapped
                and logical >= 0
                and ((logical + 1) % compress_ratio) == 0
                and 0 <= req < bt_rows
                and lblk < bt_cols
            )
            safe_req = min(max(req, 0), max(bt_rows - 1, 0))
            safe_blk = min(max(lblk, 0), max(bt_cols - 1, 0))
            phys = int(bt[safe_req, safe_blk].item()) if valid else -1
            valid = valid and phys >= 0
            slot = phys * storage_block_size + cpos % storage_block_size
            slot = slot if valid else -1
            if main_slot is not None and int(main_slot[row].item()) < 0:
                slot = -1
            metadata.slot_mapping[row] = slot

    kwork = metadata.k_work_metadata
    if kwork is not None and kwork.numel() > 0:
        for w in range(int(kwork.shape[0])):
            active = w < qsl_last
            kwork[w, 0] = w if active else -1
            kwork[w, 1] = 0 if active else -1


def _run_case(name, spec, R, active, base_seq, compress_ratio, is_circular):
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    vcfg = t._make_vllm_config(max_tokens=4096, max_reqs=64)
    builder = qc.QSAMetadataBuilder(spec, ["layer0"], vcfg, torch.device("cpu"))
    ref_builder = qc.QSAMetadataBuilder(spec, ["layer0"], vcfg, torch.device("cpu"))
    # Capture-time dummy shape: full graph batch and seq_lens=1, then padded
    # runtime replay with fewer active requests.
    cap_qsl = torch.arange(R + 1, dtype=torch.int32)
    cap_seq = torch.ones(R, dtype=torch.int32)
    cap_bt = torch.zeros((R, 4), dtype=torch.int32)
    cap_main = torch.full((R,), -1, dtype=torch.int64)
    cap_cm = t._make_common(cap_qsl, cap_seq, cap_bt, cap_main, R, R)
    cap_cm.max_seq_len = 40960
    md = builder.build(0, cap_cm, False)

    qsl = cap_qsl
    seq = cap_seq
    bt = cap_bt
    main_slot = cap_main
    qsl.zero_()
    qsl[: active + 1] = torch.arange(active + 1, dtype=torch.int32)
    qsl[active + 1 :] = active
    seq.zero_()
    for i in range(active):
        seq[i] = base_seq + i * 17
    bt.zero_()
    for r in range(R):
        bt[r] = torch.tensor([r + 3, r + 103, r + 203, r + 303], dtype=torch.int32)
    main_slot.fill_(-1)
    for i in range(active):
        main_slot[i] = 100000 + i * 544
    _kernel_reference(md, compress_ratio, is_circular)

    ref_cm = t._make_common(qsl.clone(), seq, bt, main_slot, R, R)
    ref_cm.max_seq_len = 40960
    expected = ref_builder.build(0, ref_cm, False)
    t._assert_equal(f"{name} R={R} active={active} base={base_seq}", md, expected)
    print(f"PASS {name} R={R} active={active} base={base_seq}")


def main():
    t._install_cpu_token_to_req_stub()
    import patch_qsa_draft_metadata as patch
    assert patch.install() is True
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

    circ = CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=128, head_size_v=0,
        dtype=torch.bfloat16,
    )
    mla = MLAAttentionSpec(
        block_size=544, num_kv_heads=1, head_size=128,
        dtype=torch.bfloat16, tokens_per_state=4,
    )
    for seq in (535, 543, 544, 545, 823, 824, 1024, 1088, 1500, 2048):
        _run_case("circular", circ, 3, 1, seq, 1, True)
        _run_case("compressed", mla, 3, 1, seq, 4, False)
    for R, active, base in ((3, 3, 824), (64, 5, 1500), (64, 64, 824), (64, 1, 2048)):
        _run_case("circular", circ, R, active, base, 1, True)
        _run_case("compressed", mla, R, active, base, 4, False)
    print("ALL FUSED QSA KERNEL FORMULA CPU TESTS PASSED")


if __name__ == "__main__":
    main()
