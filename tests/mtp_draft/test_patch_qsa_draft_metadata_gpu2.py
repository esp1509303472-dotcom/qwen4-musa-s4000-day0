"""GPU2 capture-safety + correctness test for track_d2 QSA draft metadata.

Captures QSAMetadataBuilder.update_draft_decode_metadata inside a real
torch.musa.MUSAGraph capture (the same construct that failed startup in
profile_cudagraph_memory), replays it for full and padded draft-decode batches,
and compares fields against a fresh builder.build.  Also asserts no
c10_retrieve_device_side_assertion_info warning and that the stream is clean
after capture.
"""
from __future__ import annotations

import json
import sys
import types
import warnings

import torch


def _make_vllm_config():
    sched = types.SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=16)
    spec_cfg = types.SimpleNamespace(num_speculative_tokens=2, parallel_drafting=False)
    return types.SimpleNamespace(
        scheduler_config=sched,
        speculative_config=spec_cfg,
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )


def _make_cm(qsl_cpu, qsl_gpu, seq_lens, block_table, main_slot, num_tokens):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    return CommonAttentionMetadata(
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens,
        num_reqs=num_tokens,
        num_actual_tokens=num_tokens,
        max_query_len=1,
        max_seq_len=64,
        block_table_tensor=block_table,
        slot_mapping=main_slot,
    )


def _assert_equal(label, got, expected):
    for field in (
        "slot_mapping",
        "token_to_req",
        "logical_positions",
        "visible_blocks",
        "k_work_metadata",
    ):
        a = getattr(got, field)
        b = getattr(expected, field)
        assert a.shape == b.shape, f"{label}.{field} shape {a.shape} != {b.shape}"
        assert a.dtype == b.dtype, f"{label}.{field} dtype {a.dtype} != {b.dtype}"
        assert torch.equal(a, b), (
            f"{label}.{field} mismatch:\n got={a}\n exp={b}"
        )


def run_case(name, spec):
    import patch_qsa_draft_metadata as patch
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    device = torch.device("musa")
    builder = qc.QSAMetadataBuilder(spec, ["l"], _make_vllm_config(), device)
    ref_builder = qc.QSAMetadataBuilder(spec, ["l"], _make_vllm_config(), device)

    R = 8  # graph/capture padded reqs and tokens (uniform q=1)
    qsl_cpu = torch.arange(R + 1, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(device)
    seq_lens = torch.tensor(
        [15, 17, 20, 21, 25, 28, 31, 35], dtype=torch.int32, device=device
    )
    block_table = (
        torch.arange(R * 4, dtype=torch.int32, device=device).reshape(R, 4) + 1
    )
    main_slot = torch.arange(100, 100 + R, dtype=torch.int64, device=device)

    cm0 = _make_cm(qsl_cpu, qsl_gpu, seq_lens, block_table, main_slot, R)
    md = builder.build(0, cm0, False)
    assert getattr(md, "_qsa_inplace_update_ready", False)
    assert patch._is_uniform_q1(md, R), (
        f"{name}: expected uniform q=1 captured fast path; "
        f"decode_query_len={md.decode_query_len} max_query_len={md.max_query_len}"
    )
    # Warm reference builder Triton kernel outside capture.
    ref_cm0 = _make_cm(qsl_cpu.clone(), qsl_gpu, seq_lens, block_table, main_slot, R)
    _ = ref_builder.build(0, ref_cm0, False)
    torch.musa.synchronize()

    graph = torch.musa.MUSAGraph()
    caught = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.musa.graph(graph):
            builder.update_draft_decode_metadata(md)
        torch.musa.synchronize()
    bad_warnings = [
        str(w.message) for w in caught
        if "c10_retrieve_device_side_assertion_info" in str(w.message)
        or "not permitted" in str(w.message)
    ]
    assert not bad_warnings, f"{name}: capture warnings: {bad_warnings}"
    assert not torch.musa.is_current_stream_capturing(), (
        f"{name}: stream still flagged capturing after capture"
    )
    print(f"PASS {name}: capture clean, warnings={len(caught)}")

    def set_state(active, step):
        if active < R:
            v = torch.tensor(
                list(range(active + 1)) + [active] * (R - active),
                dtype=torch.int32,
                device=device,
            )
            qsl_gpu.copy_(v)
            qsl_cpu.copy_(v.cpu())
            new_seq = torch.tensor(
                [15 + 3 * i + step for i in range(active)]
                + [0] * (R - active),
                dtype=torch.int32,
                device=device,
            )
            seq_lens.copy_(new_seq)
            slots = torch.tensor(
                [200 + step * 10 + i for i in range(active)] + [-1] * (R - active),
                dtype=torch.int64,
                device=device,
            )
            main_slot.copy_(slots)
        else:
            qsl_cpu.copy_(torch.arange(R + 1, dtype=torch.int32))
            qsl_gpu.copy_(qsl_cpu.to(device))
            seq_lens.copy_(
                torch.tensor(
                    [15 + 3 * i + step for i in range(R)], dtype=torch.int32, device=device
                )
            )
            main_slot.copy_(
                torch.tensor(
                    [200 + step * 10 + i for i in range(R)],
                    dtype=torch.int64,
                    device=device,
                )
            )
        torch.musa.synchronize()

    for active in (R, 4, 1):
        for step in (1, 2):
            set_state(active, step)
            graph.replay()
            torch.musa.synchronize()
            ref_cm = _make_cm(
                qsl_cpu.clone(), qsl_gpu, seq_lens, block_table, main_slot, R
            )
            expected = ref_builder.build(0, ref_cm, False)
            _assert_equal(f"{name} active={active} step={step}", md, expected)
        print(f"PASS {name}: graph replay matches fresh build for active={active} (padded={active < R})")

    # Capture another time after eager work to ensure no lingering state.
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        g2 = torch.musa.MUSAGraph()
        with torch.musa.graph(g2):
            builder.update_draft_decode_metadata(md)
        torch.musa.synchronize()
    bad2 = [
        str(w.message) for w in caught2
        if "c10_retrieve_device_side_assertion_info" in str(w.message)
        or "not permitted" in str(w.message)
    ]
    assert not bad2, f"{name}: second capture warnings: {bad2}"
    assert not torch.musa.is_current_stream_capturing()
    print(f"PASS {name}: second capture + sync clean")


def main():
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
    import patch_qsa_draft_metadata as patch
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

    assert patch.install() is True
    circ = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    mla = MLAAttentionSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    run_case("circular", circ)
    run_case("compressed", mla)
    print("ALL TRACK_D2 QSA METADATA GPU2 CAPTURE TESTS PASSED")


if __name__ == "__main__":
    main()
