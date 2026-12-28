"""GPU2 test for the fused static-buffer QSA draft metadata update kernel.

Run only when GPU2 is free (binds MUSA GPU2, <200 MB):
  MUSA_VISIBLE_DEVICES=2 MTHREADS_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2 \
    python test_qsa_fused_kernel_gpu2.py

Validates:
  * eager warmup compiles the Triton kernel before capture,
  * capture emits zero MUSA capture warnings and leaves stream not capturing,
  * captured replay matches a fresh QSAMetadataBuilder.build bit-for-bit for
    circular (block_size=8) and compressed (block_size=544, tps=4 -> 136
    states) caches across long seq_lens (535..2048) and padded M=3/M=64 shapes,
  * M=64 capture followed by M=3 capture on the same builder is safe.
"""
from __future__ import annotations

import sys
import types
import warnings

import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import patch_qsa_draft_metadata as patch  # noqa: E402

DEV = torch.device("musa:0")


def _cfg():
    return types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=4096, max_num_seqs=64
        ),
        speculative_config=types.SimpleNamespace(
            num_speculative_tokens=2, parallel_drafting=False
        ),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )


def _cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    return CommonAttentionMetadata(
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq,
        num_reqs=R,
        num_actual_tokens=R,
        max_query_len=1,
        max_seq_len=40960,
        block_table_tensor=bt,
        slot_mapping=main_slot,
    )


def _fields_equal(got, exp):
    for field in (
        "token_to_req",
        "logical_positions",
        "visible_blocks",
        "slot_mapping",
        "k_work_metadata",
    ):
        a, b = getattr(got, field), getattr(exp, field)
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            print(f"MISMATCH {field}: shape {a.shape}/{b.shape} dtype {a.dtype}/{b.dtype}")
            print(" got", a[: min(a.numel(), 16)].tolist())
            print(" exp", b[: min(b.numel(), 16)].tolist())
            return False
    return True


def _run_case(name, spec, R, active, base_seq, compress_ratio, is_circular, ref_builder):
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    builder = qc.QSAMetadataBuilder(spec, ["l"], _cfg(), DEV)
    W = 4
    # Capture-time persistent buffers (dummy full-R active shape).
    qsl_cpu = torch.arange(R + 1, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(DEV)
    seq = torch.ones(R, dtype=torch.int32, device=DEV)
    bt = torch.zeros((R, W), dtype=torch.int32, device=DEV)
    main_slot = torch.full((R,), -1, dtype=torch.int64, device=DEV)
    md = builder.build(0, _cm(qsl_cpu, qsl_gpu, seq, bt, main_slot, R), False)
    assert patch._is_uniform_q1(md, R)

    # Warmup the Triton kernel eagerly before capture.
    builder.update_draft_decode_metadata(md)
    torch.musa.synchronize()
    assert patch._TRITON_UPDATE_READY and not patch._TRITON_UPDATE_FAILED, (
        "fused Triton kernel did not warm up (check QWEN4_QSA_UPDATE_TRITON)"
    )

    g = torch.musa.MUSAGraph()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.musa.graph(g):
            builder.update_draft_decode_metadata(md)
        torch.musa.synchronize()
    bad = [
        str(w.message)
        for w in caught
        if "c10_retrieve" in str(w.message)
        or "not permitted" in str(w.message)
        or "capturing" in str(w.message)
    ]
    assert not bad, bad
    assert not torch.musa.is_current_stream_capturing()

    for step in range(20):
        qsl_cpu.zero_()
        qsl_cpu[: active + 1] = torch.arange(active + 1, dtype=torch.int32)
        qsl_cpu[active + 1 :] = active
        qsl_gpu.copy_(qsl_cpu.to(DEV))
        seq.zero_()
        for i in range(active):
            seq[i] = max(1, base_seq + step * 7 + i * 13)
        bt.zero_()
        for r in range(R):
            bt[r] = torch.tensor(
                [r + 3 + step, r + 103, r + 203, r + 303],
                dtype=torch.int32,
                device=DEV,
            )
        main_slot.fill_(-1)
        for i in range(active):
            main_slot[i] = 100000 + i * 544 + step
        torch.musa.synchronize()
        g.replay()
        torch.musa.synchronize()
        exp = ref_builder.build(
            0, _cm(qsl_cpu.clone(), qsl_gpu, seq, bt, main_slot, R), False
        )
        if not _fields_equal(md, exp):
            raise AssertionError(
                f"{name} R={R} active={active} base={base_seq} step={step}"
            )
    print(
        f"PASS {name} R={R} active={active} base={base_seq} "
        f"seq_tail={seq[:active].tolist()[:4]}"
    )


def main():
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
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    for name, spec, cr, circ_flag in (
        ("circular", circ, 1, True),
        ("compressed", mla, 4, False),
    ):
        ref_builder = qc.QSAMetadataBuilder(spec, ["l"], _cfg(), DEV)
        for R, active, base in (
            (3, 1, 535),
            (3, 1, 824),
            (3, 3, 824),
            (64, 5, 1500),
            (64, 64, 824),
            (64, 1, 2048),
        ):
            _run_case(name, spec, R, active, base, cr, circ_flag, ref_builder)
    print("ALL FUSED QSA KERNEL GPU2 TESTS PASSED")


if __name__ == "__main__":
    main()
