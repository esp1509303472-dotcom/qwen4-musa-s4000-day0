"""CPU correctness test: in-place QSA draft metadata update == fresh build.

Run:
    source /workspace/musa_env.sh
    python /workspace/qwen4_moe_plugin/track_d_mtp_fast/test_patch_qsa_draft_metadata_cpu.py
"""
from __future__ import annotations

import sys
import types

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec


def _install_cpu_token_to_req_stub():
    """Replace the Triton token->req kernel with an equivalent CPU loop."""

    def cpu_token_to_req_indices(self, buffer):
        num_tokens = int(self.num_actual_tokens)
        qsl = self.query_start_loc_cpu
        num_mapped = int(qsl[-1])
        num_reqs = int(qsl.shape[0] - 1)
        out = buffer
        for t in range(num_tokens):
            if t < num_mapped:
                req = num_reqs - 1
                for r in range(num_reqs):
                    if int(qsl[r]) <= t < int(qsl[r + 1]):
                        req = r
                        break
                out[t] = req
            else:
                out[t] = 0
        return out[:num_tokens]

    CommonAttentionMetadata.token_to_req_indices = cpu_token_to_req_indices


def _make_vllm_config():
    sched = types.SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=16)
    spec_cfg = types.SimpleNamespace(
        num_speculative_tokens=2, parallel_drafting=False
    )
    return types.SimpleNamespace(
        scheduler_config=sched,
        speculative_config=spec_cfg,
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )


def _make_common(
    query_start_loc,
    seq_lens,
    block_table,
    slot_mapping,
    num_reqs_padded,
    num_tokens,
):
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.clone(),
        seq_lens=seq_lens,
        num_reqs=num_reqs_padded,
        num_actual_tokens=num_tokens,
        max_query_len=1,
        max_seq_len=64,
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
    )


def _assert_metadata_equal(label, got, expected):
    for field in (
        "block_table",
        "slot_mapping",
        "seq_lens",
        "query_start_loc",
        "token_to_req",
        "logical_positions",
        "visible_blocks",
        "k_work_metadata",
    ):
        a = getattr(got, field)
        b = getattr(expected, field)
        assert a.shape == b.shape, f"{label}.{field}: shape {a.shape} != {b.shape}"
        assert a.dtype == b.dtype, f"{label}.{field}: dtype {a.dtype} != {b.dtype}"
        assert torch.equal(a, b), (
            f"{label}.{field} mismatch:\n got={a}\n exp={b}"
        )
    for field in (
        "num_actual_tokens",
        "num_decodes",
        "num_decode_tokens",
        "num_prefills",
        "num_prefill_tokens",
        "max_query_len",
        "decode_query_len",
        "max_seq_len",
        "storage_block_size",
        "compress_ratio",
    ):
        a = getattr(got, field)
        b = getattr(expected, field)
        assert a == b, f"{label}.{field}: {a!r} != {b!r}"


def _run_case(name, kv_cache_spec, num_steps=3, num_reqs=6):
    qc = __import__(
        "vllm.models.qwen4_exp.common.qsa_cache", fromlist=["QSAMetadataBuilder"]
    )
    vcfg = _make_vllm_config()
    builder = qc.QSAMetadataBuilder(kv_cache_spec, ["layer0"], vcfg, torch.device("cpu"))
    ref_builder = qc.QSAMetadataBuilder(
        kv_cache_spec, ["layer0"], vcfg, torch.device("cpu")
    )
    assert builder.supports_draft_decode_metadata_update is True

    # Persistent buffers (same layout as speculator draft decode).
    num_reqs_padded = 8
    num_tokens = 8
    query_start_loc = torch.zeros(num_reqs_padded + 1, dtype=torch.int32)
    for i in range(num_reqs_padded + 1):
        query_start_loc[i] = min(i, num_reqs)
    base_lens = [15 + 3 * i for i in range(num_reqs)]
    seq_lens = torch.tensor(
        base_lens + [0] * (num_reqs_padded - num_reqs), dtype=torch.int32
    )
    block_table = (
        torch.arange(num_reqs_padded * 4, dtype=torch.int32).reshape(
            num_reqs_padded, 4
        )
        + 1
    )
    slots = torch.arange(100, 100 + num_tokens, dtype=torch.int64)
    slots[num_reqs:] = -1
    slot_mapping = slots.clone()

    cm = _make_common(
        query_start_loc,
        seq_lens,
        block_table,
        slot_mapping,
        num_reqs_padded,
        num_tokens,
    )
    metadata = builder.build(0, cm, False)
    assert getattr(metadata, "_qsa_inplace_update_ready", False)

    for step in range(step_start := 2, step_start + num_steps):
        # Simulate update_draft_inputs + compute_slot_mappings in place.
        seq_lens[:num_reqs] += 1
        slot_mapping[:num_reqs] = 200 + step * 10 + torch.arange(num_reqs)
        slot_mapping[num_reqs:] = -1
        builder.update_draft_decode_metadata(metadata)
        ref_cm = _make_common(
            query_start_loc,
            seq_lens,
            block_table,
            slot_mapping,
            num_reqs_padded,
            num_tokens,
        )
        expected = ref_builder.build(0, ref_cm, False)
        _assert_metadata_equal(f"{name} step={step}", metadata, expected)
    print(f"PASS {name}: {num_steps} in-place steps match fresh build exactly")


def main():
    _install_cpu_token_to_req_stub()
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d_mtp_fast")
    import patch_qsa_draft_metadata as patch

    assert patch.install() is True
    circ = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=64,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    _run_case("circular(compress_ratio=1)", circ, num_reqs=6)
    _run_case("circular(compress_ratio=1,single-req-padded)", circ, num_reqs=1)
    mla = MLAAttentionSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    _run_case("compressed(compress_ratio=4,k_work)", mla, num_reqs=6)
    _run_case("compressed(compress_ratio=4,k_work,single-req-padded)", mla, num_reqs=1)
    print("ALL QSA METADATA TESTS PASSED")


if __name__ == "__main__":
    main()
