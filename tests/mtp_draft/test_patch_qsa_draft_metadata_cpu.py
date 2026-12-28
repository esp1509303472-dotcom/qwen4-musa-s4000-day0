"""CPU correctness test for track_d2 capture-safe QSA draft metadata update.

Compares in-place updated metadata against a fresh QSAMetadataBuilder.build
for circular (compress_ratio=1) and compressed (compress_ratio=4 + k_work)
caches, across full and padded FULL-graph replay shapes.
"""
from __future__ import annotations

import sys
import types

import torch


def _install_cpu_token_to_req_stub():
    def cpu_token_to_req_indices(self, buffer):
        num_tokens = int(self.num_actual_tokens)
        qsl = self.query_start_loc_cpu
        num_mapped = int(qsl[-1])
        num_reqs = int(qsl.shape[0] - 1)
        out = buffer
        for t in range(num_tokens):
            if t < num_mapped:
                req = min(t, num_reqs - 1)
                for r in range(num_reqs):
                    if int(qsl[r]) <= t < int(qsl[r + 1]):
                        req = r
                        break
                out[t] = req
            else:
                out[t] = 0
        return out[:num_tokens]

    from vllm.v1.attention.backend import CommonAttentionMetadata

    CommonAttentionMetadata.token_to_req_indices = cpu_token_to_req_indices


def _make_vllm_config(max_tokens=64, max_reqs=16):
    sched = types.SimpleNamespace(
        max_num_batched_tokens=max_tokens, max_num_seqs=max_reqs
    )
    spec_cfg = types.SimpleNamespace(
        num_speculative_tokens=2, parallel_drafting=False
    )
    return types.SimpleNamespace(
        scheduler_config=sched,
        speculative_config=spec_cfg,
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )


def _make_common(qsl, seq_lens, block_table, slot_mapping, num_reqs_padded, num_tokens):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=seq_lens,
        num_reqs=num_reqs_padded,
        num_actual_tokens=num_tokens,
        max_query_len=1,
        max_seq_len=64,
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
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
        assert torch.equal(a, b), f"{label}.{field} mismatch:\n got={a}\n exp={b}"


def _run_case(name, kv_cache_spec, padded=False, num_steps=3):
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    if sys.path[0] != "/workspace/qwen4_moe_plugin/track_d2_mtp_debug":
        sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
    import patch_qsa_draft_metadata as patch

    assert patch.install() is True
    vcfg = _make_vllm_config(max_tokens=32, max_reqs=16)
    builder = qc.QSAMetadataBuilder(kv_cache_spec, ["layer0"], vcfg, torch.device("cpu"))
    ref_builder = qc.QSAMetadataBuilder(
        kv_cache_spec, ["layer0"], vcfg, torch.device("cpu")
    )
    assert builder.supports_draft_decode_metadata_update is True

    num_padded = 8
    num_tokens = 8
    qsl = torch.zeros(num_padded + 1, dtype=torch.int32)
    for i in range(num_padded + 1):
        qsl[i] = i
    base = [15, 17, 20, 21, 25, 28, 31, 35]
    seq_lens = torch.tensor(base, dtype=torch.int32)
    block_table = (
        torch.arange(num_padded * 4, dtype=torch.int32).reshape(num_padded, 4) + 1
    )
    main_slot = torch.arange(100, 100 + num_tokens, dtype=torch.int64)
    cm = _make_common(qsl, seq_lens, block_table, main_slot, num_padded, num_tokens)
    md = builder.build(0, cm, False)
    assert getattr(md, "_qsa_inplace_update_ready", False)

    active = 4 if padded else num_padded
    for step in range(num_steps):
        # Simulate draft step: q=1 positions advance; seq_lens +1 for active
        # requests; trailing padded requests keep seq_lens=0 and query_len=0.
        if padded:
            qsl[: active + 1] = torch.arange(active + 1, dtype=torch.int32)
            qsl[active + 1 :] = active
        seq_lens[:active] += 1
        if padded:
            seq_lens[active:] = 0
        main_slot[:active] = 200 + step * 10 + torch.arange(active)
        main_slot[active:] = -1

        builder.update_draft_decode_metadata(md)
        ref_cm = _make_common(
            qsl, seq_lens, block_table, main_slot, num_padded, num_tokens
        )
        expected = ref_builder.build(0, ref_cm, False)
        _assert_equal(f"{name} step={step}", md, expected)
    print(f"PASS {name} padded={padded}: {num_steps} in-place steps match fresh build")


def main():
    _install_cpu_token_to_req_stub()
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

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
    _run_case("circular", circ, padded=False)
    _run_case("circular", circ, padded=True)
    _run_case("compressed", mla, padded=False)
    _run_case("compressed", mla, padded=True)
    print("ALL TRACK_D2 QSA METADATA CPU TESTS PASSED")


if __name__ == "__main__":
    main()
