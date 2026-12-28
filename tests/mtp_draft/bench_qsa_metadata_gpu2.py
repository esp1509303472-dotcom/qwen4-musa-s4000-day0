"""GPU2 microbench: eager QSA metadata rebuild vs captured in-place update."""
from __future__ import annotations

import sys
import time
import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import patch_qsa_draft_metadata as patch
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

DEV = torch.device("musa:0")


def make_cfg():
    import types
    return types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=64),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=2, parallel_drafting=False),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        use_v2_model_runner=True,
    )


def make_cm(R=64):
    qsl_cpu = torch.arange(R + 1, dtype=torch.int32)
    qsl_gpu = qsl_cpu.to(DEV)
    seq_lens = torch.randint(32, 2048, (R,), dtype=torch.int32, device=DEV)
    block_table = (torch.randint(0, 200, (R, 16), dtype=torch.int32, device=DEV) + 1)
    main_slot = torch.randint(0, 100000, (R,), dtype=torch.int64, device=DEV)
    cm = CommonAttentionMetadata(
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens,
        num_reqs=R,
        num_actual_tokens=R,
        max_query_len=1,
        max_seq_len=2048,
        block_table_tensor=block_table,
        slot_mapping=main_slot,
    )
    return cm, qsl_gpu, seq_lens, main_slot


def time_events(fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) / iters


def time_wall(fn, warmup=5, iters=100):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def run(name, spec):
    from vllm.models.qwen4_exp.common import qsa_cache as qc
    builder = qc.QSAMetadataBuilder(spec, ["l"], make_cfg(), DEV)
    ref = qc.QSAMetadataBuilder(spec, ["l"], make_cfg(), DEV)
    cm, qsl, seq, slots = make_cm()
    md = builder.build(0, cm, False)
    _ = ref.build(0, cm, False)
    torch.musa.synchronize()

    build_ms_gpu = time_events(lambda: builder.build(0, cm, False))
    build_ms_wall = time_wall(lambda: builder.build(0, cm, False))
    upd_ms_gpu = time_events(lambda: builder.update_draft_decode_metadata(md))
    upd_ms_wall = time_wall(lambda: builder.update_draft_decode_metadata(md))

    # Capture update-only graph and measure replay latency (inclusive of launch/sync)
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        builder.update_draft_decode_metadata(md)
    torch.musa.synchronize()
    replay_ms = time_events(lambda: g.replay(), warmup=5, iters=50)
    print(
        f"{name}: build gpu={build_ms_gpu:.3f} ms wall={build_ms_wall:.3f} ms | "
        f"update eager gpu={upd_ms_gpu:.3f} ms wall={upd_ms_wall:.3f} ms | "
        f"update graph replay={replay_ms:.3f} ms"
    )


if __name__ == "__main__":
    assert patch.install() is True
    circ = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.bfloat16)
    mla = MLAAttentionSpec(block_size=32, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, tokens_per_state=4)
    run("circular", circ)
    run("compressed", mla)
