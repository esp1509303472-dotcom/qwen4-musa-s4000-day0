"""GPU2 microbench: QSA short-KV shared-KV kernel with Q_LEN=1 (draft decode).

Calls QSA short-KV's Triton kernels directly (track_b guard currently rejects
q_len=1) to measure feasibility/benefit for draft decode q=1 M=64.
Uses tiny 2-block KV cache (<2MB).
"""
from __future__ import annotations

import sys
import torch
from vllm.triton_utils import triton

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_b_fast_qsa")
import qsa_shared_kv as skv

DEV = torch.device("musa:0")
PAGE = 544
HD = 256
HQ = 4
BLOCK_N = 32
SPLITS = 8


def make_kv_compact(num_blocks=2):
    storage = torch.randn(num_blocks, 1, PAGE, 2 * HD, dtype=torch.bfloat16, device=DEV) * 0.05
    kv = storage.transpose(1, 2)  # [blocks, PAGE, 1, 2*HD]
    k, v = kv.split(HD, dim=-1)
    return k, v


def run_kernel(q, k, v, block_table, logical_pos, gate, out, q_len, num_splits=SPLITS):
    num_rows, num_q_heads, head_dim = q.shape
    num_reqs = num_rows // q_len
    block_m = triton.next_power_of_2(q_len * num_q_heads)
    if block_m < 16:
        block_m = 16
    partial_out = torch.empty((num_splits, num_rows, num_q_heads, head_dim), dtype=torch.float32, device=DEV)
    partial_lse = torch.empty((num_splits, num_rows, num_q_heads), dtype=torch.float32, device=DEV)
    skv._qsa_shared_kv_splitk_kernel[(num_reqs * num_splits,)](
        q, k, v, block_table, logical_pos, partial_out, partial_lse, out, gate,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        block_table.stride(0),
        out.stride(0), out.stride(1),
        gate.stride(0), gate.stride(1),
        num_rows, k.shape[0], block_table.shape[1], head_dim ** -0.5,
        Q_LEN=q_len, NUM_Q_HEADS=num_q_heads, HEAD_DIM=head_dim,
        PAGE_SIZE=PAGE, BLOCK_M=block_m, BLOCK_N=BLOCK_N,
        NUM_SPLITS=num_splits, num_warps=2, num_stages=2, en_wmma=True,
    )
    skv._qsa_shared_kv_merge_kernel[(num_rows,)](
        partial_out, partial_lse, gate, out,
        out.stride(0), out.stride(1), gate.stride(0), gate.stride(1),
        num_rows, NUM_Q_HEADS=num_q_heads, HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=4, num_stages=1,
    )
    return out


def bench(fn, warmup=5, iters=50):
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


def main():
    torch.manual_seed(0)
    k, v = make_kv_compact()
    # Correctness check q_len=1, small seq=128, varying positions
    M = 32
    q = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
    gate = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
    out = torch.empty_like(q)
    bt = torch.ones((M, 2), dtype=torch.int32, device=DEV)
    lobes = torch.full((M,), 127, dtype=torch.int64, device=DEV)
    run_kernel(q, k, v, bt, lobes, gate, out, q_len=1)
    torch.musa.synchronize()
    # Dense reference for request 0 (all logical_pos=127)
    kk = k[1, :128, 0, :].float()  # [128, 256]
    vv = v[1, :128, 0, :].float()
    q0 = q[0].float()  # [4,256]
    scores = (q0 @ kk.t()) * (HD ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    ref = (probs @ vv) * torch.sigmoid(gate[0].float())
    got = out[0].float()
    rel = (got - ref).norm() / (ref.norm() + 1e-12)
    print(f"q1 correctness M={M} seq=128: max_abs={(got-ref).abs().max().item():.5f} rel_l2={rel.item():.5f}")
    assert rel < 0.05

    # Timing: q_len=1 with M=3 and M=64 (draft decode graph shapes), seq=1024
    for M, pos in ((3, 1023), (64, 1023), (64, 511)):
        q = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
        gate = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
        out = torch.empty_like(q)
        bt = torch.ones((M, 2), dtype=torch.int32, device=DEV)
        lobes = torch.full((M,), pos, dtype=torch.int64, device=DEV)
        ms = bench(lambda: run_kernel(q, k, v, bt, lobes, gate, out, q_len=1))
        print(f"TrackB q_len=1 M={M} seq={pos+1}: {ms:.3f} ms")

    # Compare q_len=3 M=192 (draft prefill) at seq=1024
    M = 192
    q = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
    gate = torch.randn(M, HQ, HD, dtype=torch.bfloat16, device=DEV) * 0.1
    out = torch.empty_like(q)
    bt = torch.ones((M // 3, 2), dtype=torch.int32, device=DEV)
    lobes = torch.full((M,), 1023, dtype=torch.int64, device=DEV)
    ms = bench(lambda: run_kernel(q, k, v, bt, lobes, gate, out, q_len=3))
    print(f"TrackB q_len=3 M=192 seq=1024: {ms:.3f} ms")
    print("Q1 TRACKB BENCH PASSED")


if __name__ == "__main__":
    main()
