"""Tiny GPU3 functional test: MUSA topk_softmax(topk=2/3) + S4000 gemv.

Only run on GPU3 with <50MB extra memory; does not touch vLLM service ports.
"""
from __future__ import annotations

import torch


def test_topk_softmax():
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        vllm_topk_softmax,
    )

    torch.manual_seed(0)
    device = torch.device("musa")
    logits_cpu = torch.randn(64, 256)
    for k in (2, 3):
        logits = logits_cpu.to(device)
        topk_weights = torch.empty(64, k, dtype=torch.float32, device=device)
        topk_ids = torch.empty(64, k, dtype=torch.int32, device=device)
        token_expert = torch.empty(64, k, dtype=torch.int32, device=device)
        w, ids = vllm_topk_softmax(
            topk_weights, topk_ids, token_expert, logits, renormalize=True
        )
        w_cpu = w.cpu()
        ids_cpu = ids.cpu().long()
        ref_vals, ref_ids = torch.topk(logits_cpu, k=k, dim=-1)
        ref_w = torch.softmax(ref_vals, dim=-1)
        # ids order may be arbitrary; compare as sorted sets and matching weights
        for r in range(64):
            got = {int(ids_cpu[r, j]): float(w_cpu[r, j]) for j in range(k)}
            exp = {int(ref_ids[r, j]): float(ref_w[r, j]) for j in range(k)}
            assert set(got) == set(exp), (k, r, got, exp)
            for eid, ew in exp.items():
                assert abs(got[eid] - ew) < 2e-4, (k, r, got, exp)
        print(f"PASS topk_softmax topk={k} (MUSA, matches CPU reference)")


def test_s4000_gemv_small():
    from S4000_ops import fused_moe_gemv
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    torch.manual_seed(1)
    device = torch.device("musa")
    E, M, K, N, topk = 4, 64, 128, 256, 2
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(E, N, K, dtype=torch.bfloat16, device=device) * 0.05
    w2 = torch.randn(E, K, N // 2, dtype=torch.bfloat16, device=device) * 0.05
    topk_weights = torch.full((M, topk), 0.5, dtype=torch.float32, device=device)
    topk_ids = torch.stack(
        [
            torch.arange(M, device=device, dtype=torch.int32) % E,
            (torch.arange(M, device=device, dtype=torch.int32) + 1) % E,
        ],
        dim=1,
    )
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, 32, E, None
    )
    c2 = torch.empty(M * topk, N // 2, dtype=torch.bfloat16, device=device)
    c3 = torch.empty(M, topk, K, dtype=torch.bfloat16, device=device)
    fused_moe_gemv(
        hidden, w1, c2, None, None, topk_weights, topk_ids,
        sorted_ids, expert_ids, num_post, False, topk, False, True, None,
    )
    fused_moe_gemv(
        c2, w2, c3, None, None, topk_weights, topk_ids,
        sorted_ids, expert_ids, num_post, True, 1, False, False, None,
    )
    out = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
    from vllm import _custom_ops as ops

    ops.moe_sum(c3, out)
    # Reference: route by topk ids, fused gate/up -> silu_mul -> down, weighted sum.
    ref = torch.zeros(M, K, dtype=torch.float32)
    hidden_f = hidden.float().cpu()
    w1_f = w1.float().cpu()
    w2_f = w2.float().cpu()
    ids_cpu = topk_ids.cpu().long()
    wts_cpu = topk_weights.cpu()
    for m in range(M):
        acc = torch.zeros(K)
        for j in range(topk):
            e = int(ids_cpu[m, j])
            gate_up = hidden_f[m] @ w1_f[e].t()
            gate, up = gate_up[: N // 2], gate_up[N // 2 :]
            act = torch.nn.functional.silu(gate) * up
            down = act @ w2_f[e].t()
            acc += wts_cpu[m, j] * down
        ref[m] = acc
    max_diff = (out.float().cpu() - ref).abs().max().item()
    rel = ((out.float().cpu() - ref).abs().max() / ref.abs().max()).item()
    print(f"PASS S4000 gemv small BF16 M={M} topk={topk} max_diff={max_diff:.5f} rel={rel:.5f}")
    assert rel < 0.03, (max_diff, rel)



def test_patch_run_draft_gemv():
    import sys

    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d_mtp_fast")
    import patch_mtp_draft_topk as patch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm import _custom_ops as ops

    torch.manual_seed(2)
    device = torch.device("musa")
    assert patch._patch_triton_experts_gemv() is True
    E, M, K, N, topk = 4, 64, 128, 256, 2
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(E, N, K, dtype=torch.bfloat16, device=device) * 0.05
    w2 = torch.randn(E, K, N // 2, dtype=torch.bfloat16, device=device) * 0.05
    topk_weights = torch.full((M, topk), 0.5, dtype=torch.float32, device=device)
    topk_ids = torch.stack(
        [
            torch.arange(M, device=device, dtype=torch.int32) % E,
            (torch.arange(M, device=device, dtype=torch.int32) + 1) % E,
        ],
        dim=1,
    )
    output = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
    workspace13 = torch.empty(M * topk * (N // 2), dtype=torch.bfloat16, device=device)
    workspace2 = torch.empty(M * topk * max(N, K), dtype=torch.bfloat16, device=device)

    class FakeExperts:
        def moe_problem_size(self, a1, w1_, w2_, topk_ids_):
            return E, M, N, K, topk

        def adjust_N_for_activation(self, n, activation):
            return n // 2

        def moe_sum(self, inp, out, topk_ids_=None, expert_map_=None):
            ops.moe_sum(inp, out)

    patch._run_draft_gemv(
        FakeExperts(), output, hidden, w1, w2, topk_weights, topk_ids,
        MoEActivation.SILU, E, None, workspace13, workspace2, False,
    )
    ref = torch.zeros(M, K, dtype=torch.float32)
    hidden_f = hidden.float().cpu()
    w1_f = w1.float().cpu()
    w2_f = w2.float().cpu()
    ids_cpu = topk_ids.cpu().long()
    for m in range(M):
        acc = torch.zeros(K)
        for j in range(topk):
            e = int(ids_cpu[m, j])
            gate_up = hidden_f[m] @ w1_f[e].t()
            act = torch.nn.functional.silu(gate_up[: N // 2]) * gate_up[N // 2 :]
            acc += 0.5 * (act @ w2_f[e].t())
        ref[m] = acc
    rel = ((output.float().cpu() - ref).abs().max() / ref.abs().max()).item()
    print(f"PASS patch_mtp_draft_topk._run_draft_gemv BF16 M={M} topk={topk} rel={rel:.5f}")
    assert rel < 0.03, rel

if __name__ == "__main__":
    print("device:", torch.device("musa"))
    test_topk_softmax()
    test_s4000_gemv_small()
    test_patch_run_draft_gemv()
    print("ALL GPU3 MICROTESTS PASSED")
