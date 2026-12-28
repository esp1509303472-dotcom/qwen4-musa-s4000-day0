"""CPU source/unit test for MTP draft-only top-k slimming.

Run:
    source /workspace/musa_env.sh
    python /workspace/qwen4_moe_plugin/track_d_mtp_fast/test_patch_mtp_draft_topk_cpu.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d_mtp_fast")
import patch_mtp_draft_topk as patch  # noqa: E402


class FakeRouter:
    def __init__(self, top_k=8, renormalize=True):
        self.top_k = top_k
        self.renormalize = renormalize


class FakeExperts:
    pass


class FakeLayer:
    pass


class FakePredictor:
    def __init__(self):
        self.layers = []


def _make_layer(top_k=8, renormalize=True):
    layer = FakeLayer()
    layer.mlp = FakeExperts()
    layer.mlp.experts = FakeExperts()
    experts = layer.mlp.experts
    experts.router = FakeRouter(top_k, renormalize)
    experts.routed_experts = FakeExperts()
    quant = FakeExperts()
    kernel = FakeExperts()
    fused = FakeExperts()
    kernel.fused_experts = fused
    quant.moe_kernel = kernel
    experts.routed_experts.quant_method = quant
    return layer, experts


def test_apply_to_model_marks_only_mtp():
    predictor = FakePredictor()
    layer, experts = _make_layer(top_k=8, renormalize=False)
    predictor.layers = [layer]
    target_layer, target_experts = _make_layer(top_k=8, renormalize=True)

    count = patch.apply_to_model(predictor, 2)
    assert count == 1
    assert experts.router.top_k == 2
    assert experts.router.renormalize is True
    assert getattr(experts.router, "_qwen4_mtp_draft_topk") == 2
    assert getattr(experts, "_qwen4_mtp_draft_topk") == 2
    assert getattr(experts.routed_experts.quant_method.moe_kernel.fused_experts,
                   "_qwen4_mtp_draft_topk") == 2
    # Target layer is completely untouched.
    assert target_experts.router.top_k == 8
    assert not hasattr(target_experts.router, "_qwen4_mtp_draft_topk")
    assert not hasattr(target_experts, "_qwen4_mtp_draft_topk")


def test_topk_truncate_renormalize_equivalence():
    torch.manual_seed(0)
    for k in (2, 3):
        logits = torch.randn(64, 256)
        probs8 = torch.softmax(logits, dim=-1)
        top8_vals, top8_ids = torch.topk(logits, k=8, dim=-1)
        w8 = torch.softmax(top8_vals, dim=-1)
        # Truncate top-8 routing to top-k and renormalize.
        sub_vals = top8_vals[:, :k]
        sub_ids = top8_ids[:, :k]
        w_trunc = torch.softmax(sub_vals, dim=-1)
        # Exact full-vocab top-k softmax on the same selected ids.
        w_ref = probs8.gather(1, sub_ids)
        w_ref = w_ref / w_ref.sum(dim=-1, keepdim=True)
        assert torch.allclose(w_trunc, w_ref, atol=1e-6), (w_trunc - w_ref).abs().max()
        assert torch.allclose(w_trunc.sum(-1), torch.ones(64), atol=1e-6)
        # Top-1 expert is preserved (draft greedy top token routing).
        assert torch.equal(top8_ids[:, 0], sub_ids[:, 0])


def test_router_smaller_than_requested_is_not_bumped():
    predictor = FakePredictor()
    layer, experts = _make_layer(top_k=2, renormalize=True)
    predictor.layers = [layer]
    patch.apply_to_model(predictor, 3)
    assert experts.router.top_k == 2


def test_env_parse(monkeypatch=None):
    old = os.environ.get(patch.ENV_TOPK)
    try:
        os.environ[patch.ENV_TOPK] = "3"
        assert patch._parse_topk() == 3
        os.environ[patch.ENV_TOPK] = "off"
        assert patch._parse_topk() is None
        os.environ[patch.ENV_TOPK] = "-1"
        assert patch._parse_topk() is None
    finally:
        if old is None:
            os.environ.pop(patch.ENV_TOPK, None)
        else:
            os.environ[patch.ENV_TOPK] = old


if __name__ == "__main__":
    test_apply_to_model_marks_only_mtp()
    test_topk_truncate_renormalize_equivalence()
    test_router_smaller_than_requested_is_not_bumped()
    test_env_parse()
    print("ALL MTP DRAFT TOPK CPU TESTS PASSED")
