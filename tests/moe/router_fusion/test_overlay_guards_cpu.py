"""CPU-only guard/eligibility tests for router fusion overlay (no vllm import)."""
from __future__ import annotations

import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

os.environ.pop("QWEN4_TRACK_W_ROUTER_FUSION", None)
import fused_router_patch as overlay


class FusedTopKRouter:
    def __init__(self, top_k=8, global_num_experts=256, scoring_func="softmax", renormalize=True):
        self.top_k = top_k
        self.global_num_experts = global_num_experts
        self.scoring_func = scoring_func
        self.renormalize = renormalize
        self.eplb_state = None
        self.capture_fn = None
        self._routing_replay_out = None
        self.bias_vl = None


def _expect(router, dtype, expected_ok, reason_prefix=None):
    ok, info = overlay._router_eligible(router, dtype, 256)
    assert ok is expected_ok, (ok, info, expected_ok)
    if expected_ok:
        assert info == (int(router.top_k), bool(router.renormalize)), info
    elif reason_prefix:
        assert str(info).startswith(reason_prefix), (info, reason_prefix)
    return info


def main():
    r = FusedTopKRouter()
    assert overlay.install() is False  # env off
    _expect(r, torch.int32, True)
    _expect(r, None, True)
    _expect(FusedTopKRouter(renormalize=False), torch.int32, True)
    for k in (1, 3, 8):
        _expect(FusedTopKRouter(top_k=k), torch.int32, True)
    _expect(FusedTopKRouter(top_k=9), torch.int32, False, "top_k_")
    _expect(FusedTopKRouter(scoring_func="sigmoid"), torch.int32, False, "scoring_func")
    _expect(FusedTopKRouter(), torch.int64, False, "indices_dtype")
    _expect(FusedTopKRouter(global_num_experts=128), torch.int32, False, "experts")
    bad = FusedTopKRouter(); bad.eplb_state = object()
    _expect(bad, torch.int32, False, "eplb")
    bad = FusedTopKRouter(); bad.capture_fn = lambda x: None
    _expect(bad, torch.int32, False, "capture_fn")
    bad = FusedTopKRouter(); bad._routing_replay_out = torch.empty(1)
    _expect(bad, torch.int32, False, "routing_replay")
    bad = FusedTopKRouter(); bad.bias_vl = torch.zeros(256)
    _expect(bad, torch.int32, False, "bias_vl")
    bad = FusedTopKRouter(); bad.custom_routing_function = lambda *a: None
    _expect(bad, torch.int32, False, "custom_routing")
    bad = FusedTopKRouter(); bad.e_score_correction_bias = torch.zeros(256)
    _expect(bad, torch.int32, False, "routing_bias")
    bad = FusedTopKRouter(); bad.renormalize = None
    _expect(bad, torch.int32, False, "renormalize")
    class GroupedTopKRouter(FusedTopKRouter):
        pass
    # subclass name still includes FusedTopKRouter in MRO; matches design
    _expect(GroupedTopKRouter(), torch.int32, True)
    class OtherRouter:
        top_k = 8; global_num_experts = 256; scoring_func = "softmax"; renormalize = True
    _expect(OtherRouter(), torch.int32, False, "router_type")
    st = overlay._get_scratch("cpu", 7, 256, 128, 2048, 8)
    assert st.router.shape == (7, 256) and st.router.dtype == torch.bfloat16
    assert st.act.shape == (7, 128) and st.act.dtype == torch.bfloat16
    assert st.gate.shape == (7,) and st.gate.dtype == torch.bfloat16
    assert st.topk_weights.shape == (7, 8) and st.topk_weights.dtype == torch.float32
    assert st.topk_ids.shape == (7, 8) and st.topk_ids.dtype == torch.int32
    assert overlay._get_scratch("cpu", 7, 256, 128, 2048, 8) is st
    overlay.clear_caches()
    assert overlay._get_scratch("cpu", 7, 256, 128, 2048, 8) is not st
    print("ALL TRACK W OVERLAY GUARD CPU TESTS PASSED")


if __name__ == "__main__":
    main()
