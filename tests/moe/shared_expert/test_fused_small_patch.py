"""GPU2 tests for shared-expert fused gate+shared-expert patch (real TP4 shard weights)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch

TRACK = os.path.dirname(os.path.abspath(__file__))
if TRACK not in sys.path:
    sys.path.insert(0, TRACK)

import fused_small_expert_patch as patch
from layer_weights import LayerNonRoutedWeights, H, E, I_LOCAL

torch.musa.set_device(0)


class _FakeLinear:
    def __init__(self, weight):
        self.weight = weight
        self.bias = None


class _FakeSharedExpert:
    def __init__(self, gu_w, down_w, sg_w):
        self.gate_up_proj = _FakeLinear(gu_w)
        self.down_proj = _FakeLinear(down_w)
        self.expert_gate = _FakeLinear(sg_w)


class _FakeSharedWrapper:
    def __init__(self, layer):
        self._layer = layer


class _FakeRouter:
    def __init__(self):
        self.calls = []

    def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, input_ids=None):
        self.calls.append(router_logits.clone())
        vals, ids = torch.topk(torch.softmax(router_logits.float(), dim=-1), 8, dim=-1)
        return vals.to(torch.float32), ids.to(torch.int32)


class _FakeRouted:
    def __init__(self, w):
        self.w = w
        self.calls = 0

    def forward_modular(self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        assert shared_experts is None and shared_experts_input is None
        self.calls += 1
        return torch.nn.functional.linear(x, self.w)


class _FakeRunner:
    def __init__(self, lw, rw, layer_name="model.language_model.layers.0.mlp"):
        self.layer_name = layer_name
        self.gate = _FakeLinear(lw.gate)
        self.shared_expert_gate = None
        self._fse_fuse_gate = False
        self.routed_input_transform = None
        self.routed_output_transform = None
        self.routed_scaling_factor = 1.0
        self._shared_experts = _FakeSharedWrapper(
            _FakeSharedExpert(lw.gu, lw.down, lw.shared_gate)
        )
        self._quant_method = SimpleNamespace(
            is_monolithic=False,
            has_unpadded_output=False,
            mk_can_overlap_shared_experts=False,
            topk_indices_dtype=torch.int32,
        )
        self.moe_config = SimpleNamespace(
            is_sequence_parallel=False,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            hidden_dim=H,
            skip_final_all_reduce=False,
        )
        self.routed_experts = _FakeRouted(rw)
        self.router = _FakeRouter()
        self._fused_output_is_reduced = False
        self.reduce_calls = 0
        self.zero_calls = 0

    @property
    def do_naive_dispatch_combine(self):
        return False

    def _maybe_reduce_final_output(self, states, trunc_size=None, output_is_reduced=None):
        self.reduce_calls += 1
        return states

    def _maybe_add_zero_expert_output(self, result):
        self.zero_calls += 1
        return result


def cos64(a, b):
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


def baseline_forward(runner, x):
    lw_gate = runner.gate.weight
    sh = runner._shared_experts._layer
    w_gu = sh.gate_up_proj.weight
    w_down = sh.down_proj.weight
    w_sg = sh.expert_gate.weight
    r_logits = torch.nn.functional.linear(x, lw_gate)
    gu = torch.nn.functional.linear(x, w_gu)
    g, u = gu[:, :I_LOCAL], gu[:, I_LOCAL:]
    act = torch.nn.functional.silu(g) * u
    gate = torch.nn.functional.linear(x, w_sg)  # [M,1]
    down = torch.nn.functional.linear(act, w_down)
    shared = torch.sigmoid(gate) * down
    topk_weights, topk_ids = runner.router.select_experts(
        hidden_states=x,
        router_logits=r_logits,
        topk_indices_dtype=torch.int32,
        input_ids=None,
    )
    routed = runner.routed_experts.forward_modular(
        x=x,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    )
    return routed + shared, r_logits, topk_ids


def main():
    print("env before install:", os.environ.get(patch.ENV_ENABLE))
    assert patch.install() is False or os.environ.get(patch.ENV_ENABLE) in ("1", "true", "yes", "on")
    os.environ[patch.ENV_ENABLE] = "1"
    assert patch.install() is True
    assert patch.install() is True  # idempotent
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    assert getattr(MoERunner.forward, "_qwen4_track_i_fused_small", False)
    assert getattr(MoERunner.__init__, "_qwen4_track_i_init", False)
    print("install ok; custom op:", hasattr(torch.ops.vllm, "qwen4_track_i_moe_fused_small"))

    lw = LayerNonRoutedWeights(rank=0, device="musa")
    # Read-only weight check
    src_before = [t.clone() for t in (lw.gate, lw.gu, lw.down, lw.shared_gate)]
    ptrs_before = [t.data_ptr() for t in (lw.gate, lw.gu, lw.down, lw.shared_gate)]
    gen = torch.Generator(device="cpu").manual_seed(42)
    routed_w = (torch.randn(H, H, generator=gen) * 0.01).to(torch.bfloat16).musa().contiguous()

    patch.clear_caches()
    patch._STATS["fast"] = 0
    patch._STATS["fallback"] = 0
    patch._STATS["reasons"].clear()

    for M in (64, 192):
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).musa().contiguous()
        runner = _FakeRunner(lw, routed_w)
        name = patch.register_runner_for_test(runner)
        out_ref, r_ref, ids_ref = baseline_forward(runner, x)
        runner.router.calls.clear()
        runner.routed_experts.calls = 0
        # direct patched forward through custom op path
        out_fused = patch._patched_forward(runner, x, x)
        torch.musa.synchronize()
        assert isinstance(out_fused, torch.Tensor) and out_fused.shape == (M, H)
        assert runner.reduce_calls == 1, runner.reduce_calls
        assert runner.zero_calls == 1
        assert runner.routed_experts.calls == 1
        assert len(runner.router.calls) == 1
        # router logits must be bit identical to baseline gate F.linear
        assert torch.equal(runner.router.calls[0], r_ref), "router logits differ"
        bit_eq = torch.equal(out_fused, out_ref)
        max_abs = (out_fused.float() - out_ref.float()).abs().max().item()
        c = cos64(out_fused, out_ref)
        print(f"M={M}: fast_out bit_equal={bit_eq} max_abs={max_abs:.3e} cos64={c:.12f} stats={patch.debug_stats()}")
        assert bit_eq or c > 0.999999
        # weights untouched
        for a, b, p in zip(src_before, (lw.gate, lw.gu, lw.down, lw.shared_gate), ptrs_before):
            assert torch.equal(a, b) and p == b.data_ptr()

    # cache per device reused
    stats = patch.debug_stats()
    assert stats["fast"] == 2 and stats["fallback"] == 0, stats
    assert stats["weight_cache"] >= 1
    print("cache stats ok:", stats)

    # Unsupported dtype dynamic fallback -> original impl called inside op
    x16 = torch.randn(8, H, device="musa").to(torch.float16)
    runner_fb = _FakeRunner(lw, routed_w, layer_name="fallback.layer")
    patch.register_runner_for_test(runner_fb)
    fallback_called = {"n": 0}

    def fake_orig_impl(self, hidden_states, router_logits, shared_experts_input, input_ids=None):
        fallback_called["n"] += 1
        return torch.zeros_like(hidden_states), torch.ones_like(hidden_states)

    old_orig_impl = patch._ORIGINAL_FORWARD_IMPL
    patch._ORIGINAL_FORWARD_IMPL = fake_orig_impl
    try:
        out_fb = patch._patched_forward(runner_fb, x16, x16)
        torch.musa.synchronize()
        assert fallback_called["n"] == 1
        assert torch.equal(out_fb, torch.ones_like(x16))
    finally:
        patch._ORIGINAL_FORWARD_IMPL = old_orig_impl
    print("dynamic dtype fallback ok; stats:", patch.debug_stats())

    # Static unsupported shape (fp16 weight) -> wrapper falls back to original forward
    runner_bad = _FakeRunner(lw, routed_w, layer_name="bad.dtype.layer")
    runner_bad.gate.weight = runner_bad.gate.weight.to(torch.float16)
    patch.register_runner_for_test(runner_bad)
    orig_calls = {"n": 0}
    old_orig = patch._ORIGINAL_FORWARD

    def fake_orig_fwd(self, hidden_states, router_logits, input_ids=None, shared_experts_input=None):
        orig_calls["n"] += 1
        return torch.full_like(hidden_states, 3.0)

    patch._ORIGINAL_FORWARD = fake_orig_fwd
    try:
        xb = torch.zeros(4, H, dtype=torch.bfloat16, device="musa")
        out_bad = patch._patched_forward(runner_bad, xb, xb)
        assert orig_calls["n"] == 1
        assert torch.equal(out_bad, torch.full_like(xb, 3.0))
    finally:
        patch._ORIGINAL_FORWARD = old_orig
    print("static unsupported-weight fallback ok")

    # MUSA graph capture + 50 replay, 0 diff vs eager fused output
    M = 192
    xg = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).musa().contiguous()
    runner_g = _FakeRunner(lw, routed_w, layer_name="graph.layer")
    gname = patch.register_runner_for_test(runner_g)
    # prewarm caches outside capture
    eager_out = patch._patched_forward(runner_g, xg, xg).clone()
    torch.musa.synchronize()
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    runner_g.router.calls.clear()
    with torch.musa.stream(s):
        with torch.musa.graph(g):
            graph_out = torch.ops.vllm.qwen4_track_i_moe_fused_small(
                xg, xg, None, gname
            )
    torch.musa.current_stream().wait_stream(s)
    torch.musa.synchronize()
    max_diff = 0.0
    for i in range(50):
        g.replay()
        torch.musa.synchronize()
        eq = torch.equal(graph_out, eager_out)
        d = (graph_out.float() - eager_out.float()).abs().max().item()
        max_diff = max(max_diff, d)
        if not eq:
            raise AssertionError(f"graph replay {i} differs max={d} cos={cos64(graph_out, eager_out)}")
    print(f"graph capture + 50 replay: bit-exact, max_diff={max_diff:.3e}")
    # also compare graph output to baseline reference
    ref_g, _, _ = baseline_forward(runner_g, xg)
    print("graph output vs baseline: bit_equal=", torch.equal(graph_out, ref_g),
          "max_abs=", (graph_out.float() - ref_g.float()).abs().max().item(),
          "cos64=", cos64(graph_out, ref_g))

    patch.clear_caches()
    print("ALL PATCH TESTS PASSED")


if __name__ == "__main__":
    main()
