"""GPU validation + benchmark for router fusion router fusion (run LATER on a free GPU).

DO NOT run during router fusion CPU-only work.  This script was not executed by the
router fusion agent.  Intended to be run by main on a free MUSA GPU (no vLLM service
or port needed; it only imports vLLM ops + allocates small test tensors):

    cd /workspace/qwen4_moe_plugin/track_w_router_fusion
    MUSA_VISIBLE_DEVICES=<free_gpu_id> python3 test_router_fusion_gpu.py

The script prints PASS/FAIL and timings and exits non-zero on failure.  It
checks:

  1. Direct kernel bit-exactness vs vLLM MUSA ``vllm_topk_softmax`` for
     E=256 / k=8/3, M=3/64/192/256, renormalize True/False, exact ties,
     near-ties, -inf, NaN/+inf, large magnitudes, and padding mask (-1 ids).
  2. shared-expert outputs (act_out / gate_out / router_out) bit-exact vs shared-expert
     post_gemm_kernel on the same fused input.
  3. Full-layer overlay vs original shared-expert path with a real FusedTopKRouter
     (synthetic weights, no checkpoint load): bit-exact output, topk weights
     and ids; fallback guards for unsupported router/top_k/indices dtype.
  4. MUSA graph capture + 50 replays bit-exact vs eager.
  5. Isolated and full-layer timing (us/layer, x41 ms/step) for M=64/192.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_TI_DIR = os.path.join(os.path.dirname(_DIR), "track_i_shared_expert_1d")
for p in (_DIR, _TI_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import router_fusion_small as wsmall
import router_topk_mock as cpu_mock
import fused_router_patch as overlay
import track_i_small as tsmall


H = 2048
E = 256
I_LOCAL = 128
STRIDE = 528


def _make_fused(M, logits_cpu, device):
    """Build a bf16 [M, 528] fused buffer with supplied router logits."""
    g = torch.Generator(device="cpu").manual_seed(101 + M)
    fused = torch.empty((M, STRIDE), dtype=torch.bfloat16)
    fused[:, :E] = logits_cpu.to(torch.bfloat16)
    fused[:, E:E + 2 * I_LOCAL] = (torch.randn(M, 2 * I_LOCAL, generator=g) * 0.2).to(torch.bfloat16)
    fused[:, E + 2 * I_LOCAL:E + 2 * I_LOCAL + 1] = (torch.randn(M, 1, generator=g) * 0.2).to(torch.bfloat16)
    fused[:, E + 2 * I_LOCAL + 1:] = 0
    return fused.to(device).contiguous()


def _bit_equal_f32(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def _assert_topk_equal(label, w_got, ids_got, w_ref, ids_ref):
    if not torch.equal(ids_got, ids_ref):
        diff = (ids_got != ids_ref).nonzero()
        i = diff[0].tolist()
        raise AssertionError(f"{label}: ids mismatch at {i}: {ids_got[tuple(i)].item()} vs {ids_ref[tuple(i)].item()}")
    if not _bit_equal_f32(w_got, w_ref):
        diff = (w_got.contiguous().view(torch.int32) != w_ref.contiguous().view(torch.int32)).nonzero()
        i = diff[0].tolist()
        raise AssertionError(
            f"{label}: weight bit mismatch at {i}: "
            f"{w_got[tuple(i)].item()} vs {w_ref[tuple(i)].item()}"
        )


def _vllm_topk(logits_bf16_musa, k, renormalize, is_padding=None):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import vllm_topk_softmax
    from vllm import _custom_ops as ops

    M = int(logits_bf16_musa.shape[0])
    w = torch.empty((M, k), dtype=torch.float32, device=logits_bf16_musa.device)
    ids = torch.empty((M, k), dtype=torch.int32, device=logits_bf16_musa.device)
    tok = torch.empty((M, k), dtype=torch.int32, device=logits_bf16_musa.device)
    if is_padding is None:
        vllm_topk_softmax(w, ids, tok, logits_bf16_musa, renormalize=renormalize)
    else:
        ops.topk_softmax(
            w, ids, tok, logits_bf16_musa, renormalize,
            e_score_correction_bias=None, is_padding=is_padding,
        )
    return w, ids


def _special_logit_cases(M):
    torch.manual_seed(31 + M)
    cases = {}
    cases["random"] = (torch.randn(M, E) * 2.0).to(torch.bfloat16)
    cases["random_scale_1e4"] = (torch.randn(M, E) * 1e4).to(torch.bfloat16)

    # exact ties: row 0 all zero, row 1 tied top experts across lanes, rest random
    ties = (torch.randn(M, E) * 1.0).to(torch.bfloat16)
    ties[0] = 0
    top = [2, 3, 10, 11, 64, 65, 130, 131, 250, 251]
    if M > 1:
        ties[1] = float("-inf")
        for e in top:
            ties[1, e] = 1.0
    cases["exact_ties"] = ties

    # near ties with bf16 1-ULP neighbors
    near = torch.full((M, E), float("-inf"), dtype=torch.bfloat16)
    near[0, 200] = 1.0
    near[0, 100] = 1.0078125
    near[0, 0] = 0.9921875
    if M > 1:
        near[1, 8] = 1.0
        near[1, 9] = 1.0078125
        near[1, 200] = 1.0
        near[1, 100] = 1.015625
    cases["near_ties"] = near

    # -inf / NaN / +inf rows
    spec = (torch.randn(M, E) * 2.0).to(torch.bfloat16)
    if M > 0:
        spec[0, ::7] = float("-inf")
    if M > 1:
        spec[1] = float("-inf")
    if M > 2:
        spec[2] = float("nan")
    if M > 3:
        spec[3, 17] = float("nan")
    if M > 4:
        spec[4] = 0.0
        spec[4, 9] = float("inf")
    cases["special_values"] = spec

    # large positive/negative offsets (max subtraction stability)
    mag = (torch.randn(M, E) * 3.0).to(torch.bfloat16)
    if M > 0:
        mag[0] = (mag[0].float() + 5000.0).to(torch.bfloat16)
    if M > 1:
        mag[1] = (mag[1].float() - 5000.0).to(torch.bfloat16)
    if M > 2:
        mag[2, 5] = 3.0e38
        mag[2, 6] = -3.0e38
    cases["magnitudes"] = mag
    return cases


def test_direct_kernel():
    print("== test_direct_kernel ==")
    device = torch.device("musa")
    for M in (3, 64, 192, 256):
        for case_name, logits_cpu in _special_logit_cases(M).items():
            logits = logits_cpu.to(device).contiguous()
            fused = _make_fused(M, logits_cpu, device)
            for k in ((8,) if M != 64 else (8, 3)):
                for renorm in (True, False):
                    router_out = torch.empty((M, E), dtype=torch.bfloat16, device=device)
                    act_out = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device=device)
                    gate_out = torch.empty((M,), dtype=torch.bfloat16, device=device)
                    w_got = torch.empty((M, k), dtype=torch.float32, device=device)
                    ids_got = torch.empty((M, k), dtype=torch.int32, device=device)
                    wsmall.post_gemm_router(
                        fused, router_out, act_out, gate_out, w_got, ids_got,
                        router_n=E, inter_n=I_LOCAL, k=k, renormalize=renorm,
                    )
                    # shared-expert post_gemm reference outputs
                    r_ref = torch.empty_like(router_out)
                    act_ref = torch.empty_like(act_out)
                    gate_ref = torch.empty_like(gate_out)
                    tsmall.post_gemm(fused, r_ref, act_ref, gate_ref, router_n=E, inter_n=I_LOCAL)
                    torch.musa.synchronize()
                    assert torch.equal(router_out.view(torch.int16), r_ref.view(torch.int16)), (M, k, case_name, "router_out")
                    assert torch.equal(act_out.view(torch.int16), act_ref.view(torch.int16)), (M, k, case_name, "act_out")
                    assert torch.equal(gate_out.view(torch.int16), gate_ref.view(torch.int16)), (M, k, case_name, "gate_out")
                    # vLLM topk reference on the same router logits
                    w_ref, ids_ref = _vllm_topk(logits, k, renorm)
                    torch.musa.synchronize()
                    label = f"M={M} k={k} renorm={renorm} {case_name}"
                    _assert_topk_equal(label, w_got, ids_got, w_ref, ids_ref)
                    # CPU mock ids sanity (exact ties / -inf cases); weights may
                    # differ by expf ULP between CPU torch and MUSA libdevice.
                    if case_name in ("exact_ties", "special_values"):
                        _, ids_cpu = cpu_mock.mock_vllm_topk_gating(logits_cpu, k, renormalize=renorm)
                        assert torch.equal(ids_got.cpu(), ids_cpu), (label, "cpu mock ids")
            print(f"  PASS M={M} all cases (k=8/3, renorm=True/False)")

            # padding-mask test: mark rows 0 and last as padding
            if M >= 3:
                pad_cpu = torch.zeros(M, dtype=torch.bool)
                pad_cpu[0] = True
                pad_cpu[M // 2] = True
                pad = pad_cpu.to(device)
                k = 8
                router_out = torch.empty((M, E), dtype=torch.bfloat16, device=device)
                act_out = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device=device)
                gate_out = torch.empty((M,), dtype=torch.bfloat16, device=device)
                w_got = torch.empty((M, k), dtype=torch.float32, device=device)
                ids_got = torch.empty((M, k), dtype=torch.int32, device=device)
                wsmall.post_gemm_router(
                    fused, router_out, act_out, gate_out, w_got, ids_got,
                    is_padding=pad, router_n=E, inter_n=I_LOCAL, k=k, renormalize=True,
                )
                w_ref, ids_ref = _vllm_topk(logits, k, True, is_padding=pad)
                torch.musa.synchronize()
                _assert_topk_equal(f"M={M} padding", w_got, ids_got, w_ref, ids_ref)
                assert torch.all(ids_got[pad_cpu] == -1)
                print(f"  PASS M={M} padding mask (-1 ids, weights bit-exact)")
    print("PASS test_direct_kernel")


class _Lin:
    def __init__(self, w):
        self.weight = w
        self.bias = None


class _FakeSharedExpert:
    def __init__(self, gu, down, sg):
        self.gate_up_proj = _Lin(gu)
        self.down_proj = _Lin(down)
        self.expert_gate = _Lin(sg)


class _FakeSharedWrapper:
    def __init__(self, layer):
        self._layer = layer


class _FakeRouted:
    def __init__(self, w):
        self.w = w
        self.calls = 0
        self.last_topk_weights = None
        self.last_topk_ids = None

    def forward_modular(self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        assert shared_experts is None and shared_experts_input is None
        self.calls += 1
        self.last_topk_weights = topk_weights.clone()
        self.last_topk_ids = topk_ids.clone()
        return torch.nn.functional.linear(x, self.w)


class _FakeRunner:
    def __init__(self, gate, gu, down, sg, routed_w, router, layer_name="model.language_model.layers.0.mlp"):
        dev = gate.device
        self.layer_name = layer_name
        self.gate = _Lin(gate)
        self.shared_expert_gate = None
        self._fse_fuse_gate = False
        self.routed_input_transform = None
        self.routed_output_transform = None
        self.routed_scaling_factor = 1.0
        self._shared_experts = _FakeSharedWrapper(_FakeSharedExpert(gu, down, sg))
        self._quant_method = SimpleNamespace(
            is_monolithic=False,
            has_unpadded_output=False,
            mk_can_overlap_shared_experts=False,
            topk_indices_dtype=torch.int32,
        )
        self.moe_config = SimpleNamespace(
            is_sequence_parallel=False, pcp_size=1, dp_size=1, ep_size=1,
            hidden_dim=H, skip_final_all_reduce=False,
        )
        self.routed_experts = _FakeRouted(routed_w)
        self.router = router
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


def _make_synthetic_runner(router, seed=77, M_hint=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = torch.device("musa")
    gate = (torch.randn(E, H, generator=gen) * 0.02).to(torch.bfloat16).to(device).contiguous()
    gu = (torch.randn(2 * I_LOCAL, H, generator=gen) * 0.02).to(torch.bfloat16).to(device).contiguous()
    down = (torch.randn(H, I_LOCAL, generator=gen) * 0.02).to(torch.bfloat16).to(device).contiguous()
    sg = (torch.randn(1, H, generator=gen) * 0.02).to(torch.bfloat16).to(device).contiguous()
    routed = (torch.randn(H, H, generator=gen) * 0.01).to(torch.bfloat16).to(device).contiguous()
    return _FakeRunner(gate, gu, down, sg, routed, router)


def test_overlay_integration():
    print("== test_overlay_integration ==")
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter

    os.environ[overlay.ENV_ENABLE] = "1"
    os.environ["QWEN4_TRACK_I_FUSED_SMALL"] = "1"
    assert overlay._ti.install() is True
    assert overlay.install() is True
    assert overlay.install() is True
    assert getattr(overlay._ti._fused_forward_impl, "_qwen4_track_w_router", False)

    device = torch.device("musa")
    gen = torch.Generator(device="cpu").manual_seed(55)
    for M in (64, 192):
        router = FusedTopKRouter(top_k=8, global_num_experts=E, scoring_func="softmax", renormalize=True)
        runner = _make_synthetic_runner(router, seed=90 + M)
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).to(device).contiguous()
        overlay.clear_caches()
        overlay._ti.clear_caches()
        overlay._STATS["fast"] = 0
        overlay._STATS["fallback"] = 0
        overlay._STATS["reasons"].clear()

        # Original shared-expert path (calls real router.select_experts)
        out_ref = overlay._ORIG_FUSED_IMPL(runner, x, x, None).clone()
        ref_w = runner.routed_experts.last_topk_weights.clone()
        ref_ids = runner.routed_experts.last_topk_ids.clone()
        # Overlay fused path
        runner.routed_experts.calls = 0
        out_got = overlay._fused_forward_impl_w(runner, x, x, None)
        torch.musa.synchronize()
        got_w = runner.routed_experts.last_topk_weights
        got_ids = runner.routed_experts.last_topk_ids
        assert torch.equal(got_w, ref_w), (M, "topk_weights mismatch")
        assert torch.equal(got_ids, ref_ids), (M, "topk_ids mismatch")
        assert torch.equal(out_got, out_ref), (M, "full layer output mismatch")
        stats = overlay.debug_stats()
        assert stats["fast"] == 1 and stats["fallback"] == 0, stats
        print(f"  PASS M={M} overlay bit-exact vs shared-expert original; stats={stats}")

        # Fallback guard: unsupported router top_k -> original path
        router_bad = FusedTopKRouter(top_k=12, global_num_experts=E, scoring_func="softmax", renormalize=True)
        runner_bad = _make_synthetic_runner(router_bad, seed=91 + M)
        overlay._STATS["fallback"] = 0
        overlay._STATS["reasons"].clear()
        out_bad = overlay._fused_forward_impl_w(runner_bad, x, x, None)
        torch.musa.synchronize()
        runner_bad.routed_experts.calls = 0
        out_bad_ref = overlay._ORIG_FUSED_IMPL(runner_bad, x, x, None)
        assert torch.equal(out_bad, out_bad_ref)
        assert overlay.debug_stats()["fallback"] >= 1
        print(f"  PASS M={M} unsupported router top_k=12 fallback -> shared-expert select_experts")

    # Graph capture + 50 replays for M=192
    M = 192
    router = FusedTopKRouter(top_k=8, global_num_experts=E, scoring_func="softmax", renormalize=True)
    runner_g = _make_synthetic_runner(router, seed=123)
    xg = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).to(device).contiguous()
    name = overlay._ti.register_runner_for_test(runner_g)
    overlay.clear_caches()
    overlay._ti.clear_caches()
    # Prewarm caches outside capture.
    eager = overlay._fused_forward_impl_w(runner_g, xg, xg, None).clone()
    torch.musa.synchronize()
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(g):
            graph_out = torch.ops.vllm.qwen4_track_i_moe_fused_small(xg, xg, None, name)
    torch.musa.current_stream().wait_stream(s)
    torch.musa.synchronize()
    for i in range(50):
        g.replay()
        torch.musa.synchronize()
        if not torch.equal(graph_out, eager):
            d = (graph_out.float() - eager.float()).abs().max().item()
            raise AssertionError(f"graph replay {i} differs max={d}")
    print("PASS graph capture + 50 replay bit-exact")
    print("PASS test_overlay_integration")


def _time_us(fn, iters=300, warmup=30):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def test_benchmark():
    print("== test_benchmark (synthetic routed linear; measures router fusion delta only) ==")
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter

    os.environ[overlay.ENV_ENABLE] = "1"
    os.environ["QWEN4_TRACK_I_FUSED_SMALL"] = "1"
    overlay._ti.install()
    overlay.install()
    device = torch.device("musa")
    gen = torch.Generator(device="cpu").manual_seed(202)
    for M in (64, 192):
        router = FusedTopKRouter(top_k=8, global_num_experts=E, scoring_func="softmax", renormalize=True)
        runner = _make_synthetic_runner(router, seed=300 + M)
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).to(device).contiguous()
        overlay.clear_caches()
        overlay._ti.clear_caches()
        # warmup / caches
        overlay._ORIG_FUSED_IMPL(runner, x, x, None)
        overlay._fused_forward_impl_w(runner, x, x, None)
        torch.musa.synchronize()

        base_us = _time_us(lambda: overlay._ORIG_FUSED_IMPL(runner, x, x, None))
        fused_us = _time_us(lambda: overlay._fused_forward_impl_w(runner, x, x, None))
        print(f"M={M} full layer: TrackI_base={base_us:.2f} us  TrackW_fused={fused_us:.2f} us  "
              f"delta={(base_us - fused_us):.2f} us/layer  x41={(base_us - fused_us) * 41 / 1000:.3f} ms/step")

        # Isolated post-GEMM kernel comparison (same fused input)
        logits_cpu = (torch.randn(M, E) * 2.0).to(torch.bfloat16)
        fused_buf = _make_fused(M, logits_cpu, device)
        r = torch.empty((M, E), dtype=torch.bfloat16, device=device)
        a = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device=device)
        gt = torch.empty((M,), dtype=torch.bfloat16, device=device)
        w = torch.empty((M, 8), dtype=torch.float32, device=device)
        ids = torch.empty((M, 8), dtype=torch.int32, device=device)
        pg_us = _time_us(lambda: tsmall.post_gemm(fused_buf, r, a, gt, router_n=E, inter_n=I_LOCAL))
        wsmall.post_gemm_router(fused_buf, r, a, gt, w, ids, router_n=E, inter_n=I_LOCAL, k=8, renormalize=True)
        pgr_us = _time_us(lambda: wsmall.post_gemm_router(
            fused_buf, r, a, gt, w, ids, router_n=E, inter_n=I_LOCAL, k=8, renormalize=True))
        logits = logits_cpu.to(device).contiguous()
        sel_us = _time_us(lambda: router.select_experts(
            hidden_states=x, router_logits=logits, topk_indices_dtype=torch.int32))
        print(f"M={M} isolated: TrackI_post_gemm={pg_us:.2f} us  TrackW_post_gemm_router={pgr_us:.2f} us  "
              f"vllm_select_experts={sel_us:.2f} us  mixed_delta={(pg_us + sel_us - pgr_us):.2f} us/layer")
    print("PASS test_benchmark")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()
    assert wsmall.lib_available(), f"missing {wsmall._LIB_PATH}; run build.sh first"
    assert tsmall.lib_available(), "missing shared-expert kernel library"
    assert overlay._ti is not None
    torch.musa.set_device(0)
    test_direct_kernel()
    test_overlay_integration()
    if not args.skip_bench:
        test_benchmark()
    print("ALL TRACK W GPU TESTS PASSED")


if __name__ == "__main__":
    main()
