"""GPU2 full-layer timing (M=64/192): baseline sync, baseline aux-overlap, shared-expert fused.
Uses real TP4 rank-0 non-routed weights and FastMoE W4A16 fast_moe routed experts.
"""
from __future__ import annotations
import os, sys, torch
from types import SimpleNamespace
TRACK = os.path.dirname(os.path.abspath(__file__))
if TRACK not in sys.path:
    sys.path.insert(0, TRACK)
import fused_small_expert_patch as patch
from layer_weights import LayerNonRoutedWeights, H, E, I_LOCAL

TRACK_A = "/workspace/qwen4_moe_plugin/track_a_fast_moe"
if TRACK_A not in sys.path:
    sys.path.insert(0, TRACK_A)
import layer_utils as talu
import qwen4_fast_moe as tafm

torch.musa.set_device(0)


def cos64(a, b):
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


class _Lin:
    def __init__(self, w):
        self.weight = w
        self.bias = None


class _Router:
    def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, input_ids=None):
        vals, ids = torch.topk(torch.softmax(router_logits.float(), dim=-1), 8, dim=-1)
        return vals.to(torch.float32), ids.to(torch.int32)


class _Routed:
    def __init__(self, w13, s13, w2, s2, ws):
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2
        self.ws = ws

    def forward_modular(self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        out = torch.empty_like(x)
        tafm.launch(x, topk_ids, topk_weights, self.w13, self.s13, self.w2, self.s2,
                    out, ws=self.ws, stream=torch.musa.current_stream().musa_stream)
        return out


class _FakeRunner:
    def __init__(self, lw, routed, layer_name="model.language_model.layers.0.mlp"):
        self.layer_name = layer_name
        self.gate = _Lin(lw.gate)
        self.shared_expert_gate = None
        self._fse_fuse_gate = False
        self.routed_input_transform = None
        self.routed_output_transform = None
        self.routed_scaling_factor = 1.0
        self._shared_experts = SimpleNamespace(
            _layer=SimpleNamespace(
                gate_up_proj=_Lin(lw.gu),
                down_proj=_Lin(lw.down),
                expert_gate=_Lin(lw.shared_gate),
            )
        )
        self._quant_method = SimpleNamespace(
            is_monolithic=False, has_unpadded_output=False,
            mk_can_overlap_shared_experts=False, topk_indices_dtype=torch.int32)
        self.moe_config = SimpleNamespace(
            is_sequence_parallel=False, pcp_size=1, dp_size=1, ep_size=1,
            hidden_dim=H, skip_final_all_reduce=False)
        self.router = _Router()
        self.routed_experts = routed
        self._fused_output_is_reduced = False

    @property
    def do_naive_dispatch_combine(self):
        return False

    def _maybe_reduce_final_output(self, states, trunc_size=None, output_is_reduced=None):
        return states

    def _maybe_add_zero_expert_output(self, result):
        return result


def shared_mlp(x, lw):
    gu = torch.nn.functional.linear(x, lw.gu)
    g, u = gu[:, :I_LOCAL], gu[:, I_LOCAL:]
    act = torch.nn.functional.silu(g) * u
    gate = torch.nn.functional.linear(x, lw.shared_gate)
    down = torch.nn.functional.linear(act, lw.down)
    return torch.sigmoid(gate) * down


def router_routed_torch(x, lw, routed_experts):
    r_logits = torch.nn.functional.linear(x, lw.gate)
    vals, ids = torch.topk(torch.softmax(r_logits.float(), dim=-1), 8, dim=-1)
    out = torch.empty_like(x)
    tafm.launch(x, ids.to(torch.int32), vals.to(torch.float32), routed_experts.w13,
                routed_experts.s13, routed_experts.w2, routed_experts.s2, out,
                ws=routed_experts.ws, stream=torch.musa.current_stream().musa_stream)
    return r_logits, out


def baseline_full_sync(x, lw, routed_experts):
    r_logits, routed = router_routed_torch(x, lw, routed_experts)
    shared = shared_mlp(x, lw)
    return r_logits, routed + shared


def fused_full(x, runner):
    return patch._patched_forward(runner, x, x)


def time_loop(fn, iters=200, warmup=30):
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
    return e0.elapsed_time(e1) / iters


def time_overlap(x, lw, routed_experts, iters=200, warmup=30):
    aux = torch.musa.Stream()
    main = torch.musa.current_stream()
    ev_in = torch.musa.Event()
    ev_out = torch.musa.Event()

    def one():
        ev_in.record(main)
        with torch.musa.stream(aux):
            ev_in.wait(aux)
            shared = shared_mlp(x, lw)
            ev_out.record(aux)
        r_logits, routed = router_routed_torch(x, lw, routed_experts)
        main.wait_event(ev_out)
        return r_logits, routed + shared

    def one_alt():
        # vLLM Event API style: event.wait(stream) / event.record(stream)
        ev_in.record(main)
        with torch.musa.stream(aux):
            ev_in.wait(aux)
            shared = shared_mlp(x, lw)
            ev_out.record(aux)
        r_logits, routed = router_routed_torch(x, lw, routed_experts)
        ev_out.wait(main)
        return r_logits, routed + shared

    try:
        out = one()
        torch.musa.synchronize()
        fn = one
    except Exception as e:
        print("wait_event API failed:", repr(e))
        out = one_alt()
        torch.musa.synchronize()
        fn = one_alt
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
    return e0.elapsed_time(e1) / iters, out


def main():
    os.environ[patch.ENV_ENABLE] = "1"
    assert patch.install() is True
    lw = LayerNonRoutedWeights(rank=0, device="musa")
    print("loading FastMoE layer0 rank0 W4A16 weights...")
    w13, s13, w2, s2 = talu.load_layer_tensors(rank=0, device="musa", layer=0)
    gen = torch.Generator(device='cpu').manual_seed(11)
    for M in (64, 192):
        ws = tafm.get_workspace(M, 8, 256, 2048, 128, "musa")
        routed_experts = _Routed(w13, s13, w2, s2, ws)
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).musa().contiguous()
        runner = _FakeRunner(lw, routed_experts)
        patch.register_runner_for_test(runner)
        patch.clear_caches()
        # numerics check in eager
        r_ref, out_ref = baseline_full_sync(x, lw, routed_experts)
        out_fused = fused_full(x, runner)
        torch.musa.synchronize()
        print(f"M={M} full-layer numerics: out bit_equal={torch.equal(out_fused, out_ref)} "
              f"max_abs={(out_fused.float()-out_ref.float()).abs().max().item():.3e} cos64={cos64(out_fused, out_ref):.12f}")
        # warm caches / weights
        for _ in range(10):
            fused_full(x, runner)
        r_out = r_ref  # unused
        sync_ms = time_loop(lambda: baseline_full_sync(x, lw, routed_experts))
        ov_ms, _ = time_overlap(x, lw, routed_experts)
        fused_ms = time_loop(lambda: fused_full(x, runner))
        print(f"M={M} full-layer: baseline_sync={sync_ms*1000:.2f} us  baseline_overlap={ov_ms*1000:.2f} us  "
              f"fused={fused_ms*1000:.2f} us")
        print(f"   delta_vs_sync={((sync_ms-fused_ms)*1000):.2f} us/layer  x41={((sync_ms-fused_ms)*41):.3f} ms/step  "
              f"speedup={sync_ms/fused_ms:.2f}x")
        print(f"   delta_vs_overlap={((ov_ms-fused_ms)*1000):.2f} us/layer  x41={((ov_ms-fused_ms)*41):.3f} ms/step  "
              f"speedup={ov_ms/fused_ms:.2f}x")
    print("mem MB", torch.musa.memory_allocated()/1e6, "peak", torch.musa.max_memory_allocated()/1e6)


if __name__ == "__main__":
    main()
