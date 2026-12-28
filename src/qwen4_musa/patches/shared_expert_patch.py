# SPDX-License-Identifier: Apache-2.0
"""shared-expert: fuse per-layer router gate + shared expert BF16 ops.

Env-gated overlay for vLLM's Qwen4/Qwen3-Next MoE runner:

  QWEN4_TRACK_I_FUSED_SMALL=1

Call ``install()`` once from the plugin registration path after model config is
available (see ``integration_snippet.py``).  The patch is process-local and
never edits model or checkpoint weights.

Per MoE layer (40 target + 1 MTP) under W4A16 TP4 runtime shapes:
  router gate      [256, 2048] BF16 (full)
  shared gate_up   [256, 2048] BF16 (local TP4 shard: 128 gate + 128 up)
  shared_gate      [  1, 2048] BF16 (replicated)
are lazily concatenated into one padded ``[528, 2048]`` BF16 matrix and
computed with ONE ``F.linear``.  A compact MUSA kernel then slices the
contiguous router logits ``[M,256]``, computes the native-exact SwiGLU shared
activation ``[M,128]`` and extracts the shared gate logit.  After the shared
down projection ``F.linear([M,128], [2048,128])`` and the routed-expert MoE
(unchanged router top-k / expert path), a vectorized uint4 MUSA epilogue
computes ``routed_out += bf16(bf16(sigmoid(shared_gate)) * shared_down)``
in-place, before the single existing TP all-reduce in ``MoERunner.forward``.

Guards:
  * unsupported dtype/shape/module layout, FSE, transforms, scaling, sequence
    parallel, DP/EP, monolithic kernels, already-reduced output, or collective
    failures fall back to the original vLLM path;
  * scratch and fused-weight caches are lazy per device; weights are read-only;
  * a custom op boundary keeps torch.compile / MUSA graph capture opaque and
    graph-safe.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from types import SimpleNamespace

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from . import shared_expert_small as _small

logger = logging.getLogger("qwen4_musa.track_i_fused_small")

ENV_ENABLE = "QWEN4_TRACK_I_FUSED_SMALL"
_TRUTHY = ("1", "true", "yes", "on")

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_REGISTERED = False
_WARNED: set[str] = set()
_WARN_LOCK = threading.Lock()

_ORIGINAL_FORWARD = None
_ORIGINAL_FORWARD_IMPL = None
_WEIGHT_CACHE: dict = {}
_SCRATCH_CACHE: dict = {}
_RUNNER_REGISTRY: dict = {}
_STATS = {"fast": 0, "fallback": 0, "reasons": {}}
_STATS_LOCK = threading.Lock()


def _env_enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "").strip().lower() in _TRUTHY


def _warn_once(message: str, exc_info: bool = False) -> None:
    if message in _WARNED:
        return
    with _WARN_LOCK:
        if message in _WARNED:
            return
        _WARNED.add(message)
    logger.warning("qwen4_musa: %s", message, exc_info=exc_info)


def _note_fallback(reason: str) -> None:
    with _STATS_LOCK:
        _STATS["fallback"] += 1
        _STATS["reasons"][reason] = _STATS["reasons"].get(reason, 0) + 1
    _warn_once(f"shared-expert fused small-expert patch falling back ({reason})")


def _note_fast() -> None:
    with _STATS_LOCK:
        _STATS["fast"] += 1


def debug_stats() -> dict:
    with _STATS_LOCK:
        return {
            "fast": _STATS["fast"],
            "fallback": _STATS["fallback"],
            "reasons": dict(_STATS["reasons"]),
            "weight_cache": len(_WEIGHT_CACHE),
            "scratch_cache": len(_SCRATCH_CACHE),
        }


def clear_caches() -> None:
    _WEIGHT_CACHE.clear()
    _SCRATCH_CACHE.clear()


def register_runner_for_test(runner) -> str:
    name = str(getattr(runner, "layer_name", "") or f"runner_{id(runner)}")
    _RUNNER_REGISTRY[name] = runner
    return name


#
# Static eligibility (module structure/shapes).  Dynamic dtype/M/shape checks
# are repeated in the custom-op implementation so eager callers can fall back
# safely at runtime too.
#
def _get_mlp_layers(runner):
    gate = getattr(runner, "gate", None)
    se = getattr(runner, "_shared_experts", None)
    layer = getattr(se, "_layer", None) if se is not None else None
    if gate is None or layer is None:
        return None
    gu = getattr(layer, "gate_up_proj", None)
    down = getattr(layer, "down_proj", None)
    sg = getattr(layer, "expert_gate", None)
    if gu is None or down is None or sg is None:
        return None
    return gate, gu, down, sg


def runner_eligible(runner, *, cache: bool = True) -> bool:
    if cache:
        try:
            cached = runner.__dict__.get("_qwen4_track_i_elig", None)
        except Exception:
            cached = getattr(runner, "_qwen4_track_i_elig", None)
        if cached is not None:
            return bool(cached)
    if torch.compiler.is_compiling():
        # Never mutate Python state while Dynamo traces; real MoERunner
        # instances get the cached flag from the wrapped __init__.
        return False
    ok, _reason = _check_runner_static(runner)
    try:
        setattr(runner, "_qwen4_track_i_elig", bool(ok))
    except Exception:
        pass
    return ok


def _check_runner_static(runner) -> tuple[bool, str | None]:
    if getattr(runner, "_fse_fuse_gate", False):
        return False, "fse_fuse_gate"
    if getattr(runner, "shared_expert_gate", None) is not None:
        return False, "runner_shared_expert_gate"
    if getattr(runner, "enable_dbo", False):
        return False, "enable_dbo"
    if getattr(runner, "routed_input_transform", None) is not None:
        return False, "routed_input_transform"
    if getattr(runner, "routed_output_transform", None) is not None:
        return False, "routed_output_transform"
    try:
        if float(getattr(runner, "routed_scaling_factor", 1.0)) != 1.0:
            return False, "routed_scaling_factor"
    except Exception:
        return False, "routed_scaling_factor_invalid"

    parts = _get_mlp_layers(runner)
    if parts is None:
        return False, "missing_mlp_layers"
    gate, gu, down, sg = parts
    if getattr(gate, "bias", None) is not None or getattr(gu, "bias", None) is not None:
        return False, "gate_bias"
    if getattr(down, "bias", None) is not None or getattr(sg, "bias", None) is not None:
        return False, "shared_bias"

    try:
        wg = gate.weight
        wgu = gu.weight
        wd = down.weight
        wsg = sg.weight
    except Exception:
        return False, "missing_weight_attr"
    for name, w in (("gate", wg), ("gate_up", wgu), ("down", wd), ("shared_gate", wsg)):
        if not isinstance(w, torch.Tensor):
            return False, f"{name}_not_tensor"
        if w.dtype != torch.bfloat16:
            return False, f"{name}_dtype_{w.dtype}"
        if not w.is_contiguous():
            return False, f"{name}_noncontig"
        if w.dim() != 2:
            return False, f"{name}_rank_{w.dim()}"
    try:
        E, H = int(wg.shape[0]), int(wg.shape[1])
        n_gu, h_gu = int(wgu.shape[0]), int(wgu.shape[1])
        h_d, I = int(wd.shape[0]), int(wd.shape[1])
        sg_n, h_sg = int(wsg.shape[0]), int(wsg.shape[1])
    except Exception:
        return False, "bad_weight_shape"
    if min(E, H, I) <= 0:
        return False, "empty_weight_shape"
    if not (H == h_gu == h_d == h_sg):
        return False, "hidden_mismatch"
    if n_gu != 2 * I:
        return False, "shared_gate_up_shape"
    if sg_n != 1:
        return False, "shared_gate_shape"
    if (H % 8) != 0 or (E % 8) != 0 or (I % 8) != 0:
        return False, "alignment_multiple8"

    qm = getattr(runner, "_quant_method", None)
    if qm is None:
        return False, "missing_quant_method"
    if getattr(qm, "is_monolithic", False):
        return False, "monolithic_kernel"
    if getattr(qm, "has_unpadded_output", False):
        return False, "has_unpadded_output"
    if getattr(qm, "mk_can_overlap_shared_experts", False):
        return False, "mk_overlap_shared"

    mc = getattr(runner, "moe_config", None)
    if mc is None:
        return False, "missing_moe_config"
    if getattr(mc, "is_sequence_parallel", False):
        return False, "sequence_parallel"
    for attr in ("pcp_size", "dp_size", "ep_size"):
        try:
            if int(getattr(mc, attr, 1)) != 1:
                return False, attr
        except Exception:
            return False, f"{attr}_invalid"
    try:
        if int(getattr(mc, "hidden_dim", H)) != H:
            return False, "hidden_dim_padded"
    except Exception:
        return False, "hidden_dim_invalid"

    try:
        if getattr(runner, "do_naive_dispatch_combine", False):
            return False, "naive_dispatch_combine"
    except Exception:
        return False, "dispatch_property_error"
    try:
        if runner._fused_output_is_reduced:
            return False, "fused_output_pre_reduced"
    except Exception:
        return False, "reduced_property_error"

    router = getattr(runner, "router", None)
    if router is None:
        return False, "missing_router"
    if type(router).__name__ == "ZeroExpertRouter":
        return False, "zero_expert_router"
    if getattr(runner, "routed_experts", None) is None:
        return False, "missing_routed_experts"
    if not callable(getattr(router, "select_experts", None)):
        return False, "router_select_missing"
    if not callable(getattr(runner.routed_experts, "forward_modular", None)):
        return False, "forward_modular_missing"
    return True, None


def _dynamic_ok(hidden_states: torch.Tensor, shared_experts_input: torch.Tensor) -> bool:
    if not isinstance(hidden_states, torch.Tensor):
        return False
    if hidden_states.dim() != 2:
        return False
    if int(hidden_states.shape[0]) <= 0:
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    if not hidden_states.is_contiguous():
        return False
    if not isinstance(shared_experts_input, torch.Tensor):
        return False
    if shared_experts_input is not hidden_states:
        if (
            shared_experts_input.shape != hidden_states.shape
            or shared_experts_input.dtype != hidden_states.dtype
            or shared_experts_input.device != hidden_states.device
            or shared_experts_input.data_ptr() != hidden_states.data_ptr()
        ):
            return False
    return True


def _get_weights(runner, device) -> SimpleNamespace:
    parts = _get_mlp_layers(runner)
    if parts is None:
        raise RuntimeError("missing mlp layers")
    gate, gu, down, sg = parts
    wg = gate.weight
    wgu = gu.weight
    wd = down.weight
    wsg = sg.weight
    E, H = int(wg.shape[0]), int(wg.shape[1])
    I = int(wd.shape[1])
    stride = ((E + 2 * I + 1 + 15) // 16) * 16
    dev_key = str(device)
    key = (id(runner), dev_key)
    src_sig = (
        (int(wg.data_ptr()), tuple(wg.shape)),
        (int(wgu.data_ptr()), tuple(wgu.shape)),
        (int(wd.data_ptr()), tuple(wd.shape)),
        (int(wsg.data_ptr()), tuple(wsg.shape)),
    )
    entry = _WEIGHT_CACHE.get(key)
    if entry is not None and entry.sig == src_sig:
        return entry
    if not (wg.device == wgu.device == wd.device == wsg.device == device):
        raise RuntimeError("weights/activation device mismatch")
    w = torch.zeros((stride, H), dtype=torch.bfloat16, device=device)
    w[:E].copy_(wg)
    w[E:E + 2 * I].copy_(wgu)
    w[E + 2 * I:E + 2 * I + 1].copy_(wsg)
    entry = SimpleNamespace(
        fused_weight=w.contiguous(),
        down_weight=wd,
        E=E,
        I=I,
        H=H,
        stride=stride,
        sig=src_sig,
        device=device,
    )
    _WEIGHT_CACHE[key] = entry
    return entry


def _get_scratch(device, M: int, E: int, I: int, H: int) -> SimpleNamespace:
    dev_key = str(device)
    key = (dev_key, M, E, I, H)
    entry = _SCRATCH_CACHE.get(key)
    if entry is not None:
        return entry
    entry = SimpleNamespace(
        router=torch.empty((M, E), dtype=torch.bfloat16, device=device),
        act=torch.empty((M, I), dtype=torch.bfloat16, device=device),
        gate=torch.empty((M,), dtype=torch.bfloat16, device=device),
    )
    _SCRATCH_CACHE[key] = entry
    return entry


def _fused_forward_impl(runner, hidden_states: torch.Tensor, shared_experts_input: torch.Tensor, input_ids=None) -> torch.Tensor:
    if _small is None or not _small.lib_available():
        raise RuntimeError("shared-expert small kernels unavailable")
    if not _dynamic_ok(hidden_states, shared_experts_input):
        raise RuntimeError("unsupported dtype/shape/layout")
    # Re-check runtime kernel flags that can change after weight loading.
    qm = getattr(runner, "_quant_method", None)
    if qm is None or getattr(qm, "is_monolithic", False) or getattr(qm, "has_unpadded_output", False):
        raise RuntimeError("unsupported quant kernel flags")
    try:
        if bool(runner._fused_output_is_reduced):
            raise RuntimeError("fused output pre-reduced")
    except AttributeError:
        pass
    try:
        if bool(runner.do_naive_dispatch_combine):
            raise RuntimeError("naive dispatch/combine")
    except Exception:
        pass
    weights = _get_weights(runner, hidden_states.device)
    E, I, H, stride = weights.E, weights.I, weights.H, weights.stride
    if int(hidden_states.shape[1]) != H:
        raise RuntimeError("hidden size mismatch")
    M = int(hidden_states.shape[0])
    scratch = _get_scratch(hidden_states.device, M, E, I, H)

    fused_out = torch.nn.functional.linear(hidden_states, weights.fused_weight)
    if fused_out.shape != (M, stride):
        raise RuntimeError("unexpected fused linear output shape")
    _small.post_gemm(
        fused_out,
        scratch.router,
        scratch.act,
        scratch.gate,
        router_n=E,
        inter_n=I,
    )

    topk_weights, topk_ids = runner.router.select_experts(
        hidden_states=hidden_states,
        router_logits=scratch.router,
        topk_indices_dtype=runner._quant_method.topk_indices_dtype,
        input_ids=input_ids,
    )
    routed_out = runner.routed_experts.forward_modular(
        x=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    )
    if not isinstance(routed_out, torch.Tensor) or routed_out.shape != hidden_states.shape:
        raise RuntimeError("unexpected routed expert output")
    if routed_out.dtype != torch.bfloat16 or not routed_out.is_contiguous():
        raise RuntimeError("unsupported routed output layout")

    shared_down = torch.nn.functional.linear(scratch.act, weights.down_weight)
    if shared_down.shape != (M, H):
        raise RuntimeError("unexpected shared down output shape")
    _small.epilogue(routed_out, shared_down, scratch.gate)
    return routed_out


def _fallback_combine(runner, hidden_states, shared_experts_input, input_ids):
    res = _ORIGINAL_FORWARD_IMPL(
        runner,
        hidden_states,
        hidden_states,
        shared_experts_input,
        input_ids,
    )
    if isinstance(res, tuple):
        shared, fused = res
        if shared is None:
            return fused
        return shared + fused
    return res


def _moe_fused_small_impl(
    hidden_states: torch.Tensor,
    shared_experts_input: torch.Tensor,
    input_ids: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    runner = None
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if is_forward_context_available():
            ctx = get_forward_context()
            runner = ctx.no_compile_layers.get(str(layer_name))
    except Exception:
        runner = None
    if runner is None:
        runner = _RUNNER_REGISTRY.get(str(layer_name))
    if runner is None:
        raise RuntimeError(f"shared-expert runner not found for layer {layer_name!r}")
    try:
        _note_fast()
        return _fused_forward_impl(runner, hidden_states, shared_experts_input, input_ids)
    except Exception as exc:
        _note_fallback(f"runtime:{type(exc).__name__}:{str(exc)[:80]}")
        return _fallback_combine(runner, hidden_states, shared_experts_input, input_ids)


def _moe_fused_small_fake(
    hidden_states: torch.Tensor,
    shared_experts_input: torch.Tensor,
    input_ids: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


def _register_custom_op() -> bool:
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        logger.exception("qwen4_musa: shared-expert failed to import custom op helper")
        return False
    try:
        direct_register_custom_op(
            op_name="qwen4_track_i_moe_fused_small",
            op_func=_moe_fused_small_impl,
            mutates_args=[],
            fake_impl=_moe_fused_small_fake,
        )
    except Exception:
        logger.exception("qwen4_musa: shared-expert failed to register custom op")
        return False
    _REGISTERED = True
    return True


def _patched_forward(
    self,
    hidden_states,
    router_logits,
    input_ids=None,
    shared_experts_input=None,
):
    if _ORIGINAL_FORWARD is None or not runner_eligible(self):
        return _ORIGINAL_FORWARD(
            self, hidden_states, router_logits, input_ids, shared_experts_input
        )
    if shared_experts_input is None:
        shared_experts_input = hidden_states
    elif shared_experts_input is not hidden_states:
        return _ORIGINAL_FORWARD(
            self, hidden_states, router_logits, input_ids, shared_experts_input
        )
    try:
        result = torch.ops.vllm.qwen4_track_i_moe_fused_small(
            hidden_states,
            shared_experts_input,
            input_ids,
            str(getattr(self, "layer_name", "")),
        )
    except Exception:
        _note_fallback("custom_op_exception")
        return _ORIGINAL_FORWARD(
            self, hidden_states, router_logits, input_ids, shared_experts_input
        )
    result = self._maybe_reduce_final_output(result, None, False)
    add_zero = getattr(self, "_maybe_add_zero_expert_output", None)
    if callable(add_zero):
        result = add_zero(result)
    return result


_patched_forward._qwen4_track_i_fused_small = True  # type: ignore[attr-defined]


_ORIGINAL_INIT = None


def _patched_init(self, *args, **kwargs):
    _ORIGINAL_INIT(self, *args, **kwargs)
    try:
        ok, _reason = _check_runner_static(self)
        self._qwen4_track_i_elig = bool(ok)
    except Exception:
        self._qwen4_track_i_elig = False


_patched_init._qwen4_track_i_init = True  # type: ignore[attr-defined]


def install() -> bool:
    """Install fused gate+shared-expert path when enabled by env."""
    global _INSTALLED, _ORIGINAL_FORWARD, _ORIGINAL_FORWARD_IMPL, _ORIGINAL_INIT
    if not _env_enabled():
        return False
    if _INSTALLED:
        return True
    if _small is None or not _small.lib_available():
        logger.warning(
            "qwen4_musa: %s enabled but shared-expert kernels are unavailable; skipping",
            ENV_ENABLE,
        )
        return False
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        try:
            from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
                MoERunner,
            )
        except Exception:
            logger.exception("qwen4_musa: shared-expert failed to import MoERunner")
            return False
        if not _register_custom_op():
            return False
        existing = MoERunner.forward
        if getattr(existing, "_qwen4_track_i_fused_small", False):
            _INSTALLED = True
            return True
        _ORIGINAL_FORWARD = existing
        _ORIGINAL_FORWARD_IMPL = MoERunner._forward_impl
        existing_init = MoERunner.__init__
        if not getattr(existing_init, "_qwen4_track_i_init", False):
            _ORIGINAL_INIT = existing_init
            MoERunner.__init__ = _patched_init
        MoERunner.forward = _patched_forward
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: installed fused gate+shared-expert BF16 path "
            "(env %s=1)",
            ENV_ENABLE,
        )
        return True


__all__ = [
    "ENV_ENABLE",
    "install",
    "runner_eligible",
    "debug_stats",
    "clear_caches",
    "register_runner_for_test",
    "_fused_forward_impl",
    "_patched_forward",
]
