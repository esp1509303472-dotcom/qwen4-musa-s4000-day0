# SPDX-License-Identifier: Apache-2.0
"""draft prenorm: fuse MoE tail epilogue ops (MUSA).

Env-gated overlay; install AFTER shared-expert (and optionally router fusion):

    QWEN4_TRACK_I_FUSED_SMALL=1
    QWEN4_TRACK_W_ROUTER_FUSION=1   # optional (production cfg has it)
    QWEN4_WAVE6_EPILOGUE=1           # values: 1|nobar|safe (default) ; fused
    QWEN4_WAVE6_FUSED_MAX_M=64       # threshold for fused GEMM+epilogue (only in fused mode)

Modes:
  * ``nobar``/``1``/``safe`` (bit-exact, default): replaces
    ``track_i_small.epilogue`` with a barrier-free MUSA kernel computing the
    exact same expression with identical BF16 rounding order:
        routed = bf16(routed + bf16(bf16(sigmoid(gate)) * shared_down))
    Removes ``__shared__`` + ``__syncthreads()`` (MUSA barrier-class kernel), so
    it no longer incurs the ~19us barrier-class transition penalty against
    neighbouring non-barrier kernels (MUDNN GEMM at small M / all-reduce).
  * ``fused``: additionally overlays the router fusion forward impl so the shared
    down ``F.linear(act, down_weight)`` + epilogue become a single barrier-free
    MUSA kernel (warp-shuffle K=128 reduction + exact epilogue rounding) when
    ``M <= QWEN4_WAVE6_FUSED_MAX_M`` (default 64) and I==128, H%32==0.
    For larger M it uses the ``nobar`` epilogue.  Fallback to the previous
    ``_fused_forward_impl`` on any unsupported shape/error.  Note: fused GEMM
    accumulation order can differ from MUDNN by <=8 ULP on rare elements
    (cos64 >= 0.9999999999); use mode ``nobar`` when strict bit-exactness is
    required.  Works with shared-expert-only installs too (shared-expert path uses the
    bit-exact nobar epilogue; fused GEMM requires router fusion).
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
_TI_DIR = ""
_TW_DIR = ""
for _p in (_TI_DIR, _TW_DIR):
    if False:
        pass

from . import moe_epilogue_small as _w6

try:
    from . import shared_expert_patch as _ti  # type: ignore
except Exception:  # pragma: no cover
    _ti = None  # type: ignore
try:
    from . import router_fusion_small as _wsmall  # type: ignore
except Exception:  # pragma: no cover
    _wsmall = None  # type: ignore

logger = logging.getLogger("qwen4_musa.wave6_moe_epilogue")

ENV_ENABLE = "QWEN4_WAVE6_EPILOGUE"
ENV_FUSED_MAX_M = "QWEN4_WAVE6_FUSED_MAX_M"
_TRUTHY = ("1", "true", "yes", "on")

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_ORIG_EPILOGUE = None
_ORIG_FUSED_IMPL = None
_STATS = {"nobar": 0, "fused": 0, "fallback": 0, "reasons": {}}
_STATS_LOCK = threading.Lock()


def _env_mode() -> str:
    v = os.environ.get(ENV_ENABLE, "").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return ""
    if v in ("fused", "fused_gemm"):
        return "fused"
    return "nobar"


def _fused_max_m() -> int:
    try:
        return int(os.environ.get(ENV_FUSED_MAX_M, "64"))
    except Exception:
        return 64


def _note(key: str, reason: str | None = None) -> None:
    with _STATS_LOCK:
        _STATS[key] += 1
        if reason:
            _STATS["reasons"][reason] = _STATS["reasons"].get(reason, 0) + 1


def debug_stats() -> dict:
    with _STATS_LOCK:
        return {
            "nobar": _STATS["nobar"],
            "fused": _STATS["fused"],
            "fallback": _STATS["fallback"],
            "reasons": dict(_STATS["reasons"]),
            "installed": _INSTALLED,
            "mode": _env_mode(),
        }


#
# Safe barrier-free epilogue (drop-in replacement for track_i_small.epilogue)
#
def _epilogue_nobar(
    routed_out: torch.Tensor,
    shared_down: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    stream_ptr: int | None = None,
) -> None:
    orig = _ORIG_EPILOGUE
    try:
        if (
            _w6.lib_available()
            and isinstance(routed_out, torch.Tensor)
            and routed_out.dim() == 2
            and routed_out.dtype == torch.bfloat16
            and shared_down.shape == routed_out.shape
            and shared_down.dtype == torch.bfloat16
            and gate_out.dtype == torch.bfloat16
            and gate_out.shape == (int(routed_out.shape[0]),)
            and routed_out.is_contiguous()
            and shared_down.is_contiguous()
            and gate_out.is_contiguous()
            and routed_out.device == shared_down.device == gate_out.device
        ):
            _w6.epilogue_nobar(routed_out, shared_down, gate_out, stream_ptr=stream_ptr)
            _note("nobar")
            return
        _note("fallback", "epilogue_shape")
    except Exception as exc:
        _note("fallback", f"epilogue_exc:{type(exc).__name__}")
    if orig is not None:
        orig(routed_out, shared_down, gate_out, stream_ptr=stream_ptr)
    else:  # pragma: no cover
        raise RuntimeError("draft prenorm: original shared-expert epilogue unavailable")


#
# Fused shared-down GEMM + epilogue overlay on router fusion forward (M <= max_m)
#
def _get_scratch(device, M: int, E: int, I: int, H: int, k: int) -> SimpleNamespace:
    key = (str(device), M, E, I, H, k)
    cache = getattr(_ti, "_SCRATCH_CACHE", None)
    if cache is None:
        return _make_scratch(device, M, E, I, H, k)
    entry = cache.get(("_wave6", key))
    if entry is None:
        entry = _make_scratch(device, M, E, I, H, k)
        cache[("_wave6", key)] = entry
    return entry


def _make_scratch(device, M, E, I, H, k):
    return SimpleNamespace(
        router=torch.empty((M, E), dtype=torch.bfloat16, device=device),
        act=torch.empty((M, I), dtype=torch.bfloat16, device=device),
        gate=torch.empty((M,), dtype=torch.bfloat16, device=device),
        topk_weights=torch.empty((M, k), dtype=torch.float32, device=device),
        topk_ids=torch.empty((M, k), dtype=torch.int32, device=device),
    )


def _fused_forward_impl_wave6(runner, hidden_states, shared_experts_input, input_ids=None):
    orig = _ORIG_FUSED_IMPL
    if orig is None:
        raise RuntimeError("draft prenorm: no previous router fusion/I forward impl")
    try:
        import fused_router_patch as _tw  # type: ignore
    except Exception:
        _tw = None
    # Only handle router fusion-installed flow; otherwise delegate (nobar epilogue applies).
    if (
        _tw is None
        or _wsmall is None
        or _ti is None
        or not _wsmall.lib_available()
        or not getattr(orig, "_qwen4_track_w_router", False)
        or not _w6.lib_available()
    ):
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    if not _ti._dynamic_ok(hidden_states, shared_experts_input):
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    qm = getattr(runner, "_quant_method", None)
    if qm is None or getattr(qm, "is_monolithic", False) or getattr(qm, "has_unpadded_output", False):
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    try:
        if bool(runner._fused_output_is_reduced):
            return orig(runner, hidden_states, shared_experts_input, input_ids)
    except AttributeError:
        pass
    try:
        if bool(runner.do_naive_dispatch_combine):
            return orig(runner, hidden_states, shared_experts_input, input_ids)
    except Exception:
        pass
    router = getattr(runner, "router", None)
    ok, info = _tw._router_eligible(router, getattr(qm, "topk_indices_dtype", None), 256)
    if not ok:
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    k, renorm = info
    weights = _ti._get_weights(runner, hidden_states.device)
    E, I, H, stride = weights.E, weights.I, weights.H, weights.stride
    if E != 256 or int(hidden_states.shape[1]) != H:
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    M = int(hidden_states.shape[0])
    if M <= 0:
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    pad_ok, pad = _tw._padding_info(M, hidden_states)
    if not pad_ok:
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    scratch = _get_scratch(hidden_states.device, M, E, I, H, k)
    fused_out = torch.nn.functional.linear(hidden_states, weights.fused_weight)
    if fused_out.shape != (M, stride):
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    _wsmall.post_gemm_router(
        fused_out, scratch.router, scratch.act, scratch.gate,
        scratch.topk_weights, scratch.topk_ids,
        is_padding=pad, router_n=E, inter_n=I, k=k, renormalize=renorm,
    )
    routed_out = runner.routed_experts.forward_modular(
        x=hidden_states, topk_weights=scratch.topk_weights, topk_ids=scratch.topk_ids,
        shared_experts=None, shared_experts_input=None,
    )
    if (
        not isinstance(routed_out, torch.Tensor)
        or routed_out.shape != hidden_states.shape
        or routed_out.dtype != torch.bfloat16
        or not routed_out.is_contiguous()
    ):
        raise RuntimeError("unexpected routed expert output")
    use_fused = (
        M <= _fused_max_m()
        and I == 128
        and (H % 32) == 0
        and weights.down_weight.is_contiguous()
        and weights.down_weight.dtype == torch.bfloat16
        and tuple(weights.down_weight.shape) == (H, I)
    )
    if use_fused:
        try:
            _w6.fused_down_epilogue(routed_out, scratch.act, weights.down_weight, scratch.gate)
            _note("fused")
            return routed_out
        except Exception as exc:
            _note("fallback", f"fused_exc:{type(exc).__name__}")
    shared_down = torch.nn.functional.linear(scratch.act, weights.down_weight)
    if shared_down.shape != (M, H):
        raise RuntimeError("unexpected shared down output shape")
    _w6.epilogue_nobar(routed_out, shared_down, scratch.gate)
    _note("nobar")
    return routed_out


def install() -> bool:
    global _INSTALLED, _ORIG_EPILOGUE, _ORIG_FUSED_IMPL
    mode = _env_mode()
    if not mode:
        return False
    if _INSTALLED:
        return True
    if not _w6.lib_available():
        logger.warning("qwen4_musa: %s set but draft prenorm kernels missing", ENV_ENABLE)
        return False
    if _ti is None:
        logger.warning("qwen4_musa: draft prenorm requires shared-expert module; skipping")
        return False
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        try:
            from . import shared_expert_small as _tis  # type: ignore
        except Exception:
            logger.exception("qwen4_musa: moe_epilogue cannot import shared_expert_small")
            return False
        if not getattr(_tis.epilogue, "_qwen4_wave6_nobar", False):
            _ORIG_EPILOGUE = _tis.epilogue
            _epilogue_nobar._qwen4_wave6_nobar = True  # type: ignore[attr-defined]
            _epilogue_nobar._qwen4_wave6_orig = _ORIG_EPILOGUE  # type: ignore[attr-defined]
            _tis.epilogue = _epilogue_nobar
        else:
            _ORIG_EPILOGUE = getattr(_tis.epilogue, "_qwen4_wave6_orig", None)
        if mode == "fused":
            existing = getattr(_ti, "_fused_forward_impl", None)
            if callable(existing) and not getattr(existing, "_qwen4_wave6", False):
                _ORIG_FUSED_IMPL = existing
                _fused_forward_impl_wave6._qwen4_wave6 = True  # type: ignore[attr-defined]
                _fused_forward_impl_wave6._qwen4_wave6_orig = existing  # type: ignore[attr-defined]
                _ti._fused_forward_impl = _fused_forward_impl_wave6
            else:
                _ORIG_FUSED_IMPL = getattr(existing, "_qwen4_wave6_orig", existing)
        _INSTALLED = True
        logger.warning("qwen4_musa: installed MoE epilogue fusion (mode=%s)", mode)
        return True


__all__ = ["ENV_ENABLE", "install", "debug_stats", "_epilogue_nobar", "_fused_forward_impl_wave6"]
