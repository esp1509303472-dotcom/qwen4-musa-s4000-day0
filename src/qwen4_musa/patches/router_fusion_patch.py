# SPDX-License-Identifier: Apache-2.0
"""router fusion: fuse vLLM router softmax+top-k into shared-expert fused small-expert path.

Env-gated overlay for shared-expert's ``fused_small_expert_patch`` (shared-expert files are
not edited).  Install AFTER shared-expert's ``install()``:

    QWEN4_TRACK_I_FUSED_SMALL=1
    QWEN4_TRACK_W_ROUTER_FUSION=1

Per eligible MoE layer the shared-expert flow:

    fused F.linear([M,528])
      -> post_gemm_kernel (slice router logits / SwiGLU / shared gate)
      -> runner.router.select_experts (vLLM topkGating kernel)
      -> routed_experts.forward_modular
      -> shared down F.linear + epilogue

becomes:

    fused F.linear([M,528])
      -> fused_post_gemm_router_kernel (shared-expert outputs + vLLM-exact
         fp32 softmax + top-k ids/weights for E=256, k<=8)
      -> routed_experts.forward_modular
      -> shared down F.linear + epilogue

Guards / fallback to shared-expert's original ``_fused_forward_impl`` (which calls
``runner.router.select_experts``):
  * router is not a plain FusedTopKRouter (bias/grouped/custom/zero/simulator/EPLB)
  * router.scoring_func != "softmax", missing renormalize, top_k not in [1,8],
    global_num_experts != 256, EPLB/capture/replay/bias state present
  * topk_indices_dtype not None/int32
  * kernel/runtime shape or padding-mask invariant unsupported
  * any exception inside the fused kernel launch (shared-expert custom op then falls
    back to its original MoE forward)

The padding mask (``forward_context().is_padding``, when
``VLLM_MOE_SKIP_PADDING`` is enabled) is forwarded to the kernel so padding
rows get topk_ids=-1 exactly like vLLM topkGating.  Scratch buffers are cached
per (device, M, E, I, H, k); no allocation occurs during graph replay.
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
_TI_DIR = os.path.join(os.path.dirname(_DIR), "track_i_shared_expert_1d")
if _TI_DIR not in sys.path:
    sys.path.insert(0, _TI_DIR)

try:
    from . import router_fusion_small as _wsmall  # package-relative placement
except Exception:  # pragma: no cover - track-directory import
    from . import router_fusion_small as _wsmall  # type: ignore

try:
    from . import shared_expert_patch as _ti  # package-relative placement
except Exception:  # pragma: no cover - track-directory import
    try:
        from . import shared_expert_patch as _ti  # type: ignore
    except Exception:
        _ti = None  # type: ignore[assignment]

logger = logging.getLogger("qwen4_musa.track_w_router_fusion")

ENV_ENABLE = "QWEN4_TRACK_W_ROUTER_FUSION"
_TRUTHY = ("1", "true", "yes", "on")

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_ORIG_FUSED_IMPL = None
_SCRATCH_CACHE: dict = {}
_WARNED: set[str] = set()
_WARN_LOCK = threading.Lock()
_STATS = {"fast": 0, "fallback": 0, "reasons": {}}
_STATS_LOCK = threading.Lock()
_SKIP_PADDING_CACHE = None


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


def _note_fast() -> None:
    with _STATS_LOCK:
        _STATS["fast"] += 1


def _note_fallback(reason: str) -> None:
    with _STATS_LOCK:
        _STATS["fallback"] += 1
        _STATS["reasons"][reason] = _STATS["reasons"].get(reason, 0) + 1
    _warn_once(f"router fusion falling back ({reason})")


def debug_stats() -> dict:
    with _STATS_LOCK:
        return {
            "fast": _STATS["fast"],
            "fallback": _STATS["fallback"],
            "reasons": dict(_STATS["reasons"]),
            "scratch_cache": len(_SCRATCH_CACHE),
            "installed": _INSTALLED,
        }


def clear_caches() -> None:
    _SCRATCH_CACHE.clear()


def _moe_skip_padding() -> bool | None:
    """Mirror vllm.envs.VLLM_MOE_SKIP_PADDING; None if unavailable."""
    global _SKIP_PADDING_CACHE
    if _SKIP_PADDING_CACHE is not None:
        return _SKIP_PADDING_CACHE
    try:
        import vllm.envs as _envs

        _SKIP_PADDING_CACHE = bool(_envs.VLLM_MOE_SKIP_PADDING)
    except Exception:
        return None
    return _SKIP_PADDING_CACHE


def _padding_info(M: int, hidden_states: torch.Tensor):
    """Return (supported, is_padding_tensor_or_None).

    Mirrors FusedTopKRouter.vllm_topk_softmax's _get_padding_mask(): only use
    context.is_padding when VLLM_MOE_SKIP_PADDING is enabled.  If a mask is
    present but has an unexpected layout, report unsupported so the caller
    falls back to the original select_experts path instead of mislabeling rows.
    """
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except Exception:
        return False, None
    try:
        if not is_forward_context_available():
            return True, None
        ctx = get_forward_context()
        pad = getattr(ctx, "is_padding", None)
    except Exception:
        return False, None
    if pad is None:
        return True, None
    skip = _moe_skip_padding()
    if skip is None:
        return False, None
    if not skip:
        return True, None
    if not isinstance(pad, torch.Tensor):
        return False, None
    if pad.dtype != torch.bool:
        return False, None
    if pad.dim() != 1 or not pad.is_contiguous():
        return False, None
    if pad.device != hidden_states.device:
        return False, None
    if int(pad.numel()) < M:
        return False, None
    return True, pad


def _router_eligible(router, topk_indices_dtype, E: int):
    """Static router semantics check; returns (ok, info_or_reason)."""
    if router is None:
        return False, "missing_router"
    if "FusedTopKRouter" not in [c.__name__ for c in type(router).__mro__]:
        return False, f"router_type:{type(router).__name__}"
    if getattr(router, "scoring_func", None) != "softmax":
        return False, "scoring_func"
    if getattr(router, "eplb_state", None) is not None:
        return False, "eplb"
    if getattr(router, "capture_fn", None) is not None:
        return False, "capture_fn"
    if getattr(router, "_routing_replay_out", None) is not None:
        return False, "routing_replay"
    if getattr(router, "bias_vl", None) is not None:
        return False, "bias_vl"
    if getattr(router, "custom_routing_function", None) is not None:
        return False, "custom_routing"
    if getattr(router, "hash_indices_table", None) is not None:
        return False, "hash_routing"
    if getattr(router, "e_score_correction_bias", None) is not None:
        return False, "routing_bias"
    try:
        top_k = int(getattr(router, "top_k", 0))
    except Exception:
        return False, "top_k_invalid"
    if top_k < 1 or top_k > 8:
        return False, f"top_k_{top_k}"
    try:
        global_e = int(getattr(router, "global_num_experts", E))
    except Exception:
        return False, "global_experts_invalid"
    if E != 256 or global_e != 256:
        return False, f"experts_{E}_{global_e}"
    renorm = getattr(router, "renormalize", None)
    if not isinstance(renorm, bool):
        return False, "renormalize_missing"
    if topk_indices_dtype not in (None, torch.int32):
        return False, f"indices_dtype_{topk_indices_dtype}"
    return True, (top_k, renorm)


def _get_scratch(device, M: int, E: int, I: int, H: int, k: int) -> SimpleNamespace:
    dev_key = str(device)
    key = (dev_key, M, E, I, H, k)
    entry = _SCRATCH_CACHE.get(key)
    if entry is not None:
        return entry
    entry = SimpleNamespace(
        router=torch.empty((M, E), dtype=torch.bfloat16, device=device),
        act=torch.empty((M, I), dtype=torch.bfloat16, device=device),
        gate=torch.empty((M,), dtype=torch.bfloat16, device=device),
        topk_weights=torch.empty((M, k), dtype=torch.float32, device=device),
        topk_ids=torch.empty((M, k), dtype=torch.int32, device=device),
        pad_ref=None,
    )
    _SCRATCH_CACHE[key] = entry
    return entry


def _fused_forward_impl_w(
    runner,
    hidden_states: torch.Tensor,
    shared_experts_input: torch.Tensor,
    input_ids=None,
) -> torch.Tensor:
    """Replacement for fused_small_expert_patch._fused_forward_impl."""
    orig = _ORIG_FUSED_IMPL
    if orig is None or not _env_enabled() or not _wsmall.lib_available():
        if orig is None:
            raise RuntimeError("shared-expert fused small-expert patch is not available")
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    if _ti is None or getattr(_ti, "_small", None) is None or not _ti._small.lib_available():
        raise RuntimeError("shared-expert small kernels unavailable")
    if not _ti._dynamic_ok(hidden_states, shared_experts_input):
        raise RuntimeError("unsupported dtype/shape/layout")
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

    router = getattr(runner, "router", None)
    ok, info = _router_eligible(
        router, getattr(qm, "topk_indices_dtype", None), 256
    )
    if not ok:
        _note_fallback(info)
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    k, renorm = info

    weights = _ti._get_weights(runner, hidden_states.device)
    E, I, H, stride = weights.E, weights.I, weights.H, weights.stride
    if E != 256:
        _note_fallback(f"experts_{E}")
        return orig(runner, hidden_states, shared_experts_input, input_ids)
    if int(hidden_states.shape[1]) != H:
        raise RuntimeError("hidden size mismatch")
    M = int(hidden_states.shape[0])
    if M <= 0:
        raise RuntimeError("empty hidden_states batch")

    pad_ok, pad = _padding_info(M, hidden_states)
    if not pad_ok:
        _note_fallback("padding_mask_unsupported")
        return orig(runner, hidden_states, shared_experts_input, input_ids)

    scratch = _get_scratch(hidden_states.device, M, E, I, H, k)
    scratch.pad_ref = pad

    fused_out = torch.nn.functional.linear(hidden_states, weights.fused_weight)
    if fused_out.shape != (M, stride):
        raise RuntimeError("unexpected fused linear output shape")
    _wsmall.post_gemm_router(
        fused_out,
        scratch.router,
        scratch.act,
        scratch.gate,
        scratch.topk_weights,
        scratch.topk_ids,
        is_padding=pad,
        router_n=E,
        inter_n=I,
        k=k,
        renormalize=renorm,
    )

    routed_out = runner.routed_experts.forward_modular(
        x=hidden_states,
        topk_weights=scratch.topk_weights,
        topk_ids=scratch.topk_ids,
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
    _ti._small.epilogue(routed_out, shared_down, scratch.gate)
    _note_fast()
    return routed_out


_fused_forward_impl_w._qwen4_track_w_router = True  # type: ignore[attr-defined]


def install() -> bool:
    """Install router fusion router-fusion overlay on shared-expert (env-gated)."""
    global _INSTALLED, _ORIG_FUSED_IMPL
    if not _env_enabled():
        return False
    if _INSTALLED:
        return True
    if _ti is None:
        logger.warning(
            "qwen4_musa: %s set but shared-expert module is unavailable",
            ENV_ENABLE,
        )
        return False
    if not _wsmall.lib_available():
        logger.warning(
            "qwen4_musa: %s set but router fusion router kernel is unavailable (%s)",
            ENV_ENABLE,
            _wsmall._LIB_PATH,
        )
        return False
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        existing = getattr(_ti, "_fused_forward_impl", None)
        if getattr(existing, "_qwen4_track_w_router", False):
            _ORIG_FUSED_IMPL = existing._qwen4_track_w_orig
            _INSTALLED = True
            return True
        if not callable(existing):
            logger.warning(
                "qwen4_musa: router fusion could not find shared-expert _fused_forward_impl"
            )
            return False
        _ORIG_FUSED_IMPL = existing
        _fused_forward_impl_w._qwen4_track_w_orig = existing  # type: ignore[attr-defined]
        _ti._fused_forward_impl = _fused_forward_impl_w
        _INSTALLED = True
        if not getattr(_ti, "_INSTALLED", False):
            logger.warning(
                "qwen4_musa: installed router fusion overlay, but "
                "shared-expert install() has not run yet (set %s=1)",
                getattr(_ti, "ENV_ENABLE", "QWEN4_TRACK_I_FUSED_SMALL"),
            )
        else:
            logger.warning(
                "qwen4_musa: installed router fusion overlay "
                "(env %s=1; E=256 softmax/top-k fused into shared-expert post-GEMM)",
                ENV_ENABLE,
            )
        return True


__all__ = [
    "ENV_ENABLE",
    "install",
    "debug_stats",
    "clear_caches",
    "_router_eligible",
    "_get_scratch",
    "_fused_forward_impl_w",
]
