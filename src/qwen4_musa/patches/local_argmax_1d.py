# SPDX-License-Identifier: Apache-2.0
"""shared-expert: 1D contiguous packed local-argmax TP reduction for greedy sampling.

Drop-in overlay for ``qwen4_musa/patch_lmhead_greedy.py``
(do not edit the live file; install from the plugin registration path when
``QWEN4_LOCAL_ARGMAX_1D=1``).

Instead of two sequential all-gathers (values + int32 ids) or the known-unsafe
2D ``[N, 2]`` ``dim=-1`` all-gather on MUSA, this module packs each rank's
local greedy result into ONE flat contiguous 1D int32 tensor of shape ``[2*N]``:

    packed_1d = torch.cat(
        [local_vals.float().view(torch.int32), global_idx.to(torch.int32)],
        dim=0,
    )

It calls ``group.all_gather(packed_1d, dim=0)`` once, reshapes the rank-major
contiguous result as ``view(tp_size, 2, N)`` (rank, {vals_bits, ids}, token),
reinterprets the value bits back to float32, and reduces with simple contiguous
ops (no ``movedim`` / stride-2 2D layout tricks).  Exact first-rank/first-index
tie semantics match full-vocabulary ``max(dim=-1)``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger("qwen4_musa.local_argmax_1d")

ENV_ENABLE = "QWEN4_LOCAL_ARGMAX_1D"

try:  # package import (if placed next to patch_lmhead_greedy.py)
    from . import lmhead_greedy as _base
except Exception:  # track-directory / standalone import
    try:
        from . import lmhead_greedy as _base  # type: ignore
    except Exception:
        _base = None  # type: ignore[assignment]

_ORIGINAL: Optional[Callable[..., Any]] = None
_INSTALLED = False


def _default_get_tp_group():
    from vllm.distributed import get_tp_group

    return get_tp_group()


def _resolve_head_local(model):
    if model is None:
        return None, None
    lp = getattr(model, "logits_processor", None)
    lm = getattr(model, "lm_head", None)
    if lp is not None and lm is not None:
        return lp, lm
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        lp = getattr(language_model, "logits_processor", None)
        lm = getattr(language_model, "lm_head", None)
        if lp is not None and lm is not None:
            return lp, lm
    return None, None


def _warn(warn_fn, message: str, exc_info: bool = False) -> None:
    if warn_fn is not None:
        try:
            warn_fn(message, exc_info=exc_info)
            return
        except TypeError:
            try:
                warn_fn(message)
                return
            except Exception:
                pass
        except Exception:
            pass
    if _base is not None and hasattr(_base, "_warn_once"):
        try:
            _base._warn_once(message, exc_info=exc_info)
            return
        except Exception:
            pass
    logger.warning("qwen4_musa: %s", message, exc_info=exc_info)


def local_argmax_ids_1d(
    model,
    hidden_states,
    spec_step_idx: int = 0,
    *,
    torch_module=None,
    get_tp_group_fn: Optional[Callable[[], Any]] = None,
    warn_fn: Optional[Callable[..., None]] = None,
    fallback_fn: Optional[Callable[..., Any]] = None,
):
    """Return global greedy token ids using ONE flat 1D packed all_gather.

    Returns None on unsupported conditions or collective failure so the caller
    falls back to vLLM's original full-logits sampling path.
    """
    torch = torch_module
    if torch is None and _base is not None:
        torch = getattr(_base, "_torch", None)
    if torch is None:
        try:
            import torch as _t

            torch = _t
        except Exception:
            return None
    if model is None or hidden_states is None:
        return None
    if hidden_states.ndim != 2:
        return None
    n_rows = int(hidden_states.shape[0])
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)

    if _base is not None and hasattr(_base, "_resolve_head"):
        lp, lm = _base._resolve_head(model)
    else:
        lp, lm = _resolve_head_local(model)
    if lp is None or lm is None:
        return None
    if getattr(lp, "logits_as_input", False):
        return None

    scale = float(getattr(lp, "scale", 1.0))
    if scale <= 0.0 and scale != 1.0:
        return None

    logits = lp._apply_head(lm, hidden_states, None)
    if getattr(lp, "soft_cap", None) is not None:
        logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
    if scale != 1.0:
        logits = logits * scale

    num_pad = int(getattr(lm.shard_indices, "num_org_vocab_padding", 0) or 0)
    if num_pad > 0:
        logits = logits.clone()
        logits[..., -num_pad:] = -float("inf")

    local_vals, local_idx = logits.max(dim=-1)
    start = int(getattr(lm.shard_indices, "org_vocab_start_index", 0))
    global_idx = local_idx.to(torch.int64) + start
    tp_size = int(getattr(lm, "tp_size", 1) or 1)
    d2t = getattr(model, "draft_id_to_target_id", None)
    if tp_size <= 1:
        if d2t is not None:
            global_idx = global_idx + d2t[global_idx]
        return global_idx.to(torch.int64)

    id_bound = start + int(logits.shape[-1])
    if id_bound >= (1 << 31):
        if fallback_fn is not None:
            return fallback_fn(model, hidden_states, spec_step_idx)
        return None

    try:
        vals_f = local_vals.float().contiguous().reshape(-1)
        vals_i32 = vals_f.view(torch.int32)
        ids_i32 = global_idx.to(torch.int32).contiguous().reshape(-1)
        if int(vals_i32.numel()) != n_rows or int(ids_i32.numel()) != n_rows:
            return None
        # One flat contiguous 1D int32 tensor, shape [2*N]: [all value bits, all ids].
        packed_1d = torch.cat([vals_i32, ids_i32], dim=0)
        if packed_1d.ndim != 1 or int(packed_1d.shape[0]) != 2 * n_rows or not packed_1d.is_contiguous():
            return None

        if get_tp_group_fn is None:
            if _base is not None and hasattr(_base, "_get_tp_group"):
                get_tp_group_fn = _base._get_tp_group
            else:
                get_tp_group_fn = _default_get_tp_group
        group = get_tp_group_fn()
        # Single 1D dim=0 gather: rank-major contiguous chunks of length 2*N.
        gathered = group.all_gather(packed_1d, dim=0)
        if (
            not isinstance(gathered, torch.Tensor)
            or gathered.ndim != 1
            or int(gathered.shape[0]) != 2 * tp_size * n_rows
            or gathered.dtype != torch.int32
        ):
            _warn(
                warn_fn,
                f"unexpected packed 1D all_gather result "
                f"(shape={getattr(gathered, 'shape', None)}, dtype={getattr(gathered, 'dtype', None)})",
            )
            return None
        gathered = gathered.contiguous()
        # Rank-major [tp, 2, N]: index 0 = value bit patterns, index 1 = ids.
        packed_view = gathered.view(tp_size, 2, n_rows)
        vals_bits = packed_view[:, 0, :].contiguous()
        ids = packed_view[:, 1, :].contiguous()
        vals = vals_bits.view(torch.float32)
        # PyTorch argmax returns the first maximal index on MUSA/CPU; this
        # preserves the original plugin's first-rank tie-breaking.
        max_rank = vals.argmax(dim=0, keepdim=False)  # [N], int64
        top = ids.gather(0, max_rank.unsqueeze(0)).squeeze(0).to(torch.int64)
    except Exception:
        _warn(warn_fn, "1D packed local-argmax TP reduction failed", exc_info=True)
        return None

    if d2t is not None:
        top = top + d2t[top]
    return top.to(torch.int64)


def install() -> bool:
    """Monkeypatch patch_lmhead_greedy._model_local_argmax_ids in place."""
    global _ORIGINAL, _INSTALLED
    if _base is None:
        logger.warning("1D local-argmax: base module unavailable")
        return False
    if _INSTALLED or getattr(_base._model_local_argmax_ids, "_qwen4_local_argmax_1d", False):
        _INSTALLED = True
        return True
    original = _base._model_local_argmax_ids
    _ORIGINAL = original

    def _replacement(model, hidden_states, spec_step_idx: int = 0):
        try:
            out = local_argmax_ids_1d(
                model,
                hidden_states,
                spec_step_idx,
                torch_module=getattr(_base, "_torch", None),
                get_tp_group_fn=getattr(_base, "_get_tp_group", None),
                warn_fn=getattr(_base, "_warn_once", None),
                fallback_fn=original,
            )
            if out is not None:
                return out
        except Exception:
            try:
                _base._warn_once(
                    "1D packed local-argmax overlay failed; using original helper",
                    exc_info=True,
                )
            except Exception:
                pass
        return None

    _replacement._qwen4_local_argmax_1d = True  # type: ignore[attr-defined]
    _base._model_local_argmax_ids = _replacement
    _INSTALLED = True
    logger.warning(
        "qwen4_musa: enabled 1D contiguous packed local-argmax "
        "(single flat dim=0 all_gather, layout [tp,2,N])"
    )
    return True


def restore() -> None:
    """Restore the original base helper (tests)."""
    global _INSTALLED, _ORIGINAL
    if _base is not None and _ORIGINAL is not None:
        _base._model_local_argmax_ids = _ORIGINAL
    _INSTALLED = False
    _ORIGINAL = None


__all__ = ["ENV_ENABLE", "local_argmax_ids_1d", "install", "restore"]
