"""MTP draft fc_embedding/fc_hidden: eliminate per-step TP all_gathers (MTP draft).

Qwen4ExpMTP builds ``fc_embedding`` and ``fc_hidden`` as
``ColumnParallelLinear(2048, 2048, gather_output=True, bias=False,
return_bias=False)``.  On TP4 each rank computes a local ``[T, 512]`` shard and
all-gathers to ``[T, 2048]`` on every draft forward (2 all-gathers for draft
prefill + 2 per draft decode step = 4-6 per proposal step, for k=2/3).

Since these two projections are tiny (2 x [2048, 2048] BF16 = 16 MB total),
this module gathers their weights ONCE after model load into full ``[2048,2048]``
matrices on every TP rank and replaces ``forward`` with a local
``torch.nn.functional.linear``.  On MUSA the full linear is bit-identical to
shard-local F.linear followed by rank-order concat (verified on GPU2 with the
actual checkpoint weights for M=192/64 and 3-D [M,4,2048] inputs:
max_diff=0.0), and removes all per-step draft TP communication for these two
layers.  Only the MTP draft model's modules are touched; target untouched.

Environment
-----------
QWEN4_MTP_DRAFT_FC_LOCAL   default "1" when install() is called; 0 disables.

Integration
-----------
In qwen4_musa/__init__.py register() (after plugin/FastMoE patches)::

    if os.environ.get("QWEN4_MTP_DRAFT_FC_LOCAL", "1").strip().lower() not in ("0","off","false","no","none","disabled"):
        try:
            import sys as _sys
            _d2 = ""
            if _d2 not in _sys.path:
                _sys.path.insert(0, _d2)
            import patch_mtp_draft_fc_local as _fc_local
            _fc_local.install()
        except Exception:
            logger.exception("qwen4_musa: failed to install MTP draft fc local-linear patch")

The hook wraps ``TargetDependentARSpeculator.load_model`` and runs after draft
weights are loaded on device (all TP ranks execute the same single all_gather).
"""

from __future__ import annotations

import logging
import os
import threading
import types

logger = logging.getLogger("qwen4_musa.track_d2.mtp_draft_fc_local")

ENV_ENABLE = "QWEN4_MTP_DRAFT_FC_LOCAL"
_OFF = ("", "0", "off", "false", "no", "none", "disabled")

_LOCK = threading.Lock()
_INSTALLED = False
_TORCH = None

_EXPECTED_DIM = 2048
_TARGET_ATTRS = ("fc_embedding", "fc_hidden")


def _env_enabled(default=True):
    raw = os.environ.get(ENV_ENABLE)
    if raw is None:
        return default
    return raw.strip().lower() not in _OFF


def _optimize_module(name, module, tp_group):
    import torch
    import torch.nn.functional as F

    if module is None:
        return False
    if getattr(module, "_qwen4_fc_local_optimized", False):
        return True
    if not bool(getattr(module, "gather_output", False)):
        logger.warning(
            "qwen4_musa: MTP draft %s gather_output=False; fc-local skipped", name
        )
        return False
    if getattr(module, "bias", None) is not None:
        logger.warning(
            "qwen4_musa: MTP draft %s has bias; fc-local skipped", name
        )
        return False
    if bool(getattr(module, "skip_bias_add", False)) or bool(
        getattr(module, "return_bias", False)
    ):
        logger.warning(
            "qwen4_musa: MTP draft %s bias-return mode unsupported; fc-local skipped",
            name,
        )
        return False
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        logger.warning(
            "qwen4_musa: MTP draft %s weight is not 2D; fc-local skipped", name
        )
        return False
    tp_size = int(getattr(module, "tp_size", 0) or 0)
    input_size = int(getattr(module, "input_size", 0) or 0)
    output_size = int(getattr(module, "output_size", 0) or 0)
    if tp_size <= 1:
        return False
    if input_size != _EXPECTED_DIM or output_size != _EXPECTED_DIM:
        logger.warning(
            "qwen4_musa: MTP draft %s dims (%d,%d) != (%d,%d); fc-local skipped",
            name, input_size, output_size, _EXPECTED_DIM, _EXPECTED_DIM,
        )
        return False
    if tuple(weight.shape) != (output_size // tp_size, input_size):
        logger.warning(
            "qwen4_musa: MTP draft %s weight shape %s != expected (%d,%d); fc-local skipped",
            name, tuple(weight.shape), output_size // tp_size, input_size,
        )
        return False
    if weight.dtype != torch.bfloat16:
        logger.warning(
            "qwen4_musa: MTP draft %s weight dtype %s != bf16; fc-local skipped",
            name, weight.dtype,
        )
        return False
    if tp_group is None:
        try:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
        except Exception:
            logger.exception(
                "qwen4_musa: cannot resolve TP group for MTP fc-local"
            )
            return False
    group_size = int(getattr(tp_group, "world_size", 0) or 0)
    if group_size <= 1:
        return False
    if group_size != tp_size:
        logger.warning(
            "qwen4_musa: MTP draft %s tp_size=%d != group world_size=%d; fc-local skipped",
            name, tp_size, group_size,
        )
        return False
    local_w = weight.detach().contiguous()
    try:
        full = tp_group.all_gather(local_w, dim=0)
    except Exception:
        logger.exception(
            "qwen4_musa: MTP draft %s weight all_gather failed; fc-local skipped",
            name,
        )
        return False
    if isinstance(full, (tuple, list)):
        full = torch.cat(list(full), dim=0)
    if not isinstance(full, torch.Tensor):
        logger.warning(
            "qwen4_musa: MTP draft %s all_gather returned %s; fc-local skipped",
            name, type(full).__name__,
        )
        return False
    if tuple(full.shape) != (output_size, input_size) or full.dtype != weight.dtype:
        logger.warning(
            "qwen4_musa: MTP draft %s gathered weight %s/%s invalid; fc-local skipped",
            name, tuple(full.shape), full.dtype,
        )
        return False
    if full.device != weight.device:
        full = full.to(weight.device)
    full = full.contiguous()
    # Sanity check: rank-order concat must place this rank's shard at its slot.
    rank = int(getattr(module, "tp_rank", getattr(tp_group, "rank_in_group", 0)) or 0)
    rows = int(local_w.shape[0])
    if rank < 0 or (rank + 1) * rows > full.shape[0] or not torch.equal(
        full[rank * rows : (rank + 1) * rows], local_w
    ):
        logger.warning(
            "qwen4_musa: MTP draft %s all_gather ordering mismatch at rank=%d; fc-local skipped",
            name, rank,
        )
        return False
    new_param = torch.nn.Parameter(full, requires_grad=False)
    module.register_parameter("weight", new_param)
    module.gather_output = False

    def _local_forward(self, input_):
        return F.linear(input_, self.weight)

    module.forward = types.MethodType(_local_forward, module)
    module._qwen4_fc_local_optimized = True
    logger.warning(
        "qwen4_musa: MTP draft %s gathered full weight %s and replaced "
        "TP all_gather forward with local F.linear", name, tuple(full.shape),
    )
    return True


def optimize_draft_model(draft_model, tp_group=None):
    """Post-load optimizer: gather fc_embedding/fc_hidden weights to full local."""
    if not _env_enabled():
        return 0
    import torch

    inner = getattr(draft_model, "model", draft_model)
    patched = 0
    for name in _TARGET_ATTRS:
        module = getattr(inner, name, None)
        if module is None:
            continue
        try:
            if _optimize_module(name, module, tp_group):
                patched += 1
        except Exception:
            logger.exception(
                "qwen4_musa: MTP draft %s fc-local optimization failed", name
            )
    return patched


def _install_load_model_hook():
    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            TargetDependentARSpeculator,
        )
    except Exception:
        logger.exception(
            "qwen4_musa: cannot import TargetDependentARSpeculator for fc-local hook"
        )
        return False
    orig = TargetDependentARSpeculator.load_model
    if getattr(orig, "_qwen4_mtp_fc_local_hook", False):
        return True

    def load_model(self, target_model):
        ret = orig(self, target_model)
        try:
            model = getattr(self, "model", None)
            if model is not None:
                optimize_draft_model(model)
        except Exception:
            logger.exception(
                "qwen4_musa: MTP draft fc-local post-load optimization failed"
            )
        return ret

    load_model._qwen4_mtp_fc_local_hook = True
    TargetDependentARSpeculator.load_model = load_model
    return True


def install():
    global _INSTALLED, _TORCH
    if _INSTALLED:
        return True
    if not _env_enabled(default=True):
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            import torch
        except Exception:
            logger.exception("qwen4_musa: MTP fc-local torch import failed")
            return False
        _TORCH = torch
        if not _install_load_model_hook():
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: installed MTP draft fc_embedding/fc_hidden local-linear patch"
        )
        return True


__all__ = ["ENV_ENABLE", "install", "optimize_draft_model"]
