#!/usr/bin/env python3
"""Track H env-gated integration hook: Custom AllReduce for TP GroupCoordinator.

Behavior
--------
When QWEN4_CUSTOM_AR=1 is set in the worker environment, this module patches
``vllm.distributed.parallel_state.GroupCoordinator.all_reduce`` class method.
The wrapper intercepts ONLY the configured TP group (world_size == 4 single
node, BF16 contiguous 2D hidden tensors of last dim 2048 / <= 393216 elems)
and dispatches to the /dev/shm pinned zero-copy custom allreduce in
``libqwen4_custom_ar.so`` via ``qcar_wrapper.CustomAllreduce``.

Everything else -- all_gather, reduce_scatter, broadcast, sends/recvs, other
groups, other dtypes/shapes/ranks, non-contiguous tensors, tensor > max
elems, init failure -- falls back to the original MCCL all_reduce unchanged.

Collective/lazy init
--------------------
The custom AR shared-memory object is created lazily on the first eligible
all_reduce (all 4 TP ranks call it in lockstep during vLLM warmup/profile,
before CUDA/MUSA graph capture).  Init includes a tiny [1,2048] warmup launch
so the kernel is loaded before graph capture.  The wrapper does no host sync
and passes GPU-resident sequence state to the kernel, so it is graph-capture
and graph-replay safe.

Integration (do NOT edit live shared files in Phase 1; copy/apply when ready):
  1) Keep this directory on sys.path (or copy patch_custom_ar.py,
     qcar_wrapper.py and libqwen4_custom_ar.so together), e.g. in
     /workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py after
     existing installs:
         if os.environ.get("QWEN4_CUSTOM_AR") == "1":
             try:
                 import sys as _sys
                 _hdir = "/workspace/qwen4_moe_plugin/track_h_custom_ar"
                 if _hdir not in _sys.path:
                     _sys.path.insert(0, _hdir)
                 import patch_custom_ar as _car_patch
                 _car_patch.install()
             except Exception:
                 logger.exception("qwen4_moe_plugin: failed to install Track H Custom AR")
  2) Launch with QWEN4_CUSTOM_AR=1.
     Optional knobs:
       QWEN4_CUSTOM_AR_SHM=/dev/shm/...     explicit shared-memory path
       QWEN4_CUSTOM_AR_MAX_ELEMS=393216      max numel handled by custom AR
       QWEN4_CUSTOM_AR_MIN_ELEMS=0           min numel handled by custom AR
       QWEN4_CUSTOM_AR_HIDDEN=2048           required last dim (0 disables filter)
       QWEN4_CUSTOM_AR_DISABLE_WARMUP=1      skip [1,2048] init warmup launch
     NOTE (measured): custom host-UVA AR is FASTER than MCCL for small decode
     tensors (e.g. [3,2048]: 0.032ms vs 0.110ms/op; [64,2048]: 0.103ms vs
     0.128ms) but SLOWER at [192,2048] (0.26ms vs 0.21ms/op).  Set
     QWEN4_CUSTOM_AR_MAX_ELEMS=131072 (64 rows) if you want the win region
     only; leave default 393216 to exercise the full target shape.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Optional

logger = logging.getLogger("qwen4_moe_plugin.custom_ar")

_ORIGINAL_ALL_REDUCE = None
_INSTALLED = False
_LIB_LOADED = False
_LOCK = threading.Lock()

_STATE = {
    "ar": None,
    "init_failed": False,
    "target_name": None,
    "target_checked": False,
    "warned": False,
}


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in (
        "1", "true", "yes", "on"
    )


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _import_car():
    global _LIB_LOADED
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from qcar_wrapper import CustomAllreduce, default_shm_path  # noqa: WPS433
    _LIB_LOADED = True
    return CustomAllreduce, default_shm_path


def _tp_group_name() -> Optional[str]:
    if _STATE["target_checked"]:
        return _STATE["target_name"]
    _STATE["target_checked"] = True
    try:
        from vllm.distributed import get_tp_group
        g = get_tp_group()
        name = getattr(g, "unique_name", None)
        if name is None and getattr(g, "device_communicator", None) is not None:
            name = getattr(g.device_communicator, "unique_name", None)
        _STATE["target_name"] = name
    except Exception:
        _STATE["target_name"] = None
    return _STATE["target_name"]


def _is_eligible(group: Any, tensor: Any) -> bool:
    try:
        import torch
        if tensor is None or not isinstance(tensor, torch.Tensor):
            return False
        if getattr(group, "world_size", 0) != 4:
            return False
        if tensor.dtype != torch.bfloat16:
            return False
        if not tensor.is_contiguous():
            return False
        if tensor.dim() != 2:
            return False
        n = int(tensor.numel())
        if n <= 0:
            return False
        min_elems = _env_int("QWEN4_CUSTOM_AR_MIN_ELEMS", 0)
        max_elems = _env_int("QWEN4_CUSTOM_AR_MAX_ELEMS", 393216)
        if n < min_elems or n > max_elems:
            return False
        hidden = _env_int("QWEN4_CUSTOM_AR_HIDDEN", 2048)
        if hidden > 0 and int(tensor.shape[-1]) != hidden:
            return False
        name = _tp_group_name()
        if name is not None and getattr(group, "unique_name", None) != name:
            return False
        # If TP group name could not be resolved, stay conservative and fall
        # back to the original collective rather than risk another 4-rank group.
        if name is None:
            return False
        return True
    except Exception:
        return False


def _ensure_ar(group: Any, ref_tensor: Any):
    if _STATE["init_failed"]:
        return None
    ar = _STATE["ar"]
    if ar is not None:
        return ar
    with _LOCK:
        if _STATE["init_failed"]:
            return None
        if _STATE["ar"] is not None:
            return _STATE["ar"]
        try:
            import torch
            CustomAllreduce, default_shm_path = _import_car()
            world = int(getattr(group, "world_size", 4))
            rank = int(getattr(group, "rank_in_group", 0))
            if rank < 0 or rank >= world:
                rank = int(torch.distributed.get_rank())
            try:
                device_id = int(torch.musa.current_device())
            except Exception:
                device_id = int(getattr(group, "local_rank", rank))
            tag = str(getattr(group, "unique_name", "tp"))
            shm_path = os.environ.get("QWEN4_CUSTOM_AR_SHM", "").strip() or default_shm_path(tag)
            ar = CustomAllreduce(rank=rank, world_size=world,
                                 device_id=device_id, shm_path=shm_path)
            # Preload kernel before graph capture with a tiny collective launch.
            if not _env_flag("QWEN4_CUSTOM_AR_DISABLE_WARMUP", "0"):
                dummy = torch.zeros((1, 2048), dtype=torch.bfloat16,
                                    device=ref_tensor.device)
                ar.all_reduce(dummy)
                torch.musa.synchronize()
                del dummy
            _STATE["ar"] = ar
            logger.warning(
                "qwen4_moe_plugin: installed Track H Custom AR rank=%d world=%d "
                "shm=%s", rank, world, shm_path)
            return ar
        except Exception as exc:
            _STATE["init_failed"] = True
            logger.warning("qwen4_moe_plugin: Custom AR init failed; falling back "
                           "to MCCL all_reduce: %s", exc)
            return None


def _wrapped_all_reduce(self, input_):
    orig = _ORIGINAL_ALL_REDUCE
    if orig is None:
        raise RuntimeError("patch_custom_ar: original all_reduce missing")
    try:
        if not _is_eligible(self, input_):
            return orig(self, input_)
        ar = _ensure_ar(self, input_)
        if ar is None:
            return orig(self, input_)
        return ar.all_reduce(input_)
    except Exception as exc:
        # Fallback on unexpected wrapper/kernel errors (e.g. shape/device
        # edge cases).  Log once and keep MCCL serving the collective.
        if not _STATE["warned"]:
            _STATE["warned"] = True
            logger.exception("qwen4_moe_plugin: Custom AR all_reduce failed; "
                             "falling back to MCCL: %s", exc)
        return orig(self, input_)


def install(group_coordinator_cls: Any = None) -> bool:
    """Install the env-gated Class-level all_reduce hook.

    Returns True if the patch is active, False if disabled/unavailable.
    Respects QWEN4_CUSTOM_AR=1 (default off).
    """
    global _ORIGINAL_ALL_REDUCE, _INSTALLED
    if not _env_flag("QWEN4_CUSTOM_AR", "0"):
        return False
    if _INSTALLED:
        return True
    try:
        if group_coordinator_cls is None:
            from vllm.distributed.parallel_state import GroupCoordinator
            group_coordinator_cls = GroupCoordinator
        _import_car()  # verify .so + wrapper loadable before patching
        _ORIGINAL_ALL_REDUCE = group_coordinator_cls.all_reduce
        if getattr(_ORIGINAL_ALL_REDUCE, "_qwen4_custom_ar_wrapper", False):
            _INSTALLED = True
            return True
        _wrapped_all_reduce._qwen4_custom_ar_wrapper = True  # type: ignore[attr-defined]
        group_coordinator_cls.all_reduce = _wrapped_all_reduce
        _INSTALLED = True
        logger.warning("qwen4_moe_plugin: Track H Custom AR hook installed "
                       "(QWEN4_CUSTOM_AR=1)")
        return True
    except Exception as exc:
        logger.warning("qwen4_moe_plugin: Track H Custom AR hook not installed: %s", exc)
        return False


def uninstall(group_coordinator_cls: Any = None) -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    try:
        if group_coordinator_cls is None:
            from vllm.distributed.parallel_state import GroupCoordinator
            group_coordinator_cls = GroupCoordinator
        if _ORIGINAL_ALL_REDUCE is not None:
            group_coordinator_cls.all_reduce = _ORIGINAL_ALL_REDUCE
    finally:
        _INSTALLED = False


__all__ = ["install", "uninstall"]
