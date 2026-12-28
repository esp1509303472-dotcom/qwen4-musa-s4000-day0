"""Select barrier-class-aligned shared libraries for mp_22 MUSA Graph replay.

On mp_22, adjacent launches across the barrier / no-barrier scheduling class
boundary incur a ~19 us stall. When QWEN4_W6_DUMMY_SMEM=1 is set, this module
switches the wrapper library paths to the -DMUSA_BARRIER_ALIGN=1 builds.
"""
from __future__ import annotations

import logging
import os

from . import paths

logger = logging.getLogger("qwen4_musa.barrier_align")
_INSTALLED = False

_ALIGNED_TARGETS = (
    ("qwen4_musa.patches.router_fusion_small", "_LIB_PATH", "_LIB", "libqwen4_router_fusion_aligned.so"),
    ("qwen4_musa.patches.qsa_epilogue_fp8", "_LIB_PATH", "_LIB", "libqsa_epilogue_fp8_aligned.so"),
    ("qwen4_musa.patches.fast_moe", "_LIB_PATH", "_LIB", "libqwen4_fast_moe_aligned.so"),
    ("qwen4_musa.patches.qsa_sparse_wmma", "_LIB_PATH", "_LIB", "libqsa_sparse_wmma_aligned.so"),
    ("qwen4_musa.patches.hc_fused", "_LIB_LARGE_PATH", "_LIB_LARGE", "libhc_fused_large_aligned.so"),
)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def install() -> bool:
    global _INSTALLED
    if not _env_on("QWEN4_W6_DUMMY_SMEM"):
        return False
    if _INSTALLED:
        return True

    import importlib

    targets = list(_ALIGNED_TARGETS)
    if _env_on("QWEN4_ALIGN_SHARED_SMALL"):
        targets.append(
            ("qwen4_musa.patches.shared_expert_small", "_LIB_PATH", "_LIB", "libqwen4_shared_small_aligned.so")
        )

    switched: list[str] = []
    for mod_name, path_attr, handle_attr, lib_file in targets:
        so_path = paths.lib_path(lib_file)
        if not os.path.isfile(so_path):
            logger.warning("barrier_align: missing %s (run build.sh)", so_path)
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            logger.exception("barrier_align: failed to import %s", mod_name)
            continue
        if hasattr(mod, path_attr) and hasattr(mod, handle_attr):
            setattr(mod, path_attr, so_path)
            setattr(mod, handle_attr, None)
            switched.append(mod_name.rsplit(".", 1)[-1])

    _INSTALLED = True
    logger.info("qwen4_musa: barrier-aligned libraries enabled for %s", ", ".join(switched) or "none")
    return True


__all__ = ["install"]
