"""Selective MUSA full-graph replay stream sync: skip only draft speculator graphs.

MUSA needs a per-replay stream synchronize after a FULL graph replay to avoid
hangs (vLLM's base ``CudaGraphManager.run_fullgraph`` does
``current_stream().synchronize()`` under ``current_platform.is_musa()``).
Setting ``QWEN4_MUSA_GRAPH_SYNC=0`` skips it for every manager, which saves
~3.3 ms/step but crashes in the target model on this deployment.

This module implements the safer split via::

    QWEN4_MUSA_GRAPH_SYNC_MODE=target_only

which wraps ``CudaGraphManager.run_fullgraph`` so that:
  * ``SpeculatorCudaGraphManager`` (draft prefill + draft decode replays, 2 per
    proposal step) replays WITHOUT the MUSA stream synchronize;
  * every other manager (notably ``ModelCudaGraphManager`` target replay) keeps
    the original synchronize behaviour, including when the legacy
    ``QWEN4_MUSA_GRAPH_SYNC=0`` patch is also present (we restore target sync
    ourselves in that case).
All other values / unset leave vLLM behaviour untouched.

Integration
-----------
In qwen4_musa/__init__.py register() (after ``_patch_musa_graph_sync``)::

    try:
        import sys as _sys
        _d2 = ""
        if _d2 not in _sys.path:
            _sys.path.insert(0, _d2)
        import patch_musa_graph_sync_selective as _sync_mode
        _sync_mode.install()
    except Exception:
        logger.exception("qwen4_musa: failed to install selective MUSA graph sync")

Then run with ``QWEN4_MUSA_GRAPH_SYNC_MODE=target_only`` (leave
``QWEN4_MUSA_GRAPH_SYNC`` at "1" or unset).
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger("qwen4_musa.track_d2.graph_sync_selective")

ENV_MODE = "QWEN4_MUSA_GRAPH_SYNC_MODE"
_MODE_TARGET_ONLY = "target_only"

_LOCK = threading.Lock()
_INSTALLED = False


def _mode():
    raw = os.environ.get(ENV_MODE)
    if raw is None:
        return None
    return raw.strip().lower()


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    mode = _mode()
    if mode != _MODE_TARGET_ONLY:
        if mode not in (None, "", "0", "off", "false", "no", "none", "disabled", "all"):
            logger.warning(
                "qwen4_musa: unknown %s=%r (expected 'target_only'); ignored",
                ENV_MODE, mode,
            )
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            from vllm.v1.worker.gpu import cudagraph_utils as cg
            from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
                SpeculatorCudaGraphManager,
            )
        except Exception:
            logger.exception(
                "qwen4_musa: cannot import graph managers for selective sync"
            )
            return False
        orig = cg.CudaGraphManager.run_fullgraph
        if getattr(orig, "_qwen4_sync_mode_wrapped", False):
            _INSTALLED = True
            return True

        def _target_or_other(self, desc):
            if getattr(orig, "_qwen4_no_musa_sync", False):
                # Legacy QWEN4_MUSA_GRAPH_SYNC=0 replaced base run_fullgraph
                # with a replay-only wrapper.  Restore the MUSA sync for
                # target/non-speculator managers ourselves.
                assert desc.cg_mode == cg.CUDAGraphMode.FULL, (
                    f"Expected FULL mode, got {desc.cg_mode}"
                )
                assert desc in self.graphs, f"No cudagraph for {desc}"
                cg.get_offloader().sync_prev_onload()
                self.graphs[desc].replay()
                if cg.current_platform.is_musa():
                    cg.current_stream().synchronize()
                return
            return orig(self, desc)

        def run_fullgraph(self, desc):
            if isinstance(self, SpeculatorCudaGraphManager):
                # Draft prefill / fused draft decode replay: mirror the base
                # method but skip the MUSA stream synchronize.
                assert desc.cg_mode == cg.CUDAGraphMode.FULL, (
                    f"Expected FULL mode, got {desc.cg_mode}"
                )
                assert desc in self.graphs, f"No cudagraph for {desc}"
                cg.get_offloader().sync_prev_onload()
                self.graphs[desc].replay()
                return
            return _target_or_other(self, desc)

        run_fullgraph._qwen4_sync_mode_wrapped = True
        run_fullgraph._qwen4_orig_run_fullgraph = orig
        cg.CudaGraphManager.run_fullgraph = run_fullgraph
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: enabled selective MUSA graph sync mode "
            "(target_only: skip SpeculatorCudaGraphManager replay sync, keep target sync)"
        )
        return True


__all__ = ["ENV_MODE", "install"]
