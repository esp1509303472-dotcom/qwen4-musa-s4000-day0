"""Exact integration patch for Wave6 native RMSNormGated (env-gated drop-in).

Add this block to /workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py
right after the existing QWEN4_FAST_GDN / fused GDN install block (around line 943):

    if os.environ.get("QWEN4_GDN_NATIVE_NORM", "0").strip().lower() in ("1", "true", "yes", "on"):
        try:
            import sys as _sys
            _ndir = "/workspace/qwen4_moe_plugin/wave6_gdn_normfuse"
            if _ndir not in _sys.path:
                _sys.path.insert(0, _ndir)
            import gdn_normfuse as _gdn_normfuse
            _gdn_normfuse.install()
            logger.warning("qwen4_moe_plugin: installed Wave6 native RMSNormGated patch")
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to install Wave6 native RMSNormGated patch")

Launch env:
    export QWEN4_GDN_NATIVE_NORM=1
    # optional: also patch RMSNormGated.forward_cuda globally (same guarded semantics)
    # export QWEN4_GDN_NATIVE_NORM_CLASS=1

Fallback: if any guard condition fails (dtype/shape/group_size/activation/etc.)
the original vLLM RMSNormGated Triton/FLA path is called unchanged. The original
fused GDN full-fusion spec-decode path (QWEN4_FAST_GDN=1) is untouched and remains
the primary fast path; this patch covers _output_projection whenever fused GDN
full fusion does not run (e.g. non-pure-spec-decode batches / fallback).
"""
from __future__ import annotations

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)


def install(force: bool = False):
    import gdn_normfuse
    return gdn_normfuse.install(force=force)


def uninstall():
    import gdn_normfuse
    gdn_normfuse.uninstall()
