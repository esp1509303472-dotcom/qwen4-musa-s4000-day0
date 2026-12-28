"""Env-gated drop-in wiring for lane-packed HC lane-packed HC down GEMM.

Isolation: this file lives under track_y_hc_lanepacked and does NOT modify
HC/QSA originals.  To enable in HC/QSA / plugin:

Option A (no edits to HC/QSA): at plugin startup, before creating MUSAGraphs:
    import os, sys
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_y_hc_lanepacked")
    import patch_hc_lane_dropin
    patch_hc_lane_dropin.install()
and export QWEN4_HC_LANE_PACKED=1.
`install()` imports track_f hc_fused and switches only its _LIB_WMMA_PATH to
track_y/libhc_wmma_lane.so (same ctypes ABI/signature, same splits/workspace).
When QWEN4_HC_LANE_PACKED is unset/false, install() is a no-op and HC/QSA's
original library is used unchanged.

Option B (edit one line in hc_fused.py):
    _LANE_PACKED = os.environ.get("QWEN4_HC_LANE_PACKED", "").strip().lower() in ("1", "true", "yes", "on")
    _LIB_WMMA_PATH = (os.path.join(_HERE, "libhc_wmma_lane.so") if _LANE_PACKED
                      else os.path.join(_HERE, "libhc_fused_wmma.so"))

Library ABI exported by libhc_wmma_lane.so:
  int hc_wmma_down_launch(A, B, partial, lora, inj, M, N, use_combine, splits, stream)
  (identical signature/argument order to HC/QSA libhc_fused_wmma.so; also
   exports hc_lane_down_launch, hc_lane_gemm_only, hc_lane_epi_only and a
   compatibility stub hc_wmma_up_gate_launch returning -83; hc_fused.py uses
   MUDNN for the up GEMM and never calls the up stub.)
No new global workspace is required: partial buffer size/splits remain
splits*M*272 fp32 exactly as HC/QSA.  Kernels are deterministic/capture-safe
(no host sync, no atomics, no allocations).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_LANE_SO = os.path.join(_HERE, "libhc_wmma_lane.so")
_TRACK_F = "/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue"


def env_on(name: str = "QWEN4_HC_LANE_PACKED") -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def install(enable: bool | None = None, hc_fused_module=None):
    if enable is None:
        enable = env_on()
    if not enable:
        return False
    if hc_fused_module is None:
        # Prefer HC/QSA module if already importable; otherwise our lane-packed HC copy.
        if _TRACK_F not in sys.path:
            sys.path.insert(0, _TRACK_F)
        try:
            import hc_fused as hc_fused_module
        except Exception:
            if _HERE not in sys.path:
                sys.path.insert(0, _HERE)
            import hc_fused as hc_fused_module
    hc_fused_module._LIB_WMMA_PATH = _LANE_SO
    hc_fused_module._LIB_WMMA = None
    return True


__all__ = ["install", "env_on"]
