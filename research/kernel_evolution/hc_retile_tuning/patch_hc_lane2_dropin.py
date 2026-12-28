"""Env-gated drop-in loader for retiled HC lane2 HC wrapper.

Enable:
    export QWEN4_HC_LANE2=1          # master switch (default off)
    export QWEN4_HC_LANE2_UPGATE=1   # optional; default on (fused up+gate M<=64)

At plugin startup (after modules path setup, and AFTER the lane-packed HC
QWEN4_HC_LANE_PACKED preload block if that env remains set):

    import sys
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_hh_hc_retile")
    import patch_hc_lane2_dropin
    patch_hc_lane2_dropin.install()

or load `hc_fused.py` from this directory directly by path into
sys.modules["hc_fused"] before HC/QSA patch_hc_qsa_fused.install().
When QWEN4_HC_LANE2 is unset/false, install() is a no-op.
"""
import importlib.util as _ilu
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def env_on(name: str = "QWEN4_HC_LANE2") -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def install(enable: bool | None = None):
    if enable is None:
        enable = env_on()
    if not enable:
        return False
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    spec = _ilu.spec_from_file_location("hc_fused", os.path.join(_HERE, "hc_fused.py"))
    mod = _ilu.module_from_spec(spec)
    sys.modules["hc_fused"] = mod
    spec.loader.exec_module(mod)
    return True


if __name__ == "__main__":
    print("installed" if install() else "disabled (set QWEN4_HC_LANE2=1)")
