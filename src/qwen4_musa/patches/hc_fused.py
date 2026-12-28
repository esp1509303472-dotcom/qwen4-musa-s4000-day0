"""retiled HC ctypes wrapper for fused MUSA HyperConnection kernels.

Drop-in for HC hc_fused.py; owns libhc_wmma_lane.so,
libhc_fused_large.so and libhc_fused_small.so (small-M copy).

Two paths (auto-dispatched by M):
  * M <= 8  : 3-kernel small-M path from libhc_fused_small.so
              (combine_norm -> down+SiLU -> up+gate_mix)
  * M >  8  : 4-stage large-M path from libhc_fused_large.so
              (combine_norm -> split-K down+SiLU -> up GEMM -> gate_mix)
              tuned for Qwen4 production verify/draft shapes M=64/192/256.

Supported layout: hc_count=4, hidden_size=2048, hyper_hidden_size=8192,
hc_lowrank=256, BF16 contiguous tensors (injection may be row-strided), on
MUSA.  Callers must fall back to original ops when ``hc_supported`` is False.
"""
from __future__ import annotations

from ..paths import lib_path as _lib_path

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_SMALL_PATH = _lib_path("libhc_fused_small.so")
_LIB_LARGE_PATH = _lib_path("libhc_fused_large.so")
# retiled lane-packed HC wrapper: always uses libhc_wmma_lane.so + libhc_fused_large.so
# (retiled bitwise-identical down GEMM, fast 1-col epilogue, no-sync dummy
#  shared-memory fix for epilogue/gate, fused up+gate for M<=64).
_LIB_WMMA_PATH = _lib_path("libhc_wmma_lane.so")
_HH_UPGATE = os.environ.get("QWEN4_HC_LANE2_UPGATE", "1").strip().lower() in ("1", "true", "yes", "on")
_HH_UPGATE_MAX_M = 64
_LIB_SMALL = None
_LIB_LARGE = None
_LIB_WMMA = None

_HC = 4
_HIDDEN = 2048
_HYPER = 8192
_LORA = 256
_MAX_M_SMALL = 8
_MAX_M_LARGE = 1024
_WORKSPACE_CACHE: dict = {}
_INTERNAL_CACHE: dict = {}


def _get_lib():
    global _LIB_SMALL
    if _LIB_SMALL is None:
        lib = ctypes.CDLL(_LIB_SMALL_PATH)
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.hc_combine_norm_launch.argtypes = [P, P, P, P, P, P, I, I, F, P]
        lib.hc_combine_norm_launch.restype = I
        lib.hc_down_silu_launch.argtypes = [P, P, P, P, I, I, I, P]
        lib.hc_down_silu_launch.restype = I
        lib.hc_up_gate_mix_launch.argtypes = [P, P, P, P, I, P]
        lib.hc_up_gate_mix_launch.restype = I
        lib.hc_fused_site_launch.argtypes = [
            P, P, P, P, P, P, P, P, P, P, P, I, I, I, I, F, P,
        ]
        lib.hc_fused_site_launch.restype = I
        _LIB_SMALL = lib
    return _LIB_SMALL


def _get_lib_large():
    global _LIB_LARGE
    if _LIB_LARGE is None:
        lib = ctypes.CDLL(_LIB_LARGE_PATH)
        P, I, I64, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
        lib.hc_large_combine_norm_launch.argtypes = [
            P, P, P, I64, P, P, P, I, I, F, P,
        ]
        lib.hc_large_combine_norm_launch.restype = I
        lib.hc_large_down_launch.argtypes = [P, P, P, P, P, I, I, I, I, P]
        lib.hc_large_down_launch.restype = I
        lib.hc_large_up_launch.argtypes = [P, P, P, I, P]
        lib.hc_large_up_launch.restype = I
        lib.hc_large_gate_mix_launch.argtypes = [P, P, P, I, P]
        lib.hc_large_gate_mix_launch.restype = I
        if hasattr(lib, "hh_up_gate_launch"):
            lib.hh_up_gate_launch.argtypes = [P, P, P, P, I, P]
            lib.hh_up_gate_launch.restype = I
        _LIB_LARGE = lib
    return _LIB_LARGE


def _get_lib_wmma():
    global _LIB_WMMA
    if _LIB_WMMA is None:
        lib = ctypes.CDLL(_LIB_WMMA_PATH)
        P, I = ctypes.c_void_p, ctypes.c_int
        lib.hc_wmma_down_launch.argtypes = [P, P, P, P, P, I, I, I, I, P]
        lib.hc_wmma_down_launch.restype = I
        lib.hc_wmma_up_gate_launch.argtypes = [P, P, P, P, I, P]
        lib.hc_wmma_up_gate_launch.restype = I
        _LIB_WMMA = lib
    return _LIB_WMMA


def _stream_ptr(stream=None):
    if stream is None:
        stream = torch.musa.current_stream()
    return int(getattr(stream, "musa_stream", stream))


def _require_bf16(name, t, shape=None):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be bfloat16, got {t.dtype}")
    if t.device.type != "musa":
        raise ValueError(f"{name} must be on musa, got {t.device}")
    if shape is not None and tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(t.shape)} != {shape}")


def _select_splits(M: int) -> int:
    # Tuned split-K for the 32x32 WMMA down tile (clean GPU3 measurements):
    # M=64 -> sp16, M=192 -> sp8, M=256 -> sp16.
    if M <= 64:
        return 16
    if M <= 192:
        return 8
    if M <= 256:
        return 16
    return 16


def _hc_cache_max_m() -> int:
    try:
        return int(os.environ.get("QWEN4_HC_MAX_CACHED_M", "512"))
    except Exception:
        return 512


def _get_workspaces(M: int, device, splits: int | None = None):
    if splits is None:
        splits = _select_splits(M)
    if int(M) > _hc_cache_max_m():
        partial = torch.empty(splits * M * (_LORA + _HC + 12),
                              dtype=torch.float32, device=device)
        return {"partial": partial, "splits": splits}
    key = (str(device), int(M), int(splits))
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        partial = torch.empty(splits * M * (_LORA + _HC + 12),
                              dtype=torch.float32, device=device)
        ws = {"partial": partial, "splits": splits}
        _WORKSPACE_CACHE[key] = ws
    return ws


def hc_supported(
    residual,
    block_output,
    injection_logits,
    norm_weight,
    down_weight,
    up_weight,
    *,
    mode_combine: bool,
    use_combine: bool,
    hc_count: int = 4,
    hidden_size: int = 2048,
    lora_rank: int = 256,
    max_m: int = _MAX_M_LARGE,
) -> bool:
    try:
        if hc_count != _HC or hidden_size != _HIDDEN or lora_rank != _LORA:
            return False
        if not isinstance(residual, torch.Tensor) or residual.dim() != 2:
            return False
        M = int(residual.shape[0])
        if M < 0 or M > max_m:
            return False
        if residual.dtype != torch.bfloat16 or residual.device.type != "musa":
            return False
        if not residual.is_contiguous() or tuple(residual.shape) != (M, _HYPER):
            return False
        if not isinstance(norm_weight, torch.Tensor) or norm_weight.dtype != torch.bfloat16:
            return False
        if norm_weight.device != residual.device or not norm_weight.is_contiguous():
            return False
        if tuple(norm_weight.shape) != (_HYPER,):
            return False
        if not isinstance(down_weight, torch.Tensor) or down_weight.dtype != torch.bfloat16:
            return False
        if down_weight.device != residual.device or not down_weight.is_contiguous():
            return False
        if mode_combine:
            if not isinstance(block_output, torch.Tensor):
                return False
            if block_output.dtype != torch.bfloat16 or block_output.device != residual.device:
                return False
            if not block_output.is_contiguous() or tuple(block_output.shape) != (M, _HIDDEN):
                return False
            if injection_logits is not None:
                if not isinstance(injection_logits, torch.Tensor):
                    return False
                if injection_logits.dtype != torch.bfloat16 or injection_logits.device != residual.device:
                    return False
                if tuple(injection_logits.shape) != (M, _HC):
                    return False
                if injection_logits.stride(1) != 1:
                    return False
                # Small-M kernel assumes contiguous injection rows; large path
                # handles row-strided injection (e.g. stride 272 from split).
                if M <= _MAX_M_SMALL and not injection_logits.is_contiguous():
                    return False
        n_down = _LORA + _HC + ((-(_LORA + _HC)) % 16) if use_combine else _LORA
        if tuple(down_weight.shape) != (n_down, _HYPER):
            return False
        if not isinstance(up_weight, torch.Tensor) or up_weight.dtype != torch.bfloat16:
            return False
        if up_weight.device != residual.device or not up_weight.is_contiguous():
            return False
        if tuple(up_weight.shape) != (_HYPER, _LORA):
            return False
        return True
    except Exception:
        return False


def hc_fused_site_into(
    residual,
    block_output,
    injection_logits,
    norm_weight,
    down_weight,
    up_weight,
    hidden_out,
    xn_out,
    lora_out,
    injection_out,
    block_input,
    *,
    mode_combine: bool,
    use_combine: bool,
    eps: float = 1e-6,
    stream=None,
    splits: int | None = None,
    partial=None,
    gate_ws=None,
):
    """Launch fused HC site into preallocated buffers (graph-friendly)."""
    _require_bf16("residual", residual)
    M = int(residual.shape[0])
    if M == 0:
        return
    _require_bf16("norm_weight", norm_weight, (_HYPER,))
    _require_bf16("down_weight", down_weight, (int(down_weight.shape[0]), _HYPER))
    _require_bf16("up_weight", up_weight, (_HYPER, _LORA))
    if mode_combine:
        _require_bf16("block_output", block_output, (M, _HIDDEN))
        if injection_logits is not None:
            _require_bf16("injection_logits", injection_logits, (M, _HC))
    _require_bf16("xn_out", xn_out, (M, _HYPER))
    _require_bf16("lora_out", lora_out, (M, _LORA))
    _require_bf16("block_input", block_input, (M, _HIDDEN))
    if mode_combine and hidden_out is not None:
        _require_bf16("hidden_out", hidden_out, (M, _HYPER))
    if use_combine:
        _require_bf16("injection_out", injection_out, (M, _HC))
    st = _stream_ptr(stream)
    n_down = int(down_weight.shape[0])
    inj_ptr = injection_logits.data_ptr() if injection_logits is not None else None
    inj_stride = int(injection_logits.stride(0)) if injection_logits is not None else 0
    if M <= _MAX_M_SMALL:
        lib = _get_lib()
        rc = lib.hc_fused_site_launch(
            residual.data_ptr(),
            block_output.data_ptr() if block_output is not None else None,
            inj_ptr,
            norm_weight.data_ptr(),
            down_weight.data_ptr(),
            up_weight.data_ptr(),
            hidden_out.data_ptr() if hidden_out is not None else None,
            xn_out.data_ptr(),
            lora_out.data_ptr(),
            injection_out.data_ptr() if (use_combine and injection_out is not None) else None,
            block_input.data_ptr(),
            M, 0 if mode_combine else 1, 1 if use_combine else 0,
            n_down, float(eps), st,
        )
        if rc != 0:
            raise RuntimeError(f"hc_fused_site_launch rc={rc}")
        return
    # Large-M path: combine_norm -> WMMA split-K down+silu -> WMMA up+gate.
    ws = None
    if partial is None:
        ws = _get_workspaces(M, residual.device, splits)
        partial = ws["partial"]
    if splits is None:
        splits = ws["splits"] if ws is not None else _select_splits(M)
    lib_large = _get_lib_large()
    rc = lib_large.hc_large_combine_norm_launch(
        residual.data_ptr(),
        block_output.data_ptr() if block_output is not None else None,
        inj_ptr, inj_stride, norm_weight.data_ptr(),
        hidden_out.data_ptr() if hidden_out is not None else None,
        xn_out.data_ptr(), M, 0 if mode_combine else 1, float(eps), st,
    )
    if rc != 0:
        raise RuntimeError(f"hc_large_combine_norm_launch rc={rc}")
    lib_wmma = _get_lib_wmma()
    rc = lib_wmma.hc_wmma_down_launch(
        xn_out.data_ptr(), down_weight.data_ptr(), partial.data_ptr(),
        lora_out.data_ptr(),
        injection_out.data_ptr() if (use_combine and injection_out is not None) else None,
        M, n_down, 1 if use_combine else 0, int(splits), st,
    )
    if rc != 0:
        raise RuntimeError(f"hc_wmma_down_launch rc={rc}")
    # Up projection + gate mix:
    #  * M <= 64: fused WMMA up+gate (bitwise identical to MUDNN up + gate_mix)
    #    avoids the zero-shared MUDNN small-M kernel transition penalty and the
    #    separate gate_mix launch/traffic.
    #  * M > 64 : MUDNN BF16 GEMM + our dummy-shared gate_mix kernel.
    if _HH_UPGATE and M <= _HH_UPGATE_MAX_M and hasattr(lib_large, "hh_up_gate_launch"):
        rc = lib_large.hh_up_gate_launch(
            lora_out.data_ptr(), up_weight.data_ptr(), xn_out.data_ptr(),
            block_input.data_ptr(), M, st,
        )
        if rc != 0:
            raise RuntimeError(f"hh_up_gate_launch rc={rc}")
        return
    if gate_ws is not None:
        # Reuse a cached [M, 8192] bf16 gate buffer (bitwise-identical MUDNN
        # GEMM, avoids per-site graph-pool allocations).
        if (
            not isinstance(gate_ws, torch.Tensor)
            or gate_ws.dtype != torch.bfloat16
            or gate_ws.device != residual.device
            or tuple(gate_ws.shape) != (M, _HYPER)
            or not gate_ws.is_contiguous()
        ):
            raise ValueError("gate_ws shape/dtype/device mismatch")
        torch.mm(lora_out, up_weight.t(), out=gate_ws)
        gate = gate_ws
    else:
        gate = torch.nn.functional.linear(lora_out, up_weight)
    rc = lib_large.hc_large_gate_mix_launch(
        gate.data_ptr(), xn_out.data_ptr(), block_input.data_ptr(), M, st,
    )
    if rc != 0:
        raise RuntimeError(f"hc_large_gate_mix_launch rc={rc}")


def hc_fused_site(
    residual,
    block_output,
    injection_logits,
    norm_weight,
    down_weight,
    up_weight,
    *,
    mode_combine: bool,
    use_combine: bool,
    eps: float = 1e-6,
    stream=None,
    splits: int | None = None,
):
    """Allocate outputs and launch the fused HC site.

    Returns (hidden_states, xn, lora_silu, injection_logits_out, block_input).
    ``hidden_states`` is ``residual`` when mode_combine=False.
    ``injection_logits_out`` is None when use_combine=False.
    """
    _require_bf16("residual", residual)
    M = int(residual.shape[0])
    dev = residual.device
    xn = torch.empty((M, _HYPER), dtype=torch.bfloat16, device=dev)
    lora = torch.empty((M, _LORA), dtype=torch.bfloat16, device=dev)
    block_input = torch.empty((M, _HIDDEN), dtype=torch.bfloat16, device=dev)
    hidden_out = torch.empty((M, _HYPER), dtype=torch.bfloat16, device=dev) if mode_combine else None
    inj_out = torch.empty((M, _HC), dtype=torch.bfloat16, device=dev) if use_combine else None
    hc_fused_site_into(
        residual, block_output, injection_logits, norm_weight, down_weight,
        up_weight, hidden_out, xn, lora, inj_out, block_input,
        mode_combine=mode_combine, use_combine=use_combine, eps=eps,
        stream=stream, splits=splits,
    )
    return (hidden_out if mode_combine else residual), xn, lora, inj_out, block_input



def _get_internal(M: int, device):
    """Reusable per-shape internal buffers (xn, lora, gate)."""
    if int(M) > _hc_cache_max_m():
        return {
            "xn": torch.empty((M, _HYPER), dtype=torch.bfloat16, device=device),
            "lora": torch.empty((M, _LORA), dtype=torch.bfloat16, device=device),
            "gate": torch.empty((M, _HYPER), dtype=torch.bfloat16, device=device),
        }
    key = (str(device), int(M))
    bufs = _INTERNAL_CACHE.get(key)
    if bufs is None:
        xn = torch.empty((M, _HYPER), dtype=torch.bfloat16, device=device)
        lora = torch.empty((M, _LORA), dtype=torch.bfloat16, device=device)
        gate = torch.empty((M, _HYPER), dtype=torch.bfloat16, device=device)
        bufs = {"xn": xn, "lora": lora, "gate": gate}
        _INTERNAL_CACHE[key] = bufs
    return bufs


def hc_fused_site_cached(
    residual,
    block_output,
    injection_logits,
    norm_weight,
    down_weight,
    up_weight,
    *,
    mode_combine: bool,
    use_combine: bool,
    eps: float = 1e-6,
    stream=None,
    splits: int | None = None,
):
    """Like hc_fused_site but reuses per-shape internal xn/lora/gate buffers.

    Only valid for single-stream sequential callers (vLLM worker).  Outputs
    (hidden, xn, lora, injection_out, block_input) are returned for API parity;
    callers that hold xn/lora across calls must use hc_fused_site instead.
    """
    _require_bf16("residual", residual)
    M = int(residual.shape[0])
    dev = residual.device
    if M == 0:
        return residual if mode_combine else residual, None, None, None, None
    bufs = _get_internal(M, dev)
    xn = bufs["xn"]
    lora = bufs["lora"]
    block_input = torch.empty((M, _HIDDEN), dtype=torch.bfloat16, device=dev)
    hidden_out = torch.empty((M, _HYPER), dtype=torch.bfloat16, device=dev) if mode_combine else None
    inj_out = torch.empty((M, _HC), dtype=torch.bfloat16, device=dev) if use_combine else None
    ws = None
    partial = None
    gate_ws = None
    if M > _MAX_M_SMALL:
        ws = _get_workspaces(M, dev, splits)
        partial = ws["partial"]
        if splits is None:
            splits = ws["splits"]
        gate_ws = bufs["gate"]
    hc_fused_site_into(
        residual, block_output, injection_logits, norm_weight, down_weight,
        up_weight, hidden_out, xn, lora, inj_out, block_input,
        mode_combine=mode_combine, use_combine=use_combine, eps=eps,
        stream=stream, splits=splits, partial=partial, gate_ws=gate_ws,
    )
    return (hidden_out if mode_combine else residual), xn, lora, inj_out, block_input

__all__ = [
    "hc_fused_site",
    "hc_fused_site_into",
    "hc_fused_site_cached",
    "hc_supported",
    "workspace_bytes",
    "internal_bytes",
]


def workspace_bytes(M: int, splits: int | None = None) -> int:
    if splits is None:
        splits = _select_splits(M)
    n_out = _LORA + _HC + ((-(_LORA + _HC)) % 16)
    return splits * M * n_out * 4


def internal_bytes(M: int) -> int:
    """Approximate cached internal buffer bytes for hc_fused_site_cached."""
    return (2 * M * _HYPER + M * _LORA) * 2
