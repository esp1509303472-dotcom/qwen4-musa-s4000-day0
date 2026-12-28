"""ctypes wrapper for MoE epilogue fusion kernels."""
from __future__ import annotations
from ..paths import lib_path as _lib_path

import ctypes, os, threading
import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = _lib_path("libqwen4_moe_epilogue.so")
_LOCK = threading.Lock()
_LIB = None


def lib_available() -> bool:
    return os.path.isfile(_LIB_PATH)


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        lib = ctypes.CDLL(_LIB_PATH)
        lib.qwen4_wave6_epilogue_nobar_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.qwen4_wave6_epilogue_nobar_launch.restype = ctypes.c_int
        lib.qwen4_wave6_fused_down_epilogue_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.qwen4_wave6_fused_down_epilogue_launch.restype = ctypes.c_int
        lib.qwen4_wave6_fused_down_tpl_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.qwen4_wave6_fused_down_tpl_launch.restype = ctypes.c_int
        lib.qwen4_wave6_epilogue_abi.argtypes = []
        lib.qwen4_wave6_epilogue_abi.restype = ctypes.c_int
        if int(lib.qwen4_wave6_epilogue_abi()) != 1:
            raise RuntimeError("unexpected wave6 epilogue ABI")
        _LIB = lib
        return lib


def current_musa_stream_ptr() -> int:
    stream = torch.musa.current_stream()
    return int(getattr(stream, "musa_stream", stream))


def epilogue_nobar(routed_out, shared_down, gate_out, *, stream_ptr=None):
    """Barrier-free in-place: routed = bf16(routed + bf16(bf16(sigmoid(gate))*shared_down))."""
    if routed_out.dim() != 2 or shared_down.shape != routed_out.shape:
        raise ValueError("routed_out/shared_down shape mismatch")
    if routed_out.dtype != torch.bfloat16 or shared_down.dtype != torch.bfloat16 or gate_out.dtype != torch.bfloat16:
        raise TypeError("tensors must be bf16")
    M, H = int(routed_out.shape[0]), int(routed_out.shape[1])
    if gate_out.shape != (M,):
        raise ValueError("gate_out shape mismatch")
    if not (routed_out.is_contiguous() and shared_down.is_contiguous() and gate_out.is_contiguous()):
        raise ValueError("tensors must be contiguous")
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    rc = _get_lib().qwen4_wave6_epilogue_nobar_launch(
        routed_out.data_ptr(), shared_down.data_ptr(), gate_out.data_ptr(),
        M, H, ctypes.c_void_p(int(stream_ptr)))
    if rc != 0:
        raise RuntimeError(f"wave6 epilogue_nobar failed rc={rc}")


def fused_down_epilogue(routed_out, act, down_weight, gate_out, *, stream_ptr=None):
    """Fused shared-down GEMM + epilogue in-place on routed_out. Requires I==128, H%32==0."""
    if routed_out.dim() != 2 or gate_out.shape != (int(routed_out.shape[0]),):
        raise ValueError("routed_out/gate shape mismatch")
    if act.dim() != 2 or down_weight.dim() != 2:
        raise ValueError("act/down_weight must be 2D")
    M, H = int(routed_out.shape[0]), int(routed_out.shape[1])
    I = int(act.shape[1])
    if I != 128 or tuple(down_weight.shape) != (H, I) or tuple(act.shape) != (M, I):
        raise ValueError("fused_down_epilogue requires I=128 and matching shapes")
    for t in (routed_out, act, down_weight, gate_out):
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise TypeError("tensors must be contiguous bf16")
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    rc = _get_lib().qwen4_wave6_fused_down_epilogue_launch(
        routed_out.data_ptr(), act.data_ptr(), down_weight.data_ptr(), gate_out.data_ptr(),
        M, H, ctypes.c_void_p(int(stream_ptr)))
    if rc != 0:
        raise RuntimeError(f"wave6 fused_down_epilogue failed rc={rc}")


def fused_down_epilogue_variant(routed_out, act, down_weight, gate_out, variant, *, stream_ptr=None):
    M, H = int(routed_out.shape[0]), int(routed_out.shape[1])
    if tuple(act.shape) != (M, 128) or tuple(down_weight.shape) != (H, 128):
        raise ValueError("requires I=128 and matching shapes")
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    rc = _get_lib().qwen4_wave6_fused_down_tpl_launch(
        routed_out.data_ptr(), act.data_ptr(), down_weight.data_ptr(), gate_out.data_ptr(),
        M, H, int(variant), ctypes.c_void_p(int(stream_ptr)))
    if rc != 0:
        raise RuntimeError(f"wave6 fused_down_tpl failed rc={rc}")


__all__ = ["lib_available", "epilogue_nobar", "fused_down_epilogue", "fused_down_epilogue_variant", "current_musa_stream_ptr"]
