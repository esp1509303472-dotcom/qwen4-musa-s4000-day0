"""ctypes wrapper for fused gate+shared-expert BF16 kernels."""
from __future__ import annotations

from ..paths import lib_path as _lib_path

import ctypes
import os
import threading

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = _lib_path("libqwen4_shared_small.so")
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
        lib.qwen4_track_i_post_gemm_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.qwen4_track_i_post_gemm_launch.restype = ctypes.c_int
        lib.qwen4_track_i_epilogue_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.qwen4_track_i_epilogue_launch.restype = ctypes.c_int
        lib.qwen4_track_i_small_abi.argtypes = []
        lib.qwen4_track_i_small_abi.restype = ctypes.c_int
        if int(lib.qwen4_track_i_small_abi()) != 1:
            raise RuntimeError("unexpected shared-expert small kernel ABI")
        _LIB = lib
        return lib


def current_musa_stream_ptr() -> int:
    stream = torch.musa.current_stream()
    return int(getattr(stream, "musa_stream", stream))


def post_gemm(
    fused_out: torch.Tensor,
    router_out: torch.Tensor,
    act_out: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    router_n: int,
    inter_n: int,
    stream_ptr: int | None = None,
) -> None:
    """Slice router logits, compute shared SwiGLU and extract shared gate logit."""
    if fused_out.dim() != 2:
        raise ValueError("fused_out must be 2D")
    M, stride = int(fused_out.shape[0]), int(fused_out.shape[1])
    if fused_out.dtype != torch.bfloat16:
        raise TypeError("fused_out must be bf16")
    if router_out.dtype != torch.bfloat16 or act_out.dtype != torch.bfloat16 or gate_out.dtype != torch.bfloat16:
        raise TypeError("post_gemm outputs must be bf16")
    if router_out.shape != (M, router_n) or act_out.shape != (M, inter_n) or gate_out.shape != (M,):
        raise ValueError("post_gemm output shapes mismatch")
    if not (fused_out.is_contiguous() and router_out.is_contiguous() and act_out.is_contiguous() and gate_out.is_contiguous()):
        raise ValueError("post_gemm tensors must be contiguous")
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    lib = _get_lib()
    rc = lib.qwen4_track_i_post_gemm_launch(
        fused_out.data_ptr(),
        router_out.data_ptr(),
        act_out.data_ptr(),
        gate_out.data_ptr(),
        M,
        int(router_n),
        int(inter_n),
        stride,
        ctypes.c_void_p(int(stream_ptr)),
    )
    if rc != 0:
        raise RuntimeError(f"qwen4_track_i_post_gemm_launch failed rc={rc}")


def epilogue(
    routed_out: torch.Tensor,
    shared_down: torch.Tensor,
    gate_out: torch.Tensor,
    *,
    stream_ptr: int | None = None,
) -> None:
    """In-place: routed_out = bf16(routed_out + bf16(sigmoid(gate) * shared_down))."""
    if routed_out.dim() != 2 or shared_down.shape != routed_out.shape:
        raise ValueError("routed_out/shared_down must be 2D with equal shape")
    if routed_out.dtype != torch.bfloat16 or shared_down.dtype != torch.bfloat16 or gate_out.dtype != torch.bfloat16:
        raise TypeError("epilogue tensors must be bf16")
    M, H = int(routed_out.shape[0]), int(routed_out.shape[1])
    if gate_out.shape != (M,):
        raise ValueError(f"gate_out shape {tuple(gate_out.shape)} != ({M},)")
    if not (routed_out.is_contiguous() and shared_down.is_contiguous() and gate_out.is_contiguous()):
        raise ValueError("epilogue tensors must be contiguous")
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    lib = _get_lib()
    rc = lib.qwen4_track_i_epilogue_launch(
        routed_out.data_ptr(),
        shared_down.data_ptr(),
        gate_out.data_ptr(),
        M,
        H,
        ctypes.c_void_p(int(stream_ptr)),
    )
    if rc != 0:
        raise RuntimeError(f"qwen4_track_i_epilogue_launch failed rc={rc}")


__all__ = [
    "lib_available",
    "current_musa_stream_ptr",
    "post_gemm",
    "epilogue",
]
