"""ctypes wrapper for router fusion fused post-GEMM + router softmax/top-k kernel."""
from __future__ import annotations

from ..paths import lib_path as _lib_path

import ctypes
import os
import threading

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = _lib_path("libqwen4_router_fusion.so")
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
        lib.qwen4_track_w_router_post_gemm_launch.argtypes = [
            ctypes.c_void_p,  # fused
            ctypes.c_void_p,  # router_out (nullable)
            ctypes.c_void_p,  # act_out
            ctypes.c_void_p,  # gate_out
            ctypes.c_void_p,  # topk_weights
            ctypes.c_void_p,  # topk_ids
            ctypes.c_void_p,  # is_padding (nullable)
            ctypes.c_int,     # M
            ctypes.c_int,     # router_n
            ctypes.c_int,     # inter_n
            ctypes.c_int,     # stride
            ctypes.c_int,     # k
            ctypes.c_int,     # renormalize
            ctypes.c_void_p,  # stream
        ]
        lib.qwen4_track_w_router_post_gemm_launch.restype = ctypes.c_int
        lib.qwen4_track_w_router_abi.argtypes = []
        lib.qwen4_track_w_router_abi.restype = ctypes.c_int
        if int(lib.qwen4_track_w_router_abi()) != 1:
            raise RuntimeError("unexpected router fusion router kernel ABI")
        _LIB = lib
        return lib


def current_musa_stream_ptr() -> int:
    stream = torch.musa.current_stream()
    return int(getattr(stream, "musa_stream", stream))


def post_gemm_router(
    fused_out: torch.Tensor,
    router_out: torch.Tensor | None,
    act_out: torch.Tensor,
    gate_out: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    is_padding: torch.Tensor | None = None,
    router_n: int = 256,
    inter_n: int,
    k: int,
    renormalize: bool = True,
    stream_ptr: int | None = None,
) -> None:
    """Fused shared-expert post-GEMM + vLLM-exact router softmax/top-k.

    fused_out [M, stride] bf16; router_out [M,256] bf16 or None;
    act_out [M,inter_n] bf16; gate_out [M] bf16;
    topk_weights [M,k] fp32; topk_ids [M,k] int32;
    is_padding optional 1-D bool/uint8 tensor with >= M contiguous elements.
    """
    if fused_out.dim() != 2:
        raise ValueError("fused_out must be 2D")
    M, stride = int(fused_out.shape[0]), int(fused_out.shape[1])
    if fused_out.dtype != torch.bfloat16 or not fused_out.is_contiguous():
        raise TypeError("fused_out must be contiguous bf16")
    if router_n != 256:
        raise ValueError("router_n must be 256")
    if int(inter_n) <= 0 or (int(inter_n) & 7):
        raise ValueError("inter_n must be positive multiple of 8")
    if int(k) < 1 or int(k) > 8:
        raise ValueError("k must be in [1, 8]")
    if act_out.dtype != torch.bfloat16 or act_out.shape != (M, int(inter_n)) or not act_out.is_contiguous():
        raise ValueError("act_out must be contiguous bf16 [M, inter_n]")
    if gate_out.dtype != torch.bfloat16 or gate_out.shape != (M,) or not gate_out.is_contiguous():
        raise ValueError("gate_out must be contiguous bf16 [M]")
    if topk_weights.dtype != torch.float32 or topk_weights.shape != (M, int(k)) or not topk_weights.is_contiguous():
        raise ValueError("topk_weights must be contiguous fp32 [M, k]")
    if topk_ids.dtype != torch.int32 or topk_ids.shape != (M, int(k)) or not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous int32 [M, k]")
    dev = fused_out.device
    for t in (act_out, gate_out, topk_weights, topk_ids):
        if t.device != dev:
            raise ValueError("tensor device mismatch")
    if router_out is not None:
        if router_out.dtype != torch.bfloat16 or router_out.shape != (M, 256) or not router_out.is_contiguous():
            raise ValueError("router_out must be contiguous bf16 [M, 256]")
        if router_out.device != dev:
            raise ValueError("router_out device mismatch")
    pad_ptr = 0
    if is_padding is not None:
        if not isinstance(is_padding, torch.Tensor):
            raise TypeError("is_padding must be a tensor")
        if is_padding.dtype not in (torch.bool, torch.uint8):
            raise TypeError("is_padding must be bool or uint8")
        if is_padding.dim() != 1 or not is_padding.is_contiguous() or int(is_padding.numel()) < M:
            raise ValueError("is_padding must be contiguous 1-D with >= M elements")
        if is_padding.device != dev:
            raise ValueError("is_padding device mismatch")
        pad_ptr = is_padding.data_ptr()
    if stream_ptr is None:
        stream_ptr = current_musa_stream_ptr()
    lib = _get_lib()
    rc = lib.qwen4_track_w_router_post_gemm_launch(
        fused_out.data_ptr(),
        0 if router_out is None else router_out.data_ptr(),
        act_out.data_ptr(),
        gate_out.data_ptr(),
        topk_weights.data_ptr(),
        topk_ids.data_ptr(),
        pad_ptr,
        M,
        int(router_n),
        int(inter_n),
        stride,
        int(k),
        1 if renormalize else 0,
        ctypes.c_void_p(int(stream_ptr)),
    )
    if rc != 0:
        raise RuntimeError(f"qwen4_track_w_router_post_gemm_launch failed rc={rc}")


__all__ = [
    "lib_available",
    "current_musa_stream_ptr",
    "post_gemm_router",
]
