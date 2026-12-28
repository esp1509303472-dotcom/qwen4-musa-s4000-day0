"""ctypes wrapper for libqsa_epilogue_fp8.so: fused QSA QK-norm + partial-MRoPE
+ KV-cache write (BF16 or uint8 OCP e4m3fn FP8) + output-gate copy kernel.

Drop-in for track_f_hc_qsa_epilogue/qsa_epilogue.py with an additional
``k_scale`` / ``v_scale`` pair used only when ``kv_cache.dtype == torch.uint8``.
The BF16 path calls the original ``qsa_epilogue_launch`` symbol unchanged.
"""
from __future__ import annotations

import ctypes
import math
import os

import torch

from ..paths import lib_path as _lib_path

_LIB_PATH = _lib_path("libqsa_epilogue_fp8.so")
_LIB = None

_HEAD_DIM = 256
_ROT_DIM = 64
_KV_DTYPES = (torch.bfloat16, torch.uint8)


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        P = ctypes.c_void_p
        I = ctypes.c_int
        F = ctypes.c_float
        I64 = ctypes.c_int64
        legacy_args = [
            P, I64,                    # qkv, stride
            P, I, I, I64, I64,         # positions, is2d, is_i64, strides
            P, I64,                    # cos_sin_cache, stride_pos
            P, P, F,                   # q_norm_w, k_norm_w, eps
            P, P, P, P,                # q_out, gate_out, k_out, v_out
            P, I64, I64, I64, I64, I64, # kv_cache, strides block/token/head, block_size, num_blocks
            P, I,                      # slot_mapping, slot_is_i64
            I, I, I, I, I,             # M, hq, hk, head_dim, rotary_dim
            I, I, I,                   # is_mrope, mrope_h, mrope_w
            P,                         # stream
        ]
        lib.qsa_epilogue_launch.argtypes = legacy_args
        lib.qsa_epilogue_launch.restype = I
        # Extended symbol: legacy args + kv_is_fp8 (I), k_scale (F), v_scale (F), stream (P)
        lib.qsa_epilogue_launch_fp8.argtypes = legacy_args[:-1] + [I, F, F, P]
        lib.qsa_epilogue_launch_fp8.restype = I
        _LIB = lib
    return _LIB


def _stream_ptr(stream=None):
    if stream is None:
        stream = torch.musa.current_stream()
    return int(getattr(stream, "musa_stream", stream))


def _check_bf16(name, t):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be torch.Tensor")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be bfloat16, got {t.dtype}")
    if t.device.type != "musa":
        raise ValueError(f"{name} must be on musa, got {t.device}")


def _check_scale(name, value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar")
        value = value.item()
    s = float(value)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return s


def qsa_supported(
    qkv,
    positions,
    cos_sin_cache,
    q_norm_weight,
    k_norm_weight,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    kv_cache=None,
    slot_mapping=None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    max_m: int | None = None,
) -> bool:
    try:
        if head_dim != _HEAD_DIM or rotary_dim != _ROT_DIM:
            return False
        if not isinstance(qkv, torch.Tensor) or qkv.dim() != 2:
            return False
        M = int(qkv.shape[0])
        if max_m is not None and M > max_m:
            return False
        if qkv.dtype != torch.bfloat16 or qkv.device.type != "musa":
            return False
        if qkv.stride(1) != 1:
            return False
        if int(qkv.shape[1]) != (2 * num_q_heads + 2 * num_kv_heads) * head_dim:
            return False
        if not isinstance(positions, torch.Tensor):
            return False
        if positions.ndim not in (1, 2):
            return False
        if positions.ndim == 2:
            if positions.shape[0] not in (1, 3) or int(positions.shape[1]) != M:
                return False
        elif int(positions.shape[0]) != M:
            return False
        if positions.dtype not in (torch.int32, torch.int64):
            return False
        if positions.device != qkv.device:
            return False
        _check_bf16("cos_sin_cache", cos_sin_cache)
        if cos_sin_cache.device != qkv.device:
            return False
        if cos_sin_cache.dim() != 2 or int(cos_sin_cache.shape[1]) != rotary_dim:
            return False
        if cos_sin_cache.stride(1) != 1:
            return False
        for name, w in (("q_norm", q_norm_weight), ("k_norm", k_norm_weight)):
            _check_bf16(name, w)
            if w.device != qkv.device or w.dim() != 1 or int(w.shape[0]) != head_dim:
                return False
            if w.stride(0) != 1:
                return False
        if kv_cache is not None:
            if not isinstance(kv_cache, torch.Tensor):
                return False
            if kv_cache.dtype not in _KV_DTYPES:
                return False
            if kv_cache.device != qkv.device or kv_cache.dim() != 4:
                return False
            if int(kv_cache.shape[1]) != num_kv_heads or int(kv_cache.shape[3]) != 2 * head_dim:
                return False
            if kv_cache.stride(3) != 1:
                return False
            if int(kv_cache.shape[0]) <= 0 or int(kv_cache.shape[2]) <= 0:
                return False
            if kv_cache.dtype == torch.uint8:
                ks = _check_scale("k_scale", k_scale)
                vs = _check_scale("v_scale", v_scale)
                if not (math.isfinite(ks) and math.isfinite(vs)):
                    return False
            if slot_mapping is None:
                return False
            if not isinstance(slot_mapping, torch.Tensor):
                return False
            if slot_mapping.dtype not in (torch.int32, torch.int64):
                return False
            if slot_mapping.device != qkv.device or slot_mapping.ndim != 1:
                return False
            if int(slot_mapping.shape[0]) < M or slot_mapping.stride(0) != 1:
                return False
        return True
    except Exception:
        return False


def qsa_epilogue_into(
    qkv,
    positions,
    cos_sin_cache,
    q_norm_weight,
    k_norm_weight,
    eps: float,
    q_out,
    gate_out,
    *,
    k_out=None,
    v_out=None,
    kv_cache=None,
    slot_mapping=None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section=(11, 11, 10),
    stream=None,
):
    """Run fused QSA epilogue into preallocated buffers (graph-friendly)."""
    _check_bf16("qkv", qkv)
    M = int(qkv.shape[0])
    if M == 0:
        return
    if qkv.stride(1) != 1:
        raise ValueError("qkv last dim must be contiguous")
    if int(qkv.shape[1]) != (2 * num_q_heads + 2 * num_kv_heads) * head_dim:
        raise ValueError("unexpected qkv width")
    _check_bf16("q_out", q_out)
    _check_bf16("gate_out", gate_out)
    if tuple(q_out.shape) != (M, num_q_heads, head_dim) or tuple(gate_out.shape) != (M, num_q_heads, head_dim):
        raise ValueError("q_out/gate_out shape mismatch")
    if not q_out.is_contiguous() or not gate_out.is_contiguous():
        raise ValueError("q_out/gate_out must be contiguous")
    if k_out is not None:
        _check_bf16("k_out", k_out)
        if tuple(k_out.shape) != (M, num_kv_heads * head_dim) or not k_out.is_contiguous():
            raise ValueError("k_out shape/contiguity mismatch")
    if v_out is not None:
        _check_bf16("v_out", v_out)
        if tuple(v_out.shape) != (M, num_kv_heads * head_dim) or not v_out.is_contiguous():
            raise ValueError("v_out shape/contiguity mismatch")
    _check_bf16("cos_sin_cache", cos_sin_cache)
    _check_bf16("q_norm_weight", q_norm_weight)
    _check_bf16("k_norm_weight", k_norm_weight)
    if positions.ndim == 1:
        is_2d = 0
        pos_stride_axis = 0
        pos_stride_token = int(positions.stride(0))
        is_mrope = 0
        mrope_h = mrope_w = 0
    elif positions.ndim == 2:
        if positions.shape[0] not in (1, 3):
            raise ValueError("MRoPE positions must be [3, M]")
        is_2d = 1
        pos_stride_axis = int(positions.stride(0)) if positions.shape[0] == 3 else 0
        pos_stride_token = int(positions.stride(1))
        is_mrope = 1 if mrope_section is not None else 0
        if is_mrope:
            if len(mrope_section) != 3:
                raise ValueError("mrope_section must have 3 entries")
            if sum(int(x) for x in mrope_section) != rotary_dim // 2:
                raise ValueError("mrope_section must sum to rotary_dim // 2")
            mrope_h = int(mrope_section[1])
            mrope_w = int(mrope_section[2])
        else:
            mrope_h = mrope_w = 0
    else:
        raise ValueError("positions must be 1D or 2D")
    is_fp8 = False
    kv_k_scale = 1.0
    kv_v_scale = 1.0
    if kv_cache is not None:
        if slot_mapping is None:
            raise ValueError("slot_mapping required with kv_cache")
        if not isinstance(kv_cache, torch.Tensor):
            raise TypeError("kv_cache must be torch.Tensor")
        if kv_cache.dtype not in _KV_DTYPES:
            raise ValueError(f"kv_cache must be bfloat16 or uint8, got {kv_cache.dtype}")
        if kv_cache.device != qkv.device:
            raise ValueError("kv_cache must be on the qkv device")
        if kv_cache.dim() != 4 or kv_cache.stride(3) != 1:
            raise ValueError("unsupported kv_cache layout")
        if int(kv_cache.shape[1]) != num_kv_heads or int(kv_cache.shape[3]) != 2 * head_dim:
            raise ValueError("unexpected kv_cache shape")
        kv_stride_block = int(kv_cache.stride(0))
        kv_stride_head = int(kv_cache.stride(1))
        kv_stride_token = int(kv_cache.stride(2))
        kv_block_size = int(kv_cache.shape[2])
        kv_num_blocks = int(kv_cache.shape[0])
        if kv_block_size <= 0 or kv_num_blocks <= 0:
            raise ValueError("empty kv_cache")
        kv_ptr = kv_cache.data_ptr()
        slot_ptr = slot_mapping.data_ptr()
        slot_is_i64 = 1 if slot_mapping.dtype == torch.int64 else 0
        if kv_cache.dtype == torch.uint8:
            is_fp8 = True
            kv_k_scale = _check_scale("k_scale", k_scale)
            kv_v_scale = _check_scale("v_scale", v_scale)
    else:
        kv_stride_block = kv_stride_head = kv_stride_token = 0
        kv_block_size = kv_num_blocks = 0
        kv_ptr = None
        slot_ptr = None
        slot_is_i64 = 0
    args = [
        qkv.data_ptr(), int(qkv.stride(0)),
        positions.data_ptr(), is_2d,
        1 if positions.dtype == torch.int64 else 0,
        pos_stride_axis, pos_stride_token,
        cos_sin_cache.data_ptr(), int(cos_sin_cache.stride(0)),
        q_norm_weight.data_ptr(), k_norm_weight.data_ptr(), float(eps),
        q_out.data_ptr(), gate_out.data_ptr(),
        k_out.data_ptr() if k_out is not None else None,
        v_out.data_ptr() if v_out is not None else None,
        kv_ptr, kv_stride_block, kv_stride_token, kv_stride_head,
        kv_block_size, kv_num_blocks,
        slot_ptr, slot_is_i64,
        M, int(num_q_heads), int(num_kv_heads), int(head_dim), int(rotary_dim),
        is_mrope, mrope_h, mrope_w,
    ]
    lib = _get_lib()
    if is_fp8:
        rc = lib.qsa_epilogue_launch_fp8(
            *args, 1, kv_k_scale, kv_v_scale, _stream_ptr(stream))
    else:
        rc = lib.qsa_epilogue_launch(*args, _stream_ptr(stream))
    if rc != 0:
        raise RuntimeError(f"qsa_epilogue_launch rc={rc}")


def qsa_epilogue(
    qkv,
    positions,
    cos_sin_cache,
    q_norm_weight,
    k_norm_weight,
    eps: float,
    *,
    kv_cache=None,
    slot_mapping=None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    mrope_section=(11, 11, 10),
    write_k_out: bool = True,
    write_v_out: bool = True,
    stream=None,
):
    """Allocate outputs and run fused QSA epilogue.

    Returns (q_out [M,HQ,D], gate_out [M,HQ,D], k_out [M,HK*D]|None,
    v_out [M,HK*D]|None).  KV cache (BF16 or uint8 e4m3) is updated in-place
    when provided; k_out/v_out are always BF16 post-norm/RoPE K and raw V.
    """
    _check_bf16("qkv", qkv)
    M = int(qkv.shape[0])
    dev = qkv.device
    q_out = torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    gate_out = torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    k_out = torch.empty((M, num_kv_heads * head_dim), dtype=torch.bfloat16, device=dev) if write_k_out else None
    v_out = torch.empty((M, num_kv_heads * head_dim), dtype=torch.bfloat16, device=dev) if write_v_out else None
    qsa_epilogue_into(
        qkv, positions, cos_sin_cache, q_norm_weight, k_norm_weight, eps,
        q_out, gate_out, k_out=k_out, v_out=v_out,
        kv_cache=kv_cache, slot_mapping=slot_mapping,
        k_scale=k_scale, v_scale=v_scale,
        num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, rotary_dim=rotary_dim,
        mrope_section=mrope_section, stream=stream,
    )
    return q_out, gate_out, k_out, v_out


__all__ = ["qsa_epilogue", "qsa_epilogue_into", "qsa_supported"]
