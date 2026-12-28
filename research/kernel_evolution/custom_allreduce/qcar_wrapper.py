#!/usr/bin/env python3
"""ctypes wrapper for libqwen4_custom_ar.so (Track H Custom AllReduce)."""

from __future__ import annotations

import ctypes
import os
from typing import Optional

import torch

_LIB = None
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "libqwen4_custom_ar.so")


def _load_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        lib.qcar_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_char_p]
        lib.qcar_init.restype = ctypes.c_void_p
        lib.qcar_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_uint64]
        lib.qcar_allreduce.restype = ctypes.c_int
        lib.qcar_synchronize.argtypes = []
        lib.qcar_synchronize.restype = ctypes.c_int
        lib.qcar_destroy.argtypes = [ctypes.c_void_p]
        lib.qcar_destroy.restype = ctypes.c_int
        lib.qcar_last_error.argtypes = []
        lib.qcar_last_error.restype = ctypes.c_char_p
        lib.qcar_get_max_elems.argtypes = []
        lib.qcar_get_max_elems.restype = ctypes.c_int
        lib.qcar_get_total_bytes.argtypes = []
        lib.qcar_get_total_bytes.restype = ctypes.c_int
        lib.qcar_get_num_blocks.argtypes = []
        lib.qcar_get_num_blocks.restype = ctypes.c_int
        lib.qcar_get_num_slots.argtypes = []
        lib.qcar_get_num_slots.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def get_lib():
    return _load_lib()


def last_error() -> str:
    lib = _load_lib()
    msg = lib.qcar_last_error()
    return msg.decode("utf-8", "replace") if msg else ""


def default_shm_path(tag: str = "tp") -> str:
    env = os.environ.get("QWEN4_CUSTOM_AR_SHM", "").strip()
    if env:
        return env
    # Deterministic per distributed job (MASTER_ADDR/MASTER_PORT) + tag.
    mp = os.environ.get("MASTER_PORT", "0")
    addr = os.environ.get("MASTER_ADDR", "local")
    safe = "".join(c if c.isalnum() else "_" for c in f"{addr}_{mp}_{tag}")
    safe = safe[:180]
    return f"/dev/shm/qwen4_car_{safe}.bin"


class CustomAllreduce:
    """Pinned /dev/shm UVA zero-copy custom allreduce for TP4 BF16."""

    def __init__(self, rank: int, world_size: int, device_id: int,
                 shm_path: Optional[str] = None, tag: str = "tp"):
        self.lib = _load_lib()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device_id = int(device_id)
        self.max_elems = int(self.lib.qcar_get_max_elems())
        self.shm_path = shm_path or default_shm_path(tag)
        path_b = self.shm_path.encode("utf-8")
        self._h = self.lib.qcar_init(self.rank, self.world_size,
                                     self.device_id, path_b)
        if not self._h:
            raise RuntimeError(f"qcar_init failed: {last_error()}")
        self._closed = False

    def can_handle(self, tensor: torch.Tensor) -> bool:
        if tensor is None:
            return False
        try:
            if tensor.dtype != torch.bfloat16:
                return False
            if tensor.device.type not in ("musa", "cuda"):
                return False
            if tensor.dim() < 1 or tensor.numel() <= 0:
                return False
            if tensor.numel() > self.max_elems:
                return False
            if not tensor.is_contiguous():
                return False
        except Exception:
            return False
        return True

    def all_reduce(self, input_tensor: torch.Tensor,
                   out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.can_handle(input_tensor):
            raise ValueError("unsupported tensor for CustomAllreduce")
        if out is None:
            out = torch.empty_like(input_tensor)
        else:
            if (out.shape != input_tensor.shape or out.dtype != input_tensor.dtype
                    or not out.is_contiguous() or out.device != input_tensor.device):
                raise ValueError("invalid out tensor for CustomAllreduce")
        stream_obj = torch.musa.current_stream()
        stream_handle = int(getattr(stream_obj, "musa_stream", 0) or 0)
        rc = self.lib.qcar_allreduce(
            self._h,
            ctypes.c_void_p(int(input_tensor.data_ptr())),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_uint32(int(input_tensor.numel())),
            ctypes.c_uint64(stream_handle),
        )
        if rc != 0:
            raise RuntimeError(f"qcar_allreduce failed rc={rc}: {last_error()}")
        return out

    def synchronize(self) -> None:
        rc = self.lib.qcar_synchronize()
        if rc != 0:
            raise RuntimeError(f"qcar_synchronize failed rc={rc}: {last_error()}")

    def close(self) -> None:
        if not self._closed and getattr(self, "_h", None):
            try:
                self.lib.qcar_destroy(self._h)
            finally:
                self._h = None
                self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ["CustomAllreduce", "default_shm_path", "get_lib", "last_error"]
