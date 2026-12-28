"""ctypes wrapper for FastMoE single-warp SIMD WMMA BM16 W4A16 MoE."""
from __future__ import annotations
import ctypes
import os
import torch

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqwen4_fast_moe.so")
_LIB = None

def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        lib.qwen4_fast_moe_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.qwen4_fast_moe_launch.restype = ctypes.c_int
        _LIB = lib
    return _LIB

_WORKSPACE_CACHE = {}

def workspace_sizes(M, topk, E=256, H=2048, I=128):
    routes = M * topk
    min_e = min(routes, E)
    max_padded = routes + 15 * min_e
    max_blocks = max_padded // 16
    return dict(max_blocks=max_blocks,
                sorted_ids=(max_blocks * 16,),
                expert_ids=(max_blocks,),
                num_padded=(1,),
                act=(routes, I),
                y=(routes, H))

def allocate_workspace(M, topk, E=256, H=2048, I=128, device="musa"):
    sz = workspace_sizes(M, topk, E, H, I)
    ws = {
        "sorted_ids": torch.empty(sz["sorted_ids"], dtype=torch.int32, device=device),
        "expert_ids": torch.empty(sz["expert_ids"], dtype=torch.int32, device=device),
        "num_padded": torch.empty(sz["num_padded"], dtype=torch.int32, device=device),
        "act": torch.empty(sz["act"], dtype=torch.bfloat16, device=device),
        "y": torch.empty(sz["y"], dtype=torch.bfloat16, device=device),
        "max_blocks": sz["max_blocks"],
    }
    return ws

def get_workspace(M, topk, E, H, I, device):
    key = (str(device), M, topk, E, H, I)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        ws = allocate_workspace(M, topk, E, H, I, device=device)
        _WORKSPACE_CACHE[key] = ws
    return ws

def launch(hidden, topk_ids, topk_weights, w13, s13, w2, s2, out, ws=None, stream=None):
    M, H = hidden.shape
    topk = topk_ids.shape[1]
    E, N13, _ = w13.shape
    I = N13 // 2
    if ws is None:
        ws = get_workspace(M, topk, E, H, I, hidden.device)
    if stream is None:
        stream = torch.musa.current_stream().musa_stream
    weights_bf16 = 1 if topk_weights.dtype == torch.bfloat16 else 0
    lib = _get_lib()
    rc = lib.qwen4_fast_moe_launch(
        hidden.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(),
        w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(),
        out.data_ptr(),
        ws["sorted_ids"].data_ptr(), ws["expert_ids"].data_ptr(),
        ws["num_padded"].data_ptr(), ws["act"].data_ptr(), ws["y"].data_ptr(),
        int(M), int(topk), int(E), int(H), int(I),
        int(weights_bf16), int(stream),
    )
    if rc != 0:
        raise RuntimeError(f"qwen4_fast_moe_launch failed rc={rc}")
    return out

def fast_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2, out=None, ws=None, stream=None):
    if out is None:
        out = torch.empty(hidden.shape, dtype=torch.bfloat16, device=hidden.device)
    return launch(hidden, topk_ids, topk_weights, w13, s13, w2, s2, out, ws=ws, stream=stream)
