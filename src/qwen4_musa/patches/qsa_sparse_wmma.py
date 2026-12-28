# SPDX-License-Identifier: Apache-2.0
"""QSA WMMA native mcc C++/MUSA WMMA sparse+dense QSA attention wrapper.

API (graph-safe; no host tensor reads/allocs once warmed):
    qsa_sparse_wmma_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req=None,
        output_gate=None, out=None, *, seq_lens=None, query_start_loc=None,
        q_len=None, num_splits=None, k_scale=1.0, v_scale=1.0,
        softmax_scale=None, use_prefill_config=False)

Inputs:
  q            BF16 [M, 4, 256]  (request-major rows; 4 local Q heads)
  k_cache      BF16 or uint8(e4m3) [blocks, page, 1, 256]
  v_cache      same shape/dtype as k_cache
  indices      int32 [M, 2052] packed selection (2051 cols + valid count)
  block_table  int32 [num_reqs, table_width]
  token_to_req optional int32 [M] (contract check only)
  output_gate  BF16 same shape/contiguity as q
  seq_lens     optional int32 [num_reqs]; enables GPU dense path seq_len<=2048
  query_start_loc optional int32 [num_reqs+1]; else uniform q_len
  q_len        int 1..4 uniform decode query length (if qsl is None)
  num_splits   optional split-K count (1,2,4,8,16); auto by num_reqs
  k_scale/v_scale fp8 dequant scales (host floats; folded like J2/qsa ref)

Returns BF16 out [M,4,256] with output_gate sigmoid fused (configurable out).
"""
from __future__ import annotations
from ..paths import lib_path as _lib_path

import ctypes, os
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = _lib_path("libqsa_sparse_wmma.so")
_LIB = None
_PARTIAL_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_WARMED_KEYS: set[tuple] = set()

_LAUNCH_ARGTYPES = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        lib.qsa_sparse_wmma_launch.argtypes = _LAUNCH_ARGTYPES
        lib.qsa_sparse_wmma_launch.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _stream_ptr() -> int:
    s = torch.musa.current_stream()
    return int(getattr(s, "musa_stream", s))


def _is_capturing() -> bool:
    try:
        return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        try:
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False


def _auto_splits(num_reqs: int) -> int:
    if num_reqs >= 48:
        return 1
    target = max(1, 64 // max(num_reqs, 1))
    sp = 1
    while sp * 2 <= target and sp < 16:
        sp *= 2
    return sp


def _get_partial(device, M: int, num_splits: int, capturing: bool):
    key = (str(device), int(M), int(num_splits))
    ws = _PARTIAL_CACHE.get(key)
    if ws is None:
        if capturing:
            raise RuntimeError(
                "QSA WMMA partial split-K workspace not warmed before graph capture"
            )
        partial_out = torch.empty((num_splits, M, 4, 256), dtype=torch.float32, device=device)
        partial_lse = torch.empty((num_splits, M, 4), dtype=torch.float32, device=device)
        ws = (partial_out, partial_lse)
        _PARTIAL_CACHE[key] = ws
    return ws


def qsa_sparse_wmma_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    q_len: int | None = None,
    num_splits: int | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    softmax_scale: float | None = None,
    use_prefill_config: bool = False,
) -> torch.Tensor:
    if q.ndim != 3 or q.shape[1] != 4 or q.shape[2] != 256:
        raise ValueError(f"QSA WMMA requires q [M,4,256], got {tuple(q.shape)}")
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA WMMA requires BF16 q")
    if q.stride(2) != 1:
        raise ValueError("q head dim must be contiguous")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("k_cache/v_cache must be equal [blocks,page,1,256] views")
    if k_cache.shape[2] != 1 or k_cache.shape[3] != 256:
        raise ValueError("QSA WMMA requires 1 KV head and head_dim 256")
    if k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("KV head dim must be contiguous")
    if k_cache.device != v_cache.device or k_cache.device != q.device:
        raise ValueError("q/k/v must be on same device")
    if block_table.ndim != 2 or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        raise ValueError("block_table must be contiguous int32 [num_reqs,table_width]")
    if block_table.device != q.device:
        raise ValueError("block_table device mismatch")
    if indices.ndim != 2 or indices.dtype != torch.int32 or indices.stride(1) != 1:
        raise ValueError("indices must be contiguous int32 [M,2052]")
    if indices.shape[1] != 2052 or indices.shape[0] < q.shape[0]:
        raise ValueError("indices must have width 2052 and >= M rows")
    if indices.device != q.device:
        raise ValueError("indices device mismatch")
    M = int(q.shape[0])
    num_reqs = int(block_table.shape[0])
    table_width = int(block_table.shape[1])
    if M == 0:
        if out is None:
            return torch.empty_like(q)
        return out
    if num_reqs <= 0 or table_width <= 0 or k_cache.shape[0] <= 0 or k_cache.shape[1] <= 0:
        raise ValueError("empty cache/block_table")

    is_fp8 = k_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    if is_fp8:
        if v_cache.dtype != k_cache.dtype:
            raise ValueError("k_cache/v_cache dtype mismatch")
        if k_cache.dtype == torch.float8_e4m3fn:
            k_cache = k_cache.view(torch.uint8)
            v_cache = v_cache.view(torch.uint8)
    elif k_cache.dtype != torch.bfloat16:
        raise ValueError("KV cache must be bf16 or uint8/float8_e4m3fn")
    if q.device.type not in ("musa",):
        raise ValueError("QSA WMMA kernel requires MUSA tensors")
    if output_gate is None:
        raise ValueError("output_gate is required (sigmoid gate fusion)")
    if not output_gate.is_contiguous():
        raise ValueError("output_gate must be contiguous")
    gate_view = output_gate.view_as(q)
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != torch.bfloat16 or out.device != q.device:
        raise ValueError("out must match q shape/dtype/device")
    if out.stride(2) != 1:
        raise ValueError("out head dim must be contiguous")
    if token_to_req is not None:
        if token_to_req.dtype != torch.int32 or token_to_req.ndim != 1 or token_to_req.numel() != M:
            raise ValueError("token_to_req must be int32 [M]")
    if seq_lens is not None:
        if seq_lens.dtype != torch.int32 or seq_lens.ndim != 1 or seq_lens.numel() != num_reqs:
            raise ValueError("seq_lens must be int32 [num_reqs]")
        if seq_lens.device != q.device:
            raise ValueError("seq_lens device mismatch")
    if query_start_loc is not None:
        if query_start_loc.dtype != torch.int32 or query_start_loc.ndim != 1 or query_start_loc.numel() != num_reqs + 1:
            raise ValueError("query_start_loc must be int32 [num_reqs+1]")
        if query_start_loc.device != q.device:
            raise ValueError("query_start_loc device mismatch")
        q_len_uniform = 0
    else:
        if q_len is None:
            if M % num_reqs != 0:
                raise ValueError("q_len required when M is not divisible by num_reqs")
            q_len = M // num_reqs
        q_len = int(q_len)
        if q_len < 1 or q_len > 4:
            raise ValueError("q_len must be in 1..4")
        if q_len * num_reqs != M:
            raise ValueError(f"uniform q_len*qlen={q_len}*{num_reqs} must equal M={M}")
        q_len_uniform = q_len

    if softmax_scale is None:
        softmax_scale = (256 ** -0.5) * (float(k_scale) if is_fp8 else 1.0)
    else:
        softmax_scale = float(softmax_scale)
    output_scale = float(v_scale) if is_fp8 else 1.0

    capturing = _is_capturing()
    if num_splits is None:
        num_splits = _auto_splits(num_reqs)
    num_splits = int(num_splits)
    if num_splits < 1 or num_splits > 16:
        raise ValueError("num_splits must be in 1..16")
    if num_splits > 1:
        partial_out, partial_lse = _get_partial(q.device, M, num_splits, capturing)
        po_ptr = ctypes.c_void_p(partial_out.data_ptr())
        pl_ptr = ctypes.c_void_p(partial_lse.data_ptr())
    else:
        po_ptr = None
        pl_ptr = None

    lib = _get_lib()
    page_size = int(k_cache.shape[1])
    rc = lib.qsa_sparse_wmma_launch(
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(k_cache.data_ptr()),
        ctypes.c_void_p(v_cache.data_ptr()),
        ctypes.c_void_p(indices.data_ptr()),
        ctypes.c_void_p(block_table.data_ptr()),
        ctypes.c_void_p(seq_lens.data_ptr()) if seq_lens is not None else None,
        ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else None,
        ctypes.c_void_p(gate_view.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        po_ptr, pl_ptr,
        int(q_len_uniform), int(num_reqs), int(M),
        int(table_width), int(k_cache.shape[0]), int(page_size),
        int(q.stride(0)), int(q.stride(1)),
        int(k_cache.stride(0)), int(k_cache.stride(1)), int(k_cache.stride(2)),
        int(v_cache.stride(0)), int(v_cache.stride(1)), int(v_cache.stride(2)),
        int(indices.stride(0)), int(block_table.stride(0)),
        int(out.stride(0)), int(out.stride(1)),
        int(gate_view.stride(0)), int(gate_view.stride(1)),
        float(softmax_scale), float(output_scale),
        1 if is_fp8 else 0, int(num_splits), ctypes.c_void_p(_stream_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"qsa_sparse_wmma_launch failed rc={rc}")
    wkey = (str(q.device), M, num_reqs, page_size, is_fp8, num_splits)
    _WARMED_KEYS.add(wkey)
    return out


# J2-compatible alias
qsa_sparse_attention = qsa_sparse_wmma_attention


def preallocate_partial(M: int, num_splits: int, device="musa:0") -> None:
    """Preallocate split-K partial workspace outside graph capture."""
    if num_splits > 1:
        _get_partial(torch.device(device), int(M), int(num_splits), False)


__all__ = [
    "qsa_sparse_wmma_attention",
    "qsa_sparse_attention",
    "preallocate_partial",
]
