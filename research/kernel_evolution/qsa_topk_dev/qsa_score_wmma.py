"""fast top-k standalone MUSA WMMA grouped scoring wrapper (ctypes, graph safe).

Launch: 2 MUSA warpgroups (256 threads/block) x 16 keys each = 32 keys per
iteration; one block per (request, logical page). Supports q_len 1..4 and
page_size 544/576. Output logits [M, columns] fp32 matches reference head ReLU
pairwise sum; max diff vs vLLM tl.dot reference ~5e-6 (fp32 reduction order).
"""
from __future__ import annotations
import ctypes, os
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "libqsa_score_wmma.so")
_LIB = None

def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        P, I = ctypes.c_void_p, ctypes.c_int
        lib.qsa_score_wmma_launch.argtypes = [
            I, I, I, I, I, I, P, P, P, P, P, I, I, I, I, I, P]
        lib.qsa_score_wmma_launch.restype = I
        _LIB = lib
    return _LIB

def _stream_ptr():
    s = torch.musa.current_stream()
    return int(getattr(s, "musa_stream", s))

def qsa_score_paged_decode_wmma(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    q_len: int,
    columns: int | None = None,
) -> None:
    """Score paged compressed keys -> logits[M, columns] fp32, q_len in 1..4.

    Supports page_size 544/576 (template specializations). Q BF16 [M,4,128],
    k_cache BF16 [blocks,page,1,128], block_table int32 [num_reqs,table_width],
    visible int32 [M]. No allocation, launches on current stream (graph-safe).
    """
    M = q.shape[0]
    assert M % q_len == 0
    num_reqs = M // q_len
    page = int(k_cache.shape[1])
    table_width = int(block_table.shape[1])
    cols = int(columns if columns is not None else (logits.shape[1] if logits.ndim == 2 else table_width * page))
    assert q.shape[1] == 4 and q.shape[2] == 128
    assert q.dtype == torch.bfloat16 and k_cache.dtype == torch.bfloat16
    assert block_table.shape[0] == num_reqs
    assert visible_blocks.numel() == M
    lib = _get_lib()
    rc = lib.qsa_score_wmma_launch(
        int(q_len), page, num_reqs, table_width, int(os.environ.get("QSA_WMMA_TPB","1")), 256,
        ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(k_cache.data_ptr()),
        ctypes.c_void_p(block_table.data_ptr()), ctypes.c_void_p(visible_blocks.data_ptr()),
        ctypes.c_void_p(logits.data_ptr()),
        int(k_cache.stride(0)), int(k_cache.stride(1)), int(block_table.stride(0)),
        int(logits.stride(0)), cols, ctypes.c_void_p(_stream_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"qsa_score_wmma_launch rc={rc}")

__all__ = ["qsa_score_paged_decode_wmma"]
