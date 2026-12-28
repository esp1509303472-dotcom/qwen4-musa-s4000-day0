"""WMMA dynamic QSA indexer MUSA WMMA grouped scoring wrapper (ctypes, graph safe).

Extended from fast top-k qsa_score_wmma.py:
  - QLEN 1..4, compressed page sizes 136/288/544/576.
  - Optional ``short_pos``/``short_seq`` GPU predicate: rows whose max logical
    position < short_seq return immediately (keeps J1 short <=2048 graphs fast).
Default call (short_pos=None) matches fast top-k behavior exactly.
"""
from __future__ import annotations
from ..paths import lib_path as _lib_path

import ctypes, os
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = _lib_path("libqsa_score_wmma.so")
_LIB = None

SUPPORTED_PAGES = (72, 136, 144, 288, 544, 576)
SUPPORTED_QLEN = (1, 2, 3, 4)


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        P, I = ctypes.c_void_p, ctypes.c_int
        lib.qsa_score_wmma_j3_launch.argtypes = [
            I, I, I, I, I, I,      # qlen, page, num_reqs, table_width, tpb, th
            P, P, P, P, P,         # q, k_cache, block_table, visible, short_pos
            I,                     # short_seq
            P,                     # logits
            I, I, I, I,            # stride_blk, stride_tok, stride_bt, stride_logits
            I, P,                  # columns, stream
        ]
        lib.qsa_score_wmma_j3_launch.restype = I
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
    *,
    short_pos: torch.Tensor | None = None,
    short_seq: int = 0,
) -> None:
    """Score paged compressed keys -> logits[M, columns] fp32, q_len in 1..4."""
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
    assert q_len in SUPPORTED_QLEN, f"unsupported q_len={q_len}"
    assert page in SUPPORTED_PAGES, f"unsupported page_size={page}"
    if short_pos is not None and short_seq > 0:
        assert short_pos.dtype == torch.int64
        assert short_pos.numel() >= M
        assert short_pos.is_contiguous()
        pos_ptr = ctypes.c_void_p(int(short_pos.data_ptr()))
        ss = int(short_seq)
    else:
        pos_ptr = ctypes.c_void_p(0)
        ss = 0
    lib = _get_lib()
    rc = lib.qsa_score_wmma_j3_launch(
        int(q_len), page, num_reqs, table_width,
        int(os.environ.get("QSA_WMMA_TPB", "1")), 256,
        ctypes.c_void_p(int(q.data_ptr())),
        ctypes.c_void_p(int(k_cache.data_ptr())),
        ctypes.c_void_p(int(block_table.data_ptr())),
        ctypes.c_void_p(int(visible_blocks.data_ptr())),
        pos_ptr,
        ss,
        ctypes.c_void_p(int(logits.data_ptr())),
        int(k_cache.stride(0)), int(k_cache.stride(1)),
        int(block_table.stride(0)), int(logits.stride(0)),
        cols, ctypes.c_void_p(_stream_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"qsa_score_wmma_j3_launch rc={rc}")


__all__ = ["qsa_score_paged_decode_wmma", "SUPPORTED_PAGES", "SUPPORTED_QLEN"]
