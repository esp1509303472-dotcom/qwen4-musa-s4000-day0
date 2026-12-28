# SPDX-License-Identifier: Apache-2.0
"""Shared-KV Split-K GQA for QSA short-context dense causal attention.

Specialized for:
  - uniform q in {1,2,3,4,5} query tokens per request
  - 1 local KV head, all local Q heads (group_size = Hq)
  - head_dim 256, page size any multiple of 16 (544, 288, ...)
  - max_seq_len <= 2048 (<=4 logical pages; at most 2 pages for <=1024)
  - rows grouped contiguously per request: row = req * q_len + query_token

All local Q heads x q query tokens of a request stay resident in one program;
each logical KV token is read once per request (split-K over logical tiles).
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit(
    do_not_specialize=[
        "num_cache_blocks",
        "table_width",
        "stride_table_req",
        "num_rows",
    ]
)
def _qsa_shared_kv_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    logical_pos_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    out_ptr,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_table_req,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    num_cache_blocks,
    table_width,
    softmax_scale,
    Q_LEN: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    request = pid // NUM_SPLITS
    split_id = pid % NUM_SPLITS

    m_offsets = tl.arange(0, BLOCK_M)
    d_offsets = tl.arange(0, HEAD_DIM)
    n_offsets = tl.arange(0, BLOCK_N)

    qi = m_offsets // NUM_Q_HEADS
    qh = m_offsets % NUM_Q_HEADS
    m_valid = m_offsets < (Q_LEN * NUM_Q_HEADS)
    q_row = request * Q_LEN + qi

    q_ptrs = (
        q_ptr
        + q_row[:, None].to(tl.int64) * stride_q_row
        + qh[:, None].to(tl.int64) * stride_q_head
        + d_offsets[None, :].to(tl.int64)
    )
    q_tile = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

    pos_i64 = tl.load(logical_pos_ptr + q_row, mask=m_valid, other=-1)
    pos = pos_i64.to(tl.int32)
    max_pos = tl.max(tl.where(m_valid, pos, -1), axis=0)
    tile_end = tl.cdiv(tl.maximum(max_pos + 1, 0), BLOCK_N)

    score_scale = softmax_scale * 1.4426950408889634

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for tile in range(split_id, tile_end, NUM_SPLITS):
        logical_tok = tile * BLOCK_N + n_offsets
        page_idx = logical_tok // PAGE_SIZE
        page_off = logical_tok - page_idx * PAGE_SIZE
        in_table = page_idx < table_width
        safe_page_idx = tl.minimum(
            tl.maximum(page_idx, 0), tl.maximum(table_width - 1, 0)
        )
        physical_page = tl.load(
            block_table_ptr
            + request.to(tl.int64) * stride_table_req
            + safe_page_idx.to(tl.int64),
            mask=in_table,
            other=-1,
        )
        page_ok = (
            in_table
            & (physical_page >= 0)
            & (physical_page < num_cache_blocks)
        )
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)

        k_ptrs = (
            k_cache_ptr
            + safe_page[:, None] * stride_k_block
            + page_off[:, None].to(tl.int64) * stride_k_token
            + d_offsets[None, :].to(tl.int64)
        )
        keys = tl.load(k_ptrs, mask=page_ok[:, None], other=0.0)

        scores = tl.dot(q_tile, tl.trans(keys)) * score_scale
        causal = logical_tok[None, :] <= pos[:, None]
        valid = m_valid[:, None] & causal & page_ok[None, :]
        scores = tl.where(valid, scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid, tl.math.exp2(scores - next_max[:, None]), 0.0
        )

        v_ptrs = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_off[:, None].to(tl.int64) * stride_v_token
            + d_offsets[None, :].to(tl.int64)
        )
        values = tl.load(v_ptrs, mask=page_ok[:, None], other=0.0)

        accumulator = tl.dot(
            probabilities.to(tl.bfloat16),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    normalized = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )

    if NUM_SPLITS > 1:
        out_off = (
            (
                split_id.to(tl.int64) * num_rows
                + q_row[:, None].to(tl.int64)
            )
            * NUM_Q_HEADS
            + qh[:, None].to(tl.int64)
        ) * HEAD_DIM + d_offsets[None, :].to(tl.int64)
        tl.store(partial_out_ptr + out_off, normalized, mask=m_valid[:, None])
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        lse_off = (
            (split_id.to(tl.int64) * num_rows + q_row.to(tl.int64))
            * NUM_Q_HEADS
            + qh.to(tl.int64)
        )
        tl.store(partial_lse_ptr + lse_off, partial_lse, mask=m_valid)
    else:
        norm_f32 = normalized.to(tl.bfloat16).to(tl.float32)
        gate_ptrs = (
            output_gate_ptr
            + q_row[:, None].to(tl.int64) * stride_gate_row
            + qh[:, None].to(tl.int64) * stride_gate_head
            + d_offsets[None, :].to(tl.int64)
        )
        gate = tl.load(gate_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        gated = norm_f32 * tl.sigmoid(gate)
        out_ptrs = (
            out_ptr
            + q_row[:, None].to(tl.int64) * stride_out_row
            + qh[:, None].to(tl.int64) * stride_out_head
            + d_offsets[None, :].to(tl.int64)
        )
        tl.store(out_ptrs, gated.to(tl.bfloat16), mask=m_valid[:, None])


@triton.jit(
    do_not_specialize=["num_rows"]
)
def _qsa_shared_kv_merge_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    output_gate_ptr,
    out_ptr,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    splits = tl.arange(0, BLOCK_SPLITS)
    heads = tl.arange(0, NUM_Q_HEADS)
    d_offsets = tl.arange(0, HEAD_DIM)
    split_mask = splits < NUM_SPLITS

    lse_ptrs = (
        partial_lse_ptr
        + splits[:, None].to(tl.int64) * num_rows * NUM_Q_HEADS
        + row.to(tl.int64) * NUM_Q_HEADS
        + heads[None, :].to(tl.int64)
    )
    lse = tl.load(lse_ptrs, mask=split_mask[:, None], other=-float("inf"))
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(
        split_mask[:, None] & has_values[None, :],
        lse - lse_max[None, :],
        -float("inf"),
    )
    weights = tl.math.exp2(shifted)
    denom = tl.sum(weights, axis=0)

    p_ptrs = (
        partial_out_ptr
        + (
            (
                splits[:, None, None].to(tl.int64) * num_rows
                + row.to(tl.int64)
            )
            * NUM_Q_HEADS
            + heads[None, :, None].to(tl.int64)
        )
        * HEAD_DIM
        + d_offsets[None, None, :].to(tl.int64)
    )
    partial = tl.load(p_ptrs, mask=split_mask[:, None, None], other=0.0)
    w3 = tl.where(has_values[None, :, None], weights[:, :, None], 0.0)
    merged = tl.sum(partial * w3, axis=0)
    merged = tl.where(
        denom[:, None] > 0,
        merged / tl.maximum(denom[:, None], 1.0e-20),
        0.0,
    )
    merged_f32 = merged.to(tl.bfloat16).to(tl.float32)

    gate_ptrs = (
        output_gate_ptr
        + row.to(tl.int64) * stride_gate_row
        + heads[:, None].to(tl.int64) * stride_gate_head
        + d_offsets[None, :].to(tl.int64)
    )
    gate = tl.load(gate_ptrs).to(tl.float32)
    gated = merged_f32 * tl.sigmoid(gate)

    out_ptrs = (
        out_ptr
        + row.to(tl.int64) * stride_out_row
        + heads[:, None].to(tl.int64) * stride_out_head
        + d_offsets[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, gated.to(tl.bfloat16))


# Persistent workspace cache: allocated outside capture and reused.
_WORKSPACE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_WARMED: set[tuple] = set()
_ACTIVE_PAGE_SIZE: int | None = None


def set_active_page_size(page_size: int | None) -> None:
    """Record the currently bound QSA main KV page size (e.g. 544 or 288)."""
    global _ACTIVE_PAGE_SIZE
    try:
        ps = int(page_size) if page_size is not None else None
    except Exception:
        ps = None
    if ps is not None and ps > 0:
        _ACTIVE_PAGE_SIZE = ps


def get_active_page_size() -> int | None:
    return _ACTIVE_PAGE_SIZE


def _is_capturing() -> bool:
    try:
        return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        try:
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False


def _warm_key(device, q_len, num_rows, num_q_heads, head_dim, num_splits,
              block_n, num_warps, num_stages, en_wmma, page_size):
    return (
        str(device), int(q_len), int(num_rows), int(num_q_heads), int(head_dim),
        int(num_splits), int(block_n), int(num_warps), int(num_stages), bool(en_wmma),
        int(page_size),
    )


def is_qsa_shared_kv_ready(
    q_len, num_rows, num_q_heads=4, head_dim=256, *,
    device="musa:0", num_splits=8, block_n=32, num_warps=2, num_stages=2,
    en_wmma=True, page_size=544,
) -> bool:
    key = _warm_key(device, q_len, num_rows, num_q_heads, head_dim, num_splits,
                    block_n, num_warps, num_stages, en_wmma, page_size)
    return key in _WARMED


def warmup_qsa_shared_kv(
    q_len, num_rows, num_q_heads=4, head_dim=256, *,
    device="musa:0", num_splits=8, block_n=32, num_warps=2, num_stages=2,
    en_wmma=True, page_size=544, sync=True,
):
    """Compile kernels and allocate persistent workspace outside capture."""
    if device is None:
        device = "musa:0"
    dev = torch.device(device)
    num_rows = int(num_rows)
    num_reqs = max(1, num_rows // int(q_len))
    q = torch.zeros((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    gate = torch.zeros_like(q)
    out = torch.empty_like(q)
    # Small cache views with runtime token stride 512 and block stride divisible by 16.
    PAGE = int(page_size)
    if PAGE < 16 or PAGE % 16:
        raise ValueError(f"page_size must be a positive multiple of 16, got {PAGE}")
    block_stride = 2 * PAGE * 512
    storage = torch.zeros(2 * block_stride, dtype=torch.bfloat16, device=dev)
    view = torch.as_strided(
        storage, size=(2, 1, PAGE, 512),
        stride=(block_stride, PAGE * 512, 512, 1),
    )
    kv = view.transpose(1, 2)
    k, v = kv.split(head_dim, dim=-1)
    block_table = torch.zeros((num_reqs, 8), dtype=torch.int32, device=dev)
    logical_pos = torch.zeros((num_rows,), dtype=torch.int64, device=dev)
    qsa_shared_kv_attention(
        q, k, v, block_table, logical_pos, gate, out,
        q_len=q_len, num_splits=num_splits, block_n=block_n,
        num_warps=num_warps, num_stages=num_stages, en_wmma=en_wmma,
    )
    if sync:
        torch.musa.synchronize()


def _get_workspace(device, num_splits, num_rows, num_q_heads, head_dim):
    key = (device, num_splits, num_rows, num_q_heads, head_dim)
    ws = _WORKSPACE.get(key)
    if ws is None:
        partial_out = torch.empty(
            (num_splits, num_rows, num_q_heads, head_dim),
            dtype=torch.float32,
            device=device,
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_q_heads),
            dtype=torch.float32,
            device=device,
        )
        ws = (partial_out, partial_lse)
        _WORKSPACE[key] = ws
    return ws


def qsa_shared_kv_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    logical_positions: torch.Tensor,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    q_len: int,
    num_splits: int = 8,
    block_n: int = 32,
    num_warps: int = 2,
    num_stages: int = 2,
    en_wmma: bool = True,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton unavailable")
    if q.ndim != 3 or q.shape[2] != 256:
        raise ValueError("shared-KV QSA requires q [rows, q_heads, 256]")
    if q_len not in (1, 2, 3, 4, 5):
        raise ValueError("shared-KV QSA requires uniform q_len in {1,2,3,4,5}")
    num_rows, num_q_heads, head_dim = q.shape
    if num_rows % q_len:
        raise ValueError("rows must be a multiple of q_len")
    num_reqs = num_rows // q_len
    if block_table.shape[0] < num_reqs:
        raise ValueError("block_table has too few rows")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("invalid K/V cache shape")
    page_size = k_cache.shape[1]
    if k_cache.shape[2] != 1 or k_cache.shape[3] != head_dim:
        raise ValueError("shared-KV QSA requires 1 local KV head")
    if num_splits not in (1, 2, 4, 8):
        raise ValueError("num_splits must be 1, 2, 4 or 8")
    if out is None:
        out = torch.empty_like(q)
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    block_m = triton.next_power_of_2(q_len * num_q_heads)
    if block_m < 16:
        block_m = 16
    grid = (num_reqs * num_splits,)
    if page_size < 16 or page_size % 16:
        raise ValueError(f"QSA KV page_size must be a multiple of 16, got {page_size}")
    set_active_page_size(page_size)
    wkey = _warm_key(
        q.device, q_len, num_rows, num_q_heads, head_dim,
        num_splits, block_n, num_warps, num_stages, en_wmma, page_size,
    )
    capturing = _is_capturing()
    if capturing and wkey not in _WARMED:
        raise RuntimeError(
            "qsa_shared_kv kernel/workspace not warmed before MUSA graph capture"
        )
    if num_splits > 1:
        partial_out, partial_lse = _get_workspace(
            q.device, num_splits, num_rows, num_q_heads, head_dim
        )
    else:
        partial_out = out
        partial_lse = out

    _qsa_shared_kv_splitk_kernel[grid](
        q,
        k_cache,
        v_cache,
        block_table,
        logical_positions,
        partial_out,
        partial_lse,
        out,
        output_gate,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate.stride(0),
        output_gate.stride(1),
        num_rows,
        k_cache.shape[0],
        block_table.shape[1],
        softmax_scale,
        Q_LEN=q_len,
        NUM_Q_HEADS=num_q_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        num_warps=num_warps,
        num_stages=num_stages,
        en_wmma=en_wmma,
    )
    if num_splits > 1:
        block_splits = triton.next_power_of_2(num_splits)
        _qsa_shared_kv_merge_kernel[(num_rows,)](
            partial_out,
            partial_lse,
            output_gate,
            out,
            out.stride(0),
            out.stride(1),
            output_gate.stride(0),
            output_gate.stride(1),
            num_rows,
            NUM_Q_HEADS=num_q_heads,
            HEAD_DIM=head_dim,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=block_splits,
            num_warps=4,
            num_stages=1,
        )
    _WARMED.add(wkey)
    return out
