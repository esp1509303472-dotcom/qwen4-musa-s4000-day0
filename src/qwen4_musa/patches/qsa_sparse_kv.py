# SPDX-License-Identifier: Apache-2.0
"""Triton sparse QSA: long-context QSA sparse paged GQA attention for MUSA mp_22.

Reads the packed QSA selection buffer ``topk_indices_buffer`` of shape
``[num_rows, TOPK + 1]`` (TOPK = token_topk + compress_ratio - 1 = 2051 for
Qwen4; trailing column = per-row valid-entry count) and runs paged GQA directly
over a BF16 (or FP8 hook) main KV cache.

Design:
  * one program per (query row, kv head, split); query heads of the GQA group
    are packed into a BLOCK_M=16 WMMA tile (4 real local heads, padded rows).
  * BLOCK_N=64, num_warps=2, en_wmma=True for mp22 BF16 Tensor Core.
  * arbitrary row count M (decode q=1..5, mixed requests, or prefill chunks
    up to max_num_batched_tokens), arbitrary seq_len 1..68K, arbitrary page_size
    multiple of 16 (544 / 288), arbitrary block table width / strides.
  * all loop bounds / bounds checks are device-value based (valid_count,
    logical indices, block table), so the kernel is graph-capture safe; there
    is no host branch on seq_len or host scalar read.
"""
from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


# Bitwise OCP e4m3fn -> bf16 decode (MUSA ld.lld crashes on native fp8 casts).
# Adapted from FP8 QSA KV's qsa_kv8bit.py (read-only reference, copied here).
@triton.jit
def e4m3_to_bf16(b):
    """OCP e4m3fn -> bf16 decode (FP8 QSA KV reference path; exact)."""
    u = b.to(tl.int32)
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    normal_bits = (sign << 15) | ((exp + 120) << 7) | (mant << 4)
    normal_bf = normal_bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
    sub_mag = mant.to(tl.float32) * 0.001953125
    sub_f = tl.where(sign != 0, -sub_mag, sub_mag)
    sub_bf = sub_f.to(tl.bfloat16)
    out = tl.where(exp == 0, sub_bf, normal_bf)
    is_nan = (exp == 15) & (mant == 7)
    nan_bf = tl.full((), 0x7FC0, tl.int16).to(tl.bfloat16, bitcast=True)
    return tl.where(is_nan, nan_bf, out)


@triton.jit(
    do_not_specialize=[
        "num_cache_blocks",
        "num_requests",
        "table_width",
        "stride_table_req",
        "num_rows",
    ]
)
def _qsa_sparse_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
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
    stride_indices_row,
    stride_table_req,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    table_width,
    softmax_scale,
    output_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    row_i64 = row.to(tl.int64)

    request = tl.load(token_to_req_ptr + row_i64)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # Packed selection buffer: trailing column TOPK is the row's valid count.
    valid_count = tl.load(indices_ptr + row_i64 * stride_indices_row + TOPK)
    valid_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)

    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row_i64 * stride_q_row
        + (first_head + head_offsets[:, None]).to(tl.int64) * stride_q_head
        + dim_offsets[None, :].to(tl.int64),
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.cdiv(valid_count, BLOCK_N)

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row_i64 * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        logical_token = tl.where(columns < valid_count, logical_token, -1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token - logical_page * PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < table_width)
        )
        safe_physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, tl.maximum(table_width - 1, 0)).to(tl.int64),
            mask=valid,
            other=-1,
        )
        valid = valid & (safe_physical_page >= 0) & (
            safe_physical_page < num_cache_blocks
        )
        safe_page = tl.maximum(safe_physical_page, 0).to(tl.int64)
        safe_offset = page_offset.to(tl.int64)

        key_ptrs = (
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + safe_offset[None, :] * stride_k_token
            + (kv_head.to(tl.int64) * stride_k_head)
            + dim_offsets[:, None].to(tl.int64)
        )
        keys = tl.load(key_ptrs, mask=valid[None, :], other=0)
        if IS_FP8:
            keys = e4m3_to_bf16(keys)

        scores = tl.dot(query, keys)
        scores = scores * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)

        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :],
            tl.math.exp2(scores - next_max[:, None]),
            0.0,
        )

        value_ptrs = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + safe_offset[:, None] * stride_v_token
            + (kv_head.to(tl.int64) * stride_v_head)
            + dim_offsets[None, :].to(tl.int64)
        )
        values = tl.load(value_ptrs, mask=valid[:, None], other=0)
        if IS_FP8:
            values = e4m3_to_bf16(values)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE

    if NUM_SPLITS == 1:
        normalized = normalized.to(out_ptr.dtype.element_ty)
        gate_ptrs = (
            output_gate_ptr
            + row_i64 * stride_gate_row
            + (first_head + head_offsets[:, None]).to(tl.int64) * stride_gate_head
            + dim_offsets[None, :].to(tl.int64)
        )
        gate = tl.load(gate_ptrs, mask=output_mask, other=0.0).to(tl.float32)
        gated = normalized.to(tl.float32) * tl.sigmoid(gate)
        out_ptrs = (
            out_ptr
            + row_i64 * stride_out_row
            + (first_head + head_offsets[:, None]).to(tl.int64) * stride_out_head
            + dim_offsets[None, :].to(tl.int64)
        )
        tl.store(out_ptrs, gated, mask=output_mask)
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id.to(tl.int64) * num_rows + row_i64)
        tl.store(
            partial_out_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            .to(tl.int64)
            * HEAD_DIM
            + dim_offsets[None, :].to(tl.int64),
            normalized,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + partial_row * NUM_QUERY_HEADS
            + (first_head + head_offsets).to(tl.int64),
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_sparse_merge_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    out_ptr,
    output_gate_ptr,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS

    lse = tl.load(
        partial_lse_ptr
        + (split_offsets.to(tl.int64) * num_rows + row_i64) * NUM_QUERY_HEADS
        + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row_i64
    partial_output = tl.load(
        partial_out_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :].to(tl.int64),
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / tl.maximum(denominator, 1.0e-20), 0.0)
    merged = merged.to(out_ptr.dtype.element_ty)
    gate = tl.load(
        output_gate_ptr
        + row_i64 * stride_gate_row
        + head.to(tl.int64) * stride_gate_head
        + dim_offsets.to(tl.int64)
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(gate)
    tl.store(
        out_ptr
        + row_i64 * stride_out_row
        + head.to(tl.int64) * stride_out_head
        + dim_offsets.to(tl.int64),
        merged,
    )


_WORKSPACE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_WARMED: set[tuple] = set()
_ACTIVE_PAGE_SIZE: int | None = None


def set_active_page_size(page_size: int | None) -> None:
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


def _warm_key(device, num_rows, num_q_heads, num_kv_heads, head_dim, num_splits,
              block_n, block_m, num_warps, num_stages, en_wmma, page_size, is_fp8):
    return (
        str(device), int(num_rows), int(num_q_heads), int(num_kv_heads),
        int(head_dim), int(num_splits), int(block_n), int(block_m),
        int(num_warps), int(num_stages), bool(en_wmma), int(page_size),
        bool(is_fp8),
    )


def is_qsa_sparse_ready(
    num_rows, num_q_heads=4, num_kv_heads=1, head_dim=256, *,
    device="musa:0", num_splits=4, block_n=64, num_warps=2, num_stages=1,
    en_wmma=True, page_size=544, is_fp8=False,
) -> bool:
    block_m = max(16, triton.next_power_of_2(num_q_heads // num_kv_heads))
    key = _warm_key(device, num_rows, num_q_heads, num_kv_heads, head_dim,
                    num_splits, block_n, block_m, num_warps, num_stages,
                    en_wmma, page_size, is_fp8)
    return key in _WARMED


def _get_workspace(device, num_splits, num_rows, num_q_heads, head_dim, dtype):
    key = (str(device), int(num_splits), int(num_rows), int(num_q_heads),
           int(head_dim), str(dtype))
    ws = _WORKSPACE.get(key)
    if ws is None:
        partial_out = torch.empty(
            (num_splits, num_rows, num_q_heads, head_dim),
            dtype=torch.float32, device=device,
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_q_heads),
            dtype=torch.float32, device=device,
        )
        ws = (partial_out, partial_lse)
        _WORKSPACE[key] = ws
    return ws


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_splits: int = 4,
    block_n: int = 64,
    num_warps: int = 2,
    num_stages: int = 1,
    en_wmma: bool = True,
    softmax_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton unavailable")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if indices.shape[1] < 2:
        raise ValueError("QSA packed indices need selection columns plus count")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    num_query_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    if k_cache.shape[0] <= 0 or k_cache.shape[1] <= 0 or block_table.shape[1] <= 0:
        raise ValueError("QSA sparse attention cache/table must be nonempty")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("QSA requires contiguous head dimension")
    if indices.stride(1) != 1 or block_table.stride(1) != 1 or token_to_req.stride(0) != 1:
        raise ValueError("QSA requires contiguous metadata last dims")
    page_size = k_cache.shape[1]
    if page_size < 16 or page_size % 16:
        raise ValueError(f"QSA KV page_size must be a multiple of 16, got {page_size}")
    is_fp8 = k_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    if is_fp8:
        if k_scale is None or v_scale is None:
            raise ValueError("fp8 QSA requires k_scale and v_scale")
        if k_cache.dtype == torch.float8_e4m3fn:
            k_cache = k_cache.view(torch.uint8)
            v_cache = v_cache.view(torch.uint8)
        sel_scale = (head_dim**-0.5) * float(k_scale)
        out_scale = float(v_scale)
    else:
        if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
            raise ValueError("QSA sparse attention supports bf16 or fp8-e4m3 KV")
        if q.dtype != torch.bfloat16:
            raise ValueError("QSA requires BF16 query")
        sel_scale = head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
        out_scale = 1.0
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("QSA sparse output must match query")
    if out.stride(2) != 1:
        raise ValueError("QSA output head dim must be contiguous")
    if not output_gate.is_contiguous():
        raise ValueError("QSA output_gate must be contiguous")
    gate_view = output_gate.view_as(q)
    num_rows = q.shape[0]
    if num_rows == 0:
        return out
    if num_splits not in (1, 2, 4, 8, 16):
        raise ValueError("num_splits must be in {1,2,4,8,16}")
    block_m = max(16, triton.next_power_of_2(group_size))
    if block_m < 16:
        block_m = 16
    topk = indices.shape[1] - 1
    num_blocks = k_cache.shape[0]
    num_requests = block_table.shape[0]
    table_width = block_table.shape[1]

    set_active_page_size(page_size)
    wkey = _warm_key(q.device, num_rows, num_query_heads, num_kv_heads,
                     head_dim, num_splits, block_n, block_m, num_warps,
                     num_stages, en_wmma, page_size, is_fp8)
    capturing = _is_capturing()
    if capturing and wkey not in _WARMED:
        raise RuntimeError(
            "qsa_sparse_attention kernel/workspace not warmed before MUSA graph capture"
        )
    if num_splits == 1:
        partial_out = out
        partial_lse = out
    else:
        partial_out, partial_lse = _get_workspace(
            q.device, num_splits, num_rows, num_query_heads, head_dim, q.dtype
        )

    grid = (num_rows, num_kv_heads, num_splits)
    _qsa_sparse_attn_kernel[grid](
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        partial_out,
        partial_lse,
        out,
        gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        gate_view.stride(0),
        gate_view.stride(1),
        num_rows,
        num_blocks,
        num_requests,
        table_width,
        sel_scale,
        out_scale,
        TOPK=topk,
        PAGE_SIZE=page_size,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP8=is_fp8,
        num_warps=num_warps,
        num_stages=num_stages,
        en_wmma=en_wmma,
    )
    if num_splits > 1:
        block_splits = triton.next_power_of_2(num_splits)
        _qsa_sparse_merge_kernel[(num_rows, num_query_heads)](
            partial_out,
            partial_lse,
            out,
            gate_view,
            out.stride(0),
            out.stride(1),
            gate_view.stride(0),
            gate_view.stride(1),
            num_rows,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=block_splits,
            num_warps=2,
            num_stages=1,
        )
    _WARMED.add(wkey)
    return out


def warmup_qsa_sparse(
    num_rows,
    num_q_heads=4,
    num_kv_heads=1,
    head_dim=256,
    *,
    device="musa:0",
    num_splits=4,
    block_n=64,
    num_warps=2,
    num_stages=1,
    en_wmma=True,
    page_size=544,
    topk=2051,
    is_fp8=False,
    block_stride=None,
    sync=True,
):
    """Compile kernels + allocate persistent workspace outside graph capture."""
    dev = torch.device(device)
    num_rows = int(num_rows)
    if page_size < 16 or page_size % 16:
        raise ValueError(f"page_size must be positive multiple of 16, got {page_size}")
    q = torch.zeros((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    gate = torch.zeros_like(q)
    out = torch.empty_like(q)
    cache_dtype = torch.float8_e4m3fn if is_fp8 else torch.bfloat16
    kv_page_elems = head_dim * 2 * num_kv_heads
    if block_stride is None:
        block_stride = 2 * page_size * kv_page_elems
    num_blocks = 2 if num_splits > 1 else 1
    # Construct strided cache views [num_blocks, page_size, num_kv_heads, head_dim]
    # with token stride == kv_page_elems (interleaved K/V per token).
    total = (num_blocks - 1) * block_stride + page_size * kv_page_elems
    if is_fp8:
        storage = torch.zeros(total, dtype=torch.uint8, device=dev)
        block_bytes = block_stride
    else:
        storage = torch.zeros(total, dtype=torch.bfloat16, device=dev)
        block_bytes = block_stride
    cache_view = torch.as_strided(
        storage,
        size=(num_blocks, page_size, num_kv_heads, kv_page_elems),
        stride=(block_bytes, kv_page_elems, page_size * kv_page_elems, 1),
    )
    k_cache, v_cache = cache_view.split(head_dim, dim=-1)
    num_reqs = max(1, num_rows)
    block_table = torch.zeros((num_reqs, 4), dtype=torch.int32, device=dev)
    token_to_req = torch.zeros((num_rows,), dtype=torch.int32, device=dev)
    indices = torch.full((num_rows, topk + 1), -1, dtype=torch.int32, device=dev)
    indices[:, topk] = 0
    k_scale = None
    v_scale = None
    if is_fp8:
        k_scale = 1.0
        v_scale = 1.0
    qsa_sparse_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req, gate, out,
        num_splits=num_splits, block_n=block_n, num_warps=num_warps,
        num_stages=num_stages, en_wmma=en_wmma,
        k_scale=k_scale, v_scale=v_scale,
    )
    if sync:
        torch.musa.synchronize()
