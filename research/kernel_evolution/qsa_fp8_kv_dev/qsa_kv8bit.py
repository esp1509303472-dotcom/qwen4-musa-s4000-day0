# SPDX-License-Identifier: Apache-2.0
"""MUSA-safe 8-bit QSA KV cache: bitwise e4m3fn uint8 codec + QSA kernels.

Native float8_e4m3fn support is broken on MUSA S4000 / torch_musa 2.11:
  * torch_musa casts to/from float8_e4m3fn do not encode/decode values;
  * Triton lowerings for tl.float8e4nv link against non-PIC helper symbols
    (__mt_tt_e4m3_to_bf16 / __mt_tt_bf16_to_e4m3) and fail at ld.lld.

This module stores plain uint8 bytes in the exact OCP e4m3fn bit layout
(sign1 | exp4 bias 7 | mant3, finite max 448, 0x7f/0xff NaN) and decodes
them with integer bit ops inside the Triton sparse attention kernel. The
layout matches vLLM's `--kv-cache-dtype fp8_e4m3` uint8 storage and the
per-tensor host scales (`layer._k_scale_float` / `._v_scale_float`), so the
KV cache spec / block size calculation is unchanged.

Everything here is isolated under track_k_8bit_kv; no vLLM or plugin source
is modified. See patch_qsa_kv8bit.py for the env-gated hook.
"""
from __future__ import annotations

import math
import torch
from vllm.triton_utils import tl, triton


# ---------------------------------------------------------------------------
# Bitwise e4m3fn <-> fp32 codec (Triton/MUSA compatible; no tl.float8e4nv)
# ---------------------------------------------------------------------------
@triton.jit
def e4m3_to_fp32(b):
    """Decode OCP e4m3fn uint8 byte(s) to fp32 (exact, incl. subnormals/NaN)."""
    u = b.to(tl.int32)
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    # normal: fp32 exp = (exp - 7) + 127 = exp + 120, mant << 20
    normal_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    normal = normal_bits.to(tl.float32, bitcast=True)
    # subnormal/zero: value = mant * 2^-9, apply sign
    sub_mag = mant.to(tl.float32) * 0.001953125
    sub = tl.where(sign != 0, -sub_mag, sub_mag)
    out = tl.where(exp == 0, sub, normal)
    # e4m3fn NaN: exp=15, mant=7. No infinities in e4m3fn.
    is_nan = (exp == 15) & (mant == 7)
    nan_val = tl.full((), 0x7FC00000, tl.int32).to(tl.float32, bitcast=True)
    return tl.where(is_nan, nan_val, out)


@triton.jit
def e4m3_to_bf16(b):
    """Decode OCP e4m3fn uint8 byte(s) directly to bf16 (exact, bit ops)."""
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


@triton.jit
def fp32_to_e4m3(x, scale):
    """Round-to-nearest-even fp32 -> e4m3fn bits (divide by scale, saturate 448)."""
    x = x / scale
    xb = x.to(tl.int32, bitcast=True)
    sign = (xb >> 31) & 1
    ax = tl.abs(x)
    finite_sat = tl.minimum(ax, 448.0)
    ab = finite_sat.to(tl.int32, bitcast=True)
    exp32 = (ab >> 23) & 0xFF
    mant23 = ab & 0x7FFFFF
    rem = mant23 & 0xFFFFF
    m3 = mant23 >> 20
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) != 0))
    m3 = m3 + round_up.to(tl.int32)
    carry = m3 >> 3
    m3 = m3 & 7
    e4 = exp32 - 120 + carry
    e4 = tl.minimum(e4, 15)
    m3 = tl.where(e4 >= 15, tl.minimum(m3, 6), m3)
    normal_byte = (sign << 7) | (e4 << 3) | m3

    # subnormal path (< 2^-6): step 2^-9, RNE
    q = finite_sat / 0.001953125
    fl = tl.floor(q)
    frac = q - fl
    fl_i = fl.to(tl.int32)
    rup = (frac > 0.5) | ((frac == 0.5) & ((fl_i & 1) != 0))
    sub_m = fl_i + rup.to(tl.int32)
    carry_sub = sub_m >= 8
    sub_m = tl.where(carry_sub, 0, sub_m)
    sub_byte = (sign << 7) | tl.where(carry_sub, 8, sub_m)
    is_sub = finite_sat < 0.015625
    byte = tl.where(is_sub, sub_byte, normal_byte)

    # NaN preserved; +/-inf saturates to +/-448 by the clamp above.
    is_nan = (xb & 0x7FFFFFFF) > 0x7F800000
    byte = tl.where(is_nan, 0x7F | (sign << 7), byte)
    return byte.to(tl.uint8)


# ---------------------------------------------------------------------------
# Store: QSA main KV update into uint8 e4m3fn cache (matches reshape_and_cache_flash)
# ---------------------------------------------------------------------------
@triton.jit
def _qsa8_store_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    stride_k_row,
    stride_k_head,
    stride_k_dim,
    stride_v_row,
    stride_v_head,
    stride_v_dim,
    stride_kc_block,
    stride_kc_token,
    stride_kc_head,
    stride_kc_dim,
    stride_vc_block,
    stride_vc_token,
    stride_vc_head,
    stride_vc_dim,
    k_scale,
    v_scale,
    num_blocks,
    num_kv_heads,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    dmask = dims < HEAD_DIM
    slot = tl.load(slots_ptr + token).to(tl.int64)
    valid = (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    page_off = tl.maximum(slot, 0) % PAGE_SIZE
    k = tl.load(
        key_ptr
        + token * stride_k_row
        + head * stride_k_head
        + dims * stride_k_dim,
        mask=dmask & valid,
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        value_ptr
        + token * stride_v_row
        + head * stride_v_head
        + dims * stride_v_dim,
        mask=dmask & valid,
        other=0.0,
    ).to(tl.float32)
    kb = fp32_to_e4m3(k, k_scale)
    vb = fp32_to_e4m3(v, v_scale)
    tl.store(
        key_cache_ptr
        + block * stride_kc_block
        + page_off * stride_kc_token
        + head * stride_kc_head
        + dims * stride_kc_dim,
        kb,
        mask=dmask & valid,
    )
    tl.store(
        value_cache_ptr
        + block * stride_vc_block
        + page_off * stride_vc_token
        + head * stride_vc_head
        + dims * stride_vc_dim,
        vb,
        mask=dmask & valid,
    )


def qsa8_reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Store BF16/FP16/FP32 key/value rows as e4m3 uint8 bytes in QSA cache.

    key/value: [tokens, num_kv_heads, head_dim] or [tokens, head_dim]
    key_cache/value_cache: uint8 views [blocks, page, num_kv_heads, head_dim]
      (the transposed/split views used by FlashAttentionImpl.do_kv_cache_update).
    """
    if key.ndim == 2:
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("QSA KV rows must be [tokens, heads, head_dim]")
    if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
        raise ValueError("qsa8_reshape_and_cache expects uint8 cache views")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA cache must be [blocks, page, heads, head_dim]")
    num_tokens = slot_mapping.numel()
    if key.shape[0] < num_tokens or value.shape[0] < num_tokens:
        raise ValueError("QSA KV rows shorter than slot_mapping")
    num_kv_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]
    page_size = key_cache.shape[1]
    if key.shape[1] != num_kv_heads or key.shape[2] != head_dim:
        raise ValueError("QSA KV row shape does not match cache")
    if value.shape[1] != num_kv_heads or value.shape[2] != head_dim:
        raise ValueError("QSA value row shape does not match cache")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim must be power of two")
    if num_tokens == 0:
        return
    k_scale = float(k_scale)
    v_scale = float(v_scale)
    if k_scale == 0.0 or v_scale == 0.0:
        raise ValueError("KV scales must be nonzero")
    _qsa8_store_kv_kernel[(num_tokens, num_kv_heads)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        k_scale,
        v_scale,
        key_cache.shape[0],
        num_kv_heads,
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# Sparse paged QSA attention reading uint8 e4m3fn cache
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa8_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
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
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys_u8 = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0,
        )
        # Bitwise e4m3fn -> BF16 direct (Q dtype); keeps QK dot in BF16.
        keys = e4m3_to_bf16(keys_u8)
        scores = tl.dot(query, keys)
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        values_u8 = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0,
        )
        values = e4m3_to_bf16(values_u8)
        accumulator = tl.dot(
            probabilities.to(tl.bfloat16),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa8_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


def _select_config8(num_rows, num_kv_heads, use_prefill_config, num_columns):
    # MUSA bitwise-decode kernel is ALU-heavier than BF16 loads; tuned on
    # S4000 GPU1 (rows 3/64/192, topk=2048): >=2 warps avoids a 3.5-3.7x
    # slowdown, splits=4 is best for 64/192 rows, splits=16 for <=24 rows.
    base_programs = num_rows * num_kv_heads
    if base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 2) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 16, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 4
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 4, 2
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 4, 4
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 32, 4, 4
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    num_tiles = triton.cdiv(num_columns, BLOCK_N)
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def qsa8_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """Sparse GQA over uint8 e4m3fn paged K/V caches (MUSA-safe bitwise decode)."""
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError("QSA packed indices need selection columns plus the count column")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    if head_dim < 16 or (head_dim & (head_dim - 1)):
        raise ValueError("head_dim must be a power of two >= 16")
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA sparse attention requires BF16 query")
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise ValueError("qsa8_sparse_paged_attention expects uint8 e4m3 caches")
    if k_cache.device != v_cache.device or k_cache.device != q.device:
        raise ValueError("QSA sparse attention tensors must share a device")
    if logical_indices.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise ValueError("QSA indices and block table must be int32")
    if token_to_req.dtype != torch.int32:
        raise ValueError("QSA token_to_req must be int32")
    if q.stride(2) != k_cache.stride(3) != v_cache.stride(3):
        raise ValueError("QSA last dimension must be contiguous")
    if q.stride(2) != 1 or logical_indices.stride(1) != 1 or block_table.stride(1) != 1:
        raise ValueError("QSA input strides are not supported")
    if token_to_req.stride(0) != 1:
        raise ValueError("token_to_req must be contiguous")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    if out.dtype != q.dtype or out.device != q.device or out.stride(2) != 1:
        raise ValueError("QSA output must be contiguous BF16 on the query device")
    if not output_gate.is_contiguous():
        raise ValueError("output_gate must be contiguous")
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    selection_width = logical_indices.shape[1] - 1
    block_n, partial_warps, num_tiles, num_splits = _select_config8(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width
    )
    softmax_scale = (head_dim ** -0.5) * float(k_scale)
    output_scale = float(v_scale)

    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa8_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa8_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


# ---- convenience wrappers matching vLLM call signatures ---------------------
def qsa8_forward_qsa_kernel(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Mirror Qwen4ExpQSAFlashAttentionImpl.forward_qsa for uint8 fp8 cache."""
    key_cache, value_cache = kv_cache_u8.transpose(1, 2).split(q.shape[-1], dim=-1)
    return qsa8_sparse_paged_attention(
        q,
        key_cache,
        value_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )


def qsa8_sparse_attention_j2_compat(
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
    """Drop-in signature for track_j2_qsa_sparse_attn.qsa_sparse_kv.qsa_sparse_attention.

    Expects uint8 e4m3fn caches (not torch.float8_e4m3fn tensors) and ignores
    J2 tuning args, dispatching to the tuned S4000 bitwise-decode kernel.
    J2's own fp8 branches (`keys.to(query.dtype)` on float8 loads) fail at MUSA
    ld.lld; point J2 at this adapter or replace those branches with our
    e4m3_to_bf16 helper for 8-bit KV support.
    """
    if k_scale is None:
        k_scale = 1.0 if softmax_scale is None else float(softmax_scale) * (q.shape[-1] ** 0.5)
    if v_scale is None:
        v_scale = 1.0
    return qsa8_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        False,
        out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )


def qsa8_reshape_and_cache_unified(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Mirror FlashAttentionImpl.do_kv_cache_update for uint8 fp8 QSA cache."""
    head_size = key.shape[-1]
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    qsa8_reshape_and_cache(
        key, value, key_cache, value_cache, slot_mapping, k_scale, v_scale
    )


__all__ = [
    "e4m3_to_fp32",
    "e4m3_to_bf16",
    "fp32_to_e4m3",
    "qsa8_reshape_and_cache",
    "qsa8_reshape_and_cache_unified",
    "qsa8_sparse_paged_attention",
    "qsa8_forward_qsa_kernel",
    "qsa8_sparse_attention_j2_compat",
]
