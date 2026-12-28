# SPDX-License-Identifier: Apache-2.0
"""Triton sparse QSA: packed-union sparse paged GQA attention (MUSA mp_22).

Exact multi-row packing for QSA spec decode (q_len in {2,3,4}):
  * query rows of one request are contiguous (request-major uniform decode)
  * all q local-query rows (q*4 <= 16) are packed into one BLOCK_M=16 WMMA tile
  * the exact union of selected compressed blocks (4 tokens each) across the
    q rows is compacted on device; each unique block's K/V is loaded once and
    masked per row with a 4-bit nibble mask (handles differing topk lists and
    partial open-group tails exactly)
  * all loop bounds are read from device tensors (union_count, valid counts),
    so graph capture/replay with changing indices/lengths is safe.

Preprocessing (all inside the captured graph, device-only):
  1. clear_workspace: zero per-row block nibble table + union counters
  2. build_rowmask: parse packed topk buffer (groups of 4 token columns per
     compressed block; tail group is partial) into row_mask[row, block]=nibble
  3. build_union: scan row_mask per request group, compact non-zero blocks with
     packed row nibble masks into union_blocks/union_masks via tl.cumsum +
     atomic counter.
"""
from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from .qsa_sparse_kv import _qsa_sparse_merge_kernel, e4m3_to_bf16

ROWMASK_CAP = 20480  # > 68K/4 compressed blocks, independent of page_size


@triton.jit(do_not_specialize=["num_mask", "num_groups"])
def _qsa_clear_workspace_kernel(
    rowmask_ptr,
    counts_ptr,
    num_mask,
    num_groups,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(rowmask_ptr + offs, 0, mask=offs < num_mask)
    if pid == 0:
        for s in range(0, tl.cdiv(num_groups, BLOCK)):
            g = s * BLOCK + tl.arange(0, BLOCK)
            tl.store(counts_ptr + g, 0, mask=g < num_groups)


@triton.jit
def _qsa_gen_inc_kernel(gen_ptr) -> None:
    tl.atomic_add(gen_ptr, 1)


@triton.jit(do_not_specialize=["num_groups"])
def _qsa_reset_state_kernel(counts_ptr, gen_ptr, num_groups, BLOCK_G: tl.constexpr) -> None:
    tl.atomic_add(gen_ptr, 1)
    for base in range(0, tl.cdiv(num_groups, BLOCK_G)):
        g = base * BLOCK_G + tl.arange(0, BLOCK_G)
        tl.store(counts_ptr + g, 0, mask=g < num_groups)


@triton.jit(do_not_specialize=["max_blocks"])
def _qsa_build_rowmask_gen_kernel(
    indices_ptr,
    rowmask_ptr,
    gen_ptr,
    stride_indices_row,
    stride_rowmask_row,
    max_blocks,
    TOPK: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slot_base = tl.program_id(1) * BLOCK_SLOTS
    slots = slot_base + tl.arange(0, BLOCK_SLOTS)
    cols = slots * 4
    row_i64 = row.to(tl.int64)
    row_ptr = indices_ptr + row_i64 * stride_indices_row
    gen = tl.load(gen_ptr) & 0x0FFFFFFF
    valid_count = tl.load(row_ptr + TOPK)
    valid_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)
    in_topk = cols < valid_count
    t0 = tl.load(row_ptr + cols, mask=cols < valid_count, other=-1)
    t1 = tl.load(row_ptr + cols + 1, mask=cols + 1 < valid_count, other=-1)
    t2 = tl.load(row_ptr + cols + 2, mask=cols + 2 < valid_count, other=-1)
    t3 = tl.load(row_ptr + cols + 3, mask=cols + 3 < valid_count, other=-1)
    block = t0 >> 2
    m0 = (t0 >= 0) & ((t0 >> 2) == block)
    m1 = (t1 >= 0) & ((t1 >> 2) == block)
    m2 = (t2 >= 0) & ((t2 >> 2) == block)
    m3 = (t3 >= 0) & ((t3 >> 2) == block)
    nib = (
        m0.to(tl.int32)
        | (m1.to(tl.int32) << 1)
        | (m2.to(tl.int32) << 2)
        | (m3.to(tl.int32) << 3)
    )
    store_mask = in_topk & (t0 >= 0) & (block >= 0) & (block < max_blocks)
    key = (gen << 4) | nib
    tl.store(
        rowmask_ptr
        + row_i64 * stride_rowmask_row
        + tl.minimum(tl.maximum(block, 0), tl.maximum(max_blocks - 1, 0)).to(tl.int64),
        key,
        mask=store_mask,
    )


@triton.jit(
    do_not_specialize=[
        "stride_indices_row", "stride_rowmask_row", "stride_union_group",
        "max_blocks",
    ]
)
def _qsa_build_union_from_indices_kernel(
    indices_ptr,
    rowmask_ptr,
    gen_ptr,
    union_blocks_ptr,
    union_masks_ptr,
    counts_ptr,
    stride_indices_row,
    stride_rowmask_row,
    stride_union_group,
    max_blocks,
    TOPK: tl.constexpr,
    ROW_GROUP: tl.constexpr,
    SLOTS: tl.constexpr,
    MAX_UNION: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    chunk = tl.program_id(1)
    group_i64 = group.to(tl.int64)
    cand = chunk * BLOCK_C + tl.arange(0, BLOCK_C)
    total_cand: tl.constexpr = ROW_GROUP * SLOTS
    cand_ok = cand < total_cand
    rlocal = cand // SLOTS
    slot = cand - rlocal * SLOTS
    col = slot * 4
    row = group * ROW_GROUP + rlocal
    row_i64 = row.to(tl.int64)
    row_ok = cand_ok
    idx_base = indices_ptr + row_i64 * stride_indices_row
    vc = tl.load(idx_base + TOPK, mask=row_ok, other=0)
    vc = tl.minimum(tl.maximum(vc, 0), TOPK)
    t0 = tl.load(idx_base + col, mask=row_ok & (col < vc), other=-1)
    block = t0 >> 2
    safe_block = tl.minimum(tl.maximum(block, 0), tl.maximum(max_blocks - 1, 0))
    gen = tl.load(gen_ptr) & 0x0FFFFFFF
    cand_valid = (
        row_ok & (col < vc) & (t0 >= 0) & (block >= 0) & (block < max_blocks)
    )
    dup = tl.zeros((BLOCK_C,), dtype=tl.int1)
    for r in tl.static_range(0, ROW_GROUP - 1):
        check = cand_valid & (rlocal > r)
        key_r = tl.load(
            rowmask_ptr
            + (group * ROW_GROUP + r).to(tl.int64) * stride_rowmask_row
            + safe_block.to(tl.int64),
            mask=check,
            other=0,
        )
        valid_r = ((key_r >> 4) == gen) & ((key_r & 15) != 0)
        dup = dup | (check & valid_r)
    keep = cand_valid & (~dup)
    packed = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for s in tl.static_range(0, ROW_GROUP):
        check_s = keep
        key_s = tl.load(
            rowmask_ptr
            + (group * ROW_GROUP + s).to(tl.int64) * stride_rowmask_row
            + safe_block.to(tl.int64),
            mask=check_s,
            other=0,
        )
        nib_s = tl.where((key_s >> 4) == gen, key_s & 15, 0)
        packed = packed | (nib_s << (s * 4))
    keep = keep & (packed != 0)
    total = tl.sum(keep.to(tl.int32), axis=0)
    base = tl.atomic_add(counts_ptr + group, total)
    pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    dst = group_i64 * stride_union_group + base + pos
    store_mask = keep & (base + pos < MAX_UNION)
    tl.store(union_blocks_ptr + dst, block, mask=store_mask)
    tl.store(union_masks_ptr + dst, packed, mask=store_mask)


@triton.jit(do_not_specialize=["stride_indices_row", "stride_rowmask_row", "max_blocks"])
def _qsa_build_rowmask_kernel(
    indices_ptr,
    rowmask_ptr,
    stride_indices_row,
    stride_rowmask_row,
    max_blocks,
    TOPK: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slot_base = tl.program_id(1) * BLOCK_SLOTS
    slots = slot_base + tl.arange(0, BLOCK_SLOTS)
    cols = slots * 4
    row_ptr = indices_ptr + row.to(tl.int64) * stride_indices_row
    valid_count = tl.load(row_ptr + TOPK)
    valid_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)
    in_topk = cols < valid_count
    t0 = tl.load(row_ptr + cols, mask=cols < valid_count, other=-1)
    t1 = tl.load(row_ptr + cols + 1, mask=cols + 1 < valid_count, other=-1)
    t2 = tl.load(row_ptr + cols + 2, mask=cols + 2 < valid_count, other=-1)
    t3 = tl.load(row_ptr + cols + 3, mask=cols + 3 < valid_count, other=-1)
    block = t0 >> 2
    m0 = (t0 >= 0) & ((t0 >> 2) == block)
    m1 = (t1 >= 0) & ((t1 >> 2) == block)
    m2 = (t2 >= 0) & ((t2 >> 2) == block)
    m3 = (t3 >= 0) & ((t3 >> 2) == block)
    nib = (
        m0.to(tl.int32)
        | (m1.to(tl.int32) << 1)
        | (m2.to(tl.int32) << 2)
        | (m3.to(tl.int32) << 3)
    )
    store_mask = in_topk & (t0 >= 0) & (block >= 0) & (block < max_blocks)
    tl.store(
        rowmask_ptr
        + row.to(tl.int64) * stride_rowmask_row
        + tl.minimum(tl.maximum(block, 0), tl.maximum(max_blocks - 1, 0)).to(tl.int64),
        nib.to(tl.uint8),
        mask=store_mask,
    )


@triton.jit(
    do_not_specialize=[
        "stride_rowmask_row", "stride_union_group", "max_blocks"
    ]
)
def _qsa_build_union_kernel(
    rowmask_ptr,
    union_blocks_ptr,
    union_masks_ptr,
    counts_ptr,
    stride_rowmask_row,
    stride_union_group,
    max_blocks,
    ROW_GROUP: tl.constexpr,
    MAX_UNION: tl.constexpr,
    BLOCK_B: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    chunk = tl.program_id(1)
    blocks = chunk * BLOCK_B + tl.arange(0, BLOCK_B)
    b_valid = blocks < max_blocks
    packed = tl.zeros((BLOCK_B,), dtype=tl.int32)
    for s in tl.static_range(0, ROW_GROUP):
        row = group * ROW_GROUP + s
        nib = tl.load(
            rowmask_ptr
            + row.to(tl.int64) * stride_rowmask_row
            + tl.minimum(tl.maximum(blocks, 0), tl.maximum(max_blocks - 1, 0)).to(tl.int64),
            mask=b_valid,
            other=0,
        ).to(tl.int32)
        packed = packed | (nib << (s * 4))
    nz = (packed != 0) & b_valid
    total = tl.sum(nz.to(tl.int32), axis=0)
    base = tl.atomic_add(counts_ptr + group, total)
    pos = tl.cumsum(nz.to(tl.int32), axis=0) - 1
    dst = group.to(tl.int64) * stride_union_group + base + pos
    store_mask = nz & (base + pos < MAX_UNION)
    tl.store(union_blocks_ptr + dst, blocks, mask=store_mask)
    tl.store(union_masks_ptr + dst, packed, mask=store_mask)


@triton.jit(
    do_not_specialize=[
        "num_cache_blocks",
        "num_requests",
        "table_width",
        "stride_table_req",
        "num_rows",
        "num_groups",
        "stride_union_group",
    ]
)
def _qsa_sparse_packed_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    union_blocks_ptr,
    union_masks_ptr,
    union_counts_ptr,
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
    stride_union_group,
    stride_table_req,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    num_groups,
    num_cache_blocks,
    num_requests,
    table_width,
    softmax_scale,
    output_scale,
    PAGE_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ROW_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_UNION: tl.constexpr,
    IS_FP8: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    split_id = tl.program_id(1)
    group_i64 = group.to(tl.int64)

    request = tl.load(token_to_req_ptr + (group * ROW_GROUP).to(tl.int64))
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    union_count = tl.load(union_counts_ptr + group_i64)
    union_count = tl.minimum(tl.maximum(union_count, 0), MAX_UNION)

    m_offsets = tl.arange(0, BLOCK_M)
    d_offsets = tl.arange(0, HEAD_DIM)
    n_offsets = tl.arange(0, BLOCK_N)

    q_idx_m = m_offsets // GROUP_SIZE
    head_m = m_offsets % GROUP_SIZE
    valid_qm = (q_idx_m < ROW_GROUP) & (head_m < GROUP_SIZE)
    q_row = group * ROW_GROUP + q_idx_m

    query = tl.load(
        q_ptr
        + q_row[:, None].to(tl.int64) * stride_q_row
        + head_m[:, None].to(tl.int64) * stride_q_head
        + d_offsets[None, :].to(tl.int64),
        mask=valid_qm[:, None],
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    blocks_per_tile: tl.constexpr = BLOCK_N // 4
    tau = n_offsets & 3

    total_tiles = tl.cdiv(union_count * 4, BLOCK_N)
    for tile in range(split_id, total_tiles, NUM_SPLITS):
        block_slot = tile * blocks_per_tile + (n_offsets // 4)
        in_union = block_slot < union_count
        slot_idx = (
            group_i64 * stride_union_group + block_slot.to(tl.int64)
        )
        block_id = tl.load(
            union_blocks_ptr + slot_idx, mask=in_union, other=-1
        )
        packed_mask = tl.load(
            union_masks_ptr + slot_idx, mask=in_union, other=0
        )
        logical_token = block_id * 4 + tau
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token - logical_page * PAGE_SIZE
        token_any = in_union & (
            ((packed_mask >> tau) & 0x1111) != 0
        ) & (logical_token >= 0)
        page_ok = token_any & (logical_page < table_width)
        physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, tl.maximum(table_width - 1, 0)).to(tl.int64),
            mask=page_ok,
            other=-1,
        )
        page_ok = page_ok & (physical_page >= 0) & (
            physical_page < num_cache_blocks
        )
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        safe_offset = page_offset.to(tl.int64)

        key_ptrs = (
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + safe_offset[None, :] * stride_k_token
            + d_offsets[:, None].to(tl.int64)
        )
        keys = tl.load(key_ptrs, mask=page_ok[None, :], other=0)
        if IS_FP8:
            keys = e4m3_to_bf16(keys)

        scores = tl.dot(query, keys)
        scores = scores * score_scale
        token_bit_mn = q_idx_m[:, None] * 4 + tau[None, :]
        selected_mn = (
            ((packed_mask[None, :] >> token_bit_mn) & 1) != 0
        ) & page_ok[None, :] & valid_qm[:, None]
        scores = tl.where(selected_mn, scores, -1.0e20)

        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            selected_mn,
            tl.math.exp2(scores - next_max[:, None]),
            0.0,
        )

        value_ptrs = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + safe_offset[:, None] * stride_v_token
            + d_offsets[None, :].to(tl.int64)
        )
        values = tl.load(value_ptrs, mask=page_ok[:, None], other=0)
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
    output_mask = valid_qm[:, None]

    if NUM_SPLITS == 1:
        normalized = normalized.to(out_ptr.dtype.element_ty)
        gate_ptrs = (
            output_gate_ptr
            + q_row[:, None].to(tl.int64) * stride_gate_row
            + head_m[:, None].to(tl.int64) * stride_gate_head
            + d_offsets[None, :].to(tl.int64)
        )
        gate = tl.load(gate_ptrs, mask=output_mask, other=0.0).to(tl.float32)
        gated = normalized.to(tl.float32) * tl.sigmoid(gate)
        out_ptrs = (
            out_ptr
            + q_row[:, None].to(tl.int64) * stride_out_row
            + head_m[:, None].to(tl.int64) * stride_out_head
            + d_offsets[None, :].to(tl.int64)
        )
        tl.store(out_ptrs, gated, mask=output_mask)
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (
            split_id.to(tl.int64) * num_rows + q_row.to(tl.int64)
        )
        tl.store(
            partial_out_ptr
            + (partial_row[:, None] * NUM_QUERY_HEADS + head_m[:, None])
            .to(tl.int64)
            * HEAD_DIM
            + d_offsets[None, :].to(tl.int64),
            normalized,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + partial_row * NUM_QUERY_HEADS
            + head_m.to(tl.int64),
            partial_lse,
            mask=valid_qm,
        )


@triton.jit(do_not_specialize=["num_rows", "num_groups"])
def _qsa_sparse_merge_gen_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    out_ptr,
    output_gate_ptr,
    counts_ptr,
    gen_ptr,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_rows,
    num_groups,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    d_offsets = tl.arange(0, HEAD_DIM)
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
        + d_offsets[None, :].to(tl.int64),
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
        + d_offsets.to(tl.int64)
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(gate)
    tl.store(
        out_ptr
        + row_i64 * stride_out_row
        + head.to(tl.int64) * stride_out_head
        + d_offsets.to(tl.int64),
        merged,
    )
    # Advance the generation tag and clear union counters for the next call.
    if row == 0:
        if head == 0:
            tl.atomic_add(gen_ptr, 1)
            for base in range(0, tl.cdiv(num_groups, BLOCK_G)):
                g = base * BLOCK_G + tl.arange(0, BLOCK_G)
                tl.store(counts_ptr + g, 0, mask=g < num_groups)


def launch_packed_preproc(
    indices,
    ws,
    *,
    row_group: int,
    topk: int,
    max_blocks: int,
    num_groups: int,
    num_rows: int,
):
    """Launch generation-tagged row-mask build + exact union build."""
    row_mask = ws["row_mask"]
    gen_tensor = ws["gen"]
    union_blocks = ws["union_blocks"]
    union_masks = ws["union_masks"]
    counts = ws["counts"]
    block_slots = triton.cdiv(topk, 4)
    _qsa_build_rowmask_gen_kernel[
        (num_rows, triton.cdiv(block_slots, 64))
    ](
        indices,
        row_mask,
        gen_tensor,
        indices.stride(0),
        row_mask.stride(0),
        max_blocks,
        TOPK=topk,
        BLOCK_SLOTS=64,
        num_warps=2,
    )
    union_block_b = 512
    candidates = row_group * block_slots
    _qsa_build_union_from_indices_kernel[
        (num_groups, triton.cdiv(candidates, union_block_b))
    ](
        indices,
        row_mask,
        gen_tensor,
        union_blocks,
        union_masks,
        counts,
        indices.stride(0),
        row_mask.stride(0),
        union_blocks.stride(0),
        max_blocks,
        TOPK=topk,
        ROW_GROUP=row_group,
        SLOTS=block_slots,
        MAX_UNION=union_blocks.shape[1],
        BLOCK_C=union_block_b,
        num_warps=4,
    )


_WORKSPACE: dict[tuple, dict] = {}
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


def _warm_key(device, num_rows, num_groups, row_group, num_q_heads, head_dim,
              num_splits, block_n, block_m, num_warps, num_stages, en_wmma,
              page_size, max_blocks, max_union, is_fp8):
    return (
        str(device), int(num_rows), int(num_groups), int(row_group),
        int(num_q_heads), int(head_dim), int(num_splits), int(block_n),
        int(block_m), int(num_warps), int(num_stages), bool(en_wmma),
        int(page_size), int(ROWMASK_CAP), int(max_union), bool(is_fp8),
    )


def max_union_for(row_group: int, topk: int) -> int:
    return int(row_group) * ((int(topk) + 3) // 4)


def is_qsa_packed_ready(
    num_rows, num_groups, row_group, num_q_heads=4, num_kv_heads=1,
    head_dim=256, *, device="musa:0", num_splits=8, block_n=32,
    num_warps=2, num_stages=1, en_wmma=True, page_size=544,
    max_blocks=17408, max_union=None, topk=2051, is_fp8=False,
) -> bool:
    if max_union is None:
        max_union = max_union_for(row_group, topk)
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(row_group * group_size))
    key = _warm_key(device, num_rows, num_groups, row_group, num_q_heads,
                    head_dim, num_splits, block_n, block_m, num_warps,
                    num_stages, en_wmma, page_size, max_blocks, max_union,
                    is_fp8)
    return key in _WARMED


def _get_workspace(device, num_rows, num_groups, row_group, num_q_heads,
                   head_dim, num_splits, max_blocks, max_union, q_dtype):
    key = (
        str(device), int(num_rows), int(num_groups), int(row_group),
        int(num_q_heads), int(head_dim), int(num_splits), int(ROWMASK_CAP),
        int(max_union), str(q_dtype),
    )
    ws = _WORKSPACE.get(key)
    if ws is None:
        row_mask = torch.zeros(
            (num_rows, ROWMASK_CAP), dtype=torch.int32, device=device
        )
        gen = torch.ones((1,), dtype=torch.int32, device=device)
        union_blocks = torch.empty(
            (num_groups, max_union), dtype=torch.int32, device=device
        )
        union_masks = torch.empty(
            (num_groups, max_union), dtype=torch.int32, device=device
        )
        counts = torch.zeros((num_groups,), dtype=torch.int32, device=device)
        if num_splits > 1:
            partial_out = torch.empty(
                (num_splits, num_rows, num_q_heads, head_dim),
                dtype=torch.float32, device=device,
            )
            partial_lse = torch.empty(
                (num_splits, num_rows, num_q_heads),
                dtype=torch.float32, device=device,
            )
        else:
            partial_out = None
            partial_lse = None
        ws = {
            "row_mask": row_mask,
            "gen": gen,
            "union_blocks": union_blocks,
            "union_masks": union_masks,
            "counts": counts,
            "partial_out": partial_out,
            "partial_lse": partial_lse,
        }
        _WORKSPACE[key] = ws
    return ws


def qsa_sparse_packed_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    row_group: int,
    num_splits: int = 8,
    block_n: int = 32,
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
        raise ValueError("QSA packed attention received invalid K/V shapes")
    if row_group < 1 or row_group > 4:
        raise ValueError("packed QSA supports 1 <= row_group <= 4")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if q.shape[0] % row_group:
        raise ValueError("num_rows must be a multiple of row_group")
    num_rows, num_q_heads, head_dim = q.shape
    num_groups = num_rows // row_group
    num_kv_heads = k_cache.shape[2]
    group_size = num_q_heads // num_kv_heads
    if group_size * row_group > 16:
        raise ValueError("row_group * group_size must fit in BLOCK_M=16")
    if num_kv_heads != 1:
        raise ValueError("packed QSA currently expects 1 local KV head")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("QSA requires contiguous head dimension")
    if indices.stride(1) != 1 or block_table.stride(1) != 1 or token_to_req.stride(0) != 1:
        raise ValueError("QSA requires contiguous metadata last dims")
    page_size = k_cache.shape[1]
    if page_size < 16 or page_size % 16:
        raise ValueError("QSA KV page_size must be a multiple of 16")
    if block_n % 4:
        raise ValueError("block_n must be a multiple of 4")
    topk = indices.shape[1] - 1
    max_blocks = min(
        ROWMASK_CAP, max(1, (block_table.shape[1] * page_size + 3) // 4 + 1)
    )
    max_union = max_union_for(row_group, topk)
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
            raise ValueError("QSA supports bf16 or fp8-e4m3 KV")
        if q.dtype != torch.bfloat16:
            raise ValueError("QSA requires BF16 query")
        sel_scale = head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
        out_scale = 1.0
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("QSA output must match query")
    if out.stride(2) != 1:
        raise ValueError("QSA output head dim must be contiguous")
    if not output_gate.is_contiguous():
        raise ValueError("QSA output_gate must be contiguous")
    gate_view = output_gate.view_as(q)
    if num_rows == 0:
        return out
    if num_splits not in (1, 2, 4, 8, 16):
        raise ValueError("num_splits must be in {1,2,4,8,16}")
    block_m = max(16, triton.next_power_of_2(row_group * group_size))
    num_requests = block_table.shape[0]
    table_width = block_table.shape[1]

    set_active_page_size(page_size)
    wkey = _warm_key(
        q.device, num_rows, num_groups, row_group, num_q_heads, head_dim,
        num_splits, block_n, block_m, num_warps, num_stages, en_wmma,
        page_size, max_blocks, max_union, is_fp8,
    )
    capturing = _is_capturing()
    if capturing and wkey not in _WARMED:
        raise RuntimeError(
            "qsa_sparse_packed_attention kernel/workspace not warmed before capture"
        )
    ws = _get_workspace(
        q.device, num_rows, num_groups, row_group, num_q_heads, head_dim,
        num_splits, max_blocks, max_union, q.dtype,
    )
    row_mask = ws["row_mask"]
    union_blocks = ws["union_blocks"]
    union_masks = ws["union_masks"]
    counts = ws["counts"]
    if num_splits == 1:
        partial_out = out
        partial_lse = out
    else:
        partial_out = ws["partial_out"]
        partial_lse = ws["partial_lse"]

    # generation-tagged row-mask + exact union build (counts cleared by last
    # call's merge kernel; gen advanced there too).
    launch_packed_preproc(
        indices,
        ws,
        row_group=row_group,
        topk=topk,
        max_blocks=max_blocks,
        num_groups=num_groups,
        num_rows=num_rows,
    )
    # 4) packed sparse attention
    _qsa_sparse_packed_attn_kernel[(num_groups, num_splits)](
        q,
        k_cache,
        v_cache,
        union_blocks,
        union_masks,
        counts,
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
        union_blocks.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        gate_view.stride(0),
        gate_view.stride(1),
        num_rows,
        num_groups,
        k_cache.shape[0],
        num_requests,
        table_width,
        sel_scale,
        out_scale,
        PAGE_SIZE=page_size,
        GROUP_SIZE=group_size,
        ROW_GROUP=row_group,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_q_heads,
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        MAX_UNION=max_union,
        IS_FP8=is_fp8,
        num_warps=num_warps,
        num_stages=num_stages,
        en_wmma=en_wmma,
    )
    if num_splits > 1:
        block_splits = triton.next_power_of_2(num_splits)
        _qsa_sparse_merge_kernel[(num_rows, num_q_heads)](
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
            NUM_QUERY_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=block_splits,
            num_warps=2,
            num_stages=1,
        )
    _qsa_reset_state_kernel[(1,)](
        counts, ws["gen"], num_groups, BLOCK_G=256, num_warps=2
    )
    _WARMED.add(wkey)
    return out


def warmup_qsa_packed(
    num_rows,
    row_group,
    num_q_heads=4,
    num_kv_heads=1,
    head_dim=256,
    *,
    device="musa:0",
    num_splits=8,
    block_n=32,
    num_warps=2,
    num_stages=1,
    en_wmma=True,
    page_size=544,
    topk=2051,
    max_blocks=17408,
    is_fp8=False,
    block_stride=None,
    block_table_width=128,
    sync=True,
):
    dev = torch.device(device)
    num_rows = int(num_rows)
    num_groups = num_rows // int(row_group)
    max_union = max_union_for(row_group, topk)
    q = torch.zeros((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    gate = torch.zeros_like(q)
    out = torch.empty_like(q)
    cache_dtype = torch.float8_e4m3fn if is_fp8 else torch.bfloat16
    kv_page_elems = head_dim * 2 * num_kv_heads
    if block_stride is None:
        block_stride = 2 * page_size * kv_page_elems
    num_blocks = 2
    total = (num_blocks - 1) * block_stride + page_size * kv_page_elems
    if is_fp8:
        storage = torch.zeros(total, dtype=torch.uint8, device=dev)
        block_elems = block_stride
    else:
        storage = torch.zeros(total, dtype=torch.bfloat16, device=dev)
        block_elems = block_stride
    cache_view = torch.as_strided(
        storage,
        size=(num_blocks, page_size, num_kv_heads, kv_page_elems),
        stride=(block_elems, kv_page_elems, page_size * kv_page_elems, 1),
    )
    k_cache, v_cache = cache_view.split(head_dim, dim=-1)
    block_table = torch.zeros((num_groups, block_table_width), dtype=torch.int32, device=dev)
    token_to_req = torch.zeros((num_rows,), dtype=torch.int32, device=dev)
    indices = torch.full((num_rows, topk + 1), -1, dtype=torch.int32, device=dev)
    indices[:, topk] = 0
    k_scale = v_scale = None
    if is_fp8:
        k_scale = v_scale = 1.0
    qsa_sparse_packed_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req, gate, out,
        row_group=row_group, num_splits=num_splits, block_n=block_n,
        num_warps=num_warps, num_stages=num_stages, en_wmma=en_wmma,
        k_scale=k_scale, v_scale=v_scale,
    )
    if sync:
        torch.musa.synchronize()
