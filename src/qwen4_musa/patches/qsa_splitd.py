# SPDX-License-Identifier: Apache-2.0
"""Split-head-dim variant of the packed sparse attention kernel.

Loads K/V in two HALF head-dim chunks so only one 16KB (BN=64, D=128) shared
operand tile is live at a time: Q 8KB + max(K half, V half, ...) ~24KB instead
of ~72KB, allowing 2-3 CTAs/SM and enabling BLOCK_N=64 on mp_22.
"""
from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from .qsa_sparse_kv import _qsa_sparse_merge_kernel, e4m3_to_bf16
from . import qsa_packed_kv as pk


@triton.jit(
    do_not_specialize=[
        "num_cache_blocks", "num_requests", "table_width", "stride_table_req",
        "num_rows", "num_groups", "stride_union_group",
    ]
)
def _qsa_sparse_packed_splitd_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr,
    union_blocks_ptr, union_masks_ptr, union_counts_ptr,
    block_table_ptr, token_to_req_ptr,
    partial_out_ptr, partial_lse_ptr, out_ptr, output_gate_ptr,
    stride_q_row, stride_q_head,
    stride_k_block, stride_k_token, stride_k_head,
    stride_v_block, stride_v_token, stride_v_head,
    stride_union_group, stride_table_req,
    stride_out_row, stride_out_head,
    stride_gate_row, stride_gate_head,
    num_rows, num_groups, num_cache_blocks, num_requests, table_width,
    softmax_scale, output_scale,
    PAGE_SIZE: tl.constexpr, GROUP_SIZE: tl.constexpr, ROW_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    MAX_UNION: tl.constexpr, IS_FP8: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    split_id = tl.program_id(1)
    group_i64 = group.to(tl.int64)
    request = tl.load(token_to_req_ptr + (group * ROW_GROUP).to(tl.int64))
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    union_count = tl.load(union_counts_ptr + group_i64)
    union_count = tl.minimum(tl.maximum(union_count, 0), MAX_UNION)

    m_offsets = tl.arange(0, BLOCK_M)
    d0 = tl.arange(0, HEAD_DIM // 2)
    d1 = d0 + HEAD_DIM // 2
    n_offsets = tl.arange(0, BLOCK_N)
    q_idx_m = m_offsets // GROUP_SIZE
    head_m = m_offsets % GROUP_SIZE
    valid_qm = (q_idx_m < ROW_GROUP) & (head_m < GROUP_SIZE)
    q_row = group * ROW_GROUP + q_idx_m
    q_base = (
        q_ptr
        + q_row[:, None].to(tl.int64) * stride_q_row
        + head_m[:, None].to(tl.int64) * stride_q_head
    )
    q0 = tl.load(q_base + d0[None, :].to(tl.int64), mask=valid_qm[:, None], other=0.0)
    q1 = tl.load(q_base + d1[None, :].to(tl.int64), mask=valid_qm[:, None], other=0.0)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    blocks_per_tile: tl.constexpr = BLOCK_N // 4
    b_offsets = tl.arange(0, blocks_per_tile)
    tau = n_offsets & 3
    total_tiles = tl.cdiv(union_count * 4, BLOCK_N)

    for tile in range(split_id, total_tiles, NUM_SPLITS):
        # per-block metadata (4 tokens share one compressed block & page)
        block_slot_b = tile * blocks_per_tile + b_offsets
        in_union_b = block_slot_b < union_count
        slot_idx_b = group_i64 * stride_union_group + block_slot_b.to(tl.int64)
        block_id_b = tl.load(union_blocks_ptr + slot_idx_b, mask=in_union_b, other=-1)
        packed_b = tl.load(union_masks_ptr + slot_idx_b, mask=in_union_b, other=0)
        safe_token_b = tl.maximum(block_id_b * 4, 0)
        logical_page_b = safe_token_b // PAGE_SIZE
        page_offset_b = safe_token_b - logical_page_b * PAGE_SIZE
        page_ok_b = (
            in_union_b & (block_id_b >= 0) & (logical_page_b < table_width)
        )
        physical_page_b = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page_b, tl.maximum(table_width - 1, 0)).to(tl.int64),
            mask=page_ok_b, other=-1,
        )
        page_ok_b = page_ok_b & (physical_page_b >= 0) & (
            physical_page_b < num_cache_blocks
        )
        safe_page_b = tl.maximum(physical_page_b, 0).to(tl.int64)
        # expand block metadata to the 4 token columns of each union block
        packed_mask = tl.reshape(
            tl.broadcast_to(packed_b[:, None], (blocks_per_tile, 4)), (BLOCK_N,)
        )
        page_ok_exp = tl.reshape(
            tl.broadcast_to(page_ok_b[:, None], (blocks_per_tile, 4)), (BLOCK_N,)
        )
        safe_page = tl.reshape(
            tl.broadcast_to(safe_page_b[:, None], (blocks_per_tile, 4)), (BLOCK_N,)
        )
        page_offset_exp = tl.reshape(
            tl.broadcast_to(page_offset_b[:, None], (blocks_per_tile, 4)), (BLOCK_N,)
        )
        safe_offset = (page_offset_exp + tau).to(tl.int64)
        token_any = page_ok_exp & (((packed_mask >> tau) & 0x1111) != 0)
        page_ok = token_any
        k_base = (
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + safe_offset[None, :] * stride_k_token
        )
        k0 = tl.load(k_base + d0[:, None].to(tl.int64), mask=page_ok[None, :], other=0)
        if IS_FP8:
            k0 = e4m3_to_bf16(k0)
        s0 = tl.dot(q0, k0)
        k1 = tl.load(k_base + d1[:, None].to(tl.int64), mask=page_ok[None, :], other=0)
        if IS_FP8:
            k1 = e4m3_to_bf16(k1)
        s1 = tl.dot(q1, k1)
        scores = (s0 + s1) * score_scale

        token_bit_mn = q_idx_m[:, None] * 4 + tau[None, :]
        selected_mn = (
            ((packed_mask[None, :] >> token_bit_mn) & 1) != 0
        ) & page_ok[None, :] & valid_qm[:, None]
        scores = tl.where(selected_mn, scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            selected_mn, tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        p_bf = probabilities.to(q0.dtype)
        v_base = (
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + safe_offset[:, None] * stride_v_token
        )
        v0 = tl.load(v_base + d0[None, :].to(tl.int64), mask=page_ok[:, None], other=0)
        if IS_FP8:
            v0 = e4m3_to_bf16(v0)
        acc0 = tl.dot(p_bf, v0, acc=acc0 * alpha[:, None])
        v1 = tl.load(v_base + d1[None, :].to(tl.int64), mask=page_ok[:, None], other=0)
        if IS_FP8:
            v1 = e4m3_to_bf16(v1)
        acc1 = tl.dot(p_bf, v1, acc=acc1 * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    n0 = tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0)
    n1 = tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0)
    output_mask = valid_qm[:, None]
    if NUM_SPLITS == 1:
        n0 = n0.to(out_ptr.dtype.element_ty)
        n1 = n1.to(out_ptr.dtype.element_ty)
        g_base = (
            output_gate_ptr
            + q_row[:, None].to(tl.int64) * stride_gate_row
            + head_m[:, None].to(tl.int64) * stride_gate_head
        )
        g0 = tl.load(g_base + d0[None, :].to(tl.int64), mask=output_mask, other=0.0).to(tl.float32)
        g1 = tl.load(g_base + d1[None, :].to(tl.int64), mask=output_mask, other=0.0).to(tl.float32)
        o_base = (
            out_ptr
            + q_row[:, None].to(tl.int64) * stride_out_row
            + head_m[:, None].to(tl.int64) * stride_out_head
        )
        tl.store(o_base + d0[None, :].to(tl.int64), n0.to(tl.float32) * tl.sigmoid(g0), mask=output_mask)
        tl.store(o_base + d1[None, :].to(tl.int64), n1.to(tl.float32) * tl.sigmoid(g1), mask=output_mask)
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_rows + q_row.to(tl.int64)
        pbase = (
            partial_out_ptr
            + (partial_row[:, None] * NUM_QUERY_HEADS + head_m[:, None])
            .to(tl.int64)
            * HEAD_DIM
        )
        tl.store(pbase + d0[None, :].to(tl.int64), n0, mask=output_mask)
        tl.store(pbase + d1[None, :].to(tl.int64), n1, mask=output_mask)
        tl.store(
            partial_lse_ptr
            + partial_row * NUM_QUERY_HEADS
            + head_m.to(tl.int64),
            partial_lse,
            mask=valid_qm,
        )


_WARMED: set[tuple] = set()


def warmup_packed_splitd(
    num_rows, row_group, num_q_heads=4, num_kv_heads=1, head_dim=256, *,
    device="musa:0", num_splits=4, block_n=64, num_warps=2, num_stages=1,
    en_wmma=True, page_size=544, topk=2051, max_blocks=17408,
    block_stride=None, block_table_width=128, sync=True,
    is_fp8=False,
):
    dev = torch.device(device)
    num_rows = int(num_rows)
    num_groups = num_rows // int(row_group)
    max_union = pk.max_union_for(row_group, topk)
    q = torch.zeros((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
    gate = torch.zeros_like(q); out = torch.empty_like(q)
    kv_page_elems = head_dim * 2 * num_kv_heads
    if block_stride is None:
        block_stride = 2 * page_size * kv_page_elems
    cache_dtype = torch.uint8 if is_fp8 else torch.bfloat16
    storage = torch.zeros((1) * block_stride + page_size * kv_page_elems, dtype=cache_dtype, device=dev)
    cache_view = torch.as_strided(
        storage, size=(1, page_size, num_kv_heads, kv_page_elems),
        stride=(block_stride, kv_page_elems, page_size * kv_page_elems, 1))
    k_cache, v_cache = cache_view.split(head_dim, dim=-1)
    block_table = torch.zeros((num_groups, block_table_width), dtype=torch.int32, device=dev)
    token_to_req = torch.zeros((num_rows,), dtype=torch.int32, device=dev)
    indices = torch.full((num_rows, topk + 1), -1, dtype=torch.int32, device=dev)
    indices[:, topk] = 0
    k_scale = v_scale = 1.0 if is_fp8 else None
    qsa_sparse_packed_splitd_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req, gate, out,
        row_group=row_group, num_splits=num_splits, block_n=block_n,
        num_warps=num_warps, num_stages=num_stages, en_wmma=en_wmma,
        k_scale=k_scale, v_scale=v_scale)
    if sync:
        torch.musa.synchronize()


def is_packed_splitd_ready(
    num_rows, row_group, num_q_heads=4, num_kv_heads=1, head_dim=256, *,
    device="musa:0", num_splits=2, block_n=32, num_warps=2, num_stages=1,
    en_wmma=True, page_size=544, topk=2051, is_fp8=False,
) -> bool:
    group_size = num_q_heads // num_kv_heads
    max_union = pk.max_union_for(row_group, topk)
    wkey = (str(device), int(num_rows), int(num_rows // row_group), int(row_group),
            int(block_n), int(pk.ROWMASK_CAP), int(max_union), int(num_splits),
            int(num_warps), int(num_stages), bool(en_wmma), int(page_size),
            bool(is_fp8))
    return wkey in _WARMED


def qsa_sparse_packed_splitd_attention(
    q, k_cache, v_cache, indices, block_table, token_to_req, output_gate,
    out=None, *, row_group, num_splits=4, block_n=64, num_warps=2,
    num_stages=1, en_wmma=True, softmax_scale=None,
    k_scale=None, v_scale=None,
):
    num_rows, num_q_heads, head_dim = q.shape
    num_groups = num_rows // row_group
    page_size = k_cache.shape[1]
    topk = indices.shape[1] - 1
    max_blocks = min(
        pk.ROWMASK_CAP, max(1, (block_table.shape[1] * page_size + 3) // 4 + 1)
    )
    max_union = pk.max_union_for(row_group, topk)
    group_size = num_q_heads // k_cache.shape[2]
    block_m = max(16, triton.next_power_of_2(row_group * group_size))
    if out is None:
        out = torch.empty_like(q)
    gate_view = output_gate.view_as(q)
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
        sel_scale = head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
        out_scale = 1.0
    wkey = (str(q.device), int(num_rows), int(num_groups), int(row_group),
            int(block_n), int(pk.ROWMASK_CAP), int(max_union), int(num_splits),
            int(num_warps), int(num_stages), bool(en_wmma), int(page_size),
            bool(is_fp8))
    if pk._is_capturing() and wkey not in _WARMED:
        raise RuntimeError("splitd packed kernel not warmed before capture")
    ws = pk._get_workspace(q.device, num_rows, num_groups, row_group, num_q_heads,
                           head_dim, num_splits, max_blocks, max_union, q.dtype)
    row_mask, union_blocks, union_masks, counts = (
        ws["row_mask"], ws["union_blocks"], ws["union_masks"], ws["counts"])
    if num_splits == 1:
        po = pl = out
    else:
        po, pl = ws["partial_out"], ws["partial_lse"]
    pk.launch_packed_preproc(
        indices, ws, row_group=row_group, topk=topk, max_blocks=max_blocks,
        num_groups=num_groups, num_rows=num_rows)
    _qsa_sparse_packed_splitd_kernel[(num_groups, num_splits)](
        q, k_cache, v_cache, union_blocks, union_masks, counts,
        block_table, token_to_req, po, pl, out, gate_view,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        union_blocks.stride(0), block_table.stride(0),
        out.stride(0), out.stride(1), gate_view.stride(0), gate_view.stride(1),
        num_rows, num_groups, k_cache.shape[0], block_table.shape[0], block_table.shape[1],
        sel_scale, out_scale,
        PAGE_SIZE=page_size, GROUP_SIZE=group_size, ROW_GROUP=row_group,
        HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_q_heads, NUM_SPLITS=num_splits,
        BLOCK_M=block_m, BLOCK_N=block_n, MAX_UNION=max_union, IS_FP8=is_fp8,
        num_warps=num_warps, num_stages=num_stages, en_wmma=en_wmma)
    if num_splits > 1:
        _qsa_sparse_merge_kernel[(num_rows, num_q_heads)](
            po, pl, out, gate_view, out.stride(0), out.stride(1),
            gate_view.stride(0), gate_view.stride(1), num_rows,
            HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_q_heads, NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits), num_warps=2, num_stages=1)
    pk._qsa_reset_state_kernel[(1,)](
        counts, ws["gen"], num_groups, BLOCK_G=256, num_warps=2)
    _WARMED.add(wkey)
    return out
