# SPDX-License-Identifier: Apache-2.0
"""GPU-dynamic QSA indexer short/long path for MUSA graph capture/replay.

Replaces ``QSAIndexer.forward`` with a single kernel chain that is safe to
capture with MUSA graphs and handles both short (logical position < 2048,
dense causal fill) and long (>= 2048, full paged compressed-block scoring +
Top-512 selection + expand) rows from GPU-side metadata, including mixed
seq_lens inside one batch.  No Python branch on host ``max_seq_len``, no host
scalar read, no dynamic allocation during capture.

Env gate: ``QWEN4_QSA_DYNAMIC_INDEXER=1`` (install via ``install()``).
"""

from __future__ import annotations

import logging
import os
import sys

import torch

try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except Exception:
    HAS_TRITON = False
    tl = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]

logger = logging.getLogger("qwen4_moe_plugin.qsa_dynamic_indexer")

_HERE = os.path.dirname(os.path.abspath(__file__))

# Model / layout constants for Qwen4-35B-A3B QSA indexer.
_INDEX_HEADS = 4
_INDEX_KV_HEADS = 1
_INDEX_HEAD_DIM = 128
_TOKEN_TOPK = 2048
_COMPRESS_RATIO = 4
_BLOCK_TOPK = _TOKEN_TOPK // _COMPRESS_RATIO  # 512
_OUTPUT_WIDTH = _TOKEN_TOPK + _COMPRESS_RATIO - 1  # 2051
_PACKED_WIDTH = _OUTPUT_WIDTH + 1  # 2052

_SHORT_SEQ = 2048
_RADIX_BLOCK_COLS = 1024
_RADIX_CAP = 1024
_RADIX_BINS = 16
_SELECT_BN = 64
_SELECT_WARPS = 2
_SELECT_TPP = 1
_EXPAND_COL_BLOCK = 256

_INSTALLED = False
_ORIG_FORWARD = None
_READY = set()
_WORKSPACES = {}
_WARNED_FALLBACK = False


if HAS_TRITON and tl is not None and triton is not None:

    # ------------------------------------------------------------------
    # 1) Bit-exact raw/compressed side-cache update (decode rows)
    # ------------------------------------------------------------------
    @triton.jit(
        do_not_specialize=[
            "num_rows", "raw_page_size", "comp_page_size",
            "num_raw_blocks", "num_comp_blocks", "num_reqs",
            "stride_raw_keys_row", "stride_raw_block", "stride_raw_token",
            "stride_comp_block", "stride_comp_token", "stride_raw_bt_req",
            "stride_pos", "stride_t2r", "stride_qsl",
            "stride_raw_slot", "stride_comp_slot", "stride_cos_row",
        ]
    )
    def _qsa_cache_update_kernel(
        raw_keys_ptr,
        raw_cache_ptr,
        comp_cache_ptr,
        raw_slot_ptr,
        comp_slot_ptr,
        logical_pos_ptr,
        token_to_req_ptr,
        query_start_loc_ptr,
        raw_bt_ptr,
        cos_sin_cache_ptr,
        k_weight_ptr,
        stride_raw_keys_row,
        stride_raw_block,
        stride_raw_token,
        stride_comp_block,
        stride_comp_token,
        stride_raw_bt_req,
        stride_pos,
        stride_t2r,
        stride_qsl,
        stride_raw_slot,
        stride_comp_slot,
        stride_cos_row,
        raw_page_size,
        comp_page_size,
        num_raw_blocks,
        num_comp_blocks,
        num_reqs,
        eps,
        num_rows,
        COMPRESS_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROTARY_HALF: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        row_i64 = row.to(tl.int64)
        r32 = tl.arange(0, 32)
        sidx = tl.arange(0, 4)
        offs = sidx[:, None] * 32 + r32[None, :]
        pos = tl.load(logical_pos_ptr + row_i64 * stride_pos).to(tl.int32)

        # raw key ring store
        raw_slot = tl.load(raw_slot_ptr + row_i64 * stride_raw_slot)
        if raw_slot >= 0:
            if raw_slot < num_raw_blocks * raw_page_size:
                rblk = raw_slot // raw_page_size
                rtok = raw_slot - rblk * raw_page_size
                raw_dst = (
                    raw_cache_ptr
                    + rblk.to(tl.int64) * stride_raw_block
                    + rtok.to(tl.int64) * stride_raw_token
                )
                raw_src = raw_keys_ptr + row_i64 * stride_raw_keys_row
                vals_raw = tl.load(raw_src + offs)
                tl.store(raw_dst + offs, vals_raw)

        # compressed group key update (normed + first-position RoPE)
        comp_slot = tl.load(comp_slot_ptr + row_i64 * stride_comp_slot)
        if comp_slot >= 0:
            if comp_slot < num_comp_blocks * comp_page_size:
                request = tl.load(token_to_req_ptr + row_i64 * stride_t2r)
                valid_req = (request >= 0) & (request < num_reqs)
                req_i64 = tl.maximum(request, 0).to(tl.int64)
                q_start = tl.load(
                    query_start_loc_ptr + req_i64 * stride_qsl,
                    mask=valid_req,
                    other=0,
                ).to(tl.int32)
                query_end = tl.load(
                    query_start_loc_ptr + (req_i64 + 1) * stride_qsl,
                    mask=valid_req,
                    other=0,
                ).to(tl.int32)
                chunk_start = pos - (row - q_start)
                raw_bt = tl.load(
                    raw_bt_ptr + req_i64 * stride_raw_bt_req,
                    mask=valid_req,
                    other=-1,
                )
                raw_bt_ok = (
                    valid_req & (raw_bt >= 0) & (raw_bt < num_raw_blocks)
                )

                acc = tl.zeros((4, 32), dtype=tl.float32)
                for g in tl.static_range(0, COMPRESS_RATIO):
                    position = pos - (COMPRESS_RATIO - 1 - g)
                    use_raw = position >= chunk_start
                    raw_row = q_start + position - chunk_start
                    raw_row_ok = (
                        (raw_row >= q_start)
                        & (raw_row < query_end)
                        & (raw_row < num_rows)
                    )
                    src_raw = raw_keys_ptr + raw_row.to(tl.int64) * stride_raw_keys_row
                    raw_vals = tl.load(
                        src_raw + offs,
                        mask=use_raw & raw_row_ok & valid_req,
                        other=0.0,
                    )
                    cache_pos = position - (position // raw_page_size) * raw_page_size
                    src_cache = (
                        raw_cache_ptr
                        + raw_bt.to(tl.int64) * stride_raw_block
                        + cache_pos.to(tl.int64) * stride_raw_token
                    )
                    cache_vals = tl.load(
                        src_cache + offs,
                        mask=(~use_raw) & raw_bt_ok,
                        other=0.0,
                    )
                    acc += tl.where(
                        use_raw,
                        raw_vals.to(tl.float32),
                        cache_vals.to(tl.float32),
                    )

                pooled = (acc / COMPRESS_RATIO).to(tl.bfloat16).to(tl.float32)
                flat = tl.reshape(pooled, (HEAD_DIM,))
                sum_sq = tl.sum(flat * flat, axis=0)
                inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + eps)
                w = tl.load(k_weight_ptr + offs).to(tl.float32) + 1.0
                y = (pooled * inv_rms * w).to(tl.bfloat16)
                y_f = y.to(tl.float32)
                y0 = tl.sum(tl.where(sidx[:, None] == 0, y_f, 0.0), axis=0)
                y1 = tl.sum(tl.where(sidx[:, None] == 1, y_f, 0.0), axis=0)
                y2 = y.to(tl.bfloat16)

                first_pos = pos - (COMPRESS_RATIO - 1)
                cos_ptr = cos_sin_cache_ptr + first_pos.to(tl.int64) * stride_cos_row
                pos_ok = (first_pos >= 0) & (r32 >= 0)
                cos = tl.load(cos_ptr + r32, mask=pos_ok, other=1.0).to(tl.float32)
                sin = tl.load(cos_ptr + ROTARY_HALF + r32, mask=pos_ok, other=0.0).to(tl.float32)
                o0 = (y0 * cos - y1 * sin).to(tl.bfloat16)
                o1 = (y0 * sin + y1 * cos).to(tl.bfloat16)
                final = tl.where(
                    sidx[:, None] == 0,
                    o0[None, :],
                    tl.where(sidx[:, None] == 1, o1[None, :], y2),
                )
                cblk = comp_slot // comp_page_size
                ctok = comp_slot - cblk * comp_page_size
                dst_comp = (
                    comp_cache_ptr
                    + cblk.to(tl.int64) * stride_comp_block
                    + ctok.to(tl.int64) * stride_comp_token
                )
                tl.store(dst_comp + offs, final)

    # ------------------------------------------------------------------
    # 2) Query norm + partial RoPE (only for long rows; GPU predicate)
    # ------------------------------------------------------------------
    @triton.jit(
        do_not_specialize=[
            "stride_qk_row", "stride_short_pos", "stride_pos",
            "stride_qbuf_row", "stride_cos_row", "cache_rows", "eps",
        ]
    )
    def _qsa_q_prepare_kernel(
        projected_qk_ptr,
        short_pos_ptr,
        rope_pos_ptr,
        cos_sin_cache_ptr,
        q_weight_ptr,
        q_buf_ptr,
        stride_qk_row,
        stride_short_pos,
        stride_pos,
        stride_qbuf_row,
        stride_cos_row,
        cache_rows,
        eps,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        short_pos = tl.load(short_pos_ptr + row.to(tl.int64) * stride_short_pos)
        if short_pos < SHORT_SEQ:
            return
        rope_pos = tl.load(rope_pos_ptr + row.to(tl.int64) * stride_pos).to(tl.int64)
        hh = tl.arange(0, HEADS)
        d32 = tl.arange(0, 32)
        row_base = projected_qk_ptr + row.to(tl.int64) * stride_qk_row
        off0 = hh[:, None] * HEAD_DIM + d32[None, :]
        x0 = tl.load(row_base + off0).to(tl.float32)
        x1 = tl.load(row_base + off0 + 32).to(tl.float32)
        x2 = tl.load(row_base + off0 + 64).to(tl.float32)
        x3 = tl.load(row_base + off0 + 96).to(tl.float32)
        sum_sq = (
            tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
        )
        inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + eps)
        w0 = tl.load(q_weight_ptr + (0 + d32)).to(tl.float32) + 1.0
        w1 = tl.load(q_weight_ptr + (32 + d32)).to(tl.float32) + 1.0
        w2 = tl.load(q_weight_ptr + (64 + d32)).to(tl.float32) + 1.0
        w3 = tl.load(q_weight_ptr + (96 + d32)).to(tl.float32) + 1.0
        inv = inv_rms[:, None]
        y0 = (x0 * inv * w0[None, :]).to(tl.bfloat16)
        y1 = (x1 * inv * w1[None, :]).to(tl.bfloat16)
        y2 = (x2 * inv * w2[None, :]).to(tl.bfloat16)
        y3 = (x3 * inv * w3[None, :]).to(tl.bfloat16)

        pos_ok = (rope_pos >= 0) & (rope_pos < cache_rows)
        cos_base = cos_sin_cache_ptr + rope_pos * stride_cos_row
        cos = tl.load(cos_base + d32, mask=pos_ok, other=1.0).to(tl.float32)
        sin = tl.load(cos_base + 32 + d32, mask=pos_ok, other=0.0).to(tl.float32)
        y0f = y0.to(tl.float32)
        y1f = y1.to(tl.float32)
        o0 = (y0f * cos[None, :] - y1f * sin[None, :]).to(tl.bfloat16)
        o1 = (y0f * sin[None, :] + y1f * cos[None, :]).to(tl.bfloat16)

        out_base = q_buf_ptr + row.to(tl.int64) * stride_qbuf_row
        out_off0 = hh[:, None] * HEAD_DIM + d32[None, :]
        tl.store(out_base + out_off0, o0)
        tl.store(out_base + out_off0 + 32, o1)
        tl.store(out_base + out_off0 + 64, y2)
        tl.store(out_base + out_off0 + 96, y3)

    # ------------------------------------------------------------------
    # 3) Paged compressed-block scoring (elementwise, MUSA-friendly)
    # ------------------------------------------------------------------
    @triton.jit
    def _qsa_score_kernel(
        q_buf_ptr,
        k_cache_ptr,
        block_table_ptr,
        visible_ptr,
        short_pos_ptr,
        logits_ptr,
        stride_qbuf_row: tl.constexpr,
        stride_cache_block: tl.constexpr,
        stride_cache_token: tl.constexpr,
        stride_table_req: tl.constexpr,
        stride_logits_row: tl.constexpr,
        stride_vis: tl.constexpr,
        stride_short_pos: tl.constexpr,
        K: tl.constexpr,
        page_size: tl.constexpr,
        table_width: tl.constexpr,
        num_cache_blocks: tl.constexpr,
        QLEN: tl.constexpr,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BN: tl.constexpr,
        TPP: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ) -> None:
        req = tl.program_id(0)
        tile_base = tl.program_id(1) * TPP
        dims = tl.arange(0, HEAD_DIM)
        max_pos = tl.full((), -1, dtype=tl.int64)
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            p_t = tl.load(short_pos_ptr + row_t * stride_short_pos)
            max_pos = tl.maximum(max_pos, p_t)
        if max_pos < SHORT_SEQ:
            return

        max_vis = tl.zeros((), dtype=tl.int32)
        for t in tl.static_range(0, QLEN):
            row_t = req * QLEN + t
            v_t = tl.load(visible_ptr + row_t * stride_vis)
            max_vis = tl.maximum(max_vis, v_t)

        cols_off = tl.arange(0, BN)
        for it in tl.range(0, TPP):
            tile = tile_base + it
            cols = tile * BN + cols_off
            live = (cols < K) & (cols < max_vis)
            logical_page = cols // page_size
            page_off = cols - logical_page * page_size
            in_table = live & (logical_page < table_width)
            physical = tl.load(
                block_table_ptr
                + req.to(tl.int64) * stride_table_req
                + logical_page.to(tl.int64),
                mask=in_table,
                other=-1,
            )
            ok = in_table & (physical >= 0) & (physical < num_cache_blocks)
            safe_phys = tl.maximum(physical, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_phys[:, None] * stride_cache_block
                + page_off[:, None].to(tl.int64) * stride_cache_token
                + dims[None, :],
                mask=ok[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            for t in tl.static_range(0, QLEN):
                row_t = req * QLEN + t
                v_t = tl.load(visible_ptr + row_t * stride_vis)
                q_base = q_buf_ptr + row_t.to(tl.int64) * stride_qbuf_row
                acc01 = tl.zeros((BN,), dtype=tl.float32)
                for h in tl.static_range(0, 2):
                    qv = tl.load(q_base + h * HEAD_DIM + dims).to(tl.float32)
                    dot = tl.sum(keys * qv[None, :], axis=1)
                    acc01 += tl.maximum(dot, 0.0)
                acc23 = tl.zeros((BN,), dtype=tl.float32)
                for h in tl.static_range(2, 4):
                    qv = tl.load(q_base + h * HEAD_DIM + dims).to(tl.float32)
                    dot = tl.sum(keys * qv[None, :], axis=1)
                    acc23 += tl.maximum(dot, 0.0)
                # Match reference tl.sum(axis=heads) pairwise tree order.
                acc = acc01 + acc23
                tl.store(
                    logits_ptr + row_t.to(tl.int64) * stride_logits_row + cols,
                    acc,
                    mask=live & (cols < v_t),
                )

    # ------------------------------------------------------------------
    # 4) All-GPU Top-512 selection: 4-bit radix passes + sort (no topk)
    # ------------------------------------------------------------------
    @triton.jit
    def _qsa_radix_pass_kernel(
        logits_ptr,
        pos_ptr,
        visible_ptr,
        prefix_ptr,
        krem_ptr,
        stride_logits_row: tl.constexpr,
        stride_pos: tl.constexpr,
        stride_vis: tl.constexpr,
        K: tl.constexpr,
        SHIFT: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
        FIRST: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        pos = tl.load(pos_ptr + row * stride_pos)
        if pos < SHORT_SEQ:
            return
        visible = tl.load(visible_ptr + row * stride_vis)
        if FIRST:
            k_rem = TOPK
            prefix = tl.zeros((), dtype=tl.int64)
        else:
            k_rem = tl.load(krem_ptr + row)
            prefix = tl.load(prefix_ptr + row)
        ch_offs = tl.arange(0, BLOCK_COLS)
        bins = tl.arange(0, 16)
        hist = tl.zeros((16,), dtype=tl.int32)
        num_chunks = tl.cdiv(K, BLOCK_COLS)
        for chunk in tl.range(0, num_chunks):
            cols = chunk * BLOCK_COLS + ch_offs
            valid = (cols < K) & (cols < visible)
            score = tl.load(
                logits_ptr + row * stride_logits_row + cols,
                mask=valid,
                other=-1.0,
            ).to(tl.float32)
            u = score.to(tl.uint32, bitcast=True)
            key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
            if FIRST:
                incl = valid
            else:
                incl = valid & (
                    (key >> (SHIFT + 4))
                    == (prefix.to(tl.uint32) >> (SHIFT + 4))
                )
            nib = ((key >> SHIFT) & 0xF).to(tl.int32)
            hist += tl.sum(
                (incl[:, None] & (nib[:, None] == bins[None, :])).to(tl.int32),
                axis=0,
            )
        total = tl.sum(hist, axis=0)
        cs = tl.cumsum(hist, axis=0)
        desc = total - cs + hist
        cond = (desc >= k_rem) & (hist > 0)
        bucket = tl.max(tl.where(cond, bins, 0), axis=0)
        above = tl.sum(tl.where(bins > bucket, hist, 0), axis=0)
        k_rem = k_rem - above
        prefix = prefix | (bucket.to(tl.int64) << SHIFT)
        tl.store(prefix_ptr + row, prefix)
        tl.store(krem_ptr + row, k_rem)

    @triton.jit
    def _qsa_collect_sort_kernel(
        logits_ptr,
        pos_ptr,
        visible_ptr,
        prefix_ptr,
        cand_ptr,
        out_blocks_ptr,
        stride_logits_row: tl.constexpr,
        stride_pos: tl.constexpr,
        stride_vis: tl.constexpr,
        K: tl.constexpr,
        TOPK: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        pos = tl.load(pos_ptr + row * stride_pos)
        if pos < SHORT_SEQ:
            return
        visible = tl.load(visible_ptr + row * stride_vis)
        threshold = tl.load(prefix_ptr + row).to(tl.uint32)
        sentinel = -9223372036854775808
        co = tl.arange(0, CAP)
        tl.store(
            cand_ptr + row * CAP + co,
            tl.full((CAP,), sentinel, dtype=tl.int64),
        )
        tl.debug_barrier()
        ch_offs = tl.arange(0, BLOCK_COLS)
        num_chunks = tl.cdiv(K, BLOCK_COLS)
        out_pos = 0
        for chunk in tl.range(0, num_chunks):
            cols = chunk * BLOCK_COLS + ch_offs
            valid = (cols < K) & (cols < visible)
            score = tl.load(
                logits_ptr + row * stride_logits_row + cols,
                mask=valid,
                other=-1.0,
            ).to(tl.float32)
            u = score.to(tl.uint32, bitcast=True)
            key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
            match = valid & (key >= threshold)
            local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
            target = out_pos + local_rank
            low = 0xFFFFFFFF - cols.to(tl.int64)
            centered = key.to(tl.int64) - 0x80000000
            packed = (centered << 32) | low
            tl.store(
                cand_ptr + row * CAP + target,
                packed,
                mask=match & (target < CAP),
            )
            out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)
        tl.debug_barrier()
        cand = tl.load(cand_ptr + row * CAP + co)
        srt = tl.sort(cand, descending=True)
        low_s = srt & 0xFFFFFFFF
        idx = 0xFFFFFFFF - low_s
        centered_s = srt >> 32
        key_s = centered_s + 0x80000000
        finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
        ok = (
            (srt != sentinel)
            & (idx >= 0)
            & (idx < visible.to(tl.int64))
            & finite
        )
        tl.store(
            out_blocks_ptr + row * TOPK + co,
            tl.where(ok, idx.to(tl.int32), -1),
            mask=co < TOPK,
        )

    # ------------------------------------------------------------------
    # 5) Dynamic expand: dense fill for short rows, sparse expand for long
    # ------------------------------------------------------------------
    @triton.jit(
        do_not_specialize=[
            "stride_blocks_row", "stride_blocks_col",
            "stride_pos", "stride_output_row", "stride_output_col",
        ]
    )
    def _qsa_expand_dynamic_kernel(
        block_indices_ptr,
        query_positions_ptr,
        visible_blocks_ptr,
        output_ptr,
        stride_blocks_row,
        stride_blocks_col,
        stride_pos,
        stride_output_row,
        stride_output_col,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        COLUMN_BLOCK: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ) -> None:
        OUTPUT_WIDTH: tl.constexpr = (
            BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
        )
        row = tl.program_id(0)
        pid_col = tl.program_id(1)
        columns = pid_col * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
        query_position = tl.load(query_positions_ptr + row * stride_pos)
        if query_position < SHORT_SEQ:
            count = tl.minimum(
                tl.maximum(query_position + 1, 0), OUTPUT_WIDTH
            ).to(tl.int32)
            values = tl.where(columns < count, columns, -1).to(tl.int32)
            tl.store(
                output_ptr
                + row * stride_output_row
                + columns * stride_output_col,
                values,
                mask=columns < OUTPUT_WIDTH,
            )
            if pid_col == 0:
                tl.store(
                    output_ptr
                    + row * stride_output_row
                    + OUTPUT_WIDTH * stride_output_col,
                    count,
                )
            return

        visible_blocks = tl.load(visible_blocks_ptr + row)
        complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
        expanded_count = complete_blocks * COMPRESS_RATIO
        tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
        tail_count = (query_position + 1) - tail_start

        is_expanded = columns < expanded_count
        block_rank = columns // COMPRESS_RATIO
        offset = columns % COMPRESS_RATIO
        safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
        block = tl.load(
            block_indices_ptr
            + row * stride_blocks_row
            + safe_rank * stride_blocks_col,
            mask=is_expanded,
            other=-1,
        )
        expanded = block * COMPRESS_RATIO + offset
        tail_offset = columns - expanded_count
        is_tail = (
            (columns >= expanded_count)
            & (tail_offset < tail_count)
            & (tail_offset < COMPRESS_RATIO - 1)
        )
        token = tl.where(is_expanded, expanded, tail_start + tail_offset)
        valid = (
            (columns < OUTPUT_WIDTH)
            & (is_expanded | is_tail)
            & (token >= 0)
        )
        tl.store(
            output_ptr
            + row * stride_output_row
            + columns * stride_output_col,
            tl.where(valid, token, -1),
            mask=columns < OUTPUT_WIDTH,
        )
        if pid_col == 0:
            tl.store(
                output_ptr
                + row * stride_output_row
                + OUTPUT_WIDTH * stride_output_col,
                expanded_count + tail_count,
            )

else:
    _qsa_cache_update_kernel = None
    _qsa_q_prepare_kernel = None
    _qsa_score_kernel = None
    _qsa_radix_pass_kernel = None
    _qsa_collect_sort_kernel = None
    _qsa_expand_dynamic_kernel = None


def _env_enabled() -> bool:
    return os.environ.get(
        "QWEN4_QSA_DYNAMIC_INDEXER", ""
    ).strip().lower() in ("1", "true", "yes", "on")


def _is_capturing() -> bool:
    try:
        musa_mod = getattr(torch, "musa", None)
        if musa_mod is not None and hasattr(musa_mod, "is_current_stream_capturing"):
            return bool(musa_mod.is_current_stream_capturing())
    except Exception:
        pass
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _max_logits_bytes() -> int:
    try:
        mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "128"))
    except Exception:
        mb = 128
    return max(mb, 1) * 1024 * 1024


def _get_workspace(device, M: int, columns: int):
    key = (str(device), M, columns)
    ws = _WORKSPACES.get(key)
    if ws is not None:
        return ws
    budget = _max_logits_bytes()
    logits_bytes = M * columns * 4
    if logits_bytes > budget:
        return None
    q_buf = torch.zeros(
        (M, _INDEX_HEADS, _INDEX_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    logits = torch.empty((M, columns), dtype=torch.float32, device=device)
    prefix = torch.zeros((M,), dtype=torch.int64, device=device)
    krem = torch.zeros((M,), dtype=torch.int32, device=device)
    cand = torch.empty((M, _RADIX_CAP), dtype=torch.int64, device=device)
    block_indices = torch.empty(
        (M, _BLOCK_TOPK), dtype=torch.int32, device=device
    )
    ws = dict(
        q_buf=q_buf,
        logits=logits,
        prefix=prefix,
        krem=krem,
        cand=cand,
        block_indices=block_indices,
        bytes=int(
            q_buf.numel() * 2
            + logits.numel() * 4
            + prefix.numel() * 8
            + krem.numel() * 4
            + cand.numel() * 8
            + block_indices.numel() * 4
        ),
    )
    _WORKSPACES[key] = ws
    logger.info(
        "qwen4 qsa dynamic indexer workspace M=%d cols=%d bytes=%.1fMB budget=%.1fMB",
        M, columns, ws["bytes"] / 1e6, budget / 1e6,
    )
    return ws


def _eligible(
    indexer,
    attn,
    raw_meta,
    comp_meta,
    projected_qk,
    positions,
    out,
):
    """Shape/layout-only guard; never reads host max_seq_len or syncs."""
    global _WARNED_FALLBACK
    if _qsa_cache_update_kernel is None or not HAS_TRITON:
        return None
    try:
        if getattr(attn, "use_fused_qsa_prepare", False):
            return None
        if int(getattr(indexer, "index_n_heads", 0)) != _INDEX_HEADS:
            return None
        if int(getattr(indexer, "index_kv_heads", 0)) != _INDEX_KV_HEADS:
            return None
        if int(getattr(indexer, "index_head_dim", 0)) != _INDEX_HEAD_DIM:
            return None
        if int(getattr(indexer, "token_topk", 0)) != _TOKEN_TOPK:
            return None
        if int(getattr(indexer, "compress_ratio", 0)) != _COMPRESS_RATIO:
            return None
        if getattr(indexer, "indexer_dtype", torch.bfloat16) != torch.bfloat16:
            return None
        if not isinstance(projected_qk, torch.Tensor):
            return None
        if projected_qk.dtype != torch.bfloat16 or projected_qk.ndim != 2:
            return None
        if projected_qk.stride(1) != 1:
            return None
        if projected_qk.shape[1] < (_INDEX_HEADS + _INDEX_KV_HEADS) * _INDEX_HEAD_DIM:
            return None
        if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
            return None
        if positions.device != projected_qk.device:
            return None
        if not isinstance(out, torch.Tensor):
            return None
        if out.dtype != torch.int32 or out.ndim != 2 or out.stride(1) != 1:
            return None

        raw_meta_ok = raw_meta is not None and comp_meta is not None
        if not raw_meta_ok:
            return None
        M = int(raw_meta.num_actual_tokens)
        if M <= 0 or M != int(comp_meta.num_actual_tokens):
            return None
        if projected_qk.shape[0] < M:
            return None
        if out.shape[0] < M or out.shape[1] != _PACKED_WIDTH:
            return None
        if int(raw_meta.num_prefills) != 0 or int(comp_meta.num_prefills) != 0:
            return None
        if int(raw_meta.num_decode_tokens) != M or int(comp_meta.num_decode_tokens) != M:
            return None
        q_len = int(comp_meta.decode_query_len)
        if q_len not in (1, 2, 3, 4, 5):
            return None
        if int(raw_meta.decode_query_len) != q_len:
            return None
        if M % q_len != 0:
            return None
        num_reqs = M // q_len
        if int(comp_meta.num_decodes) != num_reqs or int(raw_meta.num_decodes) != num_reqs:
            return None

        rotary = getattr(indexer, "rotary_emb", None)
        if rotary is None or getattr(rotary, "mrope_section", None):
            return None
        if int(getattr(rotary, "rotary_dim", 0)) != 64:
            return None
        if not bool(getattr(rotary, "is_neox_style", False)):
            return None
        cos_sin_cache = rotary._match_cos_sin_cache_dtype(projected_qk)
        if (
            cos_sin_cache.dtype != torch.bfloat16
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != 64
            or cos_sin_cache.stride(1) != 1
            or cos_sin_cache.device != projected_qk.device
        ):
            return None

        qnorm = getattr(indexer, "q_layernorm", None)
        knorm = getattr(indexer, "k_layernorm", None)
        if qnorm is None or knorm is None:
            return None
        q_weight = getattr(qnorm, "weight", None)
        k_weight = getattr(knorm, "weight", None)
        if not isinstance(q_weight, torch.Tensor) or not isinstance(k_weight, torch.Tensor):
            return None
        for wk in (q_weight, k_weight):
            if (
                wk.dtype not in (torch.bfloat16, torch.float32)
                or wk.numel() != _INDEX_HEAD_DIM
                or wk.stride(0) != 1
                or wk.device != projected_qk.device
            ):
                return None

        raw_cache_obj = getattr(indexer, "raw_key_cache", None)
        comp_cache_obj = getattr(indexer, "compressed_key_cache", None)
        if raw_cache_obj is None or comp_cache_obj is None:
            return None
        if getattr(raw_cache_obj, "rope_position_cache", None) is not None:
            return None
        raw_cache = getattr(raw_cache_obj, "key_cache", None)
        comp_cache = getattr(comp_cache_obj, "kv_cache", None)
        if not isinstance(raw_cache, torch.Tensor) or not isinstance(comp_cache, torch.Tensor):
            return None
        for cache in (raw_cache, comp_cache):
            if (
                cache.dtype != torch.bfloat16
                or cache.ndim != 4
                or cache.shape[2] != 1
                or cache.shape[3] != _INDEX_HEAD_DIM
                or cache.stride(3) != 1
                or cache.device != projected_qk.device
            ):
                return None
        raw_page = int(raw_cache.shape[1])
        comp_page = int(comp_cache.shape[1])
        if raw_page < _COMPRESS_RATIO or comp_page < 1:
            return None

        for meta in (raw_meta, comp_meta):
            if not isinstance(meta.block_table, torch.Tensor):
                return None
            if (
                meta.block_table.dtype != torch.int32
                or meta.block_table.ndim != 2
                or meta.block_table.shape[0] < num_reqs
                or meta.block_table.stride(1) != 1
                or meta.block_table.device != projected_qk.device
            ):
                return None
            for name in ("logical_positions", "visible_blocks"):
                t = getattr(meta, name, None)
                if not isinstance(t, torch.Tensor):
                    return None
                if t.numel() < M or t.stride(0) != 1:
                    return None
                if t.device != projected_qk.device:
                    return None
            slot = getattr(meta, "slot_mapping", None)
            if not isinstance(slot, torch.Tensor):
                return None
            if (
                slot.numel() < M
                or slot.stride(0) != 1
                or slot.dtype != torch.int64
                or slot.device != projected_qk.device
            ):
                return None
        token_to_req = raw_meta.token_to_req
        query_start_loc = raw_meta.query_start_loc
        if not isinstance(token_to_req, torch.Tensor) or not isinstance(query_start_loc, torch.Tensor):
            return None
        if (
            token_to_req.numel() < M
            or token_to_req.stride(0) != 1
            or token_to_req.device != projected_qk.device
        ):
            return None
        if (
            query_start_loc.numel() < num_reqs + 1
            or query_start_loc.stride(0) != 1
            or query_start_loc.device != projected_qk.device
        ):
            return None
        raw_bt = raw_meta.block_table
        if raw_bt.shape[0] < num_reqs:
            return None
        comp_bt = comp_meta.block_table
        if comp_bt.shape[0] < num_reqs:
            return None
        columns = int(comp_bt.shape[1]) * comp_page
        if columns <= 0:
            return None
        if out.device != projected_qk.device:
            return None

        ws = _get_workspace(projected_qk.device, M, columns)
        if ws is None:
            return None
        raw_keys = projected_qk.split(
            (_INDEX_HEADS * _INDEX_HEAD_DIM, _INDEX_KV_HEADS * _INDEX_HEAD_DIM),
            dim=-1,
        )[1]
        if raw_keys.stride(1) != 1:
            return None
        skip_topk = bool(getattr(indexer, "skip_topk", False))
        return dict(
            indexer=indexer,
            projected_qk=projected_qk,
            M=M,
            num_reqs=num_reqs,
            q_len=q_len,
            columns=columns,
            raw_keys=raw_keys,
            raw_cache=raw_cache,
            comp_cache=comp_cache,
            raw_slot=raw_meta.slot_mapping,
            comp_slot=comp_meta.slot_mapping,
            raw_pos=raw_meta.logical_positions,
            comp_pos=comp_meta.logical_positions,
            positions=positions,
            visible=comp_meta.visible_blocks,
            token_to_req=token_to_req,
            query_start_loc=query_start_loc,
            raw_bt=raw_bt,
            comp_bt=comp_bt,
            cos_sin_cache=cos_sin_cache,
            q_weight=q_weight,
            k_weight=k_weight,
            q_eps=float(getattr(qnorm, "variance_epsilon", 1e-6)),
            k_eps=float(getattr(knorm, "variance_epsilon", 1e-6)),
            out=out,
            ws=ws,
            raw_page=raw_page,
            comp_page=comp_page,
            cache_rows=int(cos_sin_cache.shape[0]),
            skip_topk=skip_topk,
            device=str(projected_qk.device),
        )
    except Exception:
        if not _WARNED_FALLBACK:
            _WARNED_FALLBACK = True
            logger.exception("qwen4 qsa dynamic indexer eligibility failed")
        return None


def _launch_dynamic(args, *, warm_only: bool = False) -> None:
    M = args["M"]
    num_reqs = args["num_reqs"]
    q_len = args["q_len"]
    columns = args["columns"]
    ws = args["ws"]
    device = args["device"]
    raw_keys = args["raw_keys"]
    raw_cache = args["raw_cache"]
    comp_cache = args["comp_cache"]
    out = args["out"]
    skip_topk = args["skip_topk"]

    _qsa_cache_update_kernel[(M,)](
        raw_keys,
        raw_cache,
        comp_cache,
        args["raw_slot"],
        args["comp_slot"],
        args["raw_pos"],
        args["token_to_req"],
        args["query_start_loc"],
        args["raw_bt"],
        args["cos_sin_cache"],
        args["k_weight"],
        raw_keys.stride(0),
        raw_cache.stride(0),
        raw_cache.stride(1),
        comp_cache.stride(0),
        comp_cache.stride(1),
        args["raw_bt"].stride(0),
        args["raw_pos"].stride(0),
        args["token_to_req"].stride(0),
        args["query_start_loc"].stride(0),
        args["raw_slot"].stride(0),
        args["comp_slot"].stride(0),
        args["cos_sin_cache"].stride(0),
        args["raw_page"],
        args["comp_page"],
        raw_cache.shape[0],
        comp_cache.shape[0],
        num_reqs,
        args["k_eps"],
        M,
        COMPRESS_RATIO=_COMPRESS_RATIO,
        HEAD_DIM=_INDEX_HEAD_DIM,
        ROTARY_HALF=32,
        num_warps=1,
        num_stages=1,
    )
    if skip_topk:
        return

    q_buf = ws["q_buf"]
    logits = ws["logits"]
    prefix = ws["prefix"]
    krem = ws["krem"]
    cand = ws["cand"]
    block_indices = ws["block_indices"]

    _qsa_q_prepare_kernel[(M,)](
        args["projected_qk"],
        args["comp_pos"],
        args["positions"],
        args["cos_sin_cache"],
        args["q_weight"],
        q_buf,
        args["projected_qk"].stride(0),
        args["comp_pos"].stride(0),
        args["positions"].stride(0),
        q_buf.stride(0),
        args["cos_sin_cache"].stride(0),
        args["cache_rows"],
        args["q_eps"],
        HEADS=_INDEX_HEADS,
        HEAD_DIM=_INDEX_HEAD_DIM,
        SHORT_SEQ=_SHORT_SEQ,
        num_warps=2,
        num_stages=1,
    )

    _qsa_score_kernel[
        (num_reqs, triton.cdiv(columns, _SELECT_BN * _SELECT_TPP))
    ](
        q_buf,
        comp_cache,
        args["comp_bt"],
        args["visible"],
        args["comp_pos"],
        logits,
        q_buf.stride(0),
        comp_cache.stride(0),
        comp_cache.stride(1),
        args["comp_bt"].stride(0),
        logits.stride(0),
        args["visible"].stride(0),
        args["comp_pos"].stride(0),
        K=columns,
        page_size=args["comp_page"],
        table_width=int(args["comp_bt"].shape[1]),
        num_cache_blocks=int(comp_cache.shape[0]),
        QLEN=q_len,
        HEADS=_INDEX_HEADS,
        HEAD_DIM=_INDEX_HEAD_DIM,
        BN=_SELECT_BN,
        TPP=_SELECT_TPP,
        SHORT_SEQ=_SHORT_SEQ,
        num_warps=_SELECT_WARPS,
        num_stages=1,
    )

    shift_list = (28, 24, 20, 16)
    for idx, shift in enumerate(shift_list):
        _qsa_radix_pass_kernel[(M,)](
            logits,
            args["comp_pos"],
            args["visible"],
            prefix,
            krem,
            logits.stride(0),
            args["comp_pos"].stride(0),
            args["visible"].stride(0),
            K=columns,
            SHIFT=shift,
            TOPK=_BLOCK_TOPK,
            BLOCK_COLS=_RADIX_BLOCK_COLS,
            SHORT_SEQ=_SHORT_SEQ,
            FIRST=(idx == 0),
            num_warps=4,
            num_stages=1,
        )

    _qsa_collect_sort_kernel[(M,)](
        logits,
        args["comp_pos"],
        args["visible"],
        prefix,
        cand,
        block_indices,
        logits.stride(0),
        args["comp_pos"].stride(0),
        args["visible"].stride(0),
        K=columns,
        TOPK=_BLOCK_TOPK,
        CAP=_RADIX_CAP,
        BLOCK_COLS=_RADIX_BLOCK_COLS,
        SHORT_SEQ=_SHORT_SEQ,
        num_warps=4,
        num_stages=1,
    )

    _qsa_expand_dynamic_kernel[
        (M, triton.cdiv(_OUTPUT_WIDTH, _EXPAND_COL_BLOCK))
    ](
        block_indices,
        args["comp_pos"],
        args["visible"],
        out,
        block_indices.stride(0),
        block_indices.stride(1),
        args["comp_pos"].stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_TOPK=_BLOCK_TOPK,
        COMPRESS_RATIO=_COMPRESS_RATIO,
        COLUMN_BLOCK=_EXPAND_COL_BLOCK,
        SHORT_SEQ=_SHORT_SEQ,
        num_warps=4,
        num_stages=1,
    )


def _dynamic_forward(
    self,
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    attn,
    qkv: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
):
    global _WARNED_FALLBACK
    if not _env_enabled():
        return _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping)
    try:
        meta = self._metadata()
    except Exception:
        return _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping)
    if meta is None:
        return _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping)
    raw_meta, comp_meta = meta
    args = _eligible(
        self, attn, raw_meta, comp_meta, projected_qk, positions, out
    )
    if args is None:
        return _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping)
    key = (args["device"], args["M"], args["columns"], args["num_reqs"], args["q_len"])
    if _is_capturing() and key not in _READY:
        # Kernels are compiled during capture's eager warmup forward.  Never
        # JIT or allocate inside a graph capture.
        raise RuntimeError(
            "qwen4 qsa dynamic indexer shape was not warmed before graph capture "
            f"key={key}"
        )
    try:
        _launch_dynamic(args)
        if not _is_capturing():
            _READY.add(key)
        return args["out"], None
    except Exception:
        if _is_capturing():
            raise
        if not _WARNED_FALLBACK:
            _WARNED_FALLBACK = True
            logger.exception(
                "qwen4 qsa dynamic indexer launch failed; falling back to original"
            )
        return _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping)


def _call_orig(self, projected_qk, positions, out, attn, qkv, slot_mapping):
    orig = _ORIG_FORWARD
    if orig is None:
        raise RuntimeError("qwen4 qsa dynamic indexer has no original forward")
    return orig(
        self,
        projected_qk,
        positions,
        out=out,
        attn=attn,
        qkv=qkv,
        slot_mapping=slot_mapping,
    )


def _neutralize_eager_guards() -> None:
    """Disable CPU max_seq > 2051 graph->eager routing from patch_qsa_fast."""
    try:
        from qwen4_moe_plugin_impl import patch_qsa_fast as _qf
    except Exception:
        try:
            from .. import patch_qsa_fast as _qf  # type: ignore
        except Exception:
            _qf = None
    if _qf is not None:
        try:
            _qf._guard_requires_eager = lambda: False  # type: ignore[attr-defined]
        except Exception:
            pass

    # Defensive: unwrap plugin __init__._patch_qsa_long_context_eager wrapper
    # on GPUModelRunner.gather_batch_req_state if it was installed.
    try:
        import inspect
        from vllm.v1.worker.gpu import model_runner as mr_mod

        runner_cls = getattr(
            mr_mod, "GPUModelRunner", getattr(mr_mod, "ModelRunner", None)
        )
        fn = getattr(runner_cls, "gather_batch_req_state", None)
        if fn is not None and getattr(fn, "_qwen4_long_guard", False):
            orig = None
            try:
                cells = inspect.getclosurevars(fn).nonlocals
                orig = cells.get("orig_gather")
            except Exception:
                orig = None
            if orig is not None:
                runner_cls.gather_batch_req_state = orig  # type: ignore[assignment]
                logger.info("qwen4 qsa dynamic indexer: unwrapped long-context gather guard")
    except Exception:
        pass


def warmup_dynamic(device="musa:0", M=192, columns=17408, page_size=136, table_width=128,
                   num_rows_requests=None, q_len=3, cache_rows=40960,
                   num_cache_blocks=128, do_launch=True) -> None:
    """Compile all kernels for a shape outside graph capture."""
    if _qsa_cache_update_kernel is None or not HAS_TRITON:
        return
    dev = torch.device(device)
    num_reqs = num_rows_requests if num_rows_requests is not None else M // q_len
    ws = _get_workspace(dev, M, columns)
    if ws is None:
        return
    # Build dummy tensors matching production layout/strides.
    raw_storage = torch.zeros((max(num_reqs + 1, 2), 8, 1, 128), dtype=torch.bfloat16, device=dev)
    comp_storage = torch.zeros((max(num_cache_blocks, 2), page_size, 1, 128), dtype=torch.bfloat16, device=dev)
    raw_cache = raw_storage
    comp_cache = comp_storage
    raw_bt = torch.ones((num_reqs, 1), dtype=torch.int32, device=dev)
    comp_bt = torch.zeros((num_reqs, table_width), dtype=torch.int32, device=dev)
    raw_slot = torch.zeros((M,), dtype=torch.int64, device=dev)
    comp_slot = torch.full((M,), -1, dtype=torch.int64, device=dev)
    raw_pos = torch.zeros((M,), dtype=torch.int64, device=dev)
    comp_pos = torch.zeros((M,), dtype=torch.int64, device=dev)
    positions = torch.zeros((M,), dtype=torch.int64, device=dev)
    visible = torch.zeros((M,), dtype=torch.int32, device=dev)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=dev), q_len
    )
    query_start_loc = torch.arange(0, M + 1, q_len, dtype=torch.int32, device=dev)
    projected_qk = torch.zeros((M, (4 + 1) * 128), dtype=torch.bfloat16, device=dev)
    raw_keys = projected_qk[:, 512:]
    cos_cache = torch.zeros((max(cache_rows, 1), 64), dtype=torch.bfloat16, device=dev)
    q_weight = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    k_weight = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    out = torch.zeros((M, _PACKED_WIDTH), dtype=torch.int32, device=dev)
    args = dict(
        indexer=None, projected_qk=projected_qk, M=M, num_reqs=num_reqs, q_len=q_len, columns=columns,
        raw_keys=raw_keys, raw_cache=raw_cache, comp_cache=comp_cache,
        raw_slot=raw_slot, comp_slot=comp_slot, raw_pos=raw_pos,
        comp_pos=comp_pos, positions=positions, visible=visible,
        token_to_req=token_to_req, query_start_loc=query_start_loc,
        raw_bt=raw_bt, comp_bt=comp_bt, cos_sin_cache=cos_cache,
        q_weight=q_weight, k_weight=k_weight, q_eps=1e-6, k_eps=1e-6,
        out=out, ws=ws, raw_page=8, comp_page=page_size, cache_rows=cache_rows,
        skip_topk=False, device=str(dev),
    )
    # Warm cache-update (skip stale slot writes harmless) + remaining kernels.
    _launch_dynamic(args, warm_only=True)
    try:
        if dev.type == "musa":
            torch.musa.synchronize()
        else:
            torch.cuda.synchronize()
    except Exception:
        pass
    _READY.add((str(dev), M, columns, num_reqs, q_len))


def install() -> bool:
    global _INSTALLED, _ORIG_FORWARD
    if _INSTALLED:
        return True
    if not _env_enabled():
        logger.info(
            "qwen4 qsa dynamic indexer skipped (set QWEN4_QSA_DYNAMIC_INDEXER=1)"
        )
        return False
    if _qsa_cache_update_kernel is None or not HAS_TRITON:
        logger.warning("qwen4 qsa dynamic indexer: Triton unavailable")
        return False
    try:
        from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    except Exception:
        logger.exception("qwen4 qsa dynamic indexer: cannot import QSAIndexer")
        return False
    current = QSAIndexer.forward
    if getattr(current, "_qwen4_qsa_dynamic", False):
        _INSTALLED = True
        return True
    _ORIG_FORWARD = current
    _dynamic_forward._qwen4_qsa_dynamic = True  # type: ignore[attr-defined]
    _dynamic_forward._qwen4_qsa_dynamic_orig = current  # type: ignore[attr-defined]
    QSAIndexer.forward = _dynamic_forward
    _neutralize_eager_guards()
    _INSTALLED = True
    logger.warning(
        "qwen4 qsa dynamic indexer installed (short_seq=%d, MUSA GPU-dynamic "
        "short/long captured graph path)",
        _SHORT_SEQ,
    )
    return True


__all__ = [
    "install",
    "warmup_dynamic",
    "_launch_dynamic",
    "_eligible",
    "_dynamic_forward",
]
