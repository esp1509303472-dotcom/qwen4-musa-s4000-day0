"""fast top-k: fast graph-safe MUSA Top-K compressed-block selection for QSA indexer.

Drop-in replacement for the selection phase of qsa_select_paged_decode:
  logits [M, columns] fp32  ->  block_indices [M, block_topk] int32 (sorted,
  -1 padded, valid columns < visible_blocks[row]).

Design:
  1) sample_collect: one CTA per row.  Estimate a conservative score threshold
     by bitwise selecting the r-th largest key of SAMPLE strided values, then
     scan the row once and compact all candidates >= threshold into a fixed
     CAP-slot workspace using chunked cumsum.  Rows whose candidate count falls
     outside [min(TOPK, visible), CAP] set a fail flag.
  2) fallback_refine: rows with fail flag run an exact 4-bit x 8 pass radix
     threshold (full 32-bit monotonic float key) and recollect into the same
     workspace.  All other rows return immediately (near-zero cost).
  3) sort_out: load CAP slots, mask by count, bitonic sort packed
     (monotonic_key, ~col) int64 descending, write int32 indices, -1 padded.

Graph capture/replay safe: fixed persistent workspace, no allocations or host
sync in the launch path, deterministic lower-column-first tie order.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

DEFAULT_BLOCK_TOPK = 512
DEFAULT_CAP = 1024
DEFAULT_KMAX = 16384
DEFAULT_SAMPLE = 2048
DEFAULT_TARGET = 720
DEFAULT_BITS = 16
DEFAULT_CHUNK = 2048
DEFAULT_SORT_WARPS = 4


if triton is not None:

    @triton.jit
    def _key_from_score(score):
        u = score.to(tl.uint32, bitcast=True)
        return tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)

    @triton.jit(do_not_specialize=["stride_logits", "stride_vis", "stride_pos"])
    def qsa_select_sample_collect_kernel(
        logits_ptr,
        vis_ptr,
        pos_ptr,
        cand_ptr,
        cnt_ptr,
        fail_ptr,
        stride_logits,
        stride_vis,
        stride_pos,
        KMAX: tl.constexpr,
        TOPK: tl.constexpr,
        CAP: tl.constexpr,
        SAMPLE: tl.constexpr,
        TARGET: tl.constexpr,
        BITS: tl.constexpr,
        CHUNK: tl.constexpr,
        SHORT_VIS: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ):
        row = tl.program_id(0)
        pos = tl.load(pos_ptr + row.to(tl.int64) * stride_pos)
        if pos < SHORT_SEQ:
            return
        vis = tl.load(vis_ptr + row * stride_vis)
        ncoll = tl.minimum(vis, KMAX)
        row64 = row.to(tl.int64)
        cand_base = cand_ptr + row64 * CAP
        if ncoll <= SHORT_VIS:
            thr = tl.zeros((), dtype=tl.uint32)
        else:
            # conservative quantile target (larger candidate set on tighter vis)
            r = (TARGET * SAMPLE) // ncoll
            r = tl.maximum(1, r)
            r = tl.minimum(r, SAMPLE)
            sidx = tl.arange(0, SAMPLE)
            scols = (sidx * ncoll) // SAMPLE
            sscore = tl.load(
                logits_ptr + row64 * stride_logits + scols
            ).to(tl.float32)
            skey = _key_from_score(sscore)
            prefix = tl.zeros((), dtype=tl.uint32)
            krem = r
            for b in tl.static_range(0, BITS):
                sh = 31 - b
                if b == 0 or sh == 31:
                    hi_ok = tl.full((SAMPLE,), True, dtype=tl.int1)
                else:
                    hi_ok = (skey >> (sh + 1)) == (prefix >> (sh + 1))
                ones = hi_ok & (((skey >> sh) & 1) == 1)
                c = tl.sum(ones.to(tl.int32), axis=0)
                if c >= krem:
                    prefix = prefix | (1 << sh)
                else:
                    krem = krem - c
            if BITS < 32:
                prefix = prefix & (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (32 - BITS))
            thr = prefix
        offs = tl.arange(0, CHUNK)
        out_pos = 0
        for c in tl.range(0, tl.cdiv(ncoll, CHUNK)):
            cols = c * CHUNK + offs
            valid = cols < ncoll
            score = tl.load(
                logits_ptr + row64 * stride_logits + cols,
                mask=valid, other=-1.0,
            ).to(tl.float32)
            key = _key_from_score(score)
            match = valid & (key >= thr)
            local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
            target = out_pos + local_rank
            low = 0xFFFFFFFF - cols.to(tl.int64)
            centered = key.to(tl.int64) - 0x80000000
            packed = (centered << 32) | low
            tl.store(cand_base + target, packed, mask=match & (target < CAP))
            out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)
        tl.store(cnt_ptr + row, out_pos.to(tl.int32))
        need = tl.minimum(TOPK, ncoll)
        fail = (out_pos < need) | (out_pos > CAP)
        tl.store(fail_ptr + row, fail.to(tl.int32))

    @triton.jit(do_not_specialize=["stride_logits", "stride_vis", "stride_pos"])
    def qsa_select_fallback_refine_kernel(
        logits_ptr,
        vis_ptr,
        pos_ptr,
        fail_ptr,
        cand_ptr,
        cnt_ptr,
        stride_logits,
        stride_vis,
        stride_pos,
        KMAX: tl.constexpr,
        TOPK: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        CHUNK: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ):
        row = tl.program_id(0)
        pos = tl.load(pos_ptr + row.to(tl.int64) * stride_pos)
        if pos < SHORT_SEQ:
            return
        fail = tl.load(fail_ptr + row)
        if fail == 0:
            return
        vis = tl.load(vis_ptr + row * stride_vis)
        ncoll = tl.minimum(vis, KMAX)
        row64 = row.to(tl.int64)
        base = logits_ptr + row64 * stride_logits
        cand_base = cand_ptr + row64 * CAP
        ch = tl.arange(0, BLOCK_COLS)
        bins = tl.arange(0, 16)
        prefix = tl.zeros((), dtype=tl.int64)
        krem = TOPK
        # 8 x 4-bit passes = exact 32-bit monotonic key threshold
        for p in tl.static_range(0, 8):
            shift = 28 - 4 * p
            hist = tl.zeros((16,), dtype=tl.int32)
            for c in tl.range(0, tl.cdiv(ncoll, BLOCK_COLS)):
                cols = c * BLOCK_COLS + ch
                valid = cols < ncoll
                score = tl.load(base + cols, mask=valid, other=-1.0).to(tl.float32)
                key = _key_from_score(score)
                if p == 0:
                    incl = valid
                else:
                    incl = valid & ((key.to(tl.int64) >> (shift + 4)) == (prefix >> (shift + 4)))
                nib = ((key.to(tl.int64) >> shift) & 0xF).to(tl.int32)
                hist += tl.sum((incl[:, None] & (nib[:, None] == bins[None, :])).to(tl.int32), axis=0)
            total = tl.sum(hist, axis=0)
            cs = tl.cumsum(hist, axis=0)
            desc = total - cs + hist
            cond = (desc >= krem) & (hist > 0)
            bucket = tl.max(tl.where(cond, bins, 0), axis=0)
            above = tl.sum(tl.where(bins > bucket, hist, 0), axis=0)
            krem = krem - above
            prefix = prefix | (bucket.to(tl.int64) << shift)
        thr = prefix.to(tl.uint32)
        # collect strictly greater keys first, then equals (lower index first)
        offs = tl.arange(0, CHUNK)
        out_pos = 0
        # pass 1: key > thr
        for c in tl.range(0, tl.cdiv(ncoll, CHUNK)):
            cols = c * CHUNK + offs
            valid = cols < ncoll
            score = tl.load(base + cols, mask=valid, other=-1.0).to(tl.float32)
            key = _key_from_score(score)
            match = valid & (key > thr)
            local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
            target = out_pos + local_rank
            low = 0xFFFFFFFF - cols.to(tl.int64)
            centered = key.to(tl.int64) - 0x80000000
            packed = (centered << 32) | low
            tl.store(cand_base + target, packed, mask=match & (target < CAP))
            out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)
        # pass 2: key == thr until TOPK (or CAP)
        for c in tl.range(0, tl.cdiv(ncoll, CHUNK)):
            cols = c * CHUNK + offs
            valid = cols < ncoll
            score = tl.load(base + cols, mask=valid, other=-1.0).to(tl.float32)
            key = _key_from_score(score)
            match = valid & (key == thr)
            local_rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
            target = out_pos + local_rank
            low = 0xFFFFFFFF - cols.to(tl.int64)
            centered = key.to(tl.int64) - 0x80000000
            packed = (centered << 32) | low
            tl.store(cand_base + target, packed, mask=match & (target < CAP))
            out_pos = out_pos + tl.sum(match.to(tl.int32), axis=0)
        tl.store(cnt_ptr + row, tl.minimum(out_pos, CAP).to(tl.int32))
        nneed = tl.minimum(TOPK, ncoll)
        # clear fail only if we produced enough slots
        tl.store(fail_ptr + row, (tl.minimum(out_pos, CAP) < nneed).to(tl.int32))

    @triton.jit(do_not_specialize=["stride_vis", "stride_out", "stride_pos"])
    def qsa_select_sort_out_kernel(
        cand_ptr,
        cnt_ptr,
        vis_ptr,
        pos_ptr,
        out_ptr,
        stride_vis,
        stride_out,
        stride_pos,
        CAP: tl.constexpr,
        TOPK: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ):
        row = tl.program_id(0)
        pos = tl.load(pos_ptr + row.to(tl.int64) * stride_pos)
        if pos < SHORT_SEQ:
            return
        co = tl.arange(0, CAP)
        cnt = tl.load(cnt_ptr + row)
        vis = tl.load(vis_ptr + row * stride_vis)
        cand = tl.load(cand_ptr + row.to(tl.int64) * CAP + co)
        sentinel = -9223372036854775808
        cand = tl.where(co < cnt, cand, sentinel)
        srt = tl.sort(cand, descending=True)
        low_s = srt & 0xFFFFFFFF
        idx = 0xFFFFFFFF - low_s
        centered_s = srt >> 32
        key_s = centered_s + 0x80000000
        finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
        ok = (srt != sentinel) & (idx >= 0) & (idx < vis.to(tl.int64)) & finite
        tl.store(
            out_ptr + row.to(tl.int64) * stride_out + co.to(tl.int64),
            tl.where(ok, idx.to(tl.int32), -1),
            mask=co < TOPK,
        )

    @triton.jit
    def qsa_expand_block_indices_kernel(
        blocks_ptr,
        pos_ptr,
        vis_ptr,
        out_ptr,
        stride_blocks_row,
        stride_blocks_col,
        stride_pos,
        stride_out_row,
        stride_out_col,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        COLUMN_BLOCK: tl.constexpr,
        SHORT_SEQ: tl.constexpr,
    ):
        OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
        row = tl.program_id(0)
        cols = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
        pos = tl.load(pos_ptr + row * stride_pos)
        if SHORT_SEQ > 0:
            if pos < SHORT_SEQ:
                count = tl.minimum(tl.maximum(pos + 1, 0), OUTPUT_WIDTH).to(tl.int32)
                values = tl.where(cols < count, cols, -1).to(tl.int32)
                tl.store(
                    out_ptr + row * stride_out_row + cols * stride_out_col,
                    values,
                    mask=cols < OUTPUT_WIDTH,
                )
                if tl.program_id(1) == 0:
                    tl.store(
                        out_ptr + row * stride_out_row + OUTPUT_WIDTH * stride_out_col,
                        count,
                    )
                return
        vis = tl.load(vis_ptr + row)
        complete = tl.minimum(vis, BLOCK_TOPK)
        expanded_count = complete * COMPRESS_RATIO
        tail_start = ((pos + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
        tail_count = (pos + 1) - tail_start
        is_exp = cols < expanded_count
        rank = cols // COMPRESS_RATIO
        offset = cols % COMPRESS_RATIO
        safe_rank = tl.minimum(rank, BLOCK_TOPK - 1)
        blk = tl.load(
            blocks_ptr + row * stride_blocks_row + safe_rank * stride_blocks_col,
            mask=is_exp, other=-1,
        )
        expanded = blk * COMPRESS_RATIO + offset
        tail_off = cols - expanded_count
        is_tail = (
            (cols >= expanded_count)
            & (tail_off < tail_count)
            & (tail_off < COMPRESS_RATIO - 1)
        )
        token = tl.where(is_exp, expanded, tail_start + tail_off)
        valid = (cols < OUTPUT_WIDTH) & (is_exp | is_tail) & (token >= 0)
        tl.store(
            out_ptr + row * stride_out_row + cols * stride_out_col,
            tl.where(valid, token, -1),
            mask=cols < OUTPUT_WIDTH,
        )
        if tl.program_id(1) == 0:
            tl.store(
                out_ptr + row * stride_out_row + OUTPUT_WIDTH * stride_out_col,
                expanded_count + tail_count,
            )

else:  # pragma: no cover
    qsa_select_sample_collect_kernel = None
    qsa_select_fallback_refine_kernel = None
    qsa_select_sort_out_kernel = None
    qsa_expand_block_indices_kernel = None


_WORKSPACES: dict[tuple, dict] = {}


def _is_capturing() -> bool:
    try:
        if hasattr(torch.musa, "is_current_stream_capturing"):
            return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        pass
    return False


def get_workspace(device: torch.device, rows: int, cap: int = DEFAULT_CAP) -> dict:
    """Fixed per-(device, rows, cap) workspace; allocate during eager warmup."""
    key = (str(device), int(rows), int(cap))
    ws = _WORKSPACES.get(key)
    if ws is not None:
        return ws
    if _is_capturing():
        raise RuntimeError(
            "qsa_topk_fast workspace not warm: call qsa_select_blocks_fast once "
            "eagerly before graph capture"
        )
    ws = {
        "cand": torch.empty((rows, cap), dtype=torch.int64, device=device),
        "cnt": torch.empty((rows,), dtype=torch.int32, device=device),
        "fail": torch.empty((rows,), dtype=torch.int32, device=device),
    }
    _WORKSPACES[key] = ws
    return ws


def workspace_bytes(rows: int, cap: int = DEFAULT_CAP) -> int:
    return rows * cap * 8 + rows * 8


def qsa_select_blocks_fast(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    *,
    block_topk: int = DEFAULT_BLOCK_TOPK,
    cap: int = DEFAULT_CAP,
    kmax: int = DEFAULT_KMAX,
    sample: int = DEFAULT_SAMPLE,
    target: int = DEFAULT_TARGET,
    bits: int = DEFAULT_BITS,
    chunk: int = DEFAULT_CHUNK,
    short_pos: torch.Tensor | None = None,
    short_seq: int = 0,
) -> None:
    """Select top-``block_topk`` block indices per row in descending score order.

    Contract matches ``_qsa_topk_musa`` / J1 block_indices:
    - ``logits``: [M, columns] fp32 contiguous (or strided row), valid cols
      are [0, min(visible_blocks[row], columns)).
    - ``block_indices``: [M, block_topk] int32 output; sorted descending by
      score, exact-score ties broken by smaller column first; entries beyond
      valid count are -1; non-finite scores become -1 like the reference copy
      kernel.
    - All temporary buffers are persistent per (device, M, cap).
    """
    rows, columns = logits.shape
    if block_indices.shape[0] != rows:
        raise ValueError("block_indices row count mismatch")
    if rows == 0 or block_topk == 0:
        if rows and block_topk:
            block_indices.fill_(-1)
        return
    dev = logits.device
    ws = get_workspace(dev, rows, cap)
    vis = visible_blocks.reshape(-1)
    if short_pos is not None and short_seq > 0:
        if short_pos.dtype not in (torch.int64, torch.int32):
            raise TypeError("short_pos must be int64/int32")
        if short_pos.numel() < rows or not short_pos.is_contiguous():
            raise ValueError("short_pos must be contiguous and have >= rows entries")
        pos_t = short_pos
        stride_pos = short_pos.stride(0)
        ss = int(short_seq)
    else:
        pos_t = vis
        stride_pos = 0
        ss = 0
    qsa_select_sample_collect_kernel[(rows,)](
        logits, vis, pos_t, ws["cand"], ws["cnt"], ws["fail"],
        logits.stride(0), vis.stride(0), stride_pos,
        KMAX=kmax, TOPK=block_topk, CAP=cap, SAMPLE=sample,
        TARGET=target, BITS=bits, CHUNK=chunk, SHORT_VIS=block_topk,
        SHORT_SEQ=ss,
        num_warps=4, num_stages=1,
    )
    qsa_select_fallback_refine_kernel[(rows,)](
        logits, vis, pos_t, ws["fail"], ws["cand"], ws["cnt"],
        logits.stride(0), vis.stride(0), stride_pos,
        KMAX=kmax, TOPK=block_topk, CAP=cap,
        BLOCK_COLS=1024, CHUNK=chunk, SHORT_SEQ=ss,
        num_warps=4, num_stages=1,
    )
    qsa_select_sort_out_kernel[(rows,)](
        ws["cand"], ws["cnt"], vis, pos_t, block_indices,
        vis.stride(0), block_indices.stride(0), stride_pos,
        CAP=cap, TOPK=block_topk, SHORT_SEQ=ss,
        num_warps=DEFAULT_SORT_WARPS, num_stages=1,
    )


def expand_qsa_block_indices_musa(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
    *,
    short_seq: int = 0,
) -> None:
    """MUSA expand matching vLLM/J1 packed [M, output_width+1] contract.

    With ``short_seq > 0``, rows with query_position < short_seq write the
    dense causal fill [0..count-1] (J1 GPU-dynamic short path) and return.
    """
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    qsa_expand_block_indices_kernel[grid](
        block_indices, query_positions, visible_blocks, out,
        block_indices.stride(0), block_indices.stride(1),
        query_positions.stride(0),
        out.stride(0), out.stride(1),
        BLOCK_TOPK=block_topk, COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block, SHORT_SEQ=int(short_seq),
        num_warps=4, num_stages=1,
    )


__all__ = [
    "qsa_select_blocks_fast",
    "get_workspace",
    "workspace_bytes",
    "expand_qsa_block_indices_musa",
]
