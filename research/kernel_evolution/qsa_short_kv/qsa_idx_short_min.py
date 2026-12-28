# SPDX-License-Identifier: Apache-2.0
"""Short-context QSA indexer minimal path (MUSA, unfused prepare).

When QSA short-KV shared-KV attention handles a short-context uniform decode batch
(max context <= 2048), the indexer query-side work (q norm, q RoPE, sparse
scoring/topk) is not consumed by attention.  This module replaces the unfused
QSAIndexer.forward body with a single Triton kernel that:

  1. stores raw_keys into raw_key_cache at raw_metadata.slot_mapping,
  2. pools completed compression groups and writes the RMSNormed + RoPE'd
     compressed keys into compressed_key_cache at compressed_metadata.slot_mapping
     (bit-faithful to qsa_compress_groups_with_ratio + k_layernorm + rope +
      qsa_store_cache_rows, so future >2048 sparse fallback and 32K TTFT see
     exactly the same side-cache contents),
  3. fills topk_indices_buffer with the dense causal indices [0..pos] (same
     layout as patch_qsa_fast's short-context fast fill), keeping the buffer
     valid if an original-QSA short-context fallback occurs.

Skipped work: projected_q GemmaRMSNorm, projected_q RoPE, full sparse
scoring/decode-select/topk/expand.  Guarded and env-gated
(QWEN4_QSA_IDX_SHORT_MIN=1); falls back to the previous QSAIndexer.forward for
prefill, long context (>2048 via patch_qsa_fast._guard_get), non-uniform or
unsupported q shapes, fused prepare, mrope/rope-position-cache layers, fp8 or
unsupported layouts, and unwarmed graph capture.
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
    tl = None
    triton = None

logger = logging.getLogger("qwen4_moe_plugin.qsa_idx_short_min")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_INSTALLED = False
_FAILED = False
_KERNEL_READY = False
_MAX_SHORT_SEQ = 2048

if HAS_TRITON and tl is not None and triton is not None:

    @triton.jit(
        do_not_specialize=[
            "num_rows", "raw_page_size", "comp_page_size",
            "num_raw_blocks", "num_comp_blocks",
            "stride_raw_keys_row", "stride_raw_block", "stride_raw_token",
            "stride_comp_block", "stride_comp_token", "stride_raw_bt_req",
            "stride_pos", "stride_t2r", "stride_qsl",
            "stride_raw_slot", "stride_comp_slot", "stride_cos_row",
            "stride_out_row",
        ]
    )
    def _qsa_idx_short_min_kernel(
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
        out_ptr,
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
        stride_out_row,
        raw_page_size,
        comp_page_size,
        num_raw_blocks,
        num_comp_blocks,
        eps,
        num_rows,
        OUT_WIDTH: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROTARY_HALF: tl.constexpr,
        COL_BLOCK: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        row_i64 = row.to(tl.int64)
        r32 = tl.arange(0, 32)
        # 4x32 view of the 128-dim indexer key / layernorm vector.
        sidx = tl.arange(0, 4)
        offs = sidx[:, None] * 32 + r32[None, :]

        pos_i64 = tl.load(logical_pos_ptr + row_i64 * stride_pos)
        pos = pos_i64.to(tl.int32)

        # ---- dense causal topk selection fill (OUT_WIDTH columns + count) ----
        count = tl.minimum(tl.maximum(pos + 1, 0), OUT_WIDTH).to(tl.int32)
        fill_base = out_ptr + row_i64 * stride_out_row
        for chunk in tl.static_range(0, (OUT_WIDTH + COL_BLOCK - 1) // COL_BLOCK):
            cols = chunk * COL_BLOCK + tl.arange(0, COL_BLOCK)
            vals = tl.where(cols < count, cols, -1).to(tl.int32)
            tl.store(fill_base + cols, vals, mask=cols < OUT_WIDTH)
        tl.store(fill_base + OUT_WIDTH, count)

        # ---- raw key ring store ----
        raw_slot = tl.load(raw_slot_ptr + row_i64 * stride_raw_slot)
        if raw_slot >= 0:
            raw_slot_ok = raw_slot < num_raw_blocks * raw_page_size
            if raw_slot_ok:
                rblk = raw_slot // raw_page_size
                rtok = raw_slot - rblk * raw_page_size
                raw_dst = raw_cache_ptr + rblk.to(tl.int64) * stride_raw_block + rtok.to(tl.int64) * stride_raw_token
                raw_src = raw_keys_ptr + row_i64 * stride_raw_keys_row
                vals_raw = tl.load(raw_src + offs)
                tl.store(raw_dst + offs, vals_raw)

        # ---- compressed group key update ----
        comp_slot = tl.load(comp_slot_ptr + row_i64 * stride_comp_slot)
        if comp_slot >= 0:
            if comp_slot < num_comp_blocks * comp_page_size:
                request = tl.load(token_to_req_ptr + row_i64 * stride_t2r)
                q_start = tl.load(
                    query_start_loc_ptr + request.to(tl.int64) * stride_qsl
                ).to(tl.int32)
                query_end = tl.load(
                    query_start_loc_ptr + (request + 1).to(tl.int64) * stride_qsl
                ).to(tl.int32)
                chunk_start = pos - (row - q_start)
                raw_bt = tl.load(
                    raw_bt_ptr + request.to(tl.int64) * stride_raw_bt_req
                )
                raw_bt_ok = (raw_bt >= 0) & (raw_bt < num_raw_blocks)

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
                        mask=use_raw & raw_row_ok,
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
                    acc += tl.where(use_raw, raw_vals.to(tl.float32), cache_vals.to(tl.float32))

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
                    tl.where(
                        sidx[:, None] == 1,
                        o1[None, :],
                        y2,
                    ),
                )
                cblk = comp_slot // comp_page_size
                ctok = comp_slot - cblk * comp_page_size
                dst_comp = (
                    comp_cache_ptr
                    + cblk.to(tl.int64) * stride_comp_block
                    + ctok.to(tl.int64) * stride_comp_token
                )
                tl.store(dst_comp + offs, final)

else:
    _qsa_idx_short_min_kernel = None


def _env_enabled() -> bool:
    return (
        os.environ.get("QWEN4_QSA_SHORT_FAST", "").strip().lower()
        in ("1", "true", "yes", "on")
        and os.environ.get("QWEN4_QSA_IDX_SHORT_MIN", "").strip().lower()
        in ("1", "true", "yes", "on")
    )


def _is_capturing() -> bool:
    try:
        return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        try:
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False


def _guard_get() -> int | None:
    try:
        from qwen4_moe_plugin_impl import patch_qsa_fast as _qf
        return _qf._guard_get()
    except Exception:
        return None


def short_min_eligible(indexer, attn, raw_meta, comp_meta, projected_qk, out):
    """Cheap metadata/layout guard for the minimal cache-only indexer path."""
    if _FAILED or _qsa_idx_short_min_kernel is None or not HAS_TRITON:
        return None
    try:
        if getattr(attn, "use_fused_qsa_prepare", False):
            return None
        if getattr(indexer, "skip_topk", False):
            return None
        if getattr(indexer, "index_head_dim", 0) != 128:
            return None
        if getattr(indexer, "index_kv_heads", 0) != 1:
            return None
        if getattr(indexer, "compress_ratio", 0) != 4:
            return None
        if getattr(indexer, "token_topk", 0) % 4 != 0:
            return None
        if getattr(indexer, "indexer_dtype", torch.bfloat16) != torch.bfloat16:
            return None
        if not isinstance(projected_qk, torch.Tensor) or projected_qk.dtype != torch.bfloat16:
            return None
        if projected_qk.ndim != 2 or projected_qk.stride(1) != 1:
            return None
        if not isinstance(out, torch.Tensor) or out.dtype != torch.int32:
            return None
        out_width = int(indexer.token_topk) + int(indexer.compress_ratio) - 1
        if out.ndim != 2 or out.shape[0] < projected_qk.shape[0]:
            return None
        if out.shape[1] != out_width + 1 or out.stride(1) != 1:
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
        ):
            return None
        if cos_sin_cache.device != projected_qk.device:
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
                or cache.shape[3] != 128
                or cache.stride(3) != 1
                or cache.device != projected_qk.device
            ):
                return None
        raw_page = int(raw_cache.shape[1])
        comp_page = int(comp_cache.shape[1])
        if raw_page < 4 or comp_page < 1:
            return None

        knorm = getattr(indexer, "k_layernorm", None)
        if knorm is None:
            return None
        k_weight = getattr(knorm, "weight", None)
        if not isinstance(k_weight, torch.Tensor):
            return None
        if (
            k_weight.dtype not in (torch.bfloat16, torch.float32)
            or k_weight.numel() != 128
            or k_weight.stride(0) != 1
            or k_weight.device != projected_qk.device
        ):
            return None

        if raw_meta is None or comp_meta is None:
            return None
        M = int(raw_meta.num_actual_tokens)
        if M <= 0 or M != int(comp_meta.num_actual_tokens):
            return None
        if M != projected_qk.shape[0] or M > out.shape[0]:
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

        capturing = _is_capturing()
        guard_len = _guard_get()
        if guard_len is None:
            # During graph capture the host-side guard is unset for dummy runs;
            # eager steps require the live short-context bound.
            if not capturing:
                return None
        elif int(guard_len) > _MAX_SHORT_SEQ:
            return None

        logical_positions = raw_meta.logical_positions
        token_to_req = raw_meta.token_to_req
        query_start_loc = raw_meta.query_start_loc
        if not all(isinstance(x, torch.Tensor) for x in (logical_positions, token_to_req, query_start_loc)):
            return None
        if logical_positions.numel() < M or logical_positions.stride(0) != 1:
            return None
        if token_to_req.numel() < M or token_to_req.stride(0) != 1:
            return None
        if query_start_loc.numel() < num_reqs + 1 or query_start_loc.stride(0) != 1:
            return None
        if logical_positions.device != projected_qk.device or token_to_req.device != projected_qk.device or query_start_loc.device != projected_qk.device:
            return None

        raw_slot = raw_meta.slot_mapping
        comp_slot = comp_meta.slot_mapping
        if not isinstance(raw_slot, torch.Tensor) or not isinstance(comp_slot, torch.Tensor):
            return None
        if raw_slot.numel() < M or raw_slot.stride(0) != 1 or comp_slot.numel() < M or comp_slot.stride(0) != 1:
            return None
        if raw_slot.device != projected_qk.device or comp_slot.device != projected_qk.device:
            return None

        raw_bt = raw_meta.block_table
        if not isinstance(raw_bt, torch.Tensor) or raw_bt.ndim != 2 or raw_bt.dtype != torch.int32:
            return None
        if raw_bt.shape[0] < num_reqs or raw_bt.stride(1) != 1 or raw_bt.device != projected_qk.device:
            return None
        # Ensure the kernel is compiled/warmed before graph capture.
        if capturing and not _KERNEL_READY:
            return None

        raw_keys = projected_qk.split(
            (int(indexer.index_n_heads) * int(indexer.index_head_dim), 128), dim=-1
        )[1]
        if raw_keys.stride(1) != 1:
            return None
        return dict(
            raw_keys=raw_keys, raw_cache=raw_cache, comp_cache=comp_cache,
            raw_slot=raw_slot, comp_slot=comp_slot,
            logical_positions=logical_positions, token_to_req=token_to_req,
            query_start_loc=query_start_loc, raw_bt=raw_bt,
            cos_sin_cache=cos_sin_cache, k_weight=k_weight,
            eps=float(getattr(knorm, "variance_epsilon", 1e-6)),
            out=out, M=M, out_width=out_width,
            raw_page=raw_page, comp_page=comp_page,
        )
    except Exception:
        return None


def launch_short_min(args, num_warps=1) -> None:
    global _KERNEL_READY
    raw_keys = args["raw_keys"]
    raw_cache = args["raw_cache"]
    comp_cache = args["comp_cache"]
    out = args["out"]
    M = int(args["M"])
    out_width = int(args["out_width"])
    grid = (M,)
    _qsa_idx_short_min_kernel[grid](
        raw_keys,
        raw_cache,
        comp_cache,
        args["raw_slot"],
        args["comp_slot"],
        args["logical_positions"],
        args["token_to_req"],
        args["query_start_loc"],
        args["raw_bt"],
        args["cos_sin_cache"],
        args["k_weight"],
        out,
        raw_keys.stride(0),
        raw_cache.stride(0),
        raw_cache.stride(1),
        comp_cache.stride(0),
        comp_cache.stride(1),
        args["raw_bt"].stride(0),
        args["logical_positions"].stride(0),
        args["token_to_req"].stride(0),
        args["query_start_loc"].stride(0),
        args["raw_slot"].stride(0),
        args["comp_slot"].stride(0),
        args["cos_sin_cache"].stride(0),
        out.stride(0),
        args["raw_page"],
        args["comp_page"],
        raw_cache.shape[0],
        comp_cache.shape[0],
        args["eps"],
        M,
        OUT_WIDTH=out_width,
        COMPRESS_RATIO=4,
        HEAD_DIM=128,
        ROTARY_HALF=32,
        COL_BLOCK=256,
        num_warps=num_warps,
        num_stages=1,
    )
    _KERNEL_READY = True


def warmup_indexer_short_min(device="musa:0") -> None:
    """Compile the minimal indexer kernel outside MUSA graph capture."""
    if _qsa_idx_short_min_kernel is None or not HAS_TRITON:
        return
    dev = torch.device(device)
    raw_keys_full = torch.zeros((1, 640), dtype=torch.bfloat16, device=dev)
    raw_keys = raw_keys_full[:, 512:]
    raw_storage = torch.zeros((1, 8, 1, 128), dtype=torch.bfloat16, device=dev)
    comp_storage = torch.zeros((1, 136, 1, 128), dtype=torch.bfloat16, device=dev)
    raw_cache = raw_storage
    comp_cache = comp_storage
    raw_slot = torch.full((1,), -1, dtype=torch.int64, device=dev)
    comp_slot = torch.full((1,), -1, dtype=torch.int64, device=dev)
    logical_pos = torch.zeros((1,), dtype=torch.int64, device=dev)
    token_to_req = torch.zeros((1,), dtype=torch.int32, device=dev)
    qsl = torch.zeros((2,), dtype=torch.int32, device=dev)
    raw_bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    cos_cache = torch.zeros((40960, 64), dtype=torch.bfloat16, device=dev)
    k_weight = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    out = torch.empty((1, 2052), dtype=torch.int32, device=dev)
    args = dict(
        raw_keys=raw_keys, raw_cache=raw_cache, comp_cache=comp_cache,
        raw_slot=raw_slot, comp_slot=comp_slot, logical_positions=logical_pos,
        token_to_req=token_to_req, query_start_loc=qsl, raw_bt=raw_bt,
        cos_sin_cache=cos_cache, k_weight=k_weight, eps=1e-6, out=out,
        M=1, out_width=2051, raw_page=8, comp_page=136,
    )
    launch_short_min(args)
    torch.musa.synchronize()


def _wrap_forward(orig):
    def forward(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        attn,
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
    ):
        global _FAILED
        if not _env_enabled():
            return orig(self, projected_qk, positions, out=out, attn=attn, qkv=qkv, slot_mapping=slot_mapping)
        if not _KERNEL_READY and not _is_capturing():
            try:
                warmup_indexer_short_min(device=str(projected_qk.device))
            except Exception:
                logger.exception("qwen4 qsa indexer short-min warmup failed")
        md = self._metadata()
        if md is None:
            return orig(self, projected_qk, positions, out=out, attn=attn, qkv=qkv, slot_mapping=slot_mapping)
        raw_meta, comp_meta = md
        args = short_min_eligible(self, attn, raw_meta, comp_meta, projected_qk, out)
        if args is None:
            return orig(self, projected_qk, positions, out=out, attn=attn, qkv=qkv, slot_mapping=slot_mapping)
        try:
            launch_short_min(args)
            return out, None
        except Exception:
            if _is_capturing():
                raise
            _FAILED = True
            logger.exception(
                "qwen4 qsa indexer short-min failed; falling back to original indexer"
            )
            return orig(self, projected_qk, positions, out=out, attn=attn, qkv=qkv, slot_mapping=slot_mapping)
    forward._qwen4_qsa_idx_short_min = True
    return forward


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True
    if _qsa_idx_short_min_kernel is None or not HAS_TRITON:
        logger.warning("qwen4 qsa indexer short-min: Triton kernel unavailable")
        return False
    if not _env_enabled():
        logger.info("qwen4 qsa indexer short-min skipped (set QWEN4_QSA_IDX_SHORT_MIN=1)")
        return False
    try:
        from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    except Exception:
        logger.exception("qwen4 qsa indexer short-min: cannot import QSAIndexer")
        return False
    current = QSAIndexer.forward
    if getattr(current, "_qwen4_qsa_idx_short_min", False):
        _INSTALLED = True
        return True
    QSAIndexer.forward = _wrap_forward(current)
    _INSTALLED = True
    logger.info("qwen4 qsa indexer short-min patch installed")
    return True


__all__ = [
    "install", "warmup_indexer_short_min", "short_min_eligible",
    "launch_short_min",
]
