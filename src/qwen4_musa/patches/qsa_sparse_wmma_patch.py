"""Outer QSA forward wrapper dispatching uniform decode to native WMMA.

Installed after Triton sparse QSA (which remains the fallback for prefill, mixed batches,
q_len>4, unexpected layouts, or any AA guard failure).  All metadata checks are
host-static shape/dtype checks; seq_lens is passed as a device tensor so the
dense<=2048 / sparse>2048 branch stays 100% inside the MUSA graph.
"""
from __future__ import annotations

import logging
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_AA_DIR = ""
if False:
    pass
try:
    from . import qsa_sparse_wmma as _aa
except Exception:
    _aa = None

logger = logging.getLogger("qwen4_musa.qsa_sparse_wmma")
_INSTALLED = False
_ORIG_FORWARD = None
_FAILED = False
_PACKED_WIDTH = 2052
_DBG_ONCE = False
_AA_ACTIVE_LOGGED = False


def _env_on(name="QWEN4_QSA_SPARSE_WMMA"):
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _is_capturing():
    try:
        return bool(torch.musa.is_current_stream_capturing())
    except Exception:
        try:
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False


def _get_side_metadata(layer):
    try:
        from vllm.forward_context import get_forward_context
        md = get_forward_context().attn_metadata
    except Exception:
        return None
    if isinstance(md, list):
        md = md[0]
    if not isinstance(md, dict):
        return None
    indexer = getattr(layer, "indexer", None)
    comp = getattr(indexer, "compressed_key_cache", None)
    prefix = getattr(comp, "prefix", None)
    if prefix is None:
        return None
    return md.get(prefix)


def _try_aa(self, layer, query, key, value, kv_cache, attn_metadata, output,
            token_to_req, use_prefill_config, output_gate, output_scale,
            output_block_scale):
    global _FAILED
    if _FAILED or _aa is None:
        return None
    if output_scale is not None or output_block_scale is not None:
        return None
    if (getattr(self, "alibi_slopes", None) is not None
            or getattr(self, "sinks", None) is not None
            or getattr(self, "sliding_window", (-1, -1)) != (-1, -1)
            or getattr(self, "dcp_world_size", 1) != 1):
        return None
    if getattr(self, "head_size", None) != 256 or getattr(self, "num_kv_heads", 1) != 1:
        return None
    if not isinstance(query, torch.Tensor) or query.dtype != torch.bfloat16:
        return None
    if query.ndim != 3 or query.shape[1] != 4 or query.shape[2] != 256 or query.stride(2) != 1:
        return None
    num_tokens = int(attn_metadata.num_actual_tokens)
    if num_tokens <= 0 or query.shape[0] < num_tokens:
        return None
    q_slice = query[:num_tokens]
    if not isinstance(output, torch.Tensor) or output.dtype != torch.bfloat16:
        return None
    if output.shape[0] < num_tokens or output.shape[1:] != q_slice.shape[1:] or output.stride(2) != 1:
        return None
    out_slice = output[:num_tokens]
    if not isinstance(output_gate, torch.Tensor) or output_gate.numel() < q_slice.numel() or not output_gate.is_contiguous():
        return None
    gate_view = output_gate[:num_tokens].view_as(q_slice)

    topk_buffer = getattr(layer, "topk_indices_buffer", None)
    if not isinstance(topk_buffer, torch.Tensor) or topk_buffer.dtype != torch.int32:
        return None
    if topk_buffer.ndim != 2 or topk_buffer.shape[0] < num_tokens or topk_buffer.shape[1] != _PACKED_WIDTH or topk_buffer.stride(1) != 1:
        return None
    if topk_buffer.device != q_slice.device:
        return None
    indices = topk_buffer[:num_tokens]

    block_table = attn_metadata.block_table
    if not isinstance(block_table, torch.Tensor) or block_table.dtype != torch.int32 or block_table.ndim != 2:
        return None
    if block_table.stride(1) != 1 or block_table.device != q_slice.device:
        return None
    if not isinstance(token_to_req, torch.Tensor) or token_to_req.dtype != torch.int32 or token_to_req.ndim != 1:
        return None
    if token_to_req.numel() < num_tokens or token_to_req.stride(0) != 1 or token_to_req.device != q_slice.device:
        return None
    t2r = token_to_req[:num_tokens]

    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4 or kv_cache.device != q_slice.device:
        return None
    try:
        key_cache, value_cache = kv_cache.transpose(1, 2).split(256, dim=-1)
    except Exception:
        return None
    if (key_cache.shape != value_cache.shape or key_cache.ndim != 4
            or key_cache.shape[2] != 1 or key_cache.shape[3] != 256 or key_cache.stride(3) != 1):
        return None
    page_size = int(key_cache.shape[1])
    if page_size < 16 or page_size % 16:
        return None
    if key_cache.dtype == torch.bfloat16:
        if value_cache.dtype != torch.bfloat16:
            return None
        k_scale = v_scale = 1.0
    elif key_cache.dtype in (torch.uint8, torch.float8_e4m3fn):
        if value_cache.dtype != key_cache.dtype:
            return None
        try:
            k_scale = float(layer._k_scale_float)
            v_scale = float(layer._v_scale_float)
        except Exception:
            return None
        if key_cache.dtype == torch.float8_e4m3fn:
            key_cache = key_cache.view(torch.uint8)
            value_cache = value_cache.view(torch.uint8)
    else:
        return None

    if use_prefill_config:
        return None
    side = _get_side_metadata(layer)
    if side is None:
        return None
    try:
        if (int(side.num_actual_tokens) != num_tokens
                or int(side.num_prefills) != 0
                or int(side.num_decode_tokens) != num_tokens):
            return None
        q_len = int(side.decode_query_len)
        if q_len not in (1, 2, 3, 4) or num_tokens % q_len:
            return None
        num_reqs = num_tokens // q_len
        if int(side.num_decodes) != num_reqs:
            return None
    except Exception:
        return None
    global _DBG_ONCE
    if not _DBG_ONCE:
        _DBG_ONCE = True
        try:
            logger.warning(
                "QSA WMMA guard probe: M=%d q_len=%d num_reqs=%d bt=%s topk=%s seq_lens=%s stride=%s dev=%s",
                num_tokens, q_len, num_reqs, tuple(block_table.shape),
                tuple(topk_buffer.shape),
                (tuple(seq_lens.shape), str(seq_lens.dtype), int(seq_lens.numel())) if isinstance(seq_lens, torch.Tensor) else None,
                (seq_lens.stride(0) if isinstance(seq_lens, torch.Tensor) else None),
                str(q_slice.device),
            )
        except Exception:
            pass
    if block_table.shape[0] < num_reqs or block_table.shape[1] < 1:
        return None
    bt = block_table[:num_reqs]
    seq_lens = getattr(side, "seq_lens", None)
    if isinstance(seq_lens, torch.Tensor):
        if seq_lens.dtype != torch.int32 or seq_lens.ndim != 1 or seq_lens.device != q_slice.device:
            return None
        if seq_lens.numel() < num_reqs:
            return None
        seq_slice = seq_lens[:num_reqs]
        if seq_slice.stride(0) != 1:
            return None
    else:
        seq_slice = None
    if _is_capturing() and not _aa._WARMED_KEYS:
        raise RuntimeError("QSA WMMA kernel was not warmed before MUSA graph capture")
    _aa.qsa_sparse_wmma_attention(
        q_slice, key_cache, value_cache, indices, bt, t2r,
        gate_view, out_slice,
        seq_lens=seq_slice, query_start_loc=None, q_len=q_len,
        num_splits=None, k_scale=k_scale, v_scale=v_scale,
    )
    global _AA_ACTIVE_LOGGED
    if not _AA_ACTIVE_LOGGED:
        _AA_ACTIVE_LOGGED = True
        logger.warning("QSA WMMA QSA path ACTIVE (M=%d q_len=%d num_reqs=%d page=%d fp8=%s)", num_tokens, q_len, num_reqs, page_size, key_cache.dtype)
    return output


def install():
    global _INSTALLED, _ORIG_FORWARD
    if _INSTALLED:
        return True
    if not _env_on():
        return False
    if _aa is None:
        logger.exception("QSA WMMA QSA wrapper: failed to import qsa_sparse_wmma")
        return False
    try:
        try:
            from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
        except Exception:
            import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
            from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
    except Exception:
        logger.exception("QSA WMMA QSA wrapper: cannot import QSA owner")
        return False
    orig = Qwen4ExpQSAFlashAttentionImpl.forward_qsa
    if getattr(orig, "_qwen4_aa_wmma_wrapped", False):
        _INSTALLED = True
        return True

    def forward_qsa(self, layer, query, key, value, kv_cache, attn_metadata, output,
                    token_to_req, use_prefill_config, output_gate,
                    output_scale=None, output_block_scale=None):
        try:
            fast = _try_aa(self, layer, query, key, value, kv_cache, attn_metadata,
                           output, token_to_req, use_prefill_config, output_gate,
                           output_scale, output_block_scale)
            if fast is not None:
                return fast
        except Exception:
            if _is_capturing():
                raise
            logger.exception("QSA WMMA QSA guard failed; falling back to Triton sparse QSA/original")
        return orig(self, layer, query, key, value, kv_cache, attn_metadata,
                    output, token_to_req, use_prefill_config, output_gate,
                    output_scale=output_scale, output_block_scale=output_block_scale)

    forward_qsa._qwen4_aa_wmma_wrapped = True
    Qwen4ExpQSAFlashAttentionImpl.forward_qsa = forward_qsa
    _INSTALLED = True
    logger.warning("qwen4_musa: installed native WMMA+LUT sparse QSA attention")
    return True
