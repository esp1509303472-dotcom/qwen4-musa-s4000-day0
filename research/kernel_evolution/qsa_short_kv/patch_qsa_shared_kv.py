# SPDX-License-Identifier: Apache-2.0
"""Optional integration patch: route QSA short-context dense BF16 attention
through the shared-KV Split-K GQA kernel (qsa_shared_kv.py).

Install from the plugin (do NOT modify vLLM sources):

    from qwen4_moe_plugin.track_b_fast_qsa import patch_qsa_shared_kv
    patch_qsa_shared_kv.install()

or directly:

    import sys
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_b_fast_qsa")
    import patch_qsa_shared_kv
    patch_qsa_shared_kv.install()

The wrapper only intercepts Qwen4ExpQSAFlashAttentionImpl.forward_qsa when all
preconditions hold:
  * QWEN4_QSA_SHORT_FAST=1 (or QWEN4_QSA_SHARED_KV=1); QWEN4_QSA_SHARED_KV=0
    explicitly disables it.
  * BF16 KV cache ("auto"/"bfloat16"), 1 local KV head, 4 local Q heads,
    head_dim=256, page_size any multiple of 16 (544, 288, ...), no
    ALiBi/sinks/sliding-window/DCP/fused output quant.
  * Uniform decode batch only: num_prefills == 0, uniform decode_query_len in
    {1,2,3,4,5}, num_decodes * q_len == num_tokens, rows contiguous per request.
  * max_seq_len <= 2048 (dense causal equivalent of indexer_budget=2048).
  * Kernel + persistent workspace already warmed before MUSA graph capture.

Any other case (prefill, nonuniform q, q=1 or >5, fp8 KV cache, >2048 context,
unwarmed capture shape, missing metadata) calls the original forward_qsa path.
"""

from __future__ import annotations

import logging
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import qsa_shared_kv as _skv

logger = logging.getLogger("qwen4_moe_plugin.qsa_shared_kv")

_INSTALLED = False
_FAILED = False

_FAST_MAX_SEQ = 2048
_NUM_SPLITS = 8
_BLOCK_N = 32
_NUM_WARPS = 2
_NUM_STAGES = 2
_EN_WMMA = True


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _is_capturing() -> bool:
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
    except Exception:
        return None
    try:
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


def _try_fast_path(
    self,
    layer,
    query,
    key,
    value,
    kv_cache,
    attn_metadata,
    output,
    token_to_req,
    use_prefill_config,
    output_gate,
    output_scale,
    output_block_scale,
):
    global _FAILED
    if _FAILED:
        return None
    if output_scale is not None or output_block_scale is not None:
        return None
    if (
        self.alibi_slopes is not None
        or self.sinks is not None
        or self.sliding_window != (-1, -1)
        or self.dcp_world_size != 1
    ):
        return None
    if getattr(self, "kv_cache_dtype", None) not in ("auto", "bfloat16"):
        return None
    if getattr(self, "head_size", None) != 256 or getattr(self, "num_kv_heads", 1) != 1:
        return None
    if not isinstance(query, torch.Tensor) or query.dtype != torch.bfloat16:
        return None
    if query.ndim != 3 or query.shape[1] != 4 or query.shape[2] != 256:
        return None
    if query.stride(2) != 1:
        return None

    num_tokens = int(attn_metadata.num_actual_tokens)
    if num_tokens <= 0:
        return None
    if query.shape[0] < num_tokens:
        return None
    q_slice = query[:num_tokens]
    out_slice = output[:num_tokens]
    if out_slice.shape != q_slice.shape or out_slice.dtype != torch.bfloat16:
        return None
    if out_slice.stride(2) != 1:
        return None
    if not isinstance(output_gate, torch.Tensor):
        return None
    gate_raw = output_gate[:num_tokens]
    if gate_raw.numel() != q_slice.numel() or not gate_raw.is_contiguous():
        return None
    gate_view = gate_raw.view_as(q_slice)

    side = _get_side_metadata(layer)
    if side is None:
        if os.environ.get("QWEN4_QSA_SHARED_DEBUG", "0") == "1" and not getattr(_try_fast_path, "_dbg_side", False):
            _try_fast_path._dbg_side = True
            logger.warning("QSA_SKV_DEBUG side metadata is None; layer=%s", type(layer))
        return None
    if os.environ.get("QWEN4_QSA_SHARED_DEBUG", "0") == "1" and not getattr(_try_fast_path, "_dbg_side", False):
        _try_fast_path._dbg_side = True
        logger.warning(
            "QSA_SKV_DEBUG self: head_size=%s num_kv_heads=%s dcp=%s sw=%s alibi=%s sinks=%s kvdt=%s "
            "query=%s gate_contig=%s side: tokens=%s prefill=%s dec_tokens=%s qlen=%s decodes=%s maxseq=%s",
            getattr(self, "head_size", None), getattr(self, "num_kv_heads", None),
            getattr(self, "dcp_world_size", None), getattr(self, "sliding_window", None),
            getattr(self, "alibi_slopes", None), getattr(self, "sinks", None),
            getattr(self, "kv_cache_dtype", None), tuple(query.shape),
            getattr(output_gate, "is_contiguous", lambda: None)(),
            getattr(side, "num_actual_tokens", None), getattr(side, "num_prefills", None),
            getattr(side, "num_decode_tokens", None), getattr(side, "decode_query_len", None),
            getattr(side, "num_decodes", None), getattr(side, "max_seq_len", None),
        )
    try:
        if int(side.num_actual_tokens) != num_tokens:
            return None
        if int(side.num_prefills) != 0:
            return None
        if int(side.num_decode_tokens) != num_tokens:
            return None
        q_len = int(side.decode_query_len)
        if q_len not in (1, 2, 3, 4, 5):
            return None
        if num_tokens % q_len != 0:
            return None
        num_reqs = num_tokens // q_len
        if int(side.num_decodes) != num_reqs:
            return None
        max_seq_len = int(side.max_seq_len)
        try:
            from qwen4_moe_plugin_impl import patch_qsa_fast as _qf_guard
            guard_len = _qf_guard._guard_get()
        except Exception:
            guard_len = None
        if guard_len is not None and int(guard_len) > _FAST_MAX_SEQ:
            return None
        logical_positions = side.logical_positions
    except Exception:
        return None
    if not isinstance(logical_positions, torch.Tensor):
        return None
    if logical_positions.numel() < num_tokens or logical_positions.stride(0) != 1:
        return None
    if logical_positions.device != q_slice.device:
        return None

    block_table = attn_metadata.block_table
    if not isinstance(block_table, torch.Tensor):
        return None
    if block_table.dtype != torch.int32 or block_table.ndim != 2:
        return None
    if block_table.shape[0] < num_reqs or block_table.stride(1) != 1:
        return None

    key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
    if (
        key_cache.dtype != torch.bfloat16
        or value_cache.dtype != torch.bfloat16
        or key_cache.shape != value_cache.shape
        or key_cache.ndim != 4
        or key_cache.shape[2] != 1
        or key_cache.shape[3] != 256
        or key_cache.stride(3) != 1
    ):
        return None
    page_size = int(key_cache.shape[1])
    if page_size < 16 or page_size % 16:
        return None
    if key_cache.device != q_slice.device:
        return None
    _skv.set_active_page_size(page_size)

    device_str = str(q_slice.device)
    capturing = _is_capturing()
    if capturing and not _skv.is_qsa_shared_kv_ready(
        q_len, num_tokens, 4, 256, device=device_str,
        num_splits=_NUM_SPLITS, block_n=_BLOCK_N,
        num_warps=_NUM_WARPS, num_stages=_NUM_STAGES, en_wmma=_EN_WMMA,
        page_size=page_size,
    ):
        # Shape was not warmed on the normal stream; do not JIT/allocate inside capture.
        return None

    try:
        _skv.qsa_shared_kv_attention(
            q_slice,
            key_cache,
            value_cache,
            block_table,
            logical_positions[:num_tokens],
            gate_view,
            out_slice,
            q_len=q_len,
            num_splits=_NUM_SPLITS,
            block_n=_BLOCK_N,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            en_wmma=_EN_WMMA,
        )
        return output
    except Exception:
        if capturing:
            raise
        _FAILED = True
        logger.exception(
            "qwen4 qsa shared-kv forward failed; falling back to original QSA"
        )
        return None


def install() -> bool:
    """Install the wrapper on Qwen4ExpQSAFlashAttentionImpl.forward_qsa."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("QWEN4_QSA_SHARED_KV", "").strip().lower() in ("0", "false", "no", "off"):
        logger.info("qwen4 qsa shared-kv patch disabled by QWEN4_QSA_SHARED_KV=0")
        return False
    if not (
        _env_flag("QWEN4_QSA_SHORT_FAST") or _env_flag("QWEN4_QSA_SHARED_KV")
    ):
        logger.info(
            "qwen4 qsa shared-kv patch skipped: set QWEN4_QSA_SHORT_FAST=1 or "
            "QWEN4_QSA_SHARED_KV=1"
        )
        return False
    try:
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
    except Exception:
        logger.exception("qwen4 qsa shared-kv patch: cannot import QSA owner")
        return False

    orig = Qwen4ExpQSAFlashAttentionImpl.forward_qsa
    if getattr(orig, "_qwen4_qsa_shared_kv_wrapped", False):
        _INSTALLED = True
        return True

    def forward_qsa(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        token_to_req,
        use_prefill_config,
        output_gate,
        output_scale=None,
        output_block_scale=None,
    ):
        try:
            fast = _try_fast_path(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                token_to_req,
                use_prefill_config,
                output_gate,
                output_scale,
                output_block_scale,
            )
            if fast is not None:
                return fast
        except Exception:
            if _is_capturing():
                raise
            logger.exception(
                "qwen4 qsa shared-kv guard failed; falling back to original QSA"
            )
        return orig(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            token_to_req,
            use_prefill_config,
            output_gate,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    forward_qsa._qwen4_qsa_shared_kv_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpQSAFlashAttentionImpl.forward_qsa = forward_qsa
    _INSTALLED = True
    logger.warning(
        "qwen4_moe_plugin: QSA short-KV QSA shared-kv patch installed (max_seq=%d, splits=%d, bn=%d, warps=%d)",
        _FAST_MAX_SEQ, _NUM_SPLITS, _BLOCK_N, _NUM_WARPS,
    )
    return True


def _resolve_warm_page_sizes(page_size=None, page_sizes=None) -> list[int]:
    if page_sizes is not None:
        vals = [int(x) for x in page_sizes]
        return sorted({x for x in vals if x >= 16 and x % 16 == 0}) or [544]
    if page_size is not None:
        return [int(page_size)]
    active = _skv.get_active_page_size()
    if active is not None:
        return [int(active)]
    try:
        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
        if cfg is not None:
            bs = int(cfg.cache_config.block_size)
            if bs >= 16 and bs % 16 == 0:
                return [bs]
    except Exception:
        pass
    return [544, 288]


def warmup_shapes(
    shapes=(
        (1, 1, 1), (1, 64, 64),
        (3, 3, 1), (3, 192, 64),
        (4, 4, 1), (4, 256, 64),
    ),
    device="musa:0",
    page_size=None,
    page_sizes=None,
) -> None:
    """Warm q_len/num_rows shapes before graph capture.

    shapes entries are (q_len, num_rows, num_reqs) and num_rows must equal
    q_len * num_reqs. page_size may be passed explicitly (e.g. 288 or 544);
    otherwise the active page size, resolved vLLM attention block size, or
    both 544/288 are warmed. Called by plugin init/warmup after the MUSA
    device exists.
    """
    ps_list = _resolve_warm_page_sizes(page_size=page_size, page_sizes=page_sizes)
    for ps in ps_list:
        for q_len, num_rows, _ in shapes:
            _skv.warmup_qsa_shared_kv(
                q_len, num_rows, 4, 256, device=device,
                num_splits=_NUM_SPLITS, block_n=_BLOCK_N,
                num_warps=_NUM_WARPS, num_stages=_NUM_STAGES, en_wmma=_EN_WMMA,
                page_size=ps,
            )


__all__ = ["install", "warmup_shapes"]
