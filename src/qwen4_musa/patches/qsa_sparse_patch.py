# SPDX-License-Identifier: Apache-2.0
"""Triton sparse QSA: env-gated QSA long-context sparse attention integration (MUSA).

Enable with:
    QWEN4_QSA_SPARSE_KV=1
Optional tuning:
    QWEN4_J2_TUNE="32:2:2:1"   # block_n:num_splits:num_warps:num_stages for packed splitD

Install via ``qwen4_musa.register()`` (does NOT edit vLLM sources):

    import sys
    pass
    import patch_qsa_sparse
    patch_qsa_sparse.install()
    patch_qsa_sparse.warmup_shapes(
        device="musa:0",
        decode_shapes=((1, 64), (3, 192), (4, 256), (5, 320)),  # (q_len, num_rows)
        page_sizes=(544, 288, 576),
        is_fp8=False,
    )

Expected interface / metadata (all device tensors, no host sync):
  * layer.topk_indices_buffer: int32 [max_tokens, 2052] (TOPK=2051 selection
    columns + trailing per-row valid count). Token indices are request-relative
    logical KV positions, produced by the QSA indexer expand kernel. For packed
    splitD (uniform decode q=2..4) each group of 4 columns is one compressed
    block (4 consecutive tokens); the trailing partial open-group tail is
    supported. The per-row fallback reads arbitrary token lists column-order.
  * layer.indexer.<raw_key_cache>.prefix metadata in forward context:
    side.num_actual_tokens / num_prefills / num_decode_tokens / decode_query_len
    / num_decodes are only used as static host metadata to pick packed vs
    per-row packing (no host max_seq/seq_len branch and no tensor host read).
  * token_to_req: int32 [num_tokens] request index per query row (rows
    request-major for uniform decode; arbitrary for prefill/mixed).
  * attn_metadata.block_table: int32 [num_reqs, max_pages] stable request block
    table; page_size is dynamic (any multiple of 16: 544, 288, 576, ...).
  * kv_cache: [blocks, 1, page_size, 512] BF16, or uint8/float8_e4m3fn for FP8.
    Forward splits K/V as kv_cache.transpose(1,2).split(256, -1).
  * query: BF16 [num_tokens, 4, 256]; output_gate contiguous matching query;
    output BF16 [num_tokens, 4, 256]; output writes all rows/heads.
  * FP8 requires layer._k_scale_float / _v_scale_float (host floats); decode is
    bitwise e4m3fn -> bf16 (no native fp8 Triton casts on mp_22).

Guards are static shape/dtype/metadata only; they NEVER read max_seq/seq_len
or any tensor value on the host, never allocate/copy during capture, and all
loop bounds (valid counts, union counts) are device values so MUSA graph
capture/replay with changing sparse indices/lengths is safe. If capture is
requested for an unwarmed shape, the wrapper raises (warm via warmup_shapes).
"""
from __future__ import annotations

import logging
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from . import qsa_sparse_kv as _row
from . import qsa_packed_kv as _pk
from . import qsa_splitd as _splitd

logger = logging.getLogger("qwen4_musa.qsa_sparse_kv")

_INSTALLED = False
_FAILED = False
_PACKED_WIDTH = 2052
_PACKED_TOPK = 2051
_WARMED_SHAPES: set[tuple] = set()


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


def _packed_config() -> tuple[int, int, int, int]:
    # best measured default for mp22: bn32, splits2, warps2, stages1
    bn, splits, warps, stages = 32, 2, 2, 1
    tune = os.environ.get("QWEN4_J2_TUNE", "").strip()
    if tune:
        parts = tune.replace("x", ":").split(":")
        try:
            if len(parts) == 4:
                bn, splits, warps, stages = (int(x) for x in parts)
        except Exception:
            pass
    return bn, splits, warps, stages


def _per_row_config(num_tokens: int) -> tuple[int, int, int, int]:
    # (splits, block_n, warps, stages): prefill/large M uses splits=1.
    if num_tokens >= 256:
        return 1, 32, 2, 1
    if num_tokens <= 64:
        return 8, 32, 2, 1
    return 2, 32, 2, 1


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
        getattr(self, "alibi_slopes", None) is not None
        or getattr(self, "sinks", None) is not None
        or getattr(self, "sliding_window", (-1, -1)) != (-1, -1)
        or getattr(self, "dcp_world_size", 1) != 1
    ):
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
    if num_tokens <= 0 or query.shape[0] < num_tokens:
        return None
    q_slice = query[:num_tokens]
    if not isinstance(output, torch.Tensor) or output.dtype != torch.bfloat16:
        return None
    if output.shape[0] < num_tokens or output.stride(2) != 1:
        return None
    out_slice = output[:num_tokens]
    if out_slice.shape != q_slice.shape:
        return None
    if not isinstance(output_gate, torch.Tensor):
        return None
    gate_raw = output_gate[:num_tokens]
    if gate_raw.numel() != q_slice.numel() or not gate_raw.is_contiguous():
        return None
    gate_view = gate_raw.view_as(q_slice)

    topk_buffer = getattr(layer, "topk_indices_buffer", None)
    if not isinstance(topk_buffer, torch.Tensor):
        return None
    if topk_buffer.dtype != torch.int32 or topk_buffer.ndim != 2:
        return None
    if topk_buffer.shape[0] < num_tokens or topk_buffer.stride(1) != 1:
        return None
    if topk_buffer.shape[1] < 2 or topk_buffer.device != q_slice.device:
        return None
    indices = topk_buffer[:num_tokens]

    block_table = attn_metadata.block_table
    if not isinstance(block_table, torch.Tensor):
        return None
    if block_table.dtype != torch.int32 or block_table.ndim != 2:
        return None
    if block_table.shape[0] < 1 or block_table.shape[1] < 1 or block_table.stride(1) != 1:
        return None
    if block_table.device != q_slice.device:
        return None
    if not isinstance(token_to_req, torch.Tensor):
        return None
    if token_to_req.dtype != torch.int32 or token_to_req.ndim != 1:
        return None
    if token_to_req.numel() < num_tokens or token_to_req.stride(0) != 1:
        return None
    if token_to_req.device != q_slice.device:
        return None
    t2r = token_to_req[:num_tokens]

    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4:
        return None
    if kv_cache.device != q_slice.device:
        return None
    try:
        key_cache, value_cache = kv_cache.transpose(1, 2).split(256, dim=-1)
    except Exception:
        return None
    if (
        key_cache.shape != value_cache.shape
        or key_cache.ndim != 4
        or key_cache.shape[2] != 1
        or key_cache.shape[3] != 256
        or key_cache.stride(3) != 1
    ):
        return None
    page_size = int(key_cache.shape[1])
    if page_size < 16 or page_size % 16:
        return None

    k_scale = v_scale = None
    if key_cache.dtype == torch.bfloat16:
        if value_cache.dtype != torch.bfloat16:
            return None
        is_fp8 = False
    elif key_cache.dtype in (torch.uint8, torch.float8_e4m3fn):
        if value_cache.dtype != key_cache.dtype:
            return None
        try:
            k_scale = float(layer._k_scale_float)
            v_scale = float(layer._v_scale_float)
        except Exception:
            return None
        is_fp8 = True
    else:
        return None
    if key_cache.dtype == torch.float8_e4m3fn:
        key_cache = key_cache.view(torch.uint8)
        value_cache = value_cache.view(torch.uint8)

    device_str = str(q_slice.device)
    capturing = _is_capturing()

    # Packed splitD path for uniform spec-decode q=2..4 (request-major rows).
    use_packed = False
    q_len = 0
    if (not use_prefill_config) and indices.shape[1] == _PACKED_WIDTH:
        side = _get_side_metadata(layer)
        if side is not None:
            try:
                if (
                    int(side.num_actual_tokens) == num_tokens
                    and int(side.num_prefills) == 0
                    and int(side.num_decode_tokens) == num_tokens
                ):
                    q_len = int(side.decode_query_len)
                    if (
                        q_len in (2, 3, 4)
                        and num_tokens % q_len == 0
                        and int(side.num_decodes) == num_tokens // q_len
                    ):
                        use_packed = True
            except Exception:
                use_packed = False

    if use_packed:
        bn, splits, warps, stages = _packed_config()
        if capturing and not _splitd.is_packed_splitd_ready(
            num_tokens, q_len, 4, 1, 256, device=device_str, num_splits=splits,
            block_n=bn, num_warps=warps, num_stages=stages, en_wmma=True,
            page_size=page_size, topk=_PACKED_TOPK, is_fp8=is_fp8,
        ):
            raise RuntimeError(
                "Triton sparse QSA kernel/workspace not warmed before MUSA graph capture"
            )
        _splitd.qsa_sparse_packed_splitd_attention(
            q_slice, key_cache, value_cache, indices, block_table, t2r,
            gate_view, out_slice, row_group=q_len, num_splits=splits,
            block_n=bn, num_warps=warps, num_stages=stages, en_wmma=True,
            k_scale=k_scale, v_scale=v_scale,
        )
        return output

    splits, bn, warps, stages = _per_row_config(num_tokens)
    if capturing and not _row.is_qsa_sparse_ready(
        num_tokens, 4, 1, 256, device=device_str, num_splits=splits,
        block_n=bn, num_warps=warps, num_stages=stages, en_wmma=True,
        page_size=page_size, is_fp8=is_fp8,
    ):
        raise RuntimeError(
            "Triton sparse QSA kernel/workspace not warmed before MUSA graph capture"
        )
    _row.qsa_sparse_attention(
        q_slice, key_cache, value_cache, indices, block_table, t2r,
        gate_view, out_slice, num_splits=splits, block_n=bn,
        num_warps=warps, num_stages=stages, en_wmma=True,
        k_scale=k_scale, v_scale=v_scale,
    )
    return output


def install() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _env_flag("QWEN4_QSA_SPARSE_KV"):
        logger.info("Triton sparse QSA QSA sparse patch skipped: set QWEN4_QSA_SPARSE_KV=1")
        return False
    try:
        try:
            from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
        except Exception:
            # Avoid circular import when qsa.py is imported before model.py.
            import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
            from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
    except Exception:
        logger.exception("Triton sparse QSA QSA sparse patch: cannot import QSA owner")
        return False
    orig = Qwen4ExpQSAFlashAttentionImpl.forward_qsa
    if getattr(orig, "_qwen4_j2_sparse_wrapped", False):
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
                self, layer, query, key, value, kv_cache, attn_metadata,
                output, token_to_req, use_prefill_config, output_gate,
                output_scale, output_block_scale,
            )
            if fast is not None:
                return fast
        except Exception:
            if _is_capturing():
                raise
            logger.exception("Triton sparse QSA QSA sparse guard failed; falling back to original")
        return orig(
            self, layer, query, key, value, kv_cache, attn_metadata, output,
            token_to_req, use_prefill_config, output_gate,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    forward_qsa._qwen4_j2_sparse_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpQSAFlashAttentionImpl.forward_qsa = forward_qsa
    _INSTALLED = True
    logger.warning(
        "qwen4_musa: Triton sparse QSA long-context sparse QSA patch installed "
        "(packed splitD q2-4 + per-row fallback, 1..68K, graph-safe)"
    )
    return True


def warmup_shapes(
    device="musa:0",
    decode_shapes=((1, 64), (3, 192), (4, 256), (5, 320)),
    page_sizes=(544, 288, 576),
    is_fp8=None,
    decode_block_n=None,
    decode_num_splits=None,
    prefill_rows=(512, 4096),
    sync=True,
):
    """Warm all kernels/workspaces for graph capture (call before capture).

    decode_shapes entries may be (q_len, num_rows) or Track-B-style
    (q_len, num_rows, num_reqs). is_fp8=None warms both BF16 and FP8 kernels
    so the hook is safe before the KV dtype is known; pass is_fp8=True/False
    to halve warmup work. prefill_rows may be () to skip prefill shapes.
    """
    bn, splits, warps, stages = _packed_config()
    if decode_block_n is not None:
        bn = int(decode_block_n)
    if decode_num_splits is not None:
        splits = int(decode_num_splits)
    ps_list = [int(ps) for ps in page_sizes if int(ps) >= 16 and int(ps) % 16 == 0]
    if not ps_list:
        ps_list = [544]
    fp8_modes = (False, True) if is_fp8 is None else (bool(is_fp8),)
    for fp8 in fp8_modes:
      for ps in ps_list:
        for entry in decode_shapes:
            if len(entry) == 2:
                q_len, num_rows = int(entry[0]), int(entry[1])
            else:
                q_len = int(entry[0])
                num_rows = int(entry[1]) if int(entry[1]) >= q_len else int(entry[1]) * q_len
            key = (str(device), q_len, num_rows, ps, fp8, bn, splits, warps, stages)
            if key in _WARMED_SHAPES:
                continue
            if q_len in (2, 3, 4) and num_rows % q_len == 0:
                _splitd.warmup_packed_splitd(
                    num_rows, q_len, 4, 1, 256, device=device,
                    num_splits=splits, block_n=bn, num_warps=warps,
                    num_stages=stages, en_wmma=True, page_size=ps,
                    topk=_PACKED_TOPK, is_fp8=fp8, sync=sync,
                )
            else:
                s, pbn, pw, pst = _per_row_config(num_rows)
                _row.warmup_qsa_sparse(
                    num_rows, 4, 1, 256, device=device, num_splits=s,
                    block_n=pbn, num_warps=pw, num_stages=pst, en_wmma=True,
                    page_size=ps, topk=_PACKED_TOPK, is_fp8=fp8, sync=sync,
                )
            _WARMED_SHAPES.add(key)
        for m in prefill_rows:
            m = int(m)
            key = (str(device), "prefill", m, ps, fp8, bn, splits, warps, stages)
            if key in _WARMED_SHAPES:
                continue
            s, pbn, pw, pst = _per_row_config(m)
            _row.warmup_qsa_sparse(
                m, 4, 1, 256, device=device, num_splits=s, block_n=pbn,
                num_warps=pw, num_stages=pst, en_wmma=True, page_size=ps,
                topk=_PACKED_TOPK, is_fp8=fp8, sync=sync,
            )
            _WARMED_SHAPES.add(key)


__all__ = ["install", "warmup_shapes"]
