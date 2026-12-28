# SPDX-License-Identifier: Apache-2.0
"""Env-gated MUSA 8-bit QSA KV hook (uint8 OCP e4m3fn bitwise path).

Usage (main plugin / launcher, WITHOUT editing shared plugin files):
    import sys
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_k_8bit_kv")
    import patch_qsa_kv8bit
    patch_qsa_kv8bit.install()   # requires QWEN4_QSA_KV8BIT=1

Environment:
  QWEN4_QSA_KV8BIT=1          enable hook (default off)
  QWEN4_QSA_KV8BIT_STORE      triton (default) | native
                              triton: our bitwise e4m3 store kernel
                              native: vLLM C++ reshape_and_cache_flash fp8 path
                                      (validated byte-exact on S4000)
  QWEN4_QSA_KV8BIT_ANY_DEVICE=1  don't restrict to MUSA (testing only)

Scope: only QSA layers whose kv_cache_dtype is fp8/fp8_e4m3 and whose bound
cache tensor is uint8. BF16/auto cache paths always delegate to the previous
implementation (so QSA short-KV fast path etc. keep working when installed before
or after this hook). Side caches (QSA raw-key ring / compressed indexer key)
are unaffected; they remain BF16 as in stock vLLM.
"""
from __future__ import annotations

import logging
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _sys
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

import qsa_kv8bit as _kv8

logger = logging.getLogger("qwen4_moe_plugin.track_k.qsa_kv8bit")

_INSTALLED = False
_ORIG_FORWARD = None
_ORIG_KV_UPDATE = None


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _is_8bit_kv(self, kv_cache: torch.Tensor) -> bool:
    if getattr(self, "kv_cache_dtype", None) not in ("fp8", "fp8_e4m3"):
        return False
    if kv_cache.dtype != torch.uint8:
        return False
    if kv_cache.device.type != "musa" and not _env_flag("QWEN4_QSA_KV8BIT_ANY_DEVICE"):
        return False
    return True


def _forward_qsa_8bit(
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
    if not _is_8bit_kv(self, kv_cache):
        return _ORIG_FORWARD(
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
    if output_scale is not None or output_block_scale is not None:
        raise NotImplementedError("QSA does not support fused output quantization")
    if self.alibi_slopes is not None or self.sinks is not None:
        raise NotImplementedError("QSA does not support ALiBi or attention sinks")
    if self.sliding_window != (-1, -1):
        raise NotImplementedError("QSA does not support sliding-window attention")
    num_tokens = attn_metadata.num_actual_tokens
    output.zero_()
    if num_tokens == 0:
        return output
    topk_buffer = getattr(layer, "topk_indices_buffer", None)
    if topk_buffer is None:
        raise RuntimeError("QSA owner did not provide its top-k buffer")
    logical_indices = topk_buffer[:num_tokens]
    token_to_req = token_to_req[:num_tokens]
    key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
    if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
        raise RuntimeError("QSA 8-bit hook received a non-uint8 cache view")
    if query.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp QSA requires BF16 Q")
    k_scale = float(getattr(layer, "_k_scale_float", 1.0))
    v_scale = float(getattr(layer, "_v_scale_float", 1.0))
    _kv8.qsa8_sparse_paged_attention(
        query[:num_tokens],
        key_cache,
        value_cache,
        logical_indices,
        attn_metadata.block_table,
        token_to_req,
        use_prefill_config,
        output[:num_tokens],
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate[:num_tokens],
    )
    return output


def _do_kv_cache_update_8bit(self, layer, key, value, kv_cache, slot_mapping):
    if not _is_8bit_kv(self, kv_cache):
        return _ORIG_KV_UPDATE(self, layer, key, value, kv_cache, slot_mapping)
    mode = os.environ.get("QWEN4_QSA_KV8BIT_STORE", "triton").strip().lower()
    if mode == "native":
        return _ORIG_KV_UPDATE(self, layer, key, value, kv_cache, slot_mapping)
    k_scale = float(getattr(layer, "_k_scale_float", 1.0))
    v_scale = float(getattr(layer, "_v_scale_float", 1.0))
    _kv8.qsa8_reshape_and_cache_unified(
        key, value, kv_cache, slot_mapping, k_scale=k_scale, v_scale=v_scale
    )


def install(force: bool = False) -> bool:
    """Patch Qwen4ExpQSAFlashAttentionImpl for MUSA fp8 uint8 KV caches."""
    global _INSTALLED, _ORIG_FORWARD, _ORIG_KV_UPDATE
    if _INSTALLED:
        return True
    if not force and not _env_flag("QWEN4_QSA_KV8BIT"):
        logger.info("track_k 8-bit QSA KV hook disabled (set QWEN4_QSA_KV8BIT=1)")
        return False
    try:
        # Import model first to avoid qwen4_exp circular-import issues.
        import vllm.models.qwen4_exp.nvidia.model as _qwen4_model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
    except Exception:
        logger.exception("track_k 8-bit QSA KV hook: cannot import QSA classes")
        return False
    if getattr(Qwen4ExpQSAFlashAttentionImpl, "_trackk_kv8bit_patched", False):
        _INSTALLED = True
        return True
    _ORIG_FORWARD = Qwen4ExpQSAFlashAttentionImpl.forward_qsa
    _ORIG_KV_UPDATE = Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update
    Qwen4ExpQSAFlashAttentionImpl.forward_qsa = _forward_qsa_8bit
    Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update = _do_kv_cache_update_8bit
    Qwen4ExpQSAFlashAttentionImpl._trackk_kv8bit_patched = True
    _INSTALLED = True
    logger.info(
        "track_k 8-bit QSA KV hook installed (store=%s)",
        os.environ.get("QWEN4_QSA_KV8BIT_STORE", "triton"),
    )
    return True


__all__ = ["install"]
