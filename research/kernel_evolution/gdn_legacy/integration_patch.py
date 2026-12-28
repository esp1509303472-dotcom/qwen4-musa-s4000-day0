"""fused GDN integration + guard snippet for Qwen4 MUSA GDN spec decode.

Recommended: full fusion (1 kernel/layer: conv1d_update + delta rule + RMSNormGated).
    import sys; sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_c_fast_gdn")
    import integration_patch
    integration_patch.install()          # call BEFORE model construction
or attach to already-built layers:
    integration_patch.install(layers)    # layers = iterable of QwenGatedDeltaNetAttention

Guard: if any shape/dtype/metadata condition is not met, the patched forward calls the
original vLLM forward_cuda unchanged (Triton/FLA fallback).

Alternative drop-in for vLLM's built-in 2-kernel fused path (Triton conv + our
delta/norm kernel), monkeypatch at runtime after model init:
    import vllm._custom_ops as ops, fast_gdn
    ops.fused_gdn_decode_post_conv_mtp = fast_gdn.fused_gdn_decode_post_conv_mtp
    for m in model.modules():
        if type(m).__name__ == "QwenGatedDeltaNetAttention":
            m.gdn_decode_kernel = "cuda"
            m.enable_fused_gdn_spec_decode = True
    # also patch QwenGatedDeltaNetAttention._can_use_fused_gdn_mtp_decode to drop the
    # hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp") check
"""
from __future__ import annotations

import types

import torch

import fast_gdn

MAX_T = 8


def _is_state_layout_ok(state: torch.Tensor) -> bool:
    # fp32 path uses float4 (4 elems = 16 B); bf16 path uses uint4 (8 elems = 16 B)
    align = 4 if state.dtype == torch.float32 else 8
    return (
        state.dim() == 4
        and state.dtype in (torch.float32, torch.bfloat16)
        and state.shape[2] == 128
        and state.shape[3] == 128
        and state.stride(-1) == 1
        and state.stride(-2) == 128
        and (state.stride(0) % align) == 0
        and (state.stride(1) % align) == 0
    )


def can_use_full_fusion(layer, attn_metadata, hidden_states) -> bool:
    if attn_metadata is None:
        return False
    if (
        attn_metadata.spec_sequence_masks is None
        or attn_metadata.num_prefills != 0
        or attn_metadata.num_decodes != 0
        or attn_metadata.num_spec_decodes <= 0
        or attn_metadata.spec_state_indices_tensor is None
        or attn_metadata.spec_query_start_loc is None
        or attn_metadata.num_accepted_tokens is None
    ):
        return False
    if getattr(layer, "gqa_interleaved_layout", False):
        return False
    if (
        layer.head_k_dim != 128
        or layer.head_v_dim != 128
        or layer.conv_kernel_size != 4
        or layer.norm.group_size is not None
        or layer.norm.bias is not None
        or not layer.norm.norm_before_gate
        or layer.norm.activation not in ("silu", "swish", "sigmoid")
    ):
        return False
    if getattr(layer, "activation", "silu") not in ("silu", "swish"):
        return False
    if layer.tp_size <= 0 or layer.num_k_heads % layer.tp_size != 0 or layer.num_v_heads % layer.tp_size != 0:
        return False
    if layer.num_v_heads != 2 * layer.num_k_heads:
        return False
    hk = layer.num_k_heads // layer.tp_size
    hv = layer.num_v_heads // layer.tp_size
    if hk <= 0 or hv != 2 * hk:
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    conv_w = layer.conv1d.weight
    if conv_w.dtype != torch.bfloat16 or conv_w.shape[0] != 4 * hk * 128:
        return False
    if layer.norm.weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    if layer.norm.weight.numel() != 128:
        return False
    if layer.A_log.dtype not in (torch.bfloat16, torch.float32):
        return False
    if layer.dt_bias.dtype not in (torch.bfloat16, torch.float32):
        return False
    if not hasattr(layer, "kv_cache") or layer.kv_cache is None:
        return False
    conv_state = layer.kv_cache[0]
    state = layer.kv_cache[1]
    if conv_state.dtype != torch.bfloat16 or conv_state.dim() != 3:
        return False
    if conv_state.shape[-1] == 4 * hk * 128:
        state_len = conv_state.shape[-2]
    elif conv_state.shape[-2] == 4 * hk * 128:
        state_len = conv_state.shape[-1]
    else:
        return False
    if not _is_state_layout_ok(state) or state.shape[1] != hv:
        return False
    si = attn_metadata.spec_state_indices_tensor
    qmax = si.shape[1]
    if qmax > MAX_T or state_len < qmax + 2:
        return False
    num_req = attn_metadata.num_spec_decodes
    if (
        si.shape[0] < num_req
        or si.dtype != torch.int32
        or attn_metadata.spec_query_start_loc.numel() < num_req + 1
        or attn_metadata.spec_query_start_loc.dtype != torch.int32
        or attn_metadata.num_accepted_tokens.numel() < num_req
        or attn_metadata.num_accepted_tokens.dtype != torch.int32
    ):
        return False
    return True


def try_full_fused_forward(layer, hidden_states):
    from vllm.forward_context import get_forward_context

    fc = get_forward_context()
    if fc is None:
        return None
    raw = fc.attn_metadata
    attn_metadata = raw.get(layer.prefix) if isinstance(raw, dict) else None
    _ok = can_use_full_fusion(layer, attn_metadata, hidden_states)
    import os as _os
    if _os.environ.get("QWEN4_FAST_GDN_DEBUG") == "1" and not getattr(try_full_fused_forward, "_dbg", False):
        try_full_fused_forward._dbg = True
        import logging as _lg
        _log = _lg.getLogger("qwen4_moe_plugin")
        try:
            kv = getattr(layer, "kv_cache", None)
            st = kv[1] if kv is not None and len(kv) > 1 else None
            md = attn_metadata
            _log.warning(
                "FAST_GDN_DEBUG ok=%s raw_type=%s md=%s md_type=%s attrs=%s kv0=%s st=%s",
                _ok, type(raw), md is not None, type(md),
                {k: getattr(md, k, None) for k in ("num_actual_tokens","num_prefills","num_decodes","num_spec_decodes","decode_query_len","max_seq_len","num_decode_tokens")} if md is not None else None,
                (tuple(kv[0].shape), kv[0].dtype) if kv else None,
                (tuple(st.shape), st.dtype, tuple(st.stride())) if isinstance(st, torch.Tensor) else None,
            )
        except Exception:
            _log.exception("FAST_GDN_DEBUG failed")
    if not _ok:
        return None
    if _os.environ.get("QWEN4_FAST_GDN_DEBUG") == "1" and not getattr(try_full_fused_forward, "_dbg_ok", False):
        try_full_fused_forward._dbg_ok = True
        import logging as _lg
        _lg.getLogger("qwen4_moe_plugin").warning("FAST_GDN_DEBUG fast path EXECUTED")

    num_tokens = hidden_states.size(0)
    mixed_qkvz, _ = layer.in_proj_qkvz(hidden_states)
    ba, _ = layer.in_proj_ba(hidden_states)
    qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
    z_size = layer.value_dim // layer.tp_size
    mixed_qkv, z_flat = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    output_gate = z_flat.reshape(z_flat.size(0), -1, layer.head_v_dim)
    b, a = layer.split_ba(ba)

    num_req = attn_metadata.num_spec_decodes
    state_indices = attn_metadata.spec_state_indices_tensor[:num_req]
    cu_seqlens = attn_metadata.spec_query_start_loc[: num_req + 1]
    num_accepted = attn_metadata.num_accepted_tokens[:num_req]

    hv = layer.num_v_heads // layer.tp_size
    core_attn_out = torch.zeros(
        (num_tokens, hv, layer.head_v_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    conv_weights = layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1)
    fast_gdn.fused_gdn_decode_mtp(
        mixed_qkv, a, b, layer.A_log, layer.dt_bias,
        state_indices, cu_seqlens, num_accepted,
        layer.kv_cache[1], output_gate, layer.norm.weight,
        layer.kv_cache[0], conv_weights, out=core_attn_out,
        scale=layer.head_k_dim ** -0.5,
        norm_eps=layer.layer_norm_epsilon,
        output_gate_activation=layer.norm.activation,
    )
    output, _ = layer.out_proj(core_attn_out.flatten(-2))
    return output


def install(layers=None):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    cls = QwenGatedDeltaNetAttention
    if not getattr(cls.forward_cuda, "_track_c_fast_gdn", False):
        orig_forward_cuda = cls.forward_cuda

        def forward_cuda(self, hidden_states):
            out = try_full_fused_forward(self, hidden_states)
            if out is not None:
                return out
            return orig_forward_cuda(self, hidden_states)

        forward_cuda._track_c_fast_gdn = True
        cls.forward_cuda = forward_cuda

    if layers is not None:
        for layer in layers:
            if type(layer) is cls:
                layer.forward_cuda = types.MethodType(cls.forward_cuda, layer)
                layer._forward_method = layer.forward_cuda
