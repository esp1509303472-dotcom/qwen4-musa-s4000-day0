"""MUSA fused GDN spec-decode kernels (fused GDN).

Exposes two extern-C launches from libfused_gdn_decode.so:
  * fused_gdn_decode_mtp: full fusion (conv1d_update + qkv split/norm +
    float32 gated delta rule + RMSNormGated), 1 kernel.
  * fused_gdn_decode_post_conv_mtp: delta rule + RMSNormGated only
    (drop-in for vLLM's _C.fused_gdn_decode_post_conv_mtp contract), 1 kernel.

Supported fast-path shape: head_k_dim=head_v_dim=128, conv width=4,
GQA group HV/HK=2, bf16 activations/conv-state/conv-weight, fp32 or bf16 ssm state,
qmax <= 8.
"""
from __future__ import annotations

import ctypes
import os

import torch

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfused_gdn_decode.so")
_lib = ctypes.CDLL(_LIB_PATH)

_I64 = ctypes.c_int64
_I32 = ctypes.c_int
_F32 = ctypes.c_float
_P = ctypes.c_void_p

_prefix = [
    _P, _I64, _P, _P, _I64, _P, _I32, _P, _I32,          # 1..9
    _P, _I64, _P, _P, _P, _I64, _I64, _I32,               # 10..17 (st_fp32 after strides)
    _P, _I64, _I64, _P, _I32, _P, _I64, _I64,             # 17..24
]
# full: prefix + conv args + hk, hv, nreq, qmax, state_len, scale, eps, act, stream
_lib.gdn_fused_decode_mtp_launch.argtypes = _prefix + [
    _P, _I64, _I64, _I64, _P, _I32, _I32, _I32, _I32, _I32, _F32, _F32, _I32, _P
]
_lib.gdn_fused_decode_mtp_launch.restype = _I32
_lib.gdn_fused_decode_mtp_post_conv_launch.argtypes = _prefix + [
    _I32, _I32, _I32, _I32, _F32, _F32, _I32, _P
]
_lib.gdn_fused_decode_mtp_post_conv_launch.restype = _I32

_ACT = {"silu": 0, "swish": 0, "sigmoid": 1}


def _cur_stream(stream):
    if stream is None:
        return torch.musa.current_stream().musa_stream
    return stream.musa_stream if hasattr(stream, "musa_stream") else int(stream)


def _scalar_fp32(t):
    return 1 if t.dtype == torch.float32 else 0


def _check_inputs(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
    num_accepted_tokens, state, output_gate, norm_weight, out,
):
    if mixed_qkv.dtype != torch.bfloat16:
        raise ValueError("mixed_qkv must be bfloat16")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("a/b must be bfloat16")
    if a.stride(-1) != 1 or b.stride(-1) != 1:
        raise ValueError("a/b last dim must be contiguous")
    if mixed_qkv.stride(-1) != 1:
        raise ValueError("mixed_qkv last dim must be contiguous")
    if state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("ssm state must be float32 or bfloat16")
    if state.stride(-1) != 1 or state.stride(-2) != 128:
        raise ValueError("ssm state must be contiguous [.., 128, 128]")
    _align = 4 if state.dtype == torch.float32 else 8
    if (state.stride(0) % _align) != 0 or (state.stride(1) % _align) != 0:
        raise ValueError("ssm state block/head strides must be 16-byte aligned")
    if output_gate.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError("output_gate/out must be bfloat16")
    if output_gate.shape != out.shape:
        raise ValueError("output_gate/out shape mismatch")
    if output_gate.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("output_gate/out last dim must be contiguous")
    if norm_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("norm_weight must be bf16 or fp32")
    if A_log.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("A_log must be bf16 or fp32")
    if dt_bias.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("dt_bias must be bf16 or fp32")
    if state_indices.dtype != torch.int32 or cu_seqlens.dtype != torch.int32 or num_accepted_tokens.dtype != torch.int32:
        raise ValueError("state_indices/cu_seqlens/num_accepted_tokens must be int32")
    if state_indices.stride(-1) != 1:
        raise ValueError("state_indices last dim must be contiguous")


def _fill_common_args(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
    num_accepted_tokens, state, output_gate, norm_weight, out,
    scale, norm_eps, activation, num_k_heads_local, num_v_heads_local,
    num_requests,
):
    return [
        ctypes.c_void_p(mixed_qkv.data_ptr()), ctypes.c_int64(mixed_qkv.stride(0)),
        ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()), ctypes.c_int64(a.stride(0)),
        ctypes.c_void_p(A_log.data_ptr()), _scalar_fp32(A_log),
        ctypes.c_void_p(dt_bias.data_ptr()), _scalar_fp32(dt_bias),
        ctypes.c_void_p(state_indices.data_ptr()), ctypes.c_int64(state_indices.stride(0)),
        ctypes.c_void_p(cu_seqlens.data_ptr()),
        ctypes.c_void_p(num_accepted_tokens.data_ptr()),
        ctypes.c_void_p(state.data_ptr()), ctypes.c_int64(state.stride(0)), ctypes.c_int64(state.stride(1)),
        ctypes.c_int(1 if state.dtype == torch.float32 else 0),
        ctypes.c_void_p(output_gate.data_ptr()), ctypes.c_int64(output_gate.stride(0)), ctypes.c_int64(output_gate.stride(1)),
        ctypes.c_void_p(norm_weight.data_ptr()), _scalar_fp32(norm_weight),
        ctypes.c_void_p(out.data_ptr()), ctypes.c_int64(out.stride(0)), ctypes.c_int64(out.stride(1)),
    ]


def fused_gdn_decode_mtp(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
    num_accepted_tokens, state, output_gate, norm_weight,
    conv_state, conv_weights, out=None,
    scale: float | None = None, norm_eps: float = 1e-5,
    output_gate_activation: str = "silu",
    num_k_heads: int | None = None, num_v_heads: int | None = None,
    stream=None,
):
    """Full fused GDN spec decode: conv1d_update + delta rule + RMSNormGated."""
    if output_gate_activation not in _ACT:
        raise ValueError(f"unsupported activation: {output_gate_activation}")
    if out is None:
        out = torch.empty_like(output_gate)
    num_requests = cu_seqlens.numel() - 1
    qmax = state_indices.shape[1]
    hv = state.shape[1] if num_v_heads is None else num_v_heads
    if num_k_heads is None:
        conv_dim_local = mixed_qkv.shape[-1]
        # conv_dim = q(1) + k(1) + v(HV/HK) heads * 128; for G=2 it is 4*HK*128.
        num_k_heads = conv_dim_local // (4 * 128)
    hk = num_k_heads
    if hv != 2 * hk or hk <= 0:
        raise ValueError(f"unsupported GQA layout: hk={hk}, hv={hv}")
    if scale is None:
        scale = 128 ** -0.5
    # conv_state accepted as either (blocks, dim, state_len) view or (blocks, state_len, dim)
    if conv_state.shape[-1] == mixed_qkv.shape[-1]:
        cs = conv_state.transpose(-1, -2)
    elif conv_state.shape[-2] == mixed_qkv.shape[-1]:
        cs = conv_state
    else:
        raise ValueError(f"conv_state shape {tuple(conv_state.shape)} incompatible with conv_dim {mixed_qkv.shape[-1]}")
    conn = conv_weights
    if conn.dim() == 3 and conn.shape[1] == 1:
        conn = conn.view(conn.shape[0], conn.shape[2])
    if not conn.is_contiguous():
        conn = conn.contiguous()
    _check_inputs(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, state, output_gate, norm_weight, out)
    if conv_state.dtype != torch.bfloat16 or conn.dtype != torch.bfloat16:
        raise ValueError("conv_state/conv_weights must be bfloat16")
    if cs.shape[-1] < qmax + 2:
        raise ValueError("conv_state len too small")
    if not (a.shape[1] == b.shape[1] == hv and output_gate.shape[1] == hv and norm_weight.numel() == 128):
        raise ValueError("head dims/count mismatch")
    if num_requests > state_indices.shape[0] or num_accepted_tokens.numel() < num_requests:
        raise ValueError("metadata too short")
    args = _fill_common_args(
        mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
        num_accepted_tokens, state, output_gate, norm_weight, out,
        scale, norm_eps, _ACT[output_gate_activation], hk, hv, num_requests,
    )
    args += [
        ctypes.c_void_p(cs.data_ptr()),
        ctypes.c_int64(cs.stride(0)), ctypes.c_int64(cs.stride(1)), ctypes.c_int64(cs.stride(2)),
        ctypes.c_void_p(conn.data_ptr()),
        ctypes.c_int(hk), ctypes.c_int(hv), ctypes.c_int(num_requests),
        ctypes.c_int(qmax), ctypes.c_int(cs.shape[-1]),
        ctypes.c_float(scale), ctypes.c_float(norm_eps), ctypes.c_int(_ACT[output_gate_activation]),
        ctypes.c_void_p(_cur_stream(stream)),
    ]
    rc = _lib.gdn_fused_decode_mtp_launch(*args)
    if rc != 0:
        raise RuntimeError(f"gdn_fused_decode_mtp_launch failed: {rc}")
    return out


def fused_gdn_decode_post_conv_mtp(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
    num_accepted_tokens, state, output_gate, norm_weight, out=None,
    scale: float = 128 ** -0.5, norm_eps: float = 1e-5,
    output_gate_activation: str = "silu", stream=None,
):
    """Drop-in post-conv delta+norm op (same contract as vLLM _C fused op)."""
    if output_gate_activation not in _ACT:
        raise ValueError(f"unsupported activation: {output_gate_activation}")
    if out is None:
        out = torch.empty_like(output_gate)
    num_requests = cu_seqlens.numel() - 1
    qmax = state_indices.shape[1]
    hv = state.shape[1]
    hk = hv // 2
    if hv != 2 * hk or hk <= 0:
        raise ValueError(f"unsupported GQA layout: hv={hv}")
    _check_inputs(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
                  num_accepted_tokens, state, output_gate, norm_weight, out)
    if a.shape[1] != hv or b.shape[1] != hv or output_gate.shape[1] != hv:
        raise ValueError("head count mismatch")
    if norm_weight.numel() != 128:
        raise ValueError("norm_weight must have 128 elements")
    if num_requests > state_indices.shape[0] or num_accepted_tokens.numel() < num_requests:
        raise ValueError("metadata too short")
    args = _fill_common_args(
        mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
        num_accepted_tokens, state, output_gate, norm_weight, out,
        scale, norm_eps, _ACT[output_gate_activation], hk, hv, num_requests,
    )
    args += [
        ctypes.c_int(hk), ctypes.c_int(hv), ctypes.c_int(num_requests), ctypes.c_int(qmax),
        ctypes.c_float(scale), ctypes.c_float(norm_eps), ctypes.c_int(_ACT[output_gate_activation]),
        ctypes.c_void_p(_cur_stream(stream)),
    ]
    rc = _lib.gdn_fused_decode_mtp_post_conv_launch(*args)
    if rc != 0:
        raise RuntimeError(f"gdn_fused_decode_mtp_post_conv_launch failed: {rc}")
    return out
