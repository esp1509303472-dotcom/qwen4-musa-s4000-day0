"""Wave6 native MUSA causal_conv1d_update (BF16, q_len 1..4) wrapper.

Exposes try_native_causal_conv1d_update(...) which returns the output tensor on
success or None if the call is outside the supported fast-path contract.
"""
from __future__ import annotations

import ctypes
import os

import torch

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libconv1d_update_musa.so")
_lib = ctypes.CDLL(_LIB_PATH)

_I64 = ctypes.c_int64
_I32 = ctypes.c_int
_P = ctypes.c_void_p

_lib.conv1d_update_musa_launch.argtypes = [
    _P, _I64, _I64, _I64,        # x + strides
    _P, _I64, _I64,              # weight + strides
    _P, _I32,                    # bias, bias_fp32
    _P, _I64, _I64, _I64,        # conv_state + strides
    _P, _I64,                    # state_indices, stride
    _P, _P,                      # num_accepted, query_start_loc
    _P, _I64, _I64, _I64,        # out + strides
    _I32, _I32, _I32, _I32,      # dim, width, batch, max_query_len
    _I32, _I32, _I32,            # is_varlen, is_spec, activation
    _I32, _I32, _P,              # null_block_id, has_null_block, stream
]
_lib.conv1d_update_musa_launch.restype = _I32

MAX_Q = int(os.environ.get("QWEN4_GDN_NATIVE_CONV_MAXQ", "4"))
_ACT = {None: 0, False: 0, "silu": 1, "swish": 1, True: 1}


def _cur_stream(stream):
    if stream is None:
        return torch.musa.current_stream().musa_stream
    return stream.musa_stream if hasattr(stream, "musa_stream") else int(stream)


def try_native_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = -1,
    null_block_id: int = 0,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    validate_data: bool = False,
    out: torch.Tensor | None = None,
    stream=None,
):
    if block_idx_last_scheduled_token is not None or initial_state_idx is not None:
        return None
    if not getattr(x, "is_musa", False) or not x.is_musa:
        return None
    if not conv_state.is_musa or not weight.is_musa:
        return None
    if x.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.dim() not in (2, 3) or conv_state.dim() != 3 or weight.dim() != 2:
        return None
    if weight.shape[0] != conv_state.shape[1]:
        return None
    width = weight.shape[1]
    if width < 2 or width > 6:
        return None
    act = _ACT.get(activation, -1)
    if act < 0:
        return None
    if bias is not None:
        if not bias.is_musa or bias.dim() != 1 or bias.numel() != weight.shape[0]:
            return None
        if bias.dtype not in (torch.bfloat16, torch.float32):
            return None
    if conv_state_indices is not None:
        if conv_state_indices.dtype != torch.int32 or conv_state_indices.dim() != 1:
            return None
    if num_accepted_tokens is not None:
        if num_accepted_tokens.dtype != torch.int32 or num_accepted_tokens.dim() != 1:
            return None
    if query_start_loc is not None:
        if query_start_loc.dtype != torch.int32 or query_start_loc.dim() != 1:
            return None
        if x.dim() != 2 or conv_state_indices is None:
            return None
        if max_query_len <= 0 or max_query_len > MAX_Q:
            return None
        batch = conv_state_indices.shape[0]
        dim = x.shape[1]
        if query_start_loc.numel() < batch + 1:
            return None
        is_varlen, is_spec = 1, (1 if num_accepted_tokens is not None else 0)
        if is_spec and num_accepted_tokens.numel() < batch:
            return None
        x_seq_stride, x_dim_stride, x_tok_stride = 0, x.stride(1), x.stride(0)
        if out is None:
            out = x
        if out.shape != x.shape or out.dtype != torch.bfloat16:
            return None
        o_seq_stride, o_dim_stride, o_tok_stride = 0, out.stride(1), out.stride(0)
        seqlen = max_query_len
    else:
        if x.dim() == 2:
            batch, dim = x.shape
            seqlen = 1
            x_seq_stride, x_dim_stride, x_tok_stride = x.stride(0), x.stride(1), 0
            if out is None:
                out = x
            if out.shape != x.shape or out.dtype != torch.bfloat16:
                return None
            o_seq_stride, o_dim_stride, o_tok_stride = out.stride(0), out.stride(1), 0
        else:
            batch, dim, seqlen = x.shape
            x_seq_stride, x_dim_stride, x_tok_stride = x.stride(0), x.stride(1), x.stride(2)
            if out is None:
                out = x
            if out.shape != x.shape or out.dtype != torch.bfloat16:
                return None
            o_seq_stride, o_dim_stride, o_tok_stride = out.stride(0), out.stride(1), out.stride(2)
        if seqlen <= 0 or seqlen > MAX_Q:
            return None
        is_varlen, is_spec = 0, 0
        max_query_len = seqlen
        if conv_state_indices is not None and conv_state_indices.shape[0] < batch:
            return None
        if out.device != x.device:
            return None

    state_len_alloc = conv_state.shape[2]
    need = (width - 2 + max_query_len) if is_spec else (width - 1)
    if state_len_alloc < need:
        return None
    cs_seq_stride, cs_dim_stride, cs_tok_stride = conv_state.stride(0), conv_state.stride(1), conv_state.stride(2)

    bias_ptr = ctypes.c_void_p(bias.data_ptr()) if bias is not None else ctypes.c_void_p(0)
    bias_fp32 = 1 if (bias is not None and bias.dtype == torch.float32) else 0
    has_null = 1 if null_block_id is not None else 0
    args = [
        ctypes.c_void_p(x.data_ptr()), ctypes.c_int64(x_seq_stride), ctypes.c_int64(x_dim_stride), ctypes.c_int64(x_tok_stride),
        ctypes.c_void_p(weight.data_ptr()), ctypes.c_int64(weight.stride(0)), ctypes.c_int64(weight.stride(1)),
        bias_ptr, ctypes.c_int(bias_fp32),
        ctypes.c_void_p(conv_state.data_ptr()), ctypes.c_int64(cs_seq_stride), ctypes.c_int64(cs_dim_stride), ctypes.c_int64(cs_tok_stride),
        ctypes.c_void_p(conv_state_indices.data_ptr()) if conv_state_indices is not None else ctypes.c_void_p(0),
        ctypes.c_int64(conv_state_indices.stride(0)) if conv_state_indices is not None else ctypes.c_int64(0),
        ctypes.c_void_p(num_accepted_tokens.data_ptr()) if num_accepted_tokens is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(query_start_loc.data_ptr()) if query_start_loc is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out.data_ptr()), ctypes.c_int64(o_seq_stride), ctypes.c_int64(o_dim_stride), ctypes.c_int64(o_tok_stride),
        ctypes.c_int(dim), ctypes.c_int(width), ctypes.c_int(batch), ctypes.c_int(max_query_len),
        ctypes.c_int(is_varlen), ctypes.c_int(is_spec), ctypes.c_int(act),
        ctypes.c_int(0 if null_block_id is None else int(null_block_id)), ctypes.c_int(has_null),
        ctypes.c_void_p(_cur_stream(stream)),
    ]
    rc = _lib.conv1d_update_musa_launch(*args)
    if rc != 0:
        return None
    return out
