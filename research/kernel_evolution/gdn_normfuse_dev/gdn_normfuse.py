"""Wave6 native MUSA RMSNormGated drop-in for Qwen4 GDN output norm.

Env-gated patch (QWEN4_GDN_NATIVE_NORM=1) replaces the Triton/FLASH
RMSNormGated call in QwenGatedDeltaNetAttention._output_projection (and
optionally RMSNormGated.forward_cuda) when all Qwen4 GDN norm conditions hold;
otherwise the original vLLM implementation is called unchanged.

Exact Qwen4 GDN norm semantics:
  x, z: bfloat16 [num_tokens, num_heads, 128] (strided views supported)
  out = (x * rsqrt(mean(x^2) + eps)) * weight * act(z)   (norm_before_gate=True)
  weight: bf16 or fp32 [128]; bias=None (supported optionally); group_size=None;
  activation: "sigmoid" (Qwen4 config output_gate_type) or "silu"/"swish".
"""
from __future__ import annotations

import ctypes
import os

import torch

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "librmsnorm_gated_musa.so")
_lib = ctypes.CDLL(_LIB_PATH)

_I64 = ctypes.c_int64
_I32 = ctypes.c_int
_F32 = ctypes.c_float
_P = ctypes.c_void_p
_ARGTYPES = [
    _P, _I64, _I64,          # x, x_tok_stride, x_head_stride
    _P, _I64, _I64,          # z, z_tok_stride, z_head_stride
    _P, _I32,                # weight, weight_fp32
    _P, _I32, _I32,          # bias, has_bias, bias_fp32
    _P, _I64, _I64,          # out, out_tok_stride, out_head_stride
    _I32, _I32, _F32, _I32, _I32,  # num_tokens, num_heads, eps, activation, norm_before_gate
    _P,                      # stream
]
_lib.gdn_rmsnorm_gated_launch.argtypes = _ARGTYPES
_lib.gdn_rmsnorm_gated_launch.restype = _I32

_ACT = {"silu": 0, "swish": 0, "sigmoid": 1}


def _cur_stream(stream):
    if stream is None:
        return torch.musa.current_stream().musa_stream
    return stream.musa_stream if hasattr(stream, "musa_stream") else int(stream)


def _scalar_fp32(t):
    return 1 if t.dtype == torch.float32 else 0


def eligible(x, z, weight, bias=None, eps=1e-6, group_size=None,
             norm_before_gate=True, activation="sigmoid"):
    if not (isinstance(x, torch.Tensor) and isinstance(z, torch.Tensor)):
        return False
    if x.dtype != torch.bfloat16 or z.dtype != torch.bfloat16:
        return False
    if x.dim() not in (2, 3) or z.shape != x.shape:
        return False
    if x.shape[-1] != 128 or x.stride(-1) != 1 or z.stride(-1) != 1:
        return False
    if weight is None or weight.numel() != 128 or weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    if bias is not None and (bias.numel() != 128 or bias.dtype not in (torch.bfloat16, torch.float32)):
        return False
    if group_size is not None and group_size != 128:
        return False
    if activation not in _ACT:
        return False
    return True


def rmsnorm_gated_bf16(x, z, weight, bias=None, eps: float = 1e-6,
                       group_size=None, norm_before_gate: bool = True,
                       activation: str = "sigmoid", out=None, stream=None):
    if not eligible(x, z, weight, bias, eps, group_size, norm_before_gate, activation):
        raise ValueError("unsupported RMSNormGated shape/dtype/metadata for native kernel")
    if out is None:
        out = torch.empty_like(x)
    if out.dtype != torch.bfloat16 or out.shape != x.shape or out.stride(-1) != 1:
        raise ValueError("unsupported out tensor")
    if x.dim() == 3:
        num_tokens, num_heads = x.shape[0], x.shape[1]
        x_tok, x_head = x.stride(0), x.stride(1)
        z_tok, z_head = z.stride(0), z.stride(1)
        o_tok, o_head = out.stride(0), out.stride(1)
    else:
        num_tokens, num_heads = x.shape[0], 1
        x_tok, x_head = x.stride(0), 0
        z_tok, z_head = z.stride(0), 0
        o_tok, o_head = out.stride(0), 0
    has_bias = 1 if bias is not None else 0
    args = [
        ctypes.c_void_p(x.data_ptr()), ctypes.c_int64(x_tok), ctypes.c_int64(x_head),
        ctypes.c_void_p(z.data_ptr()), ctypes.c_int64(z_tok), ctypes.c_int64(z_head),
        ctypes.c_void_p(weight.data_ptr()), ctypes.c_int(_scalar_fp32(weight)),
        ctypes.c_void_p(0 if bias is None else bias.data_ptr()), ctypes.c_int(has_bias),
        ctypes.c_int(0 if bias is None else _scalar_fp32(bias)),
        ctypes.c_void_p(out.data_ptr()), ctypes.c_int64(o_tok), ctypes.c_int64(o_head),
        ctypes.c_int(num_tokens), ctypes.c_int(num_heads),
        ctypes.c_float(eps), ctypes.c_int(_ACT[activation]),
        ctypes.c_int(1 if norm_before_gate else 0),
        ctypes.c_void_p(_cur_stream(stream)),
    ]
    rc = _lib.gdn_rmsnorm_gated_launch(*args)
    if rc != 0:
        raise RuntimeError(f"gdn_rmsnorm_gated_launch failed: {rc}")
    return out


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _install_output_projection():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    cls = QwenGatedDeltaNetAttention
    if getattr(cls._output_projection, "_wave6_normfuse", False):
        return
    orig = cls._output_projection

    def _output_projection(self, core_attn_out, z):
        norm = getattr(self, "norm", None)
        if norm is not None and eligible(
            core_attn_out, z, norm.weight, norm.bias,
            eps=self.layer_norm_epsilon, group_size=norm.group_size,
            norm_before_gate=norm.norm_before_gate, activation=norm.activation,
        ):
            out = rmsnorm_gated_bf16(
                core_attn_out, z, norm.weight, norm.bias,
                eps=self.layer_norm_epsilon, group_size=norm.group_size,
                norm_before_gate=norm.norm_before_gate, activation=norm.activation,
            )
            prof = self.out_proj(out.flatten(-2))
            return prof[0] if isinstance(prof, tuple) else prof
        return orig(self, core_attn_out, z)

    _output_projection._wave6_normfuse = True
    _output_projection._wave6_orig = orig
    cls._output_projection = _output_projection


def _install_rmsnorm_class():
    from vllm.model_executor.layers.layernorm import RMSNormGated

    cls = RMSNormGated
    if getattr(cls.forward_cuda, "_wave6_normfuse", False):
        return
    orig = cls.forward_cuda

    def forward_cuda(self, x, z=None):
        if z is not None and eligible(
            x, z, self.weight, self.bias, eps=self.eps,
            group_size=self.group_size, norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        ):
            return rmsnorm_gated_bf16(
                x, z, self.weight, self.bias, eps=self.eps,
                group_size=self.group_size, norm_before_gate=self.norm_before_gate,
                activation=self.activation,
            )
        return orig(self, x, z)

    forward_cuda._wave6_normfuse = True
    forward_cuda._wave6_orig = orig
    cls.forward_cuda = forward_cuda


def install(force: bool = False):
    """Env-gated install. QWEN4_GDN_NATIVE_NORM=1 enables; fallback kept."""
    if not force and not _env_on("QWEN4_GDN_NATIVE_NORM"):
        return False
    _install_output_projection()
    if _env_on("QWEN4_GDN_NATIVE_NORM_CLASS"):
        _install_rmsnorm_class()
    return True


def uninstall():
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        cls = QwenGatedDeltaNetAttention
        if getattr(cls._output_projection, "_wave6_normfuse", False):
            cls._output_projection = cls._output_projection._wave6_orig
    except Exception:
        pass
    try:
        from vllm.model_executor.layers.layernorm import RMSNormGated
        cls = RMSNormGated
        if getattr(cls.forward_cuda, "_wave6_normfuse", False):
            cls.forward_cuda = cls.forward_cuda._wave6_orig
    except Exception:
        pass
