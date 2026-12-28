"""QSA epilogue integration hooks: fused MUSA HyperConnection + QSA epilogue with
uint8 OCP e4m3fn FP8 KV-cache support.

Drop-in replacement for track_f_hc_qsa_epilogue/patch_hc_qsa_fused.py.  All
runtime monkey-patches only (no vLLM source edits).  Every fast path is
guarded by shape/dtype/layout; on any mismatch or exception the previous
implementation runs unchanged.  HC coverage is identical to HC/QSA (M<=8
small-M and 9<=M<=1024 large-M WMMA/split-K paths).

QSA epilogue now supports both:
  * BF16 main KV cache (original HC/QSA path, bit-for-bit unchanged), and
  * uint8 FP8-e4m3 main KV cache: fused kernel quantizes post-norm/RoPE K and
    raw V with the exact bitwise e4m3 mapping used by FP8 QSA KV
    (qsa_kv8bit.fp32_to_e4m3 / native reshape_and_cache_flash 'fp8_e4m3'),
    using layer._k_scale_float / layer._v_scale_float.  The fused store is
    byte-identical for both QWEN4_QSA_KV8BIT_STORE=triton and =native, so the
    FP8 QSA KV do_kv_cache_update hook is skipped via the existing
    layer._trackf_kv_written flag (install FP8 QSA KV before this hook, as the
    main plugin already does).

Usage (from the plugin entry point, after vLLM classes are importable):

    import sys
    pass
    import patch_hc_qsa_fused_fp8
    patch_hc_qsa_fused_fp8.install(enable_hc=True, enable_qsa=True)

or set env QWEN4_TRACKF_HC_FUSED=1 / QWEN4_TRACKF_QSA_EPILOGUE=1 and call
install() with no arguments.  Optional QWEN4_TRACKF_QSA_BUF_CACHE=0 disables
per-layer output-buffer reuse (default on; no GPU allocations in steady call).

Do NOT enable --enable-hc-sp: the fused HC path is for the standard
non-sequence-parallel HC layout.
"""
from __future__ import annotations

import logging
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from . import hc_fused
from . import qsa_epilogue_fp8 as qsa_epilogue

logger = logging.getLogger("qwen4_musa.track_fe")

try:
    from vllm.forward_context import get_forward_context
except Exception:  # pragma: no cover
    get_forward_context = None

_ORIG_HC_MIX = None
_ORIG_HC_COMBINE_AND_MIX = None
_ORIG_QSA_PROJECT = None
_ORIG_QSA_KV_UPDATE = None
_ORIG_QSA_FORWARD = None
_WARNED = set()


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_off(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("0", "false", "no", "off")


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


#
# HC integration (identical to HC/QSA)
#
def _hc_weights(self, use_combine: bool):
    norm_w = getattr(getattr(self, "hc_norm", None), "weight", None)
    up_lin = getattr(self, "input_mix_weight_up", None)
    up_w = getattr(up_lin, "weight", None)
    down_lin = getattr(
        self,
        "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down",
        None,
    )
    down_w = getattr(down_lin, "weight", None)
    if norm_w is None or up_w is None or down_w is None:
        return None
    return norm_w, down_w, up_w


def _hc_fast_ok(self, residual, block_output, injection, mode_combine, use_combine):
    try:
        cfg = getattr(self, "config", None)
        hc = getattr(cfg, "hc_count", getattr(self, "hc_count", None))
        hidden = getattr(cfg, "hidden_size", getattr(self, "hidden_size", None))
        lora = getattr(cfg, "hc_lowrank", getattr(self, "lora_rank", None))
        if hc != 4 or hidden != 2048 or lora != 256:
            return False
        w = _hc_weights(self, use_combine)
        if w is None:
            return False
        norm_w, down_w, up_w = w
        if mode_combine and block_output is None:
            return False
        return hc_fused.hc_supported(
            residual, block_output, injection, norm_w, down_w, up_w,
            mode_combine=mode_combine, use_combine=use_combine,
            hc_count=hc, hidden_size=hidden, lora_rank=lora,
        )
    except Exception:
        return False


def _hc_site_call(self, residual, block_output, injection, mode_combine):
    cfg = getattr(self, "config", None)
    use_combine = bool(getattr(self, "use_combine", True))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    norm_w, down_w, up_w = _hc_weights(self, use_combine)
    hidden, xn, lora, inj, block = hc_fused.hc_fused_site_cached(
        residual, block_output, injection, norm_w, down_w, up_w,
        mode_combine=mode_combine, use_combine=use_combine, eps=eps,
    )
    return hidden, block, inj


def _hc_mix(self, hidden_states):
    try:
        if _hc_fast_ok(self, hidden_states, None, None, False, bool(getattr(self, "use_combine", True))):
            return _hc_site_call(self, hidden_states, None, None, False)
    except Exception:
        _warn_once("hc_mix", "track_fe: fused HC mix failed; falling back to original", exc_info=True)
    return _ORIG_HC_MIX(self, hidden_states)


def _hc_combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
    try:
        if _hc_fast_ok(self, hidden_states, prev_block_output, prev_injection, True,
                       bool(getattr(self, "use_combine", True))):
            return _hc_site_call(self, hidden_states, prev_block_output, prev_injection, True)
    except Exception:
        _warn_once("hc_comb", "track_fe: fused HC combine_and_mix failed; falling back to original", exc_info=True)
    return _ORIG_HC_COMBINE_AND_MIX(self, hidden_states, prev_block_output, prev_injection)


def _install_hc() -> bool:
    global _ORIG_HC_MIX, _ORIG_HC_COMBINE_AND_MIX
    try:
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    except Exception:
        logger.exception("track_fe: cannot import GatedResidual")
        return False
    if getattr(GatedResidual, "_trackf_hc_patched", False):
        return True
    _ORIG_HC_MIX = GatedResidual.mix
    _ORIG_HC_COMBINE_AND_MIX = GatedResidual.combine_and_mix
    GatedResidual.mix = _hc_mix
    GatedResidual.combine_and_mix = _hc_combine_and_mix
    GatedResidual._trackf_hc_patched = True
    logger.info("track_fe: installed fused HC mix/combine_and_mix hooks")
    return True


#
# QSA epilogue integration (BF16 + uint8 FP8 KV cache)
#
def _qsa_read_meta(self, M, num_q_heads, num_kv_heads, head_dim):
    if get_forward_context is None:
        return None
    try:
        fc = get_forward_context()
        md = getattr(fc, "attn_metadata", None)
        if isinstance(md, list):
            md = md[0] if md else None
        if not isinstance(md, dict):
            return None
        main = md.get(getattr(self, "layer_name", None))
        if main is None:
            return None
        slot = getattr(main, "slot_mapping", None)
        kv_cache = getattr(self, "kv_cache", None)
        if slot is None or not isinstance(slot, torch.Tensor):
            return None
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.numel() == 0:
            return None
        if kv_cache.dtype not in (torch.bfloat16, torch.uint8):
            return None
        if slot.dim() != 1 or int(slot.shape[0]) < M:
            return None
        return slot, kv_cache
    except Exception:
        return None


def _qsa_scale(self, attr_name: str):
    """Return host FP8 dequant scale (>0, finite) without device sync.

    layer._k_scale_float / _v_scale_float are Python floats set by vLLM's
    set_default_quant_scales (default 1.0).  A device-tensor scale is not
    read on the fast path; fall back to the original path instead.
    """
    val = getattr(self, attr_name, 1.0)
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
    elif isinstance(val, torch.Tensor) and val.numel() == 1 and val.device.type == "cpu":
        f = float(val.item())
    else:
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _qsa_buf_enabled() -> bool:
    return not _env_off("QWEN4_TRACKF_QSA_BUF_CACHE")


def _qsa_get_bufs(self, M, num_q_heads, num_kv_heads, head_dim, dev,
                  need_kv_out: bool):
    """Per-layer/per-shape output buffers (no steady-state allocations)."""
    try:
        _max_cache_m = int(os.environ.get("QWEN4_TRACKF_QSA_MAX_CACHE_M", "512"))
    except Exception:
        _max_cache_m = 512
    if (not _qsa_buf_enabled()) or int(M) > _max_cache_m:
        q = torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
        g = torch.empty_like(q)
        if need_kv_out:
            kv_w = num_kv_heads * head_dim
            k = torch.empty((M, kv_w), dtype=torch.bfloat16, device=dev)
            v = torch.empty_like(k)
            return q, g, k, v
        return q, g, None, None
    try:
        cache = getattr(self, "_trackfe_qsa_bufs", None)
    except Exception:
        cache = None
    if cache is None:
        cache = {}
        try:
            setattr(self, "_trackfe_qsa_bufs", cache)
        except Exception:
            return (
                torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev),
                torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev),
                torch.empty((M, num_kv_heads * head_dim), dtype=torch.bfloat16, device=dev) if need_kv_out else None,
                torch.empty((M, num_kv_heads * head_dim), dtype=torch.bfloat16, device=dev) if need_kv_out else None,
            )
    key = (str(dev), int(M), int(num_q_heads), int(head_dim), int(need_kv_out))
    bufs = cache.get(key)
    ok = (
        bufs is not None
        and bufs[0].shape == (M, num_q_heads, head_dim)
        and bufs[1].shape == (M, num_q_heads, head_dim)
        and bufs[0].device == dev
        and bufs[0].dtype == torch.bfloat16
    )
    if need_kv_out:
        kv_w = num_kv_heads * head_dim
        ok = ok and bufs[2] is not None and bufs[2].shape == (M, kv_w)
    if not ok:
        q = torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
        g = torch.empty_like(q)
        if need_kv_out:
            kv_w = num_kv_heads * head_dim
            k = torch.empty((M, kv_w), dtype=torch.bfloat16, device=dev)
            v = torch.empty_like(k)
            bufs = (q, g, k, v)
        else:
            bufs = (q, g, None, None)
        cache[key] = bufs
        return bufs
    return bufs


def _fast_project_qkv_gate(self, qkv, positions):
    """Return (q, key_placeholder_or_k, v, gate) or None to fall back."""
    self._trackf_kv_written = False
    try:
        if not getattr(self, "attn_output_gate", True):
            return None
        if getattr(self, "use_fused_qsa_prepare", False):
            return None
        rotary = getattr(self, "rotary_emb", None)
        if rotary is None or not getattr(rotary, "is_neox_style", False):
            return None
        num_q_heads = int(getattr(self, "num_heads"))
        num_kv_heads = int(getattr(self, "num_kv_heads"))
        head_dim = int(getattr(self, "head_dim"))
        rotary_dim = int(getattr(rotary, "rotary_dim", 0))
        if head_dim != 256 or rotary_dim != 64 or num_q_heads <= 0 or num_kv_heads <= 0:
            return None
        q_norm = getattr(self, "q_norm", None)
        k_norm = getattr(self, "k_norm", None)
        if q_norm is None or k_norm is None:
            return None
        qw = getattr(q_norm, "weight", None)
        kw = getattr(k_norm, "weight", None)
        eps = float(getattr(q_norm, "variance_epsilon", 1e-6))
        if kw is None or qw is None or float(getattr(k_norm, "variance_epsilon", eps)) != eps:
            return None
        cos_cache = getattr(rotary, "cos_sin_cache", None)
        if cos_cache is None:
            return None
        mrope_section = getattr(rotary, "mrope_section", None)
        if positions.ndim == 2:
            if (
                mrope_section is None
                or not getattr(rotary, "mrope_interleaved", False)
                or len(mrope_section) != 3
                or sum(int(x) for x in mrope_section) != rotary_dim // 2
            ):
                return None
        else:
            mrope_section = None
        M = int(qkv.shape[0])
        if M == 0:
            return None
        meta = _qsa_read_meta(self, M, num_q_heads, num_kv_heads, head_dim)
        kv_cache = None
        slot = None
        if meta is not None:
            slot, kv_cache = meta
        is_fp8 = kv_cache is not None and kv_cache.dtype == torch.uint8
        k_scale = 1.0
        v_scale = 1.0
        if is_fp8:
            k_scale = _qsa_scale(self, "_k_scale_float")
            v_scale = _qsa_scale(self, "_v_scale_float")
            if k_scale is None or v_scale is None:
                return None
        if not qsa_epilogue.qsa_supported(
            qkv, positions, cos_cache, qw, kw,
            num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, rotary_dim=rotary_dim,
            kv_cache=kv_cache, slot_mapping=slot,
            k_scale=k_scale, v_scale=v_scale,
        ):
            return None
        dev = qkv.device
        q_out, gate_out, k_out, v_out = _qsa_get_bufs(
            self, M, num_q_heads, num_kv_heads, head_dim, dev,
            need_kv_out=(kv_cache is None))
        if kv_cache is not None:
            qsa_epilogue.qsa_epilogue_into(
                qkv, positions, cos_cache, qw, kw, eps, q_out, gate_out,
                k_out=k_out, v_out=v_out,
                kv_cache=kv_cache, slot_mapping=slot,
                k_scale=k_scale, v_scale=v_scale,
                num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
                head_dim=head_dim, rotary_dim=rotary_dim,
                mrope_section=mrope_section,
            )
            self._trackf_kv_written = True
            k_off = 2 * num_q_heads * head_dim
            v_off = k_off + num_kv_heads * head_dim
            k_slice = qkv[:, k_off:v_off]
            v_slice = qkv[:, v_off:v_off + num_kv_heads * head_dim]
            return q_out, k_slice, v_slice, gate_out
        qsa_epilogue.qsa_epilogue_into(
            qkv, positions, cos_cache, qw, kw, eps, q_out, gate_out,
            k_out=k_out, v_out=v_out, kv_cache=None, slot_mapping=None,
            num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, rotary_dim=rotary_dim,
            mrope_section=mrope_section,
        )
        return q_out, k_out, v_out, gate_out
    except Exception:
        self._trackf_kv_written = False
        _warn_once("qsa_proj", "track_fe: fused QSA epilogue failed; falling back to original", exc_info=True)
        return None


def _qsa_project_qkv_gate(self, qkv, positions):
    res = _fast_project_qkv_gate(self, qkv, positions)
    if res is not None:
        return res
    return _ORIG_QSA_PROJECT(self, qkv, positions)


def _qsa_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
    if getattr(layer, "_trackf_kv_written", False):
        layer._trackf_kv_written = False
        return
    return _ORIG_QSA_KV_UPDATE(self, layer, key, value, kv_cache, slot_mapping)


def _qsa_forward(self, *args, **kwargs):
    self._trackf_kv_written = False
    try:
        return _ORIG_QSA_FORWARD(self, *args, **kwargs)
    finally:
        self._trackf_kv_written = False


def _install_qsa() -> bool:
    global _ORIG_QSA_PROJECT, _ORIG_QSA_KV_UPDATE, _ORIG_QSA_FORWARD
    try:
        # Import the model module first: qsa.py and model.py have a circular
        # import at package import time (model imports Qwen4ExpQSAAttention).
        import vllm.models.qwen4_exp.nvidia.model as _qwen4_model  # noqa: F401
        from vllm.models.qwen4_exp.nvidia.qsa import (
            Qwen4ExpQSAAttention,
            Qwen4ExpQSAFlashAttentionImpl,
        )
    except Exception:
        logger.exception("track_fe: cannot import QSA attention classes")
        return False
    if getattr(Qwen4ExpQSAAttention, "_trackf_qsa_patched", False):
        return True
    _ORIG_QSA_PROJECT = Qwen4ExpQSAAttention._project_qkv_gate
    _ORIG_QSA_FORWARD = Qwen4ExpQSAAttention.forward
    _ORIG_QSA_KV_UPDATE = Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update
    Qwen4ExpQSAAttention._project_qkv_gate = _qsa_project_qkv_gate
    Qwen4ExpQSAAttention.forward = _qsa_forward
    Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update = _qsa_do_kv_cache_update
    Qwen4ExpQSAAttention._trackf_qsa_patched = True
    logger.info(
        "track_fe: installed fused QSA epilogue (qk-norm+MRoPE+BF16/FP8 KV write+gate copy) hook"
    )
    return True


def install(enable_hc: bool | None = None, enable_qsa: bool | None = None) -> bool:
    if enable_hc is None:
        enable_hc = _env_on("QWEN4_TRACKF_HC_FUSED")
    if enable_qsa is None:
        enable_qsa = _env_on("QWEN4_TRACKF_QSA_EPILOGUE")
    ok = True
    if enable_hc:
        ok = _install_hc() and ok
    if enable_qsa:
        ok = _install_qsa() and ok
    if not enable_hc and not enable_qsa:
        logger.info("track_fe: hooks not requested (set QWEN4_TRACKF_HC_FUSED / QWEN4_TRACKF_QSA_EPILOGUE)")
    return ok


__all__ = ["install"]
