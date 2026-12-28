"""HC/QSA integration hooks: fused MUSA HyperConnection + QSA epilogue.

Runtime monkey-patches only (no vLLM source edits).  Every fast path is
guarded by shape/dtype/layout; on any mismatch or exception the original
implementation runs unchanged.  HC coverage: M<=8 small-M kernel path and
9<=M<=1024 large-M WMMA/split-K path (production verify/draft capture shapes
M=64, M=192, M=256 are accepted automatically; e.g. M=1024 is max).

Usage (from the plugin entry point, after vLLM classes are importable):

    import sys
    sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue")
    import patch_hc_qsa_fused
    patch_hc_qsa_fused.install(enable_hc=True, enable_qsa=True)

or set env QWEN4_TRACKF_HC_FUSED=1 / QWEN4_TRACKF_QSA_EPILOGUE=1 and call
install() with no arguments.

Do NOT enable --enable-hc-sp: the fused HC path is for the standard
non-sequence-parallel HC layout.
"""
from __future__ import annotations

import logging
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import hc_fused
import qsa_epilogue

logger = logging.getLogger("qwen4_moe_plugin.track_f")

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


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


# ---------------------------------------------------------------------------
# HC integration
# ---------------------------------------------------------------------------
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
        _warn_once("hc_mix", "track_f: fused HC mix failed; falling back to original", exc_info=True)
    return _ORIG_HC_MIX(self, hidden_states)


def _hc_combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
    try:
        if _hc_fast_ok(self, hidden_states, prev_block_output, prev_injection, True,
                       bool(getattr(self, "use_combine", True))):
            return _hc_site_call(self, hidden_states, prev_block_output, prev_injection, True)
    except Exception:
        _warn_once("hc_comb", "track_f: fused HC combine_and_mix failed; falling back to original", exc_info=True)
    return _ORIG_HC_COMBINE_AND_MIX(self, hidden_states, prev_block_output, prev_injection)


def _install_hc() -> bool:
    global _ORIG_HC_MIX, _ORIG_HC_COMBINE_AND_MIX
    try:
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    except Exception:
        logger.exception("track_f: cannot import GatedResidual")
        return False
    if getattr(GatedResidual, "_trackf_hc_patched", False):
        return True
    _ORIG_HC_MIX = GatedResidual.mix
    _ORIG_HC_COMBINE_AND_MIX = GatedResidual.combine_and_mix
    GatedResidual.mix = _hc_mix
    GatedResidual.combine_and_mix = _hc_combine_and_mix
    GatedResidual._trackf_hc_patched = True
    logger.info("track_f: installed fused HC mix/combine_and_mix hooks")
    return True


# ---------------------------------------------------------------------------
# QSA epilogue integration
# ---------------------------------------------------------------------------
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
        if kv_cache.dtype != torch.bfloat16:
            return None
        if slot.dim() != 1 or int(slot.shape[0]) < M:
            return None
        return slot, kv_cache
    except Exception:
        return None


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
        if not qsa_epilogue.qsa_supported(
            qkv, positions, cos_cache, qw, kw,
            num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, rotary_dim=rotary_dim,
            kv_cache=kv_cache, slot_mapping=slot,
        ):
            return None
        dev = qkv.device
        q_out = torch.empty((M, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev)
        gate_out = torch.empty_like(q_out)
        if kv_cache is not None:
            qsa_epilogue.qsa_epilogue_into(
                qkv, positions, cos_cache, qw, kw, eps, q_out, gate_out,
                k_out=None, v_out=None, kv_cache=kv_cache, slot_mapping=slot,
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
        k_out = torch.empty((M, num_kv_heads * head_dim), dtype=torch.bfloat16, device=dev)
        v_out = torch.empty_like(k_out)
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
        _warn_once("qsa_proj", "track_f: fused QSA epilogue failed; falling back to original", exc_info=True)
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
        logger.exception("track_f: cannot import QSA attention classes")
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
    logger.info("track_f: installed fused QSA epilogue (qk-norm+MRoPE+KV write+gate copy) hook")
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
        logger.info("track_f: hooks not requested (set QWEN4_TRACKF_HC_FUSED / QWEN4_TRACKF_QSA_EPILOGUE)")
    return ok


__all__ = ["install"]
