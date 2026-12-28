"""draft prenorm: fused MTP draft pre-layer (dual Gemma-RMSNorm + fc_embedding/fc_hidden).

Replaces the two separate draft pre-layer GemmaRMSNorm calls
(``pre_fc_norm_embedding`` over [T, 2048] and ``pre_fc_norm_hidden`` over
[T, hc_count*2048]) with ONE native MUSA kernel launch
(``libdraft_prenorm.so::draft_prenorm_launch``) and directs the two local
full-weight projections straight to ``F.linear`` (requires the MTP draft
fc-local full weights; otherwise falls back to the original forward).

No math change: fp32 variance, (w+1) affine, bf16 rounding, same fp32 reduction
order as retiled HC combine_norm (8 elems/thread -> warp shfl tree -> 8 warps).

Environment
-----------
QWEN4_DRAFT_FUSED_PRENORM: default enabled when install() is called; "0"/off/
false/no disables (original mtp.py forward is used).

Integration (do NOT edit shared plugin)
---------------------------------------
In qwen4_musa/__init__.py register(), after patch_mtp_draft_fc_local:
    try:
        import sys as _sys
        _d = ""
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
        import patch_draft_fused_prenorm as _w6_prenorm
        _w6_prenorm.install()
    except Exception:
        logger.exception("qwen4_musa: failed to install draft prenorm")
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading

import torch
import torch.nn.functional as F

logger = logging.getLogger("qwen4_musa.draft_fused_prenorm")

ENV_ENABLE = "QWEN4_DRAFT_FUSED_PRENORM"
_OFF = ("", "0", "off", "false", "no", "none", "disabled")
_LOCK = threading.Lock()
_INSTALLED = False
_LIB = None
_LIB_LOAD_TRIED = False
from ..paths import lib_path as _lib_path

_LIB_PATH = _lib_path("libdraft_prenorm.so")


def _env_enabled():
    raw = os.environ.get(ENV_ENABLE)
    if raw is None:
        return True
    return raw.strip().lower() not in _OFF


def _load_lib():
    global _LIB, _LIB_LOAD_TRIED
    if _LIB is not None:
        return _LIB
    if _LIB_LOAD_TRIED:
        return None
    _LIB_LOAD_TRIED = True
    try:
        lib = ctypes.CDLL(_LIB_PATH)
        P, I, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.draft_prenorm_launch.argtypes = [P, P, P, P, P, P, I, I, I, Fl, P]
        lib.draft_prenorm_launch.restype = I
        _LIB = lib
    except Exception:
        logger.exception("qwen4_musa: cannot load %s", _LIB_PATH)
        _LIB = None
    return _LIB


def fused_prenorm_fc(norm_e, norm_h, fc_e, fc_h, x_emb, x_hid):
    """Fused dual norm + local fc projections. Returns (emb_out, hid_out) or None.

    x_emb: [T, H] bf16 contiguous; x_hid: [T, hc*H] bf16 contiguous.
    Requires fc_e/fc_h full local weights [H, H] bf16.
    """
    lib = _load_lib()
    if lib is None:
        return None
    we = getattr(norm_e, "weight", None)
    wh = getattr(norm_h, "weight", None)
    fe_w = getattr(fc_e, "weight", None)
    fh_w = getattr(fc_h, "weight", None)
    if any(t is None for t in (we, wh, fe_w, fh_w)):
        return None
    if we.dtype != torch.float32 or wh.dtype != torch.float32:
        return None
    if x_emb.dtype != torch.bfloat16 or x_hid.dtype != torch.bfloat16:
        return None
    if x_emb.dim() != 2 or x_hid.dim() != 2:
        return None
    T, H = x_emb.shape
    hid_dim = wh.numel()
    if we.numel() != H or hid_dim <= 0 or hid_dim % H != 0:
        return None
    if H % 2048 != 0 or hid_dim % 2048 != 0 or T <= 0:
        return None
    if tuple(x_emb.shape) != (T, H) or tuple(x_hid.shape) != (T, hid_dim):
        return None
    if not (x_emb.is_contiguous() and x_hid.is_contiguous()
            and we.is_contiguous() and wh.is_contiguous()):
        return None
    if fe_w.dtype != torch.bfloat16 or fh_w.dtype != torch.bfloat16:
        return None
    if tuple(fe_w.shape) != (H, H) or tuple(fh_w.shape) != (H, H):
        return None
    if fe_w.device != x_emb.device or fh_w.device != x_emb.device:
        return None
    hc = hid_dim // H
    out_e = torch.empty((T, H), dtype=torch.bfloat16, device=x_emb.device)
    out_h = torch.empty((T, hid_dim), dtype=torch.bfloat16, device=x_emb.device)
    stream = torch.musa.current_stream().musa_stream
    eps = float(getattr(norm_e, "variance_epsilon", 1e-6))
    rc = lib.draft_prenorm_launch(
        x_emb.data_ptr(), we.data_ptr(), out_e.data_ptr(),
        x_hid.data_ptr(), wh.data_ptr(), out_h.data_ptr(),
        int(T), int(hid_dim), int(H), ctypes.c_float(eps), ctypes.c_void_p(int(stream)),
    )
    if rc != 0:
        logger.warning("qwen4_musa: draft_prenorm_launch rc=%d; falling back", rc)
        return None
    emb_out = F.linear(out_e, fe_w)
    hid_out = F.linear(out_h.view(T, hc, H), fh_w).flatten(-2)
    return emb_out, hid_out


def _make_patched_forward(orig_forward):
    def forward(self, input_ids, positions, hidden_states=None,
                intermediate_tensors=None, inputs_embeds=None, spec_step_idx=0):
        if not _env_enabled():
            return orig_forward(self, input_ids, positions, hidden_states,
                                intermediate_tensors, inputs_embeds,
                                spec_step_idx=spec_step_idx)
        try:
            from vllm.distributed import get_pp_group
            from vllm.forward_context import (
                get_forward_context, is_forward_context_available,
            )
            if (get_pp_group().is_first_rank and get_pp_group().is_last_rank
                    and not self.use_hc_sequence_parallel
                    and hidden_states is not None):
                if inputs_embeds is None:
                    if input_ids is None:
                        return orig_forward(self, input_ids, positions, hidden_states,
                                            intermediate_tensors, inputs_embeds,
                                            spec_step_idx=spec_step_idx)
                    inputs_embeds = self.embed_tokens(input_ids)
                res = fused_prenorm_fc(
                    self.pre_fc_norm_embedding, self.pre_fc_norm_hidden,
                    self.fc_embedding, self.fc_hidden,
                    inputs_embeds, hidden_states,
                )
                if res is None:
                    return orig_forward(self, input_ids, positions, hidden_states,
                                        intermediate_tensors, inputs_embeds,
                                        spec_step_idx=spec_step_idx)
                emb, hid = res
                current_step_idx = spec_step_idx % self.num_mtp_layers
                layer = self.layers[current_step_idx]
                out_hidden, block_output, injection = layer(
                    hidden_states=hid, prev_block_output=emb,
                    prev_injection=None, positions=positions,
                    input_ids=None, query_start_loc=None, ngram_context=None,
                )
                multi_hidden, sample_hidden_states, _ = (
                    self.hyper_connection_mixer.combine_and_mix(
                        out_hidden, block_output, injection
                    )
                )
                return sample_hidden_states, multi_hidden
        except Exception:
            logger.exception("qwen4_musa: fused draft prenorm forward failed; fallback")
        return orig_forward(self, input_ids, positions, hidden_states,
                            intermediate_tensors, inputs_embeds,
                            spec_step_idx=spec_step_idx)
    return forward


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _env_enabled():
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMultiTokenPredictor
            orig = Qwen4ExpMultiTokenPredictor.forward
            if getattr(orig, "_qwen4_wave6_prenorm", False):
                _INSTALLED = True
                return True
            patched = _make_patched_forward(orig)
            patched._qwen4_wave6_prenorm = True
            Qwen4ExpMultiTokenPredictor.forward = patched
            _INSTALLED = True
            logger.warning("qwen4_musa: installed draft prenorm")
            return True
        except Exception:
            logger.exception("qwen4_musa: failed to install draft fused prenorm")
            return False


__all__ = ["ENV_ENABLE", "install", "fused_prenorm_fc"]
