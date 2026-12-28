"""Share QSA topk_indices_buffer scratch across QSA layers (env-gated).

Each Qwen4 QSA layer registers a private [max_num_batched_tokens, 2052]
int32 selection buffer (~33.6 MiB at 4096 tokens).  All QSA layers run
sequentially on one stream and overwrite the buffer before attention reads it
in the same layer, so sharing one buffer preserves exact semantics while
freeing ~n_layers-1 copies (~0.3 GiB/rank).  Buffers are only shared when
shape/dtype/device match and the tensor is on an accelerator device.
"""
from __future__ import annotations

import gc
import logging
import os

logger = logging.getLogger("qwen4_musa.shared_qsa_buffer")
_INSTALLED = False
_SHARED = {}


def _env_on():
    return os.environ.get("QWEN4_SHARE_QSA_TOPK_BUFFER", "0").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _share_in_model(model):
    if model is None:
        return 0
    try:
        import torch
    except Exception:
        return 0
    shared_count = 0
    for mod in model.modules():
        buf = getattr(mod, "topk_indices_buffer", None)
        if not isinstance(buf, torch.Tensor):
            continue
        if buf.ndim != 2 or buf.shape[1] != 2052 or buf.dtype != torch.int32:
            continue
        if buf.device.type == "cpu":
            continue
        key = (str(buf.device), tuple(buf.shape), buf.dtype)
        shared = _SHARED.get(key)
        if shared is None:
            _SHARED[key] = buf
            shared = buf
        else:
            mod.topk_indices_buffer = shared
            shared_count += 1
    return shared_count


def _wrap_load(cls, attr="load_weights"):
    orig = getattr(cls, attr, None)
    if orig is None:
        return False
    if getattr(orig, "_qwen4_shared_topk_hook", False):
        return True

    def wrapped(self, *args, **kwargs):
        ret = orig(self, *args, **kwargs)
        try:
            n = _share_in_model(self)
            if n:
                try:
                    gc.collect()
                    torch = __import__("torch")
                    if hasattr(torch, "musa"):
                        torch.musa.empty_cache()
                    elif hasattr(torch, "cuda"):
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                logger.warning(
                    "qwen4_musa: shared QSA topk_indices_buffer across %d duplicate layer(s)",
                    n,
                )
        except Exception:
            logger.exception("qwen4_musa: share QSA topk buffer failed")
        return ret

    wrapped._qwen4_shared_topk_hook = True
    setattr(cls, attr, wrapped)
    return True


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _env_on():
        return False
    ok = False
    try:
        import vllm.models.qwen4_exp.nvidia.model as _m
        if hasattr(_m, "Qwen4ExpForConditionalGeneration"):
            ok = _wrap_load(_m.Qwen4ExpForConditionalGeneration) or ok
        for name in ("Qwen4ExpForCausalLM",):
            if hasattr(_m, name):
                ok = _wrap_load(getattr(_m, name)) or ok
    except Exception:
        logger.exception("qwen4_musa: shared topk hook target model import failed")
    try:
        import vllm.models.qwen4_exp.nvidia.mtp as _mtp
        for name in ("Qwen4ExpMTP", "Qwen4ExpMultiTokenPredictor"):
            if hasattr(_mtp, name):
                ok = _wrap_load(getattr(_mtp, name)) or ok
    except Exception:
        logger.exception("qwen4_musa: shared topk hook mtp import failed")
    _INSTALLED = bool(ok)
    if ok:
        logger.warning("qwen4_musa: installed shared QSA topk buffer reuse")
    return _INSTALLED
