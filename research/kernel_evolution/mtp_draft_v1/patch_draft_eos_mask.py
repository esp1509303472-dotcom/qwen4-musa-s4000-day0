"""Draft-only EOS/stop-token masking for the greedy local-argmax path (Track D).

Purpose
-------
When every request in the active speculative batch has ``ignore_eos=True``
(the benchmark / eval setting), the MTP draft model often proposes the EOS
token; that proposal disagrees with the target's non-EOS argmax and is
rejected.  This patch masks EOS and all per-request stop-token ids out of the
draft's local-argmax logits when (and only when) the entire active batch has
``ignore_eos=True``.  The target model, target argmax, target verification and
all non-greedy paths are untouched, so final generated tokens stay exact.

Compatibility
-------------
* Installs on top of ``patch_lmhead_greedy.py`` (requires
  ``QWEN4_LOCAL_ARGMAX=1`` and that patch installed first).
* Graph-capture safe on MUSA: the draft mask is a persistent device bool
  tensor captured by pointer.  Each draft forward computes
  ``logits.masked_fill(mask.unsqueeze(0), -inf)`` unconditionally; the host
  only flips the tensor's contents before graph replay when the active
  ignore_eos/stop-token signature changes.  There is no device->host sync and
  no allocation inside the captured region.
* Per-request ``ignore_eos`` and stop-token ids are captured in
  ``Sampler.add_request`` on the host (SamplingStates has no ignore_eos
  field).  The active batch is checked through ``input_batch.idx_mapping_np``.
* Masking is enabled by default when this module is installed; set
  ``QWEN4_DRAFT_EOS_MASK=0`` to disable/fallback.

Integration
-----------
In qwen4_moe_plugin_impl/__init__.py register(), immediately after
``_lmhead_patch.install()``::

    if os.environ.get("QWEN4_LOCAL_ARGMAX") == "1":
        try:
            from . import patch_lmhead_greedy as _lmhead_patch
            _lmhead_patch.install()
            if os.environ.get("QWEN4_DRAFT_EOS_MASK", "1").strip().lower() not in ("0","off","false","no","none","disabled"):
                from . import patch_draft_eos_mask as _draft_eos_patch
                _draft_eos_patch.install()
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to install local-argmax/EOS patches")
"""

from __future__ import annotations

import logging
import os
import threading
from functools import wraps

import numpy as np

logger = logging.getLogger("qwen4_moe_plugin.track_d.draft_eos_mask")

ENV_ENABLE = "QWEN4_DRAFT_EOS_MASK"
_OFF = ("", "0", "off", "false", "no", "none", "disabled")

_LOCK = threading.Lock()
_INSTALLED = False
_DISABLED_LOGGED = set()
_ACTIVE_MASK = None  # only non-None while DraftModelSpeculator.sample_draft runs
_ORIG_LOCAL_ARGMAX = None
_LMHEAD = None
_TORCH = None


def _env_enabled(default=True):
    raw = os.environ.get(ENV_ENABLE)
    if raw is None:
        return default
    return raw.strip().lower() not in _OFF


def _warn_once(msg, *args, exc_info=False):
    key = (msg, args)
    if key in _DISABLED_LOGGED:
        return
    _DISABLED_LOGGED.add(key)
    logger.warning("qwen4_moe_plugin: " + msg, *args, exc_info=exc_info)


# ---------------------------------------------------------------------------
# Host-side request metadata capture + mask state
# ---------------------------------------------------------------------------


def _record_request_params(sampler, req_idx, sampling_params):
    try:
        if not hasattr(sampler, "_qwen4_ignore_eos_np"):
            max_reqs = int(sampler.sampling_states.max_num_reqs)
            sampler._qwen4_ignore_eos_np = np.zeros(max_reqs, dtype=bool)
            sampler._qwen4_stop_token_ids = [()] * max_reqs
        sampler._qwen4_ignore_eos_np[int(req_idx)] = bool(
            getattr(sampling_params, "ignore_eos", False)
        )
        ids = set()
        all_stop = getattr(sampling_params, "all_stop_token_ids", None)
        if all_stop:
            ids.update(int(x) for x in all_stop)
        stop_ids = getattr(sampling_params, "stop_token_ids", None)
        if stop_ids:
            ids.update(int(x) for x in stop_ids)
        eos = getattr(sampling_params, "eos_token_id", None)
        if eos is not None:
            ids.add(int(eos))
        sampler._qwen4_stop_token_ids[int(req_idx)] = tuple(sorted(ids))
    except Exception:
        _warn_once("failed to record request ignore_eos/stop tokens", exc_info=True)


def _patch_sampler_add_request():
    try:
        from vllm.v1.worker.gpu.sample.sampler import Sampler
    except Exception:
        logger.warning(
            "qwen4_moe_plugin: Sampler unavailable; draft EOS mask disabled",
            exc_info=True,
        )
        return False
    orig = Sampler.add_request
    if getattr(orig, "_qwen4_draft_eos_mask_patch", False):
        return True

    def add_request(self, req_idx, sampling_params):
        ret = orig(self, req_idx, sampling_params)
        _record_request_params(self, req_idx, sampling_params)
        return ret

    add_request._qwen4_draft_eos_mask_patch = True
    Sampler.add_request = add_request
    return True


def _resolve_draft_shard(model):
    """Return (device, start, end, local_width) for the draft LM head shard."""
    torch = _TORCH
    lp, lm = _LMHEAD._resolve_head(model)
    if lp is None or lm is None:
        return None
    if getattr(lm, "draft_id_to_target_id", None) is not None:
        _warn_once(
            "draft model has draft_id_to_target_id mapping; EOS mask disabled "
            "for this model to avoid masking the wrong draft ids"
        )
        return None
    if getattr(model, "draft_id_to_target_id", None) is not None:
        _warn_once(
            "draft model has draft_id_to_target_id mapping; EOS mask disabled "
            "for this model to avoid masking the wrong draft ids"
        )
        return None
    try:
        si = lm.shard_indices
        start = int(si.org_vocab_start_index)
        end = int(si.org_vocab_end_index)
        width = int(lm.weight.shape[0])
        device = lm.weight.device
        if width <= 0 or end <= start:
            return None
        return device, start, end, width
    except Exception:
        return None


def _ensure_draft_stop_mask(speculator):
    """Allocate the persistent device mask before capture (or on first use)."""
    global _TORCH
    try:
        import torch
    except Exception:
        return None
    _TORCH = torch
    model = getattr(speculator, "model", None)
    if model is None:
        return None
    info = _resolve_draft_shard(model)
    if info is None:
        return None
    device, start, end, width = info
    mask = getattr(speculator, "_qwen4_draft_stop_mask", None)
    meta = getattr(speculator, "_qwen4_draft_stop_mask_meta", None)
    if (
        mask is None
        or not isinstance(mask, torch.Tensor)
        or mask.device != device
        or mask.shape != (width,)
        or meta != (start, end, width)
    ):
        mask = torch.zeros(width, dtype=torch.bool, device=device)
        speculator._qwen4_draft_stop_mask = mask
        speculator._qwen4_draft_stop_mask_meta = (start, end, width)
        speculator._qwen4_draft_stop_mask_sig = None
    return mask


def _active_batch_mask_state(speculator, input_batch):
    """Return (active, stop_ids_tuple) for the active batch, host-only."""
    runner = getattr(speculator, "_qwen4_runner", None)
    if runner is None:
        return False, ()
    sampler = getattr(runner, "sampler", None)
    if sampler is None or input_batch is None:
        return False, ()
    idx = getattr(input_batch, "idx_mapping_np", None)
    if idx is None or len(idx) == 0:
        return False, ()
    ignore = getattr(sampler, "_qwen4_ignore_eos_np", None)
    stop_lists = getattr(sampler, "_qwen4_stop_token_ids", None)
    if ignore is None or stop_lists is None:
        return False, ()
    try:
        if not bool(np.all(ignore[idx])):
            return False, ()
        union = set()
        for req_idx in idx:
            entries = stop_lists[int(req_idx)]
            if entries:
                union.update(entries)
        return True, tuple(sorted(union))
    except Exception:
        return False, ()


def _refresh_draft_stop_mask(speculator, active, stop_ids):
    """Update the persistent device mask contents when the active signature changes."""
    mask = _ensure_draft_stop_mask(speculator)
    if mask is None:
        return
    meta = getattr(speculator, "_qwen4_draft_stop_mask_meta", None)
    if meta is None:
        return
    start, end, width = meta
    sig = (bool(active), tuple(stop_ids))
    if getattr(speculator, "_qwen4_draft_stop_mask_sig", None) == sig:
        return
    torch = _TORCH
    cpu = torch.zeros(width, dtype=torch.bool)
    if active:
        for tid in stop_ids:
            if start <= tid < end:
                local = tid - start
                if 0 <= local < width:
                    cpu[local] = True
    try:
        # Same-stream H2D copy ordered before the next graph replay; only runs
        # when the active request stop-set signature actually changes.
        mask.copy_(cpu.to(mask.device))
        speculator._qwen4_draft_stop_mask_sig = sig
    except Exception:
        _warn_once("failed to update draft EOS/stop mask device tensor", exc_info=True)


# ---------------------------------------------------------------------------
# Masked local argmax (mirrors patch_lmhead_greedy._model_local_argmax_ids)
# ---------------------------------------------------------------------------


def _masked_local_argmax_ids(model, hidden_states, stop_mask):
    torch = _TORCH
    if model is None or hidden_states is None:
        return None
    if hidden_states.ndim != 2:
        return None
    if hidden_states.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)
    lp, lm = _LMHEAD._resolve_head(model)
    if lp is None or lm is None:
        return None
    if getattr(lp, "logits_as_input", False):
        return None
    scale = float(getattr(lp, "scale", 1.0))
    if scale <= 0.0 and scale != 1.0:
        return None
    logits = lp._apply_head(lm, hidden_states, None)
    if getattr(lp, "soft_cap", None) is not None:
        logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
    if scale != 1.0:
        logits = logits * scale
    num_pad = int(getattr(lm.shard_indices, "num_org_vocab_padding", 0) or 0)
    if num_pad > 0:
        logits = logits.clone()
        logits[..., -num_pad:] = -float("inf")
    if stop_mask is not None and stop_mask.numel() == logits.shape[-1]:
        logits = logits.masked_fill(stop_mask.unsqueeze(0), float("-inf"))
    local_vals, local_idx = logits.max(dim=-1)
    start = int(getattr(lm.shard_indices, "org_vocab_start_index", 0))
    global_idx = local_idx.to(torch.int64) + start
    tp_size = int(getattr(lm, "tp_size", 1) or 1)
    d2t = getattr(model, "draft_id_to_target_id", None)
    if tp_size <= 1:
        if d2t is not None:
            global_idx = global_idx + d2t[global_idx]
        return global_idx.to(torch.int64)
    try:
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        vals_g = group.all_gather(local_vals.float().unsqueeze(-1), dim=-1)
        idx_g = group.all_gather(global_idx.to(torch.int32).unsqueeze(-1), dim=-1)
        max_rank = vals_g.argmax(dim=-1, keepdim=True)
        top = idx_g.gather(-1, max_rank).squeeze(-1).to(torch.int64)
    except Exception:
        _LMHEAD._warn_once("manual local-argmax TP reduction failed", exc_info=True)
        return None
    if d2t is not None:
        top = top + d2t[top]
    return top.to(torch.int64)


def _patched_local_argmax_ids(model, hidden_states, spec_step_idx=0):
    mask = _ACTIVE_MASK
    if mask is None:
        return _ORIG_LOCAL_ARGMAX(model, hidden_states, spec_step_idx)
    return _masked_local_argmax_ids(model, hidden_states, mask)


# ---------------------------------------------------------------------------
# Speculator hooks
# ---------------------------------------------------------------------------


def _patch_speculator():
    global _ACTIVE_MASK
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
        TargetDependentARSpeculator,
    )

    orig_sample_draft = DraftModelSpeculator.sample_draft
    if not getattr(orig_sample_draft, "_qwen4_draft_eos_mask_sample", False):

        @wraps(orig_sample_draft)
        def sample_draft(self, *args, **kwargs):
            global _ACTIVE_MASK
            mask = getattr(self, "_qwen4_draft_stop_mask", None)
            prev = _ACTIVE_MASK
            _ACTIVE_MASK = mask
            try:
                return orig_sample_draft(self, *args, **kwargs)
            finally:
                _ACTIVE_MASK = prev

        sample_draft._qwen4_draft_eos_mask_sample = True
        DraftModelSpeculator.sample_draft = sample_draft

    orig_propose = TargetDependentARSpeculator.propose
    if not getattr(orig_propose, "_qwen4_draft_eos_mask_propose", False):

        @wraps(orig_propose)
        def propose(self, *args, **kwargs):
            try:
                input_batch = args[0] if args else kwargs.get("input_batch")
                dummy = bool(kwargs.get("dummy_run", False))
                if not dummy and len(args) > 12:
                    dummy = bool(args[12])
                if not dummy and input_batch is not None:
                    _ensure_draft_stop_mask(self)
                    active, stop_ids = _active_batch_mask_state(self, input_batch)
                    _refresh_draft_stop_mask(self, active, stop_ids)
            except Exception:
                _warn_once("draft EOS mask propose refresh failed", exc_info=True)
            return orig_propose(self, *args, **kwargs)

        propose._qwen4_draft_eos_mask_propose = True
        TargetDependentARSpeculator.propose = propose

    orig_capture = TargetDependentARSpeculator.capture
    if not getattr(orig_capture, "_qwen4_draft_eos_mask_capture", False):

        @wraps(orig_capture)
        def capture(self):
            try:
                mask = _ensure_draft_stop_mask(self)
                if mask is not None:
                    mask.zero_()
                    self._qwen4_draft_stop_mask_sig = None
            except Exception:
                _warn_once("draft EOS mask pre-capture setup failed", exc_info=True)
            return orig_capture(self)

        capture._qwen4_draft_eos_mask_capture = True
        TargetDependentARSpeculator.capture = capture
    return True


def _find_lmhead_module():
    candidates = []
    # Copied into qwen4_moe_plugin_impl next to patch_lmhead_greedy.py.
    try:
        from . import patch_lmhead_greedy as _rel  # type: ignore

        candidates.append(_rel)
    except Exception:
        pass
    for name in (
        "qwen4_moe_plugin_impl.patch_lmhead_greedy",
        "qwen4_moe_plugin.patch_lmhead_greedy",
        "patch_lmhead_greedy",
    ):
        try:
            mod = __import__(name, fromlist=["*"])
            candidates.append(mod)
        except Exception:
            continue
    import sys as _sys

    for mod in list(_sys.modules.values()):
        if mod is None:
            continue
        if hasattr(mod, "_model_local_argmax_ids") and hasattr(mod, "_INSTALLED"):
            candidates.append(mod)
    for mod in candidates:
        if hasattr(mod, "_model_local_argmax_ids") and getattr(mod, "_INSTALLED", False):
            return mod
    return None


def install(lmhead_patch=None):
    global _INSTALLED, _LMHEAD, _ORIG_LOCAL_ARGMAX, _TORCH
    if _INSTALLED:
        return True
    if not _env_enabled(default=True):
        logger.warning(
            "qwen4_moe_plugin: %s=0; draft EOS mask disabled", ENV_ENABLE
        )
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            import torch
        except Exception:
            logger.warning(
                "qwen4_moe_plugin: torch unavailable; draft EOS mask not installed",
                exc_info=True,
            )
            return False
        _lmhead = lmhead_patch if lmhead_patch is not None else _find_lmhead_module()
        if _lmhead is None:
            logger.warning(
                "qwen4_moe_plugin: patch_lmhead_greedy not importable/installed; "
                "draft EOS mask not installed"
            )
            return False
        if not getattr(_lmhead, "_INSTALLED", False):
            logger.warning(
                "qwen4_moe_plugin: patch_lmhead_greedy must be installed before "
                "patch_draft_eos_mask; skipping"
            )
            return False
        try:
            _TORCH = torch
            _LMHEAD = _lmhead
            _ORIG_LOCAL_ARGMAX = _lmhead._model_local_argmax_ids
            _lmhead._model_local_argmax_ids = _patched_local_argmax_ids
            if not _patch_sampler_add_request():
                return False
            _patch_speculator()
        except Exception:
            logger.exception(
                "qwen4_moe_plugin: failed to install draft EOS mask patch"
            )
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_moe_plugin: installed draft EOS/stop-token mask for "
            "all-ignore_eos greedy batches"
        )
        return True


__all__ = ["ENV_ENABLE", "install"]
