# SPDX-License-Identifier: Apache-2.0
"""Wave6 draft LM-head / sampling fast path (TP-local 1D greedy argmax).

Drop-in, env-gated patch for MTP/Qwen4 DraftModelSpeculator.sample_draft.
It is process-local: it never edits vLLM or model files and keeps the
original vLLM path as fallback.

Enable with:
    QWEN4_DRAFT_LOCAL_ARGMAX=1

Optional switches:
    QWEN4_DRAFT_LOCAL_ARGMAX_STRICT_GREEDY=1 (default)  only take the fast
        path when all active requests have temperature == 0 (host-side
        sampler mirror). Set 0 to use the fact that upstream sample_draft
        with draft_logits=None always does argmax, at any temperature.
    QWEN4_DRAFT_LMHEAD_CHUNK=0 (default)  if >0, project the local lm_head
        shard in column chunks of this many vocab rows (keeps the [M, chunk]
        logits in L2 instead of materializing [M, 62080]). Requires an
        unquantized floating head; otherwise transparently uses _apply_head.
    QWEN4_DRAFT_INJECT_GET_TOP_TOKENS=1 (default) attach get_top_tokens()
        to Qwen4ExpMTP so upstream use_local_argmax_reduction works too.

Semantics:
  * Exact same greedy argmax as full-vocabulary `compute_logits().argmax(-1)`
    including first-index tie-breaking (torch.max) and first-rank tie-breaking
    across TP shards (lowest vocab id), shard padding excluded, soft_cap and
    scale applied, and draft_id_to_target_id mapping (d2t) applied after
    reduction, identical to the existing plugin helper.
  * Communication is ONE flat contiguous 1D dim=0 all_gather of int32
    [2*N] = [max_val_bits (N), global_id (N)] per rank (N = hidden rows,
    e.g. 3/4/64/192/256), layout [tp, 2, N].  On MUSA the 2D dim=-1 gather
    in upstream LogitsProcessor.get_top_tokens is known to return wrong ids;
    this flat 1D layout avoids that.
  * Graph-safe: fixed shapes, no host sync, no data-dependent Python.
  * Returns None / falls back to the original sample_draft on unsupported
    configs, exceptions, or unexpected collective shape.

Integration (after existing plugin patches are installed, before models load):
  1. copy this file next to patch_lmhead_greedy.py:
       cp wave6_draft_lmhead/draft_lmhead_argmax.py \
          qwen4_moe_plugin/qwen4_moe_plugin_impl/
  2. in qwen4_moe_plugin_impl/__init__.py register(), after
     patch_lmhead_greedy.install() and local_argmax_1d.install():
       if os.environ.get("QWEN4_DRAFT_LOCAL_ARGMAX") == "1":
           try:
               from . import draft_lmhead_argmax as _draft_lmhead
               _draft_lmhead.install()
           except Exception:
               logger.exception("qwen4_moe_plugin: failed to install draft lmhead argmax")

Or without touching the plugin registration, install from a sitecustomize /
entry hook before vLLM creates the speculator:
    import sys; sys.path.insert(0, "/workspace/qwen4_moe_plugin/wave6_draft_lmhead")
    import draft_lmhead_argmax; draft_lmhead_argmax.install()
"""

from __future__ import annotations

import logging
import os
import threading
from functools import wraps

logger = logging.getLogger("qwen4_moe_plugin.wave6.draft_lmhead")

ENV_ENABLE = "QWEN4_DRAFT_LOCAL_ARGMAX"
ENV_STRICT_GREEDY = "QWEN4_DRAFT_LOCAL_ARGMAX_STRICT_GREEDY"
ENV_CHUNK = "QWEN4_DRAFT_LMHEAD_CHUNK"
ENV_INJECT_TOP = "QWEN4_DRAFT_INJECT_GET_TOP_TOKENS"

_TRUTHY = ("1", "true", "yes", "on")
_LOCK = threading.Lock()
_INSTALLED = False
_WARNED = set()
_TORCH = None
_NP = None


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def _parse_chunk_cols() -> int:
    raw = os.environ.get(ENV_CHUNK, "0").strip()
    try:
        value = int(raw)
    except Exception:
        return 0
    return value if value > 0 else 0


def _warn_once(message: str, exc_info: bool = False) -> None:
    if message in _WARNED:
        return
    _WARNED.add(message)
    logger.warning("qwen4_moe_plugin: %s", message, exc_info=exc_info)


def _is_stream_capturing() -> bool:
    torch = _TORCH
    if torch is None:
        return False
    for backend in ("musa", "cuda"):
        mod = getattr(torch, backend, None)
        fn = getattr(mod, "is_current_stream_capturing", None) if mod else None
        if fn is not None:
            try:
                return bool(fn())
            except Exception:
                return False
    return False


def _resolve_head(model):
    if model is None:
        return None, None
    lp = getattr(model, "logits_processor", None)
    lm = getattr(model, "lm_head", None)
    if lp is not None and lm is not None:
        return lp, lm
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        lp = getattr(language_model, "logits_processor", None)
        lm = getattr(language_model, "lm_head", None)
        if lp is not None and lm is not None:
            return lp, lm
    return None, None


def _shard_valid_width(lm, logits_cols: int) -> int:
    try:
        si = lm.shard_indices
        start = int(getattr(si, "org_vocab_start_index", 0))
        end = int(getattr(si, "org_vocab_end_index", start + logits_cols))
        valid = end - start
        if valid <= 0:
            return logits_cols
        if valid < logits_cols:
            return valid
        return logits_cols
    except Exception:
        return logits_cols


def _apply_monotone(torch, logits, lp):
    soft_cap = getattr(lp, "soft_cap", None)
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    scale = float(getattr(lp, "scale", 1.0))
    if scale != 1.0:
        logits = logits * scale
    return logits


def _chunkable(lp, lm, hidden_states, torch) -> bool:
    if getattr(lp, "logits_as_input", False):
        return False
    head_dtype = getattr(lp, "head_dtype", None)
    if head_dtype is not None and head_dtype != hidden_states.dtype:
        return False
    w = getattr(lm, "weight", None)
    if w is None or getattr(w, "ndim", 0) != 2:
        return False
    if not getattr(w, "is_floating_point", lambda: False)():
        return False
    qm = getattr(lm, "quant_method", None)
    qname = type(qm).__name__ if qm is not None else ""
    # Only unquantized heads are sliced; anything else uses _apply_head.
    return qname in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod", "")


def _chunked_local_max(torch, lp, lm, hidden_states, chunk_cols: int):
    """Local [N] (vals, local_idx) via chunked head projection."""
    w = lm.weight
    rows = int(w.shape[0])
    valid_rows = min(rows, _shard_valid_width(lm, rows))
    first = True
    run_vals = None
    run_idx = None
    is_nan_fn = getattr(torch, "isnan", None)
    for c0 in range(0, valid_rows, chunk_cols):
        c1 = min(c0 + chunk_cols, rows, valid_rows)
        # Slice the head weight over vocab columns only; K dim unchanged.
        logits = torch.nn.functional.linear(hidden_states, w[c0:c1])
        logits = _apply_monotone(torch, logits, lp)
        vals, idx = logits.max(dim=-1)
        idx = idx.to(torch.int64) + c0
        if first:
            run_vals, run_idx = vals, idx
            first = False
        else:
            take = vals > run_vals
            if is_nan_fn is not None:
                new_nan = is_nan_fn(vals)
                old_nan = is_nan_fn(run_vals)
                take = take | (new_nan & ~old_nan)
            run_idx = torch.where(take, idx, run_idx)
            run_vals = torch.where(take, vals, run_vals)
    if first:  # zero-width shard: mask everything
        neg_inf = torch.tensor(float("-inf"), dtype=hidden_states.dtype, device=hidden_states.device)
        run_vals = neg_inf.expand(hidden_states.shape[0]).clone()
        run_idx = torch.zeros(hidden_states.shape[0], dtype=torch.int64, device=hidden_states.device)
    return run_vals, run_idx


def _local_argmax(torch, lp, lm, hidden_states, chunk_cols: int):
    """Return (local_max_vals [N], local_idx [N]) for the local vocab shard."""
    use_chunk = (
        chunk_cols > 0
        and hidden_states.shape[0] > 0
        and _chunkable(lp, lm, hidden_states, torch)
    )
    if use_chunk:
        return _chunked_local_max(torch, lp, lm, hidden_states, chunk_cols)
    logits = lp._apply_head(lm, hidden_states, None)
    logits = _apply_monotone(torch, logits, lp)
    cols = int(logits.shape[-1])
    valid = _shard_valid_width(lm, cols)
    if valid < cols:
        # Padding columns are excluded exactly like masking them to -inf,
        # without cloning/writing the logits buffer.
        logits = logits[..., :valid]
    return logits.max(dim=-1)


def _two_gather_reduce(torch, local_vals, global_idx, tp_size: int, group):
    n = int(local_vals.shape[0])
    vals_g = group.all_gather(local_vals.float().contiguous().reshape(-1), dim=0)
    ids_g = group.all_gather(global_idx.to(torch.int32).contiguous().reshape(-1), dim=0)
    if (not isinstance(vals_g, torch.Tensor) or not isinstance(ids_g, torch.Tensor)
            or vals_g.ndim != 1 or ids_g.ndim != 1
            or int(vals_g.shape[0]) != tp_size * n
            or int(ids_g.shape[0]) != tp_size * n):
        return None
    vals_2d = vals_g.contiguous().view(tp_size, n)
    ids_2d = ids_g.contiguous().view(tp_size, n)
    max_rank = vals_2d.argmax(dim=0, keepdim=False)
    return ids_2d.gather(0, max_rank.unsqueeze(0)).squeeze(0).to(torch.int64)


def local_argmax_ids(
    model,
    hidden_states,
    spec_step_idx: int = 0,
    *,
    torch_module=None,
    get_tp_group_fn=None,
    warn_fn=None,
    fallback_fn=None,
    chunk_cols: int | None = None,
):
    """TP-local greedy argmax ids with ONE tiny flat 1D all_gather.

    Pure enough for CPU unit tests (inject torch_module + fake TP group).
    Returns None on unsupported conditions/collective failure so the caller
    can fall back to vLLM's full-logits path.
    """
    torch = torch_module if torch_module is not None else _TORCH
    if torch is None:
        try:
            import torch as _t
            torch = _t
        except Exception:
            return None
    if model is None or hidden_states is None:
        return None
    if hidden_states.ndim != 2:
        return None
    n_rows = int(hidden_states.shape[0])
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)

    lp, lm = _resolve_head(model)
    if lp is None or lm is None:
        return None
    if getattr(lp, "logits_as_input", False):
        return None
    scale = float(getattr(lp, "scale", 1.0))
    if scale <= 0.0 and scale != 1.0:
        return None

    if chunk_cols is None:
        chunk_cols = _parse_chunk_cols()
    local_vals, local_idx = _local_argmax(torch, lp, lm, hidden_states, chunk_cols)
    try:
        start = int(getattr(lm.shard_indices, "org_vocab_start_index", 0))
    except Exception:
        start = 0
    global_idx = local_idx.to(torch.int64) + start
    tp_size = int(getattr(lm, "tp_size", 1) or 1)
    d2t = getattr(model, "draft_id_to_target_id", None)
    if tp_size <= 1:
        if d2t is not None:
            global_idx = global_idx + d2t[global_idx]
        return global_idx.to(torch.int64)

    # ids are packed as int32; bound check for exactness.
    if start + int(getattr(lm.shard_indices, "org_vocab_end_index", start + 248320)) >= (1 << 31):
        if fallback_fn is not None:
            return fallback_fn(model, hidden_states, spec_step_idx)
        return None

    try:
        if get_tp_group_fn is None:
            from vllm.distributed import get_tp_group as _get_tp_group
            get_tp_group_fn = _get_tp_group
        group = get_tp_group_fn()
        vals_f = local_vals.float().contiguous().reshape(-1)
        if int(vals_f.numel()) != n_rows:
            return None
        vals_i32 = vals_f.view(torch.int32)
        ids_i32 = global_idx.to(torch.int32).contiguous().reshape(-1)
        packed = torch.cat([vals_i32, ids_i32], dim=0)
        if (packed.ndim != 1 or int(packed.shape[0]) != 2 * n_rows
                or not packed.is_contiguous()):
            return None
        gathered = group.all_gather(packed, dim=0)
        if (not isinstance(gathered, torch.Tensor) or gathered.ndim != 1
                or int(gathered.shape[0]) != 2 * tp_size * n_rows
                or gathered.dtype != torch.int32):
            if warn_fn is not None:
                warn_fn("unexpected packed 1D all_gather result; trying two-gather fallback")
            top = _two_gather_reduce(torch, local_vals, global_idx, tp_size, group)
            if top is None:
                return None
        else:
            gathered = gathered.contiguous()
            view = gathered.view(tp_size, 2, n_rows)
            vals_bits = view[:, 0, :].contiguous()
            ids = view[:, 1, :].contiguous()
            vals = vals_bits.view(torch.float32)
            max_rank = vals.argmax(dim=0, keepdim=False)
            top = ids.gather(0, max_rank.unsqueeze(0)).squeeze(0).to(torch.int64)
    except Exception:
        if warn_fn is not None:
            warn_fn("draft 1D local-argmax TP reduction failed", exc_info=True)
        return None

    if d2t is not None:
        top = top + d2t[top]
    return top.to(torch.int64)


# ---------------------------------------------------------------------------
# Runtime guards and speculator hooks
# ---------------------------------------------------------------------------


def _all_requests_temp_zero(sampler, input_batch) -> bool:
    if sampler is None or input_batch is None:
        return False
    idx = getattr(input_batch, "idx_mapping_np", None)
    if idx is None or len(idx) == 0:
        return False
    states = getattr(sampler, "sampling_states", None)
    if states is None:
        return False
    try:
        return bool(_NP.all(states.temperature.np[idx] == 0.0))
    except Exception:
        return False


def _draft_fast_ok(speculator, draft_logits) -> bool:
    if draft_logits is not None:
        return False
    if getattr(speculator, "draft_logits", None) is not None:
        return False
    if getattr(speculator, "draft_watermarker", None) is not None:
        return False
    if getattr(speculator, "dp_size", 1) != 1 and not _env_enabled("QWEN4_DP_LOCAL_ARGMAX"):
        return False
    if getattr(speculator, "acceptance_estimator", None) is not None:
        return False
    if getattr(speculator, "enable_adaptive_verification", False):
        return False
    if getattr(speculator, "pcp_manager", None) is not None:
        return False
    vllm_config = getattr(speculator, "vllm_config", None)
    if vllm_config is not None and getattr(vllm_config, "lora_config", None) is not None:
        return False
    spec_config = getattr(speculator, "speculative_config", None)
    if spec_config is not None and getattr(spec_config, "draft_sample_method", None) == "probabilistic":
        return False
    # Do not bypass an active draft EOS/stop-token mask patch.
    mask_sig = getattr(speculator, "_qwen4_draft_stop_mask_sig", None)
    if mask_sig is not None:
        try:
            if bool(mask_sig[0]):
                return False
        except Exception:
            return False

    capturing = bool(getattr(speculator, "_w6_capturing", False)) or _is_stream_capturing()
    if capturing:
        return bool(getattr(speculator, "_w6_capture_local", False))
    if _env_enabled(ENV_STRICT_GREEDY, default=True):
        return bool(getattr(speculator, "_w6_all_greedy_temp", False))
    return True


def _install_sample_patch(GPUModelRunner) -> bool:
    original = GPUModelRunner.sample
    if getattr(original, "_w6_draft_local_argmax_sample", False):
        return True

    @wraps(original)
    def sample(self, hidden_states, input_batch, grammar_output):
        try:
            if getattr(self, "speculator", None) is not None:
                self.speculator._w6_runner = self
                self.speculator._w6_all_greedy_temp = _all_requests_temp_zero(
                    getattr(self, "sampler", None), input_batch
                )
        except Exception:
            pass
        return original(self, hidden_states, input_batch, grammar_output)

    sample._w6_draft_local_argmax_sample = True
    GPUModelRunner.sample = sample
    return True


def _install_draft_patch(DraftModelSpeculator) -> bool:
    original = DraftModelSpeculator.sample_draft
    if getattr(original, "_w6_draft_local_argmax_draft", False):
        return True

    @wraps(original)
    def sample_draft(
        self,
        hidden_states,
        sample_src_positions,
        idx_mapping,
        temperature,
        seeds,
        draft_step,
        draft_logits,
        spec_step_idx: int = 0,
    ):
        if _draft_fast_ok(self, draft_logits):
            try:
                top = local_argmax_ids(
                    self.model, hidden_states, spec_step_idx,
                    torch_module=_TORCH, warn_fn=_warn_once,
                )
                if top is not None and int(top.shape[0]) == int(hidden_states.shape[0]):
                    return top
            except Exception:
                _warn_once(
                    "draft local-argmax fast path failed; falling back to original sample_draft()",
                    exc_info=True,
                )
        return original(
            self, hidden_states, sample_src_positions, idx_mapping,
            temperature, seeds, draft_step, draft_logits, spec_step_idx,
        )

    sample_draft._w6_draft_local_argmax_draft = True
    DraftModelSpeculator.sample_draft = sample_draft
    return True


def _install_speculator_patches(TargetDependentARSpeculator) -> bool:
    original_propose = TargetDependentARSpeculator.propose
    if not getattr(original_propose, "_w6_draft_local_argmax_propose", False):

        @wraps(original_propose)
        def propose(self, *args, **kwargs):
            input_batch = args[0] if args else kwargs.get("input_batch")
            dummy = bool(kwargs.get("dummy_run", False))
            if not dummy and len(args) > 12:
                dummy = bool(args[12])
            allow = False
            if not dummy and input_batch is not None:
                runner = getattr(self, "_w6_runner", None) or getattr(self, "_qwen4_runner", None)
                sampler = getattr(runner, "sampler", None) if runner is not None else None
                allow = _all_requests_temp_zero(sampler, input_batch)
            self._w6_all_greedy_temp = allow
            return original_propose(self, *args, **kwargs)

        propose._w6_draft_local_argmax_propose = True
        TargetDependentARSpeculator.propose = propose

    original_capture = TargetDependentARSpeculator.capture
    if not getattr(original_capture, "_w6_draft_local_argmax_capture", False):

        @wraps(original_capture)
        def capture(self):
            self._w6_capture_local = True
            self._w6_capturing = True
            try:
                return original_capture(self)
            finally:
                self._w6_capturing = False
                self._w6_capture_local = False

        capture._w6_draft_local_argmax_capture = True
        TargetDependentARSpeculator.capture = capture
    return True


def _inject_get_top_tokens() -> bool:
    """Attach get_top_tokens to Qwen4ExpMTP for upstream local-argmax config."""
    if not _env_enabled(ENV_INJECT_TOP, default=True):
        return False
    try:
        from vllm.models.qwen4_exp.nvidia import mtp as _nvidia_mtp
        modules = [_nvidia_mtp]
    except Exception:
        modules = []
    try:
        from vllm.models.qwen4_exp.amd import mtp as _amd_mtp
        modules.append(_amd_mtp)
    except Exception:
        pass
    patched = False
    for mod in modules:
        cls = getattr(mod, "Qwen4ExpMTP", None)
        if cls is None:
            continue
        if "get_top_tokens" in getattr(cls, "__dict__", {}):
            patched = True
            continue

        def get_top_tokens(self, hidden_states, spec_step_idx: int = 0):
            out = local_argmax_ids(
                self, hidden_states, spec_step_idx,
                torch_module=_TORCH, warn_fn=_warn_once,
            )
            if out is None:
                raise RuntimeError(
                    "Qwen4ExpMTP.get_top_tokens local-argmax unavailable"
                )
            return out

        try:
            cls.get_top_tokens = get_top_tokens
            patched = True
        except Exception:
            _warn_once("failed to inject Qwen4ExpMTP.get_top_tokens", exc_info=True)
    return patched


def install() -> bool:
    """Install the env-gated draft LM-head argmax patch."""
    global _INSTALLED, _TORCH, _NP
    if not _env_enabled(ENV_ENABLE, default=False):
        return False
    if _INSTALLED:
        return True
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            import numpy as np
            import torch
            from vllm.v1.worker.gpu.model_runner import GPUModelRunner
            from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
            from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
                TargetDependentARSpeculator,
            )
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to import draft lmhead patch deps")
            return False
        _TORCH = torch
        _NP = np
        try:
            _install_sample_patch(GPUModelRunner)
            _install_draft_patch(DraftModelSpeculator)
            _install_speculator_patches(TargetDependentARSpeculator)
            _inject_get_top_tokens()
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to install draft lmhead argmax patch")
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_moe_plugin: enabled Wave6 draft LM-head local argmax "
            "(1D packed gather, chunk=%d, strict_greedy=%s)",
            _parse_chunk_cols(),
            _env_enabled(ENV_STRICT_GREEDY, default=True),
        )
        return True


__all__ = [
    "ENV_ENABLE",
    "local_argmax_ids",
    "install",
]
