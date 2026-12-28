# SPDX-License-Identifier: Apache-2.0
"""Runtime greedy local-argmax fast path for Qwen4 target/MTP sampling.

Enable with ``QWEN4_LOCAL_ARGMAX=1`` and call ``install()`` from the plugin
registration path.  The patch is process-local and read-only with respect to
vLLM and model files.

For deterministic greedy requests it replaces the full-vocabulary TP logits
all-gather with the existing ``LogitsProcessor.get_top_tokens`` local-argmax
reduction, which communicates only a small ``[num_tokens, 2]`` (value, token
id) tensor.  Non-greedy requests, logprobs, penalties, bad words, logit bias,
allowed-token-id lists, structured outputs, LoRA, watermarking, adaptive
verification, and mixed-temperature batches keep the original vLLM paths.
"""

from __future__ import annotations

import logging
import os
import threading
from functools import wraps

logger = logging.getLogger("qwen4_musa.lmhead_greedy")

ENV_ENABLE = "QWEN4_LOCAL_ARGMAX"

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False
_WARNED: set[str] = set()
_WARN_LOCK = threading.Lock()

_torch = None
_np = None
_BatchExecutionDescriptor = None
_CUDAGraphMode = None
_SamplerOutput = None
_get_num_sampled_and_rejected = None
_gather_draft_sampled = None
_RejectionSampler = None
_DraftModelSpeculator = None


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _warn_once(message: str, exc_info: bool = False) -> None:
    if message in _WARNED:
        return
    with _WARN_LOCK:
        if message in _WARNED:
            return
        _WARNED.add(message)
    logger.warning("qwen4_musa: %s", message, exc_info=exc_info)


def _is_stream_capturing() -> bool:
    torch = _torch
    if torch is None:
        return False
    musa = getattr(torch, "musa", None)
    fn = getattr(musa, "is_current_stream_capturing", None) if musa is not None else None
    if fn is None:
        cuda = getattr(torch, "cuda", None)
        fn = getattr(cuda, "is_current_stream_capturing", None) if cuda is not None else None
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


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
        return bool(_np.all(states.temperature.np[idx] == 0.0))
    except Exception:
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


def _model_local_argmax_ids(model, hidden_states, spec_step_idx: int = 0):
    """Return global greedy token ids without all-gathering full vocab logits."""
    torch = _torch
    if model is None or hidden_states is None:
        return None
    if hidden_states.ndim != 2:
        return None
    if hidden_states.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=hidden_states.device)

    lp, lm = _resolve_head(model)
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
        _warn_once("manual local-argmax TP reduction failed", exc_info=True)
        return None

    if d2t is not None:
        top = top + d2t[top]

    return top.to(torch.int64)


def _can_fast_target(runner, input_batch, grammar_output) -> bool:
    if grammar_output is not None:
        return False
    if getattr(input_batch, "has_structured_output_reqs", False):
        return False
    if getattr(input_batch, "num_reqs", 0) <= 0:
        return False
    if getattr(runner, "batch_sharder", None) is not None:
        return False
    if getattr(runner, "lora_config", None) is not None:
        return False
    if getattr(runner, "pcp_manager", None) is not None:
        return False
    if getattr(runner, "adaptive_verification", None) is not None:
        return False
    if getattr(runner, "ubatch_runner", None) is not None:
        return False

    sampler = getattr(runner, "sampler", None)
    if sampler is None:
        return False
    vllm_config = getattr(runner, "vllm_config", None)
    if vllm_config is not None and getattr(vllm_config, "watermark_config", None) is not None:
        return False
    if getattr(sampler, "return_sampling_mask", False):
        return False
    if getattr(sampler, "compute_nans", False):
        return False
    if getattr(sampler, "trace_replay_state", None) is not None:
        return False
    if getattr(sampler, "watermarking", None) is not None:
        return False

    idx = getattr(input_batch, "idx_mapping_np", None)
    if idx is None or len(idx) == 0:
        return False
    states = getattr(sampler, "sampling_states", None)
    if states is None:
        return False
    if not _all_requests_temp_zero(sampler, input_batch):
        return False

    needs = getattr(sampler, "needs_logits_processing", None)
    if needs is None or _np.any(needs[idx]):
        return False

    try:
        if sampler.get_logprobs_dims(idx) is not None:
            return False
        if not _np.all(states.top_p.np[idx] == 1.0):
            return False
        if not _np.all(states.min_p.np[idx] == 0.0):
            return False
        vocab_size = int(getattr(states, "vocab_size", 0))
        top_k = states.top_k.np[idx]
        if vocab_size <= 0 or not _np.all((top_k <= 0) | (top_k >= vocab_size)):
            return False
    except Exception:
        return False

    num_draft = int(getattr(input_batch, "num_draft_tokens", 0) or 0)
    if num_draft > 0:
        rejection_sampler = getattr(runner, "rejection_sampler", None)
        speculator = getattr(runner, "speculator", None)
        if rejection_sampler is None or not isinstance(rejection_sampler, _RejectionSampler):
            return False
        if speculator is None or not isinstance(speculator, _DraftModelSpeculator):
            return False
        if getattr(speculator, "draft_logits", None) is not None:
            return False
        if getattr(rejection_sampler, "synthetic_conditional_rates", None) is not None:
            return False
        if getattr(rejection_sampler, "enable_adaptive_verification", False):
            return False

    model = getattr(runner, "model", None)
    if model is None:
        return False
    if _resolve_head(model) is None and not callable(getattr(model, "get_top_tokens", None)):
        return False
    return True


def _greedy_verify(input_batch, target_argmax, runner):
    """Greedy verification equivalent to rejection_sample's temp==0 branch."""
    torch = _torch
    device = target_argmax.device
    num_logits = int(target_argmax.shape[0])
    num_reqs = int(input_batch.num_reqs)
    cu = input_batch.cu_num_logits
    cu_np = input_batch.cu_num_logits_np

    draft_sampled, _ = _gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        runner.sampler.req_states.prefill_len.gpu,
    )

    starts = cu[:-1].to(torch.int64)
    ends = cu[1:].to(torch.int64)
    max_draft = max(0, int((_np.diff(cu_np) - 1).max()))
    last_logit = max(0, num_logits - 1)

    still_accepting = torch.ones(num_reqs, dtype=torch.bool, device=device)
    accepted = torch.zeros(num_reqs, dtype=torch.int64, device=device)

    for i in range(max_draft):
        rows = starts + i
        valid = (rows + 1) < ends
        row_idx = rows.clamp(0, last_logit)
        next_idx = (rows + 1).clamp(0, last_logit)
        target_tok = target_argmax[row_idx]
        draft_tok = draft_sampled[next_idx].to(torch.int64)
        step_accepted = (
            still_accepting
            & valid
            & (draft_tok >= 0)
            & (draft_tok == target_tok)
        )
        accepted = accepted + step_accepted.to(torch.int64)
        still_accepting = still_accepting & step_accepted

    speculator = getattr(runner, "speculator", None)
    num_spec_steps = 0
    if speculator is not None:
        num_spec_steps = int(getattr(speculator, "num_speculative_steps", 0) or 0)
    if num_spec_steps <= 0:
        num_spec_steps = int(
            getattr(runner, "num_speculative_steps", max_draft) or max_draft
        )
    width = max(num_spec_steps, max_draft) + 1

    columns = []
    for i in range(width):
        target_tok = target_argmax[(starts + i).clamp(0, last_logit)]
        draft_tok = draft_sampled[(starts + i + 1).clamp(0, last_logit)].to(
            torch.int64
        )
        take_draft = i < accepted
        take_target = i == accepted
        columns.append(
            torch.where(
                take_draft,
                draft_tok,
                torch.where(take_target, target_tok, torch.zeros_like(target_tok)),
            )
        )
    sampled = torch.stack(columns, dim=1)
    num_sampled = (accepted + 1).to(torch.int32)
    return sampled, num_sampled


def _fast_target_sample(runner, hidden_states, input_batch):
    sample_hidden_states = hidden_states[input_batch.logits_indices]
    target_argmax = _model_local_argmax_ids(runner.model, sample_hidden_states, 0)
    if target_argmax is None:
        return None
    num_draft = int(getattr(input_batch, "num_draft_tokens", 0) or 0)
    if num_draft == 0:
        sampled = target_argmax.view(-1, 1).to(_torch.int64)
        num_sampled = input_batch.seq_lens.new_ones(input_batch.num_reqs)
    else:
        sampled, num_sampled = _greedy_verify(input_batch, target_argmax, runner)

    num_sampled, num_rejected = _get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        runner.sampler.req_states.prefill_len.gpu,
    )
    output = _SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
    return output, num_sampled, num_rejected


def _install_sample_patch(GPUModelRunner) -> None:
    original = GPUModelRunner.sample
    if getattr(original, "_qwen4_local_argmax_sample", False):
        return

    @wraps(original)
    def sample(self, hidden_states, input_batch, grammar_output):
        try:
            if self.speculator is not None:
                self.speculator._qwen4_runner = self
                if self.sampler is not None:
                    self.speculator._qwen4_all_greedy_temp = _all_requests_temp_zero(
                        self.sampler, input_batch
                    )
            if _can_fast_target(self, input_batch, grammar_output):
                result = _fast_target_sample(self, hidden_states, input_batch)
                if result is not None:
                    return result
        except Exception:
            _warn_once(
                "target local-argmax fast path failed; falling back to original sample()",
                exc_info=True,
            )
        return original(self, hidden_states, input_batch, grammar_output)

    sample._qwen4_local_argmax_sample = True
    GPUModelRunner.sample = sample


def _draft_fast_ok(speculator, draft_logits) -> bool:
    if draft_logits is not None:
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

    if getattr(speculator, "_qwen4_capturing", False):
        return bool(getattr(speculator, "_qwen4_capture_local", False))
    if _is_stream_capturing():
        return bool(getattr(speculator, "_qwen4_capture_local", False))
    return bool(getattr(speculator, "_qwen4_all_greedy_temp", False))


def _install_draft_patch(DraftModelSpeculator) -> None:
    original = DraftModelSpeculator.sample_draft
    if getattr(original, "_qwen4_local_argmax_draft", False):
        return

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
                top = _model_local_argmax_ids(
                    self.model, hidden_states, spec_step_idx=spec_step_idx
                )
                if top is not None and top.shape[0] == hidden_states.shape[0]:
                    return top
            except Exception:
                _warn_once(
                    "draft local-argmax fast path failed; falling back to original sample_draft()",
                    exc_info=True,
                )
        return original(
            self,
            hidden_states,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
            spec_step_idx,
        )

    sample_draft._qwen4_local_argmax_draft = True
    DraftModelSpeculator.sample_draft = sample_draft


def _install_dispatch_patch(CudaGraphManager) -> None:
    original = CudaGraphManager.dispatch
    if getattr(original, "_qwen4_local_argmax_dispatch", False):
        return

    @wraps(original)
    def dispatch(
        self,
        num_reqs,
        num_tokens,
        uniform_token_count,
        num_active_loras,
        max_query_len=None,
        num_ubatches=1,
    ):
        if getattr(self, "_qwen4_allow_graph", True) is False:
            return _BatchExecutionDescriptor(
                cg_mode=_CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return original(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    dispatch._qwen4_local_argmax_dispatch = True
    CudaGraphManager.dispatch = dispatch


def _install_speculator_patches(TargetDependentARSpeculator) -> None:
    original_propose = TargetDependentARSpeculator.propose
    if not getattr(original_propose, "_qwen4_local_argmax_propose", False):

        @wraps(original_propose)
        def propose(self, *args, **kwargs):
            input_batch = args[0] if args else kwargs.get("input_batch")
            dummy = bool(kwargs.get("dummy_run", False))
            if not dummy and len(args) > 12:
                dummy = bool(args[12])

            allow = False
            if not dummy and input_batch is not None:
                runner = getattr(self, "_qwen4_runner", None)
                sampler = getattr(runner, "sampler", None) if runner is not None else None
                allow = _all_requests_temp_zero(sampler, input_batch)
            self._qwen4_all_greedy_temp = allow

            managers = [
                getattr(self, "prefill_cudagraph_manager", None),
                getattr(self, "decode_cudagraph_manager", None),
            ]
            saved = []
            for manager in managers:
                if manager is None:
                    continue
                saved.append((manager, getattr(manager, "_qwen4_allow_graph", None)))
                manager._qwen4_allow_graph = allow
            try:
                return original_propose(self, *args, **kwargs)
            finally:
                for manager, old in saved:
                    if old is None:
                        try:
                            delattr(manager, "_qwen4_allow_graph")
                        except Exception:
                            pass
                    else:
                        manager._qwen4_allow_graph = old

        propose._qwen4_local_argmax_propose = True
        TargetDependentARSpeculator.propose = propose

    original_capture = TargetDependentARSpeculator.capture
    if not getattr(original_capture, "_qwen4_local_argmax_capture", False):

        @wraps(original_capture)
        def capture(self):
            self._qwen4_capture_local = True
            self._qwen4_capturing = True
            try:
                return original_capture(self)
            finally:
                self._qwen4_capturing = False
                self._qwen4_capture_local = False

        capture._qwen4_local_argmax_capture = True
        TargetDependentARSpeculator.capture = capture


def install() -> bool:
    """Install the greedy local-argmax patches when QWEN4_LOCAL_ARGMAX is on."""
    global _INSTALLED
    global _torch, _np
    global _BatchExecutionDescriptor, _CUDAGraphMode, _SamplerOutput
    global _get_num_sampled_and_rejected, _gather_draft_sampled
    global _RejectionSampler, _DraftModelSpeculator

    if not _env_enabled(ENV_ENABLE):
        return False
    if _INSTALLED:
        return True

    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        try:
            import numpy as np
            import torch
            from vllm.config.compilation import CUDAGraphMode
            from vllm.v1.worker.gpu.cudagraph_utils import (
                BatchExecutionDescriptor,
                CudaGraphManager,
            )
            from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
            from vllm.v1.worker.gpu.model_runner import GPUModelRunner
            from vllm.v1.worker.gpu.sample.output import SamplerOutput
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                RejectionSampler,
                gather_draft_sampled,
            )
            from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
            from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
                TargetDependentARSpeculator,
            )
        except Exception:
            logger.exception(
                "qwen4_musa: failed to import local-argmax patch dependencies"
            )
            return False

        _torch = torch
        _np = np
        _BatchExecutionDescriptor = BatchExecutionDescriptor
        _CUDAGraphMode = CUDAGraphMode
        _SamplerOutput = SamplerOutput
        _get_num_sampled_and_rejected = get_num_sampled_and_rejected
        _gather_draft_sampled = gather_draft_sampled
        _RejectionSampler = RejectionSampler
        _DraftModelSpeculator = DraftModelSpeculator

        try:
            _install_sample_patch(GPUModelRunner)
            _install_draft_patch(DraftModelSpeculator)
            _install_dispatch_patch(CudaGraphManager)
            _install_speculator_patches(TargetDependentARSpeculator)
        except Exception:
            logger.exception(
                "qwen4_musa: failed to install local-argmax patch"
            )
            return False

        _INSTALLED = True
        logger.warning(
            "qwen4_musa: enabled greedy local-argmax target/MTP fast path "
            "(QWEN4_LOCAL_ARGMAX=1)"
        )
        return True


__all__ = ["ENV_ENABLE", "install"]
