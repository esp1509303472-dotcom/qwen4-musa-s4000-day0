"""MTP draft-only expert routing slim + padding-free decode GEMV (Track D).

Environment switches
--------------------
QWEN4_MTP_DRAFT_TOPK
    Integer >= 1 and < the configured draft top-k (8 for Qwen4).  Truncates
    ONLY the MTP draft model's MoE routers (``Qwen4ExpMTP`` layers) to this
    top-k and re-normalizes the selected weights (router.renormalize=True,
    which is already True for Qwen4).  The target model is never modified.
    Unset / 0 / off disables the patch.
QWEN4_MTP_DRAFT_MOE_GEMV
    Default "1" once QWEN4_MTP_DRAFT_TOPK is active.  Forces only the marked
    MTP draft MoE layers through the padding-free S4000_ops.fused_moe_gemv
    path when the draft batch has <= QWEN4_MTP_DRAFT_MOE_GEMV_MAX_TOKENS
    tokens (default 256; draft decode graphs are <= max_num_seqs).  Set "0"
    to keep the normal S4000 mutlass BLOCK_M=32 path (still with slim routing).
QWEN4_MTP_DRAFT_MOE_GEMV_MAX_TOKENS
    Token threshold for the draft gemv path (default 256).  Larger draft
    prefill batches keep mutlass; small decode batches use gemv.

Safety model
------------
The target model's logits and greedy verification are untouched, so final
output tokens remain exact under the target's verification.  Draft routing
is approximated by taking the top-K' experts of the same full-vocabulary
router logits and re-normalizing their softmax probabilities:
    w_j = exp(l_j) / sum_{i in topK'} exp(l_i)
which is exactly what FusedTopKRouter(top_k=K', renormalize=True) computes.

Graph capture
-------------
Both router.top_k and the draft-gemv decision are Python-static attributes /
shapes fixed before graph capture, so replay executes the same kernels.
The S4000 gemv path is selected at capture time only for small draft batches
and uses only shape/static checks (no host sync).

Integration
-----------
In qwen4_moe_plugin_impl/__init__.py register(), before the service creates
models::

    if os.environ.get("QWEN4_MTP_DRAFT_TOPK"):
        try:
            from . import patch_mtp_draft_topk as _mtp_topk
            _mtp_topk.install()
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to install MTP draft top-k patch")
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger("qwen4_moe_plugin.track_d.mtp_draft_topk")

ENV_TOPK = "QWEN4_MTP_DRAFT_TOPK"
ENV_GEMV = "QWEN4_MTP_DRAFT_MOE_GEMV"
ENV_GEMV_MAX_TOKENS = "QWEN4_MTP_DRAFT_MOE_GEMV_MAX_TOKENS"
DEFAULT_GEMV_MAX_TOKENS = 256

_OFF = ("", "0", "off", "false", "no", "none", "disabled")
_TRUTHY = ("1", "true", "yes", "on")

_LOCK = threading.Lock()
_INSTALLED = False
_DRAFT_GEMV_ENABLED = True
_DRAFT_GEMV_MAX_TOKENS = DEFAULT_GEMV_MAX_TOKENS
_WARNED = set()
_TORCH = None
_MOE_ACTIVATION = None
_RESIZE_CACHE = None
_MOE_ALIGN_BLOCK_SIZE = None
_FUSED_MOE_GEMV = None
_TRITON_MOE = None


def _warn_once(msg, *args, exc_info=False):
    key = (msg, args)
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning("qwen4_moe_plugin: " + msg, *args, exc_info=exc_info)


def _env_enabled(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def _parse_topk():
    raw = os.environ.get(ENV_TOPK)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in _OFF:
        return None
    try:
        k = int(value)
    except Exception:
        logger.warning(
            "qwen4_moe_plugin: ignoring invalid %s=%r (expected integer >= 1)",
            ENV_TOPK,
            raw,
        )
        return None
    if k < 1:
        logger.warning(
            "qwen4_moe_plugin: ignoring invalid %s=%r (expected integer >= 1)",
            ENV_TOPK,
            raw,
        )
        return None
    return k


def _parse_gemv_max_tokens():
    raw = os.environ.get(ENV_GEMV_MAX_TOKENS)
    if raw is None or not raw.strip():
        return DEFAULT_GEMV_MAX_TOKENS
    try:
        value = int(raw.strip())
    except Exception:
        logger.warning(
            "qwen4_moe_plugin: invalid %s=%r; using default %d",
            ENV_GEMV_MAX_TOKENS,
            raw,
            DEFAULT_GEMV_MAX_TOKENS,
        )
        return DEFAULT_GEMV_MAX_TOKENS
    if value < 0:
        logger.warning(
            "qwen4_moe_plugin: negative %s=%r; using default %d",
            ENV_GEMV_MAX_TOKENS,
            raw,
            DEFAULT_GEMV_MAX_TOKENS,
        )
        return DEFAULT_GEMV_MAX_TOKENS
    return value


def _mark_object(obj, topk, marked, *, is_router=False):
    if obj is None or id(obj) in marked:
        return
    marked.add(id(obj))
    try:
        setattr(obj, "_qwen4_mtp_draft_topk", topk)
    except Exception:
        pass
    if is_router:
        try:
            old = int(getattr(obj, "top_k", topk))
        except Exception:
            old = topk
        if old < topk:
            logger.warning(
                "qwen4_moe_plugin: MTP router top_k=%s < requested %s; keeping %s",
                old,
                topk,
                old,
            )
            try:
                setattr(obj, "_qwen4_mtp_draft_topk", old)
            except Exception:
                pass
            return
        try:
            original = int(getattr(obj, "_qwen4_mtp_draft_orig_top_k", old))
            setattr(obj, "_qwen4_mtp_draft_orig_top_k", original)
            obj.top_k = topk
            # Qwen4 uses softmax + renormalize; ensure normalization over the
            # truncated top-K' when a router exposes the flag.
            if hasattr(obj, "renormalize"):
                obj.renormalize = True
            setattr(obj, "_qwen4_mtp_draft_topk", topk)
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to slim MTP router top_k")


def _mark_moe_runner(experts, topk):
    """Mark an MTP MoE runner and all objects on its routing/experts path."""
    if experts is None:
        return 0
    marked = set()
    # Router object is a plain Python object, not an nn.Module submodule.
    router = getattr(experts, "router", None)
    if router is not None:
        _mark_object(router, topk, marked, is_router=True)
    _mark_object(experts, topk, marked)
    routed = getattr(experts, "routed_experts", None)
    _mark_object(routed, topk, marked)
    qm = getattr(routed, "quant_method", None) if routed is not None else None
    stack = [qm]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in marked:
            continue
        _mark_object(obj, topk, marked)
        for attr in ("moe_kernel", "old_quant_method", "fused_experts"):
            sub = getattr(obj, attr, None)
            if sub is not None and id(sub) not in marked:
                stack.append(sub)
    return 1


def apply_to_model(model, topk):
    """Public helper (also used by tests): mark all MTP layers in a draft model."""
    if model is None:
        return 0
    predictor = getattr(model, "model", model)
    layers = getattr(predictor, "layers", None)
    if layers is None:
        return 0
    count = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        count += _mark_moe_runner(experts, topk)
    return count


def _patch_predictor_create(topk):
    """Wrap Qwen4ExpMultiTokenPredictor.__init__ to mark only MTP layers."""
    from vllm.models.qwen4_exp.nvidia import mtp as mtp_mod

    predictor_cls = getattr(mtp_mod, "Qwen4ExpMultiTokenPredictor", None)
    if predictor_cls is None:
        return False
    orig_init = predictor_cls.__init__
    if getattr(orig_init, "_qwen4_mtp_draft_topk_patch", False):
        return True

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            count = apply_to_model(self, topk)
            logger.warning(
                "qwen4_moe_plugin: MTP draft router top-k slimmed to %d for %d "
                "draft MoE layer(s) (target untouched)",
                topk,
                count,
            )
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to mark MTP draft layers")

    patched_init._qwen4_mtp_draft_topk_patch = True
    predictor_cls.__init__ = patched_init
    return True


def _should_use_draft_gemv(
    self,
    output,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    a1q_scale,
    a2_scale,
    workspace13,
    workspace2,
):
    torch = _TORCH
    if torch is None or _MOE_ACTIVATION is None or _FUSED_MOE_GEMV is None:
        return False
    if not _DRAFT_GEMV_ENABLED or _TRITON_MOE is None:
        return False
    if not getattr(_TRITON_MOE, "use_mp22_fused_moe", False):
        return False
    if getattr(self, "_qwen4_mtp_draft_topk", None) is None:
        return False
    if not isinstance(hidden_states, torch.Tensor):
        return False
    if hidden_states.dim() != 2 or not hidden_states.is_contiguous():
        return False
    if hidden_states.dtype not in (torch.bfloat16, torch.float16):
        return False
    if activation != _MOE_ACTIVATION.SILU:
        return False
    try:
        num_tokens = int(hidden_states.size(0))
        if num_tokens <= 0 or num_tokens > _DRAFT_GEMV_MAX_TOKENS:
            return False
        if int(hidden_states.size(-1)) <= 0:
            return False
    except Exception:
        return False
    if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return False
    if w1.dim() != 3 or w2.dim() != 3:
        return False
    if w1.dtype != hidden_states.dtype or w2.dtype != hidden_states.dtype:
        return False
    if w1.device != hidden_states.device or w2.device != hidden_states.device:
        return False
    if not w1.is_contiguous() or not w2.is_contiguous():
        return False
    if w1.stride(-1) != 1 or w2.stride(-1) != 1:
        return False
    experts, n_dim, k_dim = int(w1.size(0)), int(w1.size(1)), int(w1.size(2))
    if experts <= 0 or n_dim <= 0 or k_dim <= 0:
        return False
    if n_dim % 2 != 0:
        return False
    if int(hidden_states.size(-1)) != k_dim:
        return False
    if int(w2.size(0)) != experts or int(w2.size(1)) != k_dim:
        return False
    if int(w2.size(2)) != n_dim // 2:
        return False
    if not isinstance(topk_ids, torch.Tensor) or not isinstance(topk_weights, torch.Tensor):
        return False
    if topk_ids.dim() != 2 or topk_ids.dtype != torch.int32:
        return False
    if topk_ids.size(0) != num_tokens or topk_ids.size(1) <= 0:
        return False
    if not topk_ids.is_contiguous():
        return False
    if topk_weights.shape != topk_ids.shape or not topk_weights.is_contiguous():
        return False
    if topk_ids.device != hidden_states.device or topk_weights.device != hidden_states.device:
        return False
    if not isinstance(output, torch.Tensor):
        return False
    if tuple(output.shape) != (num_tokens, k_dim):
        return False
    if output.dtype != hidden_states.dtype or not output.is_contiguous():
        return False
    if output.device != hidden_states.device:
        return False
    if not isinstance(workspace13, torch.Tensor) or not isinstance(workspace2, torch.Tensor):
        return False
    if workspace13.device != hidden_states.device or workspace2.device != hidden_states.device:
        return False
    # Unquantized BF16/FP16 only; the S4000 W4A16 bridge handles its own path.
    qc = getattr(self, "quant_config", None)
    if qc is None:
        return False
    for flag in (
        "use_fp8_w8a8",
        "use_int8_w8a8",
        "use_int8_w8a16",
        "use_int4_w4a16",
        "use_fp8_w8a16",
        "use_nvfp4_w4a16",
        "use_mxfp4_w4a16",
        "use_mxfp4_w4a4",
        "use_nvfp4_w4a4",
    ):
        if bool(getattr(qc, flag, False)):
            return False
    if getattr(self, "quant_dtype", None) is not None:
        return False
    if getattr(self, "weight_quant_dtype", None) is not None:
        return False
    for attr in ("a1_scale", "a2_scale", "w1_scale", "w2_scale", "w1_bias", "w2_bias"):
        if getattr(self, attr, None) is not None:
            return False
    if a1q_scale is not None or a2_scale is not None:
        return False
    if getattr(self, "block_shape", None) is not None:
        return False
    if bool(getattr(self, "quantization_emulation", False)):
        return False
    if getattr(self, "_lora_context", None) is not None:
        return False
    if bool(getattr(self, "expects_unquantized_inputs", False)):
        return False
    act_cfg = getattr(self, "activation_config", None)
    if act_cfg is not None:
        if getattr(act_cfg, "clamp_limit", None) is not None:
            return False
        if getattr(act_cfg, "alpha", 1.0) not in (None, 1.0):
            return False
        if getattr(act_cfg, "beta", 0.0) not in (None, 0.0):
            return False
    if expert_map is not None:
        if not isinstance(expert_map, torch.Tensor):
            return False
        if expert_map.dim() != 1 or expert_map.dtype != torch.int32:
            return False
        if not expert_map.is_contiguous() or expert_map.device != hidden_states.device:
            return False
        if expert_map.numel() <= 0:
            return False
        if global_num_experts != -1 and int(global_num_experts) != expert_map.numel():
            return False
        align_experts = int(expert_map.numel())
    else:
        align_experts = experts
    if (align_experts + 31) // 32 * 32 >= 1024:
        return False
    if int(self.adjust_N_for_activation(n_dim, activation)) != n_dim // 2:
        return False
    return True


def _run_draft_gemv(
    self,
    output,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    workspace13,
    workspace2,
    apply_router_weight_on_input,
):
    torch = _TORCH
    e, num_tokens, n_dim, k_dim, top_k_num = self.moe_problem_size(
        hidden_states, w1, w2, topk_ids
    )
    if global_num_experts == -1:
        global_num_experts = e
    align_experts = int(w1.shape[0]) if expert_map is None else int(global_num_experts)
    cache2_dim = self.adjust_N_for_activation(n_dim, activation)
    intermediate_cache2 = _RESIZE_CACHE(workspace13, (num_tokens * top_k_num, cache2_dim))
    intermediate_cache3 = _RESIZE_CACHE(workspace2, (num_tokens, top_k_num, k_dim))
    skip_invalid = expert_map is not None
    sorted_token_ids, expert_ids, num_tokens_post_padded = _MOE_ALIGN_BLOCK_SIZE(
        topk_ids,
        32,
        align_experts,
        expert_map,
        ignore_invalid_experts=skip_invalid,
    )
    # w13: S4000 gemv fuses SiLU-mul directly into intermediate_cache2 and
    # derives routes straight from topk_ids; alignment padding is not read.
    _FUSED_MOE_GEMV(
        hidden_states,
        w1,
        intermediate_cache2,
        None,
        None,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        False,
        top_k_num,
        False,
        True,
        expert_map,
    )
    _FUSED_MOE_GEMV(
        intermediate_cache2,
        w2,
        intermediate_cache3,
        None,
        None,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        not bool(apply_router_weight_on_input),
        1,
        False,
        False,
        expert_map,
    )
    self.moe_sum(intermediate_cache3, output, topk_ids, expert_map)
    _warn_once(
        "MTP draft S4000 gemv path active: tokens=%d topk=%d E=%d N=%d K=%d",
        num_tokens,
        top_k_num,
        e,
        n_dim,
        k_dim,
    )
    return None


def _patch_triton_experts_gemv():
    global _TORCH, _MOE_ACTIVATION, _RESIZE_CACHE, _MOE_ALIGN_BLOCK_SIZE
    global _FUSED_MOE_GEMV, _TRITON_MOE
    try:
        import torch
        from S4000_ops import fused_moe_gemv
        import vllm.model_executor.layers.fused_moe.experts.triton_moe as triton_moe
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )
        from vllm.model_executor.layers.fused_moe.utils import _resize_cache
    except Exception:
        logger.warning(
            "qwen4_moe_plugin: MTP draft gemv imports unavailable; "
            "keeping mutlass path (top-k slim still applies)",
            exc_info=True,
        )
        return False
    if not getattr(triton_moe, "use_mp22_fused_moe", False):
        logger.warning(
            "qwen4_moe_plugin: S4000_ops fused_moe inactive; "
            "MTP draft gemv path disabled"
        )
        return False
    triton_experts = getattr(triton_moe, "TritonExperts", None)
    if triton_experts is None:
        return False
    original = triton_experts.apply
    if getattr(original, "_qwen4_mtp_draft_gemv", False):
        return True
    _TORCH = torch
    _MOE_ACTIVATION = MoEActivation
    _RESIZE_CACHE = _resize_cache
    _MOE_ALIGN_BLOCK_SIZE = moe_align_block_size
    _FUSED_MOE_GEMV = fused_moe_gemv
    _TRITON_MOE = triton_moe

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        try:
            use_draft_gemv = _should_use_draft_gemv(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
            )
        except Exception:
            use_draft_gemv = False
            _warn_once("MTP draft gemv guard failed; using original apply", exc_info=True)
        if use_draft_gemv:
            try:
                return _run_draft_gemv(
                    self,
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    workspace13,
                    workspace2,
                    apply_router_weight_on_input,
                )
            except Exception:
                _warn_once(
                    "MTP draft gemv path failed; falling back to original apply",
                    exc_info=True,
                )
        return original(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    apply._qwen4_mtp_draft_gemv = True
    triton_experts.apply = apply
    return True


def install():
    """Install the MTP draft top-k slim (and optional draft gemv) patches."""
    global _INSTALLED, _DRAFT_GEMV_ENABLED, _DRAFT_GEMV_MAX_TOKENS
    if _INSTALLED:
        return True
    with _LOCK:
        if _INSTALLED:
            return True
        topk = _parse_topk()
        if topk is None:
            return False
        _DRAFT_GEMV_ENABLED = _env_enabled(ENV_GEMV, default=True)
        _DRAFT_GEMV_MAX_TOKENS = _parse_gemv_max_tokens()
        try:
            if not _patch_predictor_create(topk):
                logger.warning(
                    "qwen4_moe_plugin: Qwen4ExpMultiTokenPredictor unavailable; "
                    "MTP draft top-k patch not installed"
                )
                return False
            if _DRAFT_GEMV_ENABLED:
                _patch_triton_experts_gemv()
            else:
                logger.warning(
                    "qwen4_moe_plugin: MTP draft gemv disabled via %s=0; "
                    "using mutlass BLOCK_M=32 with slim routing",
                    ENV_GEMV,
                )
        except Exception:
            logger.exception("qwen4_moe_plugin: failed to install MTP draft top-k patch")
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_moe_plugin: installed MTP draft top-k slim (topk=%d, "
            "draft_gemv=%s, gemv_max_tokens=%d)",
            topk,
            _DRAFT_GEMV_ENABLED,
            _DRAFT_GEMV_MAX_TOKENS,
        )
        return True


__all__ = [
    "ENV_TOPK",
    "ENV_GEMV",
    "ENV_GEMV_MAX_TOKENS",
    "apply_to_model",
    "install",
]
