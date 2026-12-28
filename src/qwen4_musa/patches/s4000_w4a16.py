"""S4000 W4A16 MoE bridge for vLLM's TritonWNA16Experts."""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("qwen4_musa")

_ENV_FLAG = "QWEN4_S4000_W4A16"
_ENV_DEBUG = "QWEN4_S4000_W4A16_DEBUG"

_ALIGN_M = 32
_ALIGN_N = 32
_ALIGN_K = 64
_GROUP_M = 1
_SUPPORTED_GROUP_SIZES = (64, 128)
_NATIVE_CONFIG = {
    "BLOCK_SIZE_M": _ALIGN_M,
    "BLOCK_SIZE_N": _ALIGN_N,
    "BLOCK_SIZE_K": _ALIGN_K,
    "GROUP_SIZE_M": _GROUP_M,
}
_TRUTHY = ("1", "true", "yes", "on")
_OFF = ("", "0", "off", "false", "no", "none", "disabled")

_INSTALLED = False
_ORIGINAL_APPLY = None
_S4000_FUSED_MOE = None
_USE_MP22 = False
_TORCH = None
_MOE_ACTIVATION = None
_RESIZE_CACHE = None
_PREPARE_EXPERT_ASSIGNMENT = None
_MOE_ALIGN_BLOCK_SIZE = None
_DEBUG = False
_ACTIVE_LOGGED = set()
_FALLBACK_LOGGED = set()
_FAST_MOE_ENABLED = False
_FAST_MOE_MOD = None
_FAST_MOE_MAX_M = 512
_FAST_MOE_PREWARMED = set()
_FAST_MOE_LOGGED = set()


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def _env_enabled() -> bool:
    raw = os.environ.get(_ENV_FLAG)
    if raw is None:
        return False
    value = raw.strip().lower()
    if value in _OFF:
        return False
    if value in _TRUTHY:
        return True
    logger.warning("qwen4_musa: ignoring unsupported %s=%r (expected '1')", _ENV_FLAG, raw)
    return False


def _note_fallback(reason: str) -> None:
    if reason in _FALLBACK_LOGGED:
        return
    _FALLBACK_LOGGED.add(reason)
    if _DEBUG:
        logger.warning("qwen4_musa: S4000 W4A16 bridge falling back to Triton (%s)", reason)
    else:
        logger.debug("qwen4_musa: S4000 W4A16 bridge falling back to Triton (%s)", reason)


def _check_use_s4000(
    self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
    global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
    apply_router_weight_on_input,
):
    torch = _TORCH
    if torch is None or _S4000_FUSED_MOE is None or _MOE_ACTIVATION is None:
        return False, "imports unavailable"
    if not _USE_MP22:
        return False, "S4000_ops fused_moe inactive"
    qc = getattr(self, "quant_config", None)
    if qc is None:
        return False, "no quant_config"
    if not bool(getattr(qc, "use_int4_w4a16", False)):
        return False, "not use_int4_w4a16"
    for flag in (
        "use_fp8_w8a8", "use_int8_w8a8", "use_int8_w8a16", "use_fp8_w8a16",
        "use_nvfp4_w4a16", "use_mxfp4_w4a16", "use_mxfp4_w4a4", "use_nvfp4_w4a4",
        "use_mxfp4_w4a8",
    ):
        if bool(getattr(qc, flag, False)):
            return False, f"incompatible quant flag {flag}"
    if getattr(qc, "ocp_mx_scheme", None) is not None:
        return False, "ocp_mx_scheme"
    if getattr(qc, "quant_dtype", None) is not None:
        return False, "activation quantization active"
    if getattr(qc, "weight_quant_dtype", None) != "int4":
        return False, "weight_quant_dtype not int4"
    if bool(getattr(qc, "per_act_token_quant", False)):
        return False, "per_act_token_quant"
    if bool(getattr(qc, "per_out_ch_quant", False)):
        return False, "per_out_ch_quant"
    block_shape = getattr(self, "block_shape", None)
    if not isinstance(block_shape, (list, tuple)) or len(block_shape) != 2:
        return False, "block_shape missing"
    try:
        bs_row = int(block_shape[0])
        group_size = int(block_shape[1])
    except Exception:
        return False, f"invalid block_shape {block_shape}"
    if bs_row != 0 or group_size not in _SUPPORTED_GROUP_SIZES:
        return False, f"unsupported block_shape {block_shape}"
    for attr in ("w1_zp", "w2_zp", "w1_bias", "w2_bias", "a1_scale", "a2_scale"):
        if getattr(qc, attr, None) is not None:
            return False, f"unsupported {attr}"
    if a1q_scale is not None or a2_scale is not None:
        return False, "non-None a1q/a2 scale arguments"
    for attr in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"):
        if getattr(qc, attr, None) is not None:
            return False, f"unsupported {attr}"
    if getattr(self, "_lora_context", None) is not None:
        return False, "LoRA context"
    if bool(getattr(self, "expects_unquantized_inputs", False)):
        return False, "expects_unquantized_inputs"
    if bool(getattr(self, "quantization_emulation", False)):
        return False, "quantization_emulation"
    moe_cfg = getattr(self, "moe_config", None)
    if moe_cfg is not None:
        if bool(getattr(moe_cfg, "is_lora_enabled", False)):
            return False, "LoRA enabled"
        if not bool(getattr(moe_cfg, "is_act_and_mul", True)):
            return False, "non-gated MoE"
        if bool(getattr(moe_cfg, "has_bias", False)):
            return False, "MoE bias"
    act_cfg = getattr(self, "activation_config", None)
    if act_cfg is not None:
        if getattr(act_cfg, "clamp_limit", None) is not None:
            return False, "SwiGLU clamp_limit"
        if getattr(act_cfg, "alpha", 1.0) not in (None, 1.0) or getattr(act_cfg, "beta", 0.0) not in (None, 0.0):
            return False, "SwiGLU alpha/beta"
        if getattr(act_cfg, "activation_situ_beta", None) is not None:
            return False, "activation_situ_beta"
        if getattr(act_cfg, "activation_situ_linear_beta", None) is not None:
            return False, "activation_situ_linear_beta"
    if activation != _MOE_ACTIVATION.SILU:
        return False, f"activation={getattr(activation, 'value', activation)}"
    if not isinstance(hidden_states, torch.Tensor):
        return False, "hidden_states not Tensor"
    if hidden_states.dim() != 2 or not hidden_states.is_contiguous():
        return False, "hidden_states layout"
    if hidden_states.dtype != torch.bfloat16:
        return False, f"hidden_states dtype {hidden_states.dtype}"
    dev = hidden_states.device
    num_tokens = int(hidden_states.size(0))
    hidden_k = int(hidden_states.size(-1))
    if num_tokens <= 0 or hidden_k <= 0:
        return False, "empty hidden_states"
    for name, tensor in (("w1", w1), ("w2", w2)):
        if not isinstance(tensor, torch.Tensor):
            return False, f"{name} not Tensor"
        if tensor.dim() != 3:
            return False, f"{name} rank {tensor.dim()}"
        if tensor.dtype != torch.uint8:
            return False, f"{name} dtype {tensor.dtype}"
        if not tensor.is_contiguous() or tensor.stride(-1) != 1:
            return False, f"{name} layout"
        if tensor.device != dev:
            return False, f"{name} device"
    e = int(w1.size(0))
    n = int(w1.size(1))
    if e <= 0 or n <= 0 or hidden_k <= 0:
        return False, "invalid w1 shape"
    if hidden_k % 2 != 0:
        return False, "hidden_size odd"
    if int(w1.size(2)) != hidden_k // 2:
        return False, f"w1 packed K {w1.size(2)} != {hidden_k // 2}"
    if n % 2 != 0:
        return False, "w1 N odd"
    i_dim = n // 2
    if int(w2.size(0)) != e or int(w2.size(1)) != hidden_k:
        return False, "w2 shape mismatch"
    if int(w2.size(2)) != i_dim // 2:
        return False, f"w2 packed K {w2.size(2)} != {i_dim // 2}"
    if hidden_k % group_size != 0 or i_dim % group_size != 0:
        return False, "group_size does not divide K/I"
    if hidden_k % 64 != 0 or i_dim % 64 != 0 or n % 32 != 0:
        return False, "S4000 alignment (K%64, I%64, N%32)"
    scale1 = getattr(self, "w1_scale", None)
    scale2 = getattr(self, "w2_scale", None)
    if not isinstance(scale1, torch.Tensor) or not isinstance(scale2, torch.Tensor):
        return False, "missing scales"
    if scale1.dtype != torch.float32:
        return False, f"w1_scale dtype {scale1.dtype} (S4000 W4A16 mutlass requires fp32 scales)"
    if scale2.dtype != torch.float32:
        return False, f"w2_scale dtype {scale2.dtype} (S4000 W4A16 mutlass requires fp32 scales)"
    if not scale1.is_contiguous() or not scale2.is_contiguous():
        return False, "scale layout"
    if scale1.device != dev or scale2.device != dev:
        return False, "scale device"
    if tuple(scale1.shape) != (e, n, hidden_k // group_size):
        return False, f"w1_scale shape {tuple(scale1.shape)}"
    if tuple(scale2.shape) != (e, hidden_k, i_dim // group_size):
        return False, f"w2_scale shape {tuple(scale2.shape)}"
    try:
        if int(self.adjust_N_for_activation(n, activation)) != i_dim:
            return False, "activation output dim mismatch"
    except Exception:
        return False, "adjust_N_for_activation failed"
    if not isinstance(topk_ids, torch.Tensor):
        return False, "topk_ids not Tensor"
    if not isinstance(topk_weights, torch.Tensor):
        return False, "topk_weights not Tensor"
    if topk_ids.dim() != 2 or topk_ids.dtype != torch.int32:
        return False, "topk_ids layout"
    if not topk_ids.is_contiguous():
        return False, "topk_ids non-contiguous"
    if int(topk_ids.size(0)) != num_tokens:
        return False, "topk_ids rows"
    top_k_num = int(topk_ids.size(1))
    if top_k_num <= 0:
        return False, "topk empty"
    if topk_weights.shape != topk_ids.shape or not topk_weights.is_contiguous():
        return False, "topk_weights layout"
    if topk_weights.dtype not in (torch.float32, torch.bfloat16):
        return False, f"topk_weights dtype {topk_weights.dtype}"
    if topk_ids.device != dev or topk_weights.device != dev:
        return False, "topk device"
    if not isinstance(output, torch.Tensor):
        return False, "output not Tensor"
    if tuple(output.shape) != (num_tokens, hidden_k):
        return False, f"output shape {tuple(output.shape)}"
    if output.dtype != torch.bfloat16 or not output.is_contiguous():
        return False, "output dtype/layout"
    if output.device != dev:
        return False, "output device"
    if expert_map is not None:
        if not isinstance(expert_map, torch.Tensor):
            return False, "expert_map not Tensor"
        if expert_map.dim() != 1 or expert_map.dtype != torch.int32:
            return False, "expert_map dtype/rank"
        if not expert_map.is_contiguous() or expert_map.device != dev:
            return False, "expert_map layout/device"
        if expert_map.numel() <= 0:
            return False, "expert_map empty"
        if global_num_experts is None:
            return False, "expert_map without global_num_experts"
        global_count = int(global_num_experts)
        if global_count <= 0 or global_count != int(expert_map.numel()):
            return False, "expert_map/global_num_experts mismatch"
        align_experts = global_count
    else:
        align_experts = e
    padded_experts = (align_experts + 31) // 32 * 32
    if padded_experts >= 1024:
        return False, f"padded experts {padded_experts} >= 1024"
    for name, ws in (("workspace13", workspace13), ("workspace2", workspace2)):
        if not isinstance(ws, torch.Tensor):
            return False, f"{name} not Tensor"
        if ws.dtype != torch.bfloat16 or not ws.is_contiguous():
            return False, f"{name} dtype/layout"
        if ws.device != dev:
            return False, f"{name} device"
    if int(workspace13.numel()) < num_tokens * top_k_num * i_dim:
        return False, "workspace13 too small"
    if int(workspace2.numel()) < num_tokens * top_k_num * max(n, hidden_k):
        return False, "workspace2 too small"
    return True, None



def _fast_moe_enabled_now() -> bool:
    if not _FAST_MOE_ENABLED or _FAST_MOE_MOD is None or _TORCH is None:
        return False
    return os.environ.get("QWEN4_FAST_MOE", "0").strip().lower() in _TRUTHY


def _try_fast_moe_path(
    self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
    global_num_experts, expert_map, apply_router_weight_on_input,
    e, num_tokens, n, k_dim, top_k_num, group_size,
):
    if not _fast_moe_enabled_now():
        return False
    torch = _TORCH
    try:
        max_m = int(os.environ.get("QWEN4_FAST_MOE_MAX_M", str(_FAST_MOE_MAX_M)))
    except Exception:
        max_m = _FAST_MOE_MAX_M
    if (
        num_tokens <= 0 or num_tokens > max_m or e != 256 or n != 256 or k_dim != 2048
        or top_k_num != 8 or group_size != 64
    ):
        return False
    if activation != _MOE_ACTIVATION.SILU or expert_map is not None:
        return False
    if int(global_num_experts) not in (-1, e) or bool(apply_router_weight_on_input):
        return False
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return False
    if not w1.is_contiguous() or not w2.is_contiguous():
        return False
    s1 = getattr(self, "w1_scale", None)
    s2 = getattr(self, "w2_scale", None)
    if not isinstance(s1, torch.Tensor) or not isinstance(s2, torch.Tensor):
        return False
    if s1.dtype != torch.float32 or s2.dtype != torch.float32:
        return False
    if not s1.is_contiguous() or not s2.is_contiguous():
        return False
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        return False
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        return False
    if topk_weights.dtype not in (torch.float32, torch.bfloat16) or not topk_weights.is_contiguous():
        return False
    if output.dtype != torch.bfloat16 or not output.is_contiguous():
        return False
    if tuple(output.shape) != (num_tokens, k_dim):
        return False
    dev = hidden_states.device
    mod = _FAST_MOE_MOD
    # Pre-allocate fast-moe workspaces for capture shapes outside graph capture.
    try:
        capturing = bool(torch.musa.is_current_stream_capturing())
    except Exception:
        capturing = False
    dev_key = str(dev)
    if not capturing and dev_key not in _FAST_MOE_PREWARMED:
        pre_env = os.environ.get("QWEN4_FAST_MOE_PREWARM_M", "3,4,5,64,192,256,320")
        for part in pre_env.split(","):
            try:
                pm = int(part.strip())
            except Exception:
                continue
            if pm > 0:
                try:
                    mod.get_workspace(pm, 8, 256, 2048, 128, dev)
                except Exception:
                    logger.exception("qwen4_musa: fast_moe prewarm M=%d failed", pm)
        _FAST_MOE_PREWARMED.add(dev_key)
    wkey = (str(dev), int(num_tokens), 8, 256, 2048, 128)
    if wkey not in mod._WORKSPACE_CACHE:
        if capturing:
            return False
        mod.get_workspace(int(num_tokens), 8, 256, 2048, 128, dev)
    ws = mod._WORKSPACE_CACHE[wkey]
    fast_moe = getattr(mod, "fast_moe", None) or getattr(mod, "launch", None)
    if fast_moe is None:
        return False
    stream = torch.musa.current_stream().musa_stream
    fast_moe(
        hidden_states, topk_ids, topk_weights,
        w1, s1, w2, s2,
        out=output, ws=ws, stream=stream,
    )
    if "fast_bm8" not in _FAST_MOE_LOGGED:
        _FAST_MOE_LOGGED.add("fast_bm8")
        logger.warning(
            "qwen4_musa: FastMoE fast W4A16 BM8 MoE active: tokens=%d topk=%d E=%d H=%d I=%d",
            num_tokens, top_k_num, e, k_dim, n // 2,
        )
    return True


def _apply_s4000(
    self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
    global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
    expert_tokens_meta, apply_router_weight_on_input,
):
    e, num_tokens, n, k_dim, top_k_num = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
    if int(global_num_experts) == -1:
        global_num_experts = e
    block_shape = self.block_shape
    group_size = int(block_shape[1])
    if _try_fast_moe_path(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, apply_router_weight_on_input,
        e, num_tokens, n, k_dim, top_k_num, group_size,
    ):
        return None
    intermediate_cache1 = _RESIZE_CACHE(workspace2, (num_tokens, top_k_num, n))
    cache2_dim = self.adjust_N_for_activation(n, activation)
    intermediate_cache2 = _RESIZE_CACHE(workspace13, (num_tokens * top_k_num, cache2_dim))
    intermediate_cache3 = _RESIZE_CACHE(workspace2, (num_tokens, top_k_num, k_dim))
    skip_invalid = expert_map is not None
    num_align_experts = int(w1.shape[0]) if expert_map is None else int(global_num_experts)
    sorted_token_ids, expert_ids, num_tokens_post_padded = _PREPARE_EXPERT_ASSIGNMENT(
        topk_ids, _NATIVE_CONFIG, num_tokens, top_k_num, num_align_experts, expert_map,
        use_int8_w8a16=False, use_int4_w4a16=True, block_shape=block_shape,
        ignore_invalid_experts=skip_invalid,
    )
    if sorted_token_ids is None:
        sorted_token_ids, expert_ids, num_tokens_post_padded = _MOE_ALIGN_BLOCK_SIZE(
            topk_ids, _ALIGN_M, num_align_experts, expert_map, ignore_invalid_experts=skip_invalid,
        )
    use_int4 = True
    if num_tokens < 32:
        _S4000_FUSED_MOE(
            hidden_states, w1, intermediate_cache2, None, self.w1_scale, topk_weights,
            topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded, False,
            top_k_num, use_int4, _ALIGN_M, _ALIGN_N, _ALIGN_K, _GROUP_M, group_size,
            use_swigelu=True, num_tokens=num_tokens, expert_map=expert_map,
        )
        qintermediate_cache2 = intermediate_cache2
        path = "gemv"
    else:
        _S4000_FUSED_MOE(
            hidden_states, w1, intermediate_cache1, None, self.w1_scale, topk_weights,
            topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded, False,
            top_k_num, use_int4, _ALIGN_M, _ALIGN_N, _ALIGN_K, _GROUP_M, group_size,
            use_swigelu=False, num_tokens=num_tokens, expert_map=expert_map,
        )
        self.activation(activation, intermediate_cache2, intermediate_cache1.view(-1, n))
        qintermediate_cache2 = intermediate_cache2
        path = "mutlass"
    _S4000_FUSED_MOE(
        qintermediate_cache2, w2, intermediate_cache3, None, self.w2_scale, topk_weights,
        topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded,
        not bool(apply_router_weight_on_input), 1, use_int4, _ALIGN_M, _ALIGN_N, _ALIGN_K,
        _GROUP_M, group_size, use_swigelu=False, num_tokens=num_tokens, expert_map=expert_map,
    )
    self.moe_sum(intermediate_cache3, output, topk_ids, expert_map)
    if path not in _ACTIVE_LOGGED:
        _ACTIVE_LOGGED.add(path)
        logger.warning(
            "qwen4_musa: S4000_ops.fused_moe W4A16 path active (%s): tokens=%d topk=%d E=%d N=%d I=%d K=%d group=%d",
            path, num_tokens, top_k_num, e, n, n // 2, k_dim, group_size,
        )
    return None


def _resolve_original_apply(self):
    original = getattr(type(self), "_qwen4_s4000_w4a16_original_apply", None)
    if original is None:
        original = getattr(self, "_qwen4_s4000_w4a16_original_apply", None)
    if original is None:
        original = _ORIGINAL_APPLY
    return original


def _wrapped_apply(
    self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
    global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
    expert_tokens_meta, apply_router_weight_on_input,
):
    try:
        supported, reason = _check_use_s4000(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
            global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
            workspace2, apply_router_weight_on_input,
        )
    except Exception as exc:
        supported = False
        reason = f"guard exception {exc!r}"
    if supported:
        return _apply_s4000(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
            global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
            workspace2, expert_tokens_meta, apply_router_weight_on_input,
        )
    _note_fallback(reason or "unsupported")
    original = _resolve_original_apply(self)
    if original is None:
        raise RuntimeError("qwen4_musa: original TritonWNA16Experts.apply is unavailable")
    return original(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
        workspace2, expert_tokens_meta, apply_router_weight_on_input,
    )


_wrapped_apply._qwen4_s4000_w4a16_wrapped = True  # type: ignore[attr-defined]



def _install_scale_fp32_patch(torch_mod) -> None:
    """S4000 W4A16 mutlass requires fp32 group scales. CT loads bf16 scales;
    upcast once after convert_to_wna16_moe_kernel_format and rebuild kernel."""
    try:
        from functools import wraps
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (
            CompressedTensorsWNA16MoEMethod,
        )
        from vllm.model_executor.utils import replace_parameter
    except Exception:
        logger.exception("qwen4_musa: S4000 W4A16 scale patch imports failed")
        return
    orig = CompressedTensorsWNA16MoEMethod.process_weights_after_loading
    if getattr(orig, "_qwen4_s4000_w4a16_scale_patch", False):
        return
    @wraps(orig)
    def wrapped(self, layer):
        ret = orig(self, layer)
        try:
            wq = getattr(self, "weight_quant", None)
            if wq is None or int(getattr(wq, "num_bits", 0)) != 4:
                return ret
            s1 = getattr(layer, "w13_weight_scale", None)
            s2 = getattr(layer, "w2_weight_scale", None)
            if s1 is None or s2 is None:
                return ret
            if s1.dtype == torch_mod.float32 and s2.dtype == torch_mod.float32:
                return ret
            replace_parameter(layer, "w13_weight_scale", s1.data.float().contiguous())
            replace_parameter(layer, "w2_weight_scale", s2.data.float().contiguous())
            # Rebuild quant config + modular kernel so self.w1_scale/w2_scale
            # reference the new fp32 parameters.
            if hasattr(self, "moe_quant_config"):
                self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            if hasattr(self, "_setup_kernel"):
                self._setup_kernel(layer)
            logger.warning("qwen4_musa: S4000 W4A16 upcast routed-expert scales to fp32")
        except Exception:
            logger.exception("qwen4_musa: S4000 W4A16 scale upcast failed")
        return ret
    wrapped._qwen4_s4000_w4a16_scale_patch = True
    CompressedTensorsWNA16MoEMethod.process_weights_after_loading = wrapped


def install() -> bool:
    global _INSTALLED, _ORIGINAL_APPLY, _S4000_FUSED_MOE, _USE_MP22, _TORCH
    global _MOE_ACTIVATION, _RESIZE_CACHE, _PREPARE_EXPERT_ASSIGNMENT, _MOE_ALIGN_BLOCK_SIZE, _DEBUG
    if not _env_enabled():
        return False
    if _INSTALLED:
        return True
    try:
        import torch
        import vllm.model_executor.layers.fused_moe.experts.triton_moe as triton_moe
        from S4000_ops import fused_moe as s4000_fused_moe
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.fused_moe import _prepare_expert_assignment
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
        from vllm.model_executor.layers.fused_moe.utils import _resize_cache
    except Exception:
        logger.warning(
            "qwen4_musa: %s enabled but S4000_ops/vLLM MoE imports are unavailable; S4000 W4A16 bridge disabled",
            _ENV_FLAG, exc_info=True,
        )
        return False
    cls = getattr(triton_moe, "TritonWNA16Experts", None)
    if cls is None:
        logger.warning("qwen4_musa: vLLM TritonWNA16Experts is unavailable; S4000 W4A16 bridge disabled")
        return False
    if not getattr(triton_moe, "use_mp22_fused_moe", False):
        logger.warning("qwen4_musa: S4000_ops.fused_moe is not active in triton_moe; S4000 W4A16 bridge disabled")
        return False
    if not callable(s4000_fused_moe):
        logger.warning("qwen4_musa: S4000_ops.fused_moe is unavailable; S4000 W4A16 bridge disabled")
        return False
    _TORCH = torch
    global _FAST_MOE_ENABLED, _FAST_MOE_MOD, _FAST_MOE_MAX_M
    _FAST_MOE_ENABLED = False
    _FAST_MOE_MOD = None
    if os.environ.get("QWEN4_FAST_MOE", "0").strip().lower() in _TRUTHY:
        try:
            from . import fast_moe as _fast_moe_mod
            _FAST_MOE_MOD = _fast_moe_mod
            _FAST_MOE_ENABLED = True
            try:
                _FAST_MOE_MAX_M = int(os.environ.get("QWEN4_FAST_MOE_MAX_M", "512"))
            except Exception:
                _FAST_MOE_MAX_M = 512
            logger.warning("qwen4_musa: enabled FastMoE fast BM8 W4A16 MoE (max_M=%d)", _FAST_MOE_MAX_M)
        except Exception:
            logger.exception("qwen4_musa: failed to load FastMoE fast MoE; using S4000_ops")
    _MOE_ACTIVATION = MoEActivation
    _RESIZE_CACHE = _resize_cache
    _PREPARE_EXPERT_ASSIGNMENT = _prepare_expert_assignment
    _MOE_ALIGN_BLOCK_SIZE = moe_align_block_size
    _S4000_FUSED_MOE = s4000_fused_moe
    _USE_MP22 = True
    _DEBUG = _parse_bool_env(_ENV_DEBUG, False)
    _install_scale_fp32_patch(torch)
    existing = cls.apply
    if getattr(existing, "_qwen4_s4000_w4a16_wrapped", False):
        base = getattr(cls, "_qwen4_s4000_w4a16_original_apply", None)
        if base is None:
            base = getattr(existing, "_qwen4_s4000_w4a16_original_apply", None)
        if base is None:
            base = existing
        _ORIGINAL_APPLY = base
        cls._qwen4_s4000_w4a16_original_apply = base
        cls.apply = _wrapped_apply
        _INSTALLED = True
        logger.warning("qwen4_musa: S4000 W4A16 MoE bridge already installed; refreshed wrapper")
        return True
    _ORIGINAL_APPLY = existing
    cls._qwen4_s4000_w4a16_original_apply = existing
    cls.apply = _wrapped_apply
    _INSTALLED = True
    logger.warning(
        "qwen4_musa: installed S4000 W4A16 MoE bridge for TritonWNA16Experts (env %s=%s, group in %s, tiles=%dx%dx%d)",
        _ENV_FLAG, os.environ.get(_ENV_FLAG), _SUPPORTED_GROUP_SIZES, _ALIGN_M, _ALIGN_N, _ALIGN_K,
    )
    return True


__all__ = ["install"]
