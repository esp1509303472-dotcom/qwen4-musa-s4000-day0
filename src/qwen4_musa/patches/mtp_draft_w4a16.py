"""MTP draft-layer MoE W4A16 quantization + FastMoE fast_moe routing (MTP draft).

Why
---
The W4A16 checkpoint quant config ignores ``mtp.*`` (``ignore: ["re:^mtp\\."]``),
so the single MTP draft layer runs BF16 S4000_ops BM32 MoE (~9 ms at M=192 and
~7.2 ms at M=64 on TP4).  The target model's RoutedExperts already run W4A16
group64 via FastMoE ``qwen4_fast_moe.fast_moe``.  This module quantizes ONLY the
MTP draft layer's local TP4 routed-expert weights in GPU memory after load
using the exact compressed-tensors symmetric int4 group64 recipe
(``uint4b8`` nibble packing, scale = round_bf16(max_abs / 7.5), q clamped to
[-8, 7], low nibble first), stores fp32 scales for the FastMoE wrapper, and
replaces the draft layer's ``TritonExperts.apply`` with a proxy that calls the
FastMoE wrapper API (``fast_moe`` / ``get_workspace``) while keeping the full
top_k=8 router and the original BF16 apply as fallback for unsupported shapes.
The target model is untouched.

Layout checks (verified against vLLM RoutedExperts loader + Qwen4ExpMTP):
  per TP4 rank, draft layer w13_weight = BF16 [E=256, 256, 2048]
      (rows 0:128 gate, 128:256 up), w2_weight = BF16 [E=256, 2048, 128].
  Quantized: w13 uint8 [256,256,1024], s13 fp32 [256,256,32],
             w2 uint8 [256,2048,64],   s2 fp32 [256,2048,2].
Quantization matches the target W4A16 checkpoint bit-for-bit when run on the
same BF16 weights (verified on layer 0 expert 0: packed match 1.0, scale
match 1.0).

Environment
-----------
QWEN4_MTP_DRAFT_W4A16           default "1" when install() is called; 0 disables
QWEN4_MTP_DRAFT_W4A16_MAX_M     max draft tokens for fast_moe (default 512)
QWEN4_MTP_DRAFT_W4A16_PREWARM_M comma list of M to preallocate workspaces
                                (default "3,64,192,256")

Integration
-----------
Call ``install()`` in ``qwen4_musa/__init__.py register()`` after the
standard FastMoE / W4A16 patches (before models are loaded)::

    if os.environ.get("QWEN4_MTP_DRAFT_W4A16", "1").strip().lower() not in ("0","off","false","no","none","disabled"):
        try:
            import sys as _sys
            _d2 = ""
            if _d2 not in _sys.path:
                _sys.path.insert(0, _d2)
            import patch_mtp_draft_w4a16_moe as _mtp_w4
            _mtp_w4.install()
        except Exception:
            logger.exception("qwen4_musa: failed to install MTP draft W4A16 MoE patch")

The hook wraps ``TargetDependentARSpeculator.load_model`` and post-processes
``self.model`` after draft weights are loaded in every TP worker, before
attention metadata capture / graph capture.  Workspaces are prewarmed there.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

logger = logging.getLogger("qwen4_musa.track_d2.mtp_draft_w4a16")

ENV_ENABLE = "QWEN4_MTP_DRAFT_W4A16"
ENV_MAX_M = "QWEN4_MTP_DRAFT_W4A16_MAX_M"
ENV_PREWARM = "QWEN4_MTP_DRAFT_W4A16_PREWARM_M"
_OFF = ("", "0", "off", "false", "no", "none", "disabled")
_TRUTHY = ("1", "true", "yes", "on")

_LOCK = threading.Lock()
_INSTALLED = False
_TORCH = None
_MOE_ACTIVATION = None
_FAST_MOE_MOD = None
_FAST_MOE_MAX_M = 512
_PREWARM_MS = (3, 64, 192, 256)
_PREWARMED: set[tuple] = set()
_WARNED: set[str] = set()
_TRACK_A_DIR = ""


def _env_enabled(default=True):
    raw = os.environ.get(ENV_ENABLE)
    if raw is None:
        return default
    return raw.strip().lower() not in _OFF


def _warn_once(msg, *args, exc_info=False):
    key = (msg, args)
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning("qwen4_musa: " + msg, *args, exc_info=exc_info)


def _load_fast_moe_module():
    global _FAST_MOE_MOD
    if _FAST_MOE_MOD is not None:
        return _FAST_MOE_MOD
    try:
        if False:
            pass
        from . import fast_moe as mod
        if not callable(getattr(mod, "get_workspace", None)) or not (
            callable(getattr(mod, "fast_moe", None))
            or callable(getattr(mod, "launch", None))
        ):
            logger.warning(
                "qwen4_musa: FastMoE qwen4_fast_moe wrapper API missing "
                "get_workspace/fast_moe; MTP draft W4A16 disabled"
            )
            return None
        _FAST_MOE_MOD = mod
        return mod
    except Exception:
        logger.exception("qwen4_musa: cannot import FastMoE qwen4_fast_moe")
        return None


def quantize_w4a16_group64(weight, group_size=64, row_chunk_elems=1 << 20):
    """Quantize BF16/F32 weight [..., K] to FastMoE uint4b8 group64 + fp32 scales.

    Matches compressed-tensors symmetric INT4 group quantization used to build
    the target W4A16 checkpoint:
      * per group of 64 along K: max_abs in fp32, scale = bf16(max_abs / 7.5)
      * q = round(w_fp32 / scale_fp32).clamp(-8, 7)
      * packed uint8: low nibble = q+8 of even K index, high nibble = odd index.
    Returns (packed uint8 [..., K/2], scales fp32 [..., K/group_size]).
    """
    import torch

    if group_size != 64:
        raise ValueError("FastMoE W4A16 requires group_size=64")
    if not isinstance(weight, torch.Tensor) or weight.ndim < 1:
        raise ValueError("weight must be a Tensor with trailing K dim")
    orig_shape = tuple(weight.shape)
    k = int(orig_shape[-1])
    if k <= 0 or k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by {group_size}")
    num_groups = k // group_size
    w2 = weight.reshape(-1, k)
    rows = int(w2.shape[0])
    device = weight.device
    packed = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, num_groups), dtype=torch.float32, device=device)
    chunk_rows = max(1, min(rows, max(1, int(row_chunk_elems) // max(k, 1))))
    tiny = torch.finfo(torch.float32).tiny
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        wc = w2[start:end]
        wf = wc.float()
        wg = wf.view(-1, num_groups, group_size)
        max_abs = wg.abs().amax(dim=-1)
        # Exact target recipe: BF16-rounded scale, stored as fp32 for S4000 kernel.
        scale = (max_abs / 7.5).to(torch.bfloat16).to(torch.float32)
        scale = torch.where(scale > 0, scale, torch.full_like(scale, tiny))
        q = torch.round(wg / scale.unsqueeze(-1)).clamp_(-8, 7).to(torch.int16)
        q = q.view(-1, k)
        u = (q + 8).to(torch.uint8)
        packed[start:end].copy_(u[:, 0::2] | (u[:, 1::2] << 4))
        scales[start:end].copy_(scale)
    return (
        packed.view(*orig_shape[:-1], k // 2),
        scales.view(*orig_shape[:-1], num_groups),
    )


def _prewarm_workspaces(device, num_experts):
    mod = _FAST_MOE_MOD
    if mod is None:
        return
    for m in _PREWARM_MS:
        if m <= 0:
            continue
        key = (str(device), int(m), int(num_experts))
        if key in _PREWARMED:
            continue
        try:
            mod.get_workspace(int(m), 8, int(num_experts), 2048, 128, device)
            _PREWARMED.add(key)
        except Exception:
            logger.exception(
                "qwen4_musa: MTP draft fast_moe workspace prewarm failed M=%d", m
            )


def _is_capturing():
    try:
        return bool(_TORCH.musa.is_current_stream_capturing())
    except Exception:
        return False


def _find_draft_layer_targets(draft_model):
    """Yield (layer, routed_experts, fused_experts) candidates on draft model."""
    inner = getattr(draft_model, "model", draft_model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    try:
        items = list(layers)
    except TypeError:
        items = list(layers.values()) if hasattr(layers, "values") else []
    for layer in items:
        mlp = getattr(layer, "mlp", None)
        runner = getattr(mlp, "experts", None) if mlp is not None else None
        routed = getattr(runner, "routed_experts", None) if runner is not None else None
        if routed is None:
            continue
        quant_method = getattr(routed, "quant_method", None)
        kernel = getattr(quant_method, "moe_kernel", None) if quant_method else None
        if kernel is None:
            continue
        fused = getattr(kernel, "fused_experts", None)
        if fused is None:
            impl = getattr(kernel, "impl", None)
            fused = getattr(impl, "fused_experts", None) if impl is not None else None
        if fused is None:
            continue
        yield layer, routed, quant_method, fused


def _make_proxy_apply(
    layer, routed, fused_experts, orig_apply, qw13, qs13, qw2, qs2, num_experts
):
    torch = _TORCH
    fast_mod = _FAST_MOE_MOD
    max_m = _FAST_MOE_MAX_M
    fast_fn = getattr(fast_mod, "fast_moe", None) or getattr(fast_mod, "launch", None)
    activation_silu = _MOE_ACTIVATION.SILU if _MOE_ACTIVATION is not None else None
    disabled = {"failed": False}

    def _fast_ok(output, hidden_states, topk_weights, topk_ids, activation,
                 global_num_experts, expert_map, a1q_scale, a2_scale,
                 expert_tokens_meta, apply_router_weight_on_input):
        if disabled["failed"]:
            return False
        if activation_silu is None or activation != activation_silu:
            return False
        if expert_map is not None or a1q_scale is not None or a2_scale is not None:
            return False
        if expert_tokens_meta is not None or bool(apply_router_weight_on_input):
            return False
        try:
            g = int(global_num_experts)
        except Exception:
            return False
        if g not in (-1, num_experts):
            return False
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
            return False
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            return False
        m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        if m <= 0 or m > max_m or k != 2048:
            return False
        if not isinstance(output, torch.Tensor) or output.shape != hidden_states.shape:
            return False
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            return False
        if output.device != hidden_states.device:
            return False
        if not isinstance(topk_ids, torch.Tensor) or not isinstance(topk_weights, torch.Tensor):
            return False
        if topk_ids.dtype != torch.int32 or topk_ids.shape != (m, 8):
            return False
        if not topk_ids.is_contiguous() or topk_ids.device != hidden_states.device:
            return False
        if topk_weights.shape != (m, 8) or not topk_weights.is_contiguous():
            return False
        if topk_weights.dtype not in (torch.float32, torch.bfloat16):
            return False
        if topk_weights.device != hidden_states.device:
            return False
        key = (str(hidden_states.device), int(m), int(num_experts))
        if key not in _PREWARMED:
            if _is_capturing():
                return False
            try:
                fast_mod.get_workspace(int(m), 8, int(num_experts), 2048, 128, hidden_states.device)
                _PREWARMED.add(key)
            except Exception:
                logger.exception("qwen4_musa: MTP draft fast_moe workspace lazy alloc failed")
                return False
        return True

    def _proxy_apply(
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
        if _fast_ok(
            output, hidden_states, topk_weights, topk_ids, activation,
            global_num_experts, expert_map, a1q_scale, a2_scale,
            expert_tokens_meta, apply_router_weight_on_input,
        ):
            try:
                key = (str(hidden_states.device), int(hidden_states.shape[0]), int(num_experts))
                ws = fast_mod.get_workspace(
                    int(hidden_states.shape[0]), 8, int(num_experts), 2048, 128,
                    hidden_states.device,
                )
                _PREWARMED.add(key)
                stream = torch.musa.current_stream().musa_stream
                fast_fn(
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    qw13,
                    qs13,
                    qw2,
                    qs2,
                    out=output,
                    ws=ws,
                    stream=stream,
                )
                if "mtp_w4a16" not in _WARNED:
                    _WARNED.add("mtp_w4a16")
                    logger.warning(
                        "qwen4_musa: MTP draft MoE W4A16 fast_moe active "
                        "(E=%d topk=8 tokens<=%d)", num_experts, max_m,
                    )
                return None
            except Exception:
                if _is_capturing():
                    raise
                disabled["failed"] = True
                logger.exception(
                    "qwen4_musa: MTP draft fast_moe failed; falling back to BF16"
                )
        return orig_apply(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            a2_scale=a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

    return _proxy_apply


def optimize_draft_model(draft_model):
    """Post-load optimizer: quantize MTP draft MoE experts, route to FastMoE."""
    if not _env_enabled():
        return 0
    fast_mod = _load_fast_moe_module()
    if fast_mod is None:
        return 0
    torch = _TORCH
    patched = 0
    for layer, routed, quant_method, fused in _find_draft_layer_targets(draft_model):
        try:
            if getattr(routed, "_qwen4_mtp_w4a16_optimized", False):
                patched += 1
                continue
            if type(quant_method).__name__ != "UnquantizedFusedMoEMethod":
                _warn_once(
                    "MTP draft routed-expert quant_method is %s (expected "
                    "UnquantizedFusedMoEMethod); W4A16 patch skipped",
                    type(quant_method).__name__,
                )
                continue
            if type(fused).__name__ != "TritonExperts":
                _warn_once(
                    "MTP draft fused_experts is %s (expected TritonExperts); "
                    "W4A16 patch skipped",
                    type(fused).__name__,
                )
                continue
            w13 = getattr(routed, "w13_weight", None)
            w2 = getattr(routed, "w2_weight", None)
            if (
                not isinstance(w13, torch.Tensor)
                or not isinstance(w2, torch.Tensor)
                or w13.dtype != torch.bfloat16
                or w2.dtype != torch.bfloat16
                or w13.ndim != 3
                or w2.ndim != 3
            ):
                _warn_once(
                    "MTP draft expert weights are not BF16 3D tensors; "
                    "W4A16 patch skipped"
                )
                continue
            e, n13, k = map(int, w13.shape)
            e2, h, k2 = map(int, w2.shape)
            # Exact FastMoE / TP4 draft layout: E<=256, N13=2*I_tp=256,
            # K=H=2048, w2 K=I_tp=128.
            if not (
                e == e2 and 0 < e <= 256 and n13 == 256 and k == 2048
                and h == 2048 and k2 == 128
            ):
                _warn_once(
                    "MTP draft expert shape unsupported for FastMoE W4A16 "
                    "(w13=%s w2=%s); patch skipped",
                    tuple(w13.shape), tuple(w2.shape),
                )
                continue
            top_k = int(getattr(routed, "top_k", 8))
            if top_k != 8:
                _warn_once("MTP draft top_k=%d != 8; W4A16 patch skipped", top_k)
                continue

            qw13, qs13 = quantize_w4a16_group64(w13)
            qw2, qs2 = quantize_w4a16_group64(w2)
            _prewarm_workspaces(w13.device, e)
            # Smoke-test wrapper launch once outside capture on one prewarmed M.
            try:
                m_test = _PREWARM_MS[len(_PREWARM_MS) // 2]
                ws = fast_mod.get_workspace(int(m_test), 8, e, 2048, 128, w13.device)
                hid = torch.zeros((m_test, 2048), dtype=torch.bfloat16, device=w13.device)
                ids = torch.zeros((m_test, 8), dtype=torch.int32, device=w13.device)
                wts = torch.zeros((m_test, 8), dtype=torch.float32, device=w13.device)
                out = torch.empty_like(hid)
                fast_fn = getattr(fast_mod, "fast_moe", None) or getattr(fast_mod, "launch")
                fast_fn(hid, ids, wts, qw13, qs13, qw2, qs2, out=out, ws=ws,
                        stream=torch.musa.current_stream().musa_stream)
                torch.musa.synchronize()
            except Exception:
                logger.exception(
                    "qwen4_musa: MTP draft fast_moe smoke launch failed; "
                    "keeping BF16 draft MoE"
                )
                continue

            orig_apply = fused.apply
            proxy = _make_proxy_apply(
                layer, routed, fused, orig_apply, qw13, qs13, qw2, qs2, e
            )
            qdict = {
                "w13": qw13,
                "s13": qs13,
                "w2": qw2,
                "s2": qs2,
                "num_experts": e,
                "orig_apply": orig_apply,
            }
            routed._qwen4_mtp_w4a16 = qdict
            routed._qwen4_mtp_w4a16_optimized = True
            if hasattr(fused, "__dict__"):
                fused._qwen4_mtp_w4a16 = qdict
                fused.apply = proxy
            else:
                try:
                    fused.apply = proxy
                except Exception:
                    routed._qwen4_mtp_w4a16_optimized = False
                    logger.exception(
                        "qwen4_musa: cannot install MTP draft MoE proxy apply"
                    )
                    continue
            patched += 1
            logger.warning(
                "qwen4_musa: quantized MTP draft MoE experts to W4A16 "
                "group64 (E=%d w13=%s->%s w2=%s->%s) and routed to FastMoE fast_moe",
                e, tuple(w13.shape), tuple(qw13.shape), tuple(w2.shape), tuple(qw2.shape),
            )
        except Exception:
            logger.exception("qwen4_musa: MTP draft W4A16 optimization failed for a layer")
    return patched


def _install_load_model_hook():
    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            TargetDependentARSpeculator,
        )
    except Exception:
        logger.exception(
            "qwen4_musa: cannot import TargetDependentARSpeculator for MTP W4A16 hook"
        )
        return False
    orig = TargetDependentARSpeculator.load_model
    if getattr(orig, "_qwen4_mtp_w4a16_hook", False):
        return True

    def load_model(self, target_model):
        ret = orig(self, target_model)
        try:
            model = getattr(self, "model", None)
            if model is not None:
                optimize_draft_model(model)
        except Exception:
            logger.exception(
                "qwen4_musa: MTP draft W4A16 post-load optimization failed"
            )
        return ret

    load_model._qwen4_mtp_w4a16_hook = True
    TargetDependentARSpeculator.load_model = load_model
    return True


def install():
    global _INSTALLED, _TORCH, _MOE_ACTIVATION, _FAST_MOE_MAX_M, _PREWARM_MS
    if _INSTALLED:
        return True
    if not _env_enabled(default=True):
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            import torch
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        except Exception:
            logger.exception("qwen4_musa: MTP W4A16 imports failed")
            return False
        _TORCH = torch
        _MOE_ACTIVATION = MoEActivation
        try:
            _FAST_MOE_MAX_M = int(os.environ.get(ENV_MAX_M, "512"))
        except Exception:
            _FAST_MOE_MAX_M = 512
        raw = os.environ.get(ENV_PREWARM, "3,64,192,256")
        ms = []
        for part in raw.split(","):
            try:
                v = int(part.strip())
            except Exception:
                continue
            if v > 0:
                ms.append(v)
        _PREWARM_MS = tuple(ms) if ms else (3, 64, 192, 256)
        if _load_fast_moe_module() is None:
            return False
        if not _install_load_model_hook():
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: installed MTP draft W4A16 MoE patch "
            "(prewarm M=%s, max_M=%d)", _PREWARM_MS, _FAST_MOE_MAX_M
        )
        return True


__all__ = [
    "ENV_ENABLE",
    "install",
    "optimize_draft_model",
    "quantize_w4a16_group64",
]
