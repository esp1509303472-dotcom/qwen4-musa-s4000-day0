"""Env-gated drop-in patch: replace vLLM Triton causal_conv1d_update with the
native MUSA kernel in wave6_gdn_conv.

Enable with QWEN4_GDN_NATIVE_CONV=1 (default off). Calls outside the fast-path
contract (non-BF16, width != 2..6, q_len > MAX_Q, APC args, non-MUSA tensors)
transparently fall back to the original Triton implementation.
"""
from __future__ import annotations

import os

import fast_conv1d

_PATCHED_FUNCS = []


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _make_patched(orig):
    if getattr(orig, "_wave6_native_conv", False):
        return orig

    def causal_conv1d_update(
        x, conv_state, weight, bias=None, activation=None,
        conv_state_indices=None, num_accepted_tokens=None,
        query_start_loc=None, max_query_len=-1, null_block_id=0,
        block_idx_last_scheduled_token=None, initial_state_idx=None,
        validate_data=False, out=None,
    ):
        if _env_on("QWEN4_GDN_NATIVE_CONV"):
            res = fast_conv1d.try_native_causal_conv1d_update(
                x, conv_state, weight, bias, activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                null_block_id=null_block_id,
                block_idx_last_scheduled_token=block_idx_last_scheduled_token,
                initial_state_idx=initial_state_idx,
                validate_data=validate_data,
                out=out,
            )
            if res is not None:
                return res
        return orig(
            x, conv_state, weight, bias, activation,
            conv_state_indices=conv_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            null_block_id=null_block_id,
            block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            initial_state_idx=initial_state_idx,
            validate_data=validate_data,
            out=out,
        )

    causal_conv1d_update._wave6_native_conv = True
    causal_conv1d_update._wave6_orig = orig
    return causal_conv1d_update


def install(force: bool = False):
    """Patch causal_conv1d_update everywhere Qwen GDN resolves it.

    Call after vLLM modules are importable and BEFORE model graph capture.
    Safe to call repeatedly.
    """
    if not force and not _env_on("QWEN4_GDN_NATIVE_CONV"):
        return False
    mods = []
    try:
        from vllm.model_executor.layers.mamba.ops import causal_conv1d as cc
        mods.append(cc)
    except Exception:
        pass
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qg
        mods.append(qg)
    except Exception:
        pass
    for m in mods:
        orig = getattr(m, "causal_conv1d_update", None)
        if orig is None:
            continue
        new = _make_patched(orig)
        if new is not orig:
            setattr(m, "causal_conv1d_update", new)
            _PATCHED_FUNCS.append((m.__name__, new))
    return True


def uninstall():
    for name, fn in list(_PATCHED_FUNCS):
        orig = getattr(fn, "_wave6_orig", None)
        if orig is None:
            continue
        for mod_name, mod in list(__import__("sys").modules.items()):
            if mod_name == name and getattr(mod, "causal_conv1d_update", None) is fn:
                setattr(mod, "causal_conv1d_update", orig)
    _PATCHED_FUNCS.clear()
