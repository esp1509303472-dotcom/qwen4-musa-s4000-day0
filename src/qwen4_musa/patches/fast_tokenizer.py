"""Forced Rust fast tokenizer hook for Qwen4-35B-A3B (env-switchable).

Why vLLM warns:
  root `<model_dir>/tokenizer_config.json` selects the
  custom Python tokenizer `Qwen4Tokenizer` (PreTrainedTokenizer, tiktoken
  encode/decode, auto_map tokenization_qwen4.py), so `AutoTokenizer` returns
  `is_fast=False`, vLLM logs "Using a slow tokenizer" and uses
  `SlowIncrementalDetokenizer` (a Python per-token loop).

What this hook does (only when QWEN4_FAST_TOKENIZER=1):
  Patches `vllm.tokenizers.hf.CachedHfTokenizer.from_pretrained` so that for
  the Qwen4 model root (detected by tokenizer_class=Qwen4Tokenizer / auto_map
  tokenization_qwen4 + `<root>/tokenizer-compat/tokenizer.json`) it loads the
  Rust `TokenizersBackend` fast tokenizer from `tokenizer-compat/` without
  modifying any model file. The returned object is still a
  `TokenizersBackend`, so vLLM uses `FastIncrementalDetokenizer` (DecodeStream)
  and `tokenizer.is_fast == True`.
  The in-memory tokenizer is completed with the 243 unused reserved vocab slots
  (248077..248319) as non-special tokens so len()/vocab_size/decode match the
  official tokenizer exactly for every valid model token id.

Identity / accuracy:
  * Direct text `encode`/`decode` and chat-template token IDs were verified
    100% identical to the official slow tokenizer on the eval prompt suite at
    token counts 256/384/512/1024/32768 (and smoke prompts), including
    reserved-token ids and Unicode text.
  * IMPORTANT: literal protocol delimiters (e.g. `<think>`, `<tool_call>`) in
    user data tokenize differently when the fast tokenizer tokenizes the whole
    rendered Jinja string (special token IDs) versus the official Python
    segment encoder (ordinary BPE text). To guarantee bit-exactness for all
    inputs, default mode `hybrid` delegates `apply_chat_template` to the
    official slow tokenizer (lazily loaded read-only) while using the Rust
    tokenizer for decode/encode/detokenization. This also keeps prompt
    tokenization fast: tiktoken segment encode is 0.5 ms (256 tok) / 8.9 ms
    (32768 tok), whereas fast TokenizersBackend Jinja path is 0.8 ms / 79 ms
    because the `tokenizers` regex is slower on long text.
  * `QWEN4_FAST_TOKENIZER_MODE=fast` opts into the Jinja+Rust apply_chat_template
    path for safe text prompts (no added-token strings, no non-text content),
    falling back to the slow encoder otherwise. Default remains `hybrid`,
    which is exact and faster for long prompts.

Integration (plugin register(), under env switch; no shared file edits):
    if os.environ.get("QWEN4_FAST_TOKENIZER") == "1":
        try:
            from patch_fast_tokenizer import install
            install()
        except Exception:
            logger.exception("qwen4_musa: failed to install fast tokenizer hook")

Environment:
    QWEN4_FAST_TOKENIZER=1          enable hook (default off)
    QWEN4_FAST_TOKENIZER_MODE=hybrid|fast   default hybrid
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

logger = logging.getLogger("qwen4_musa")

_ENV = "QWEN4_FAST_TOKENIZER"
_MODE_ENV = "QWEN4_FAST_TOKENIZER_MODE"
_INSTALLED = False
_ORIG_FROM_PRETRAINED = None
_SLOW_LOCK = threading.Lock()
_SLOW_TOKENIZERS: dict[str, Any] = {}
_DEFAULT_QWEN4_VOCAB = 248320


def _enabled() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _mode() -> str:
    m = os.environ.get(_MODE_ENV, "hybrid").strip().lower()
    return m if m in ("hybrid", "fast") else "hybrid"


def _model_vocab_size(root: str) -> int:
    try:
        with open(os.path.join(root, "config.json")) as f:
            cfg = json.load(f)
        text_cfg = cfg.get("text_config") or {}
        v = text_cfg.get("vocab_size") or cfg.get("vocab_size")
        if isinstance(v, int) and v > 0:
            return v
    except Exception:
        pass
    return _DEFAULT_QWEN4_VOCAB


def _is_qwen4_root(path: str) -> bool:
    try:
        cfg_path = os.path.join(path, "tokenizer_config.json")
        compat_json = os.path.join(path, "tokenizer-compat", "tokenizer.json")
        if not (os.path.isfile(cfg_path) and os.path.isfile(compat_json)):
            return False
        with open(cfg_path) as f:
            cfg = json.load(f)
        auto_map = cfg.get("auto_map") or {}
        tok_class = cfg.get("tokenizer_class") or ""
        mapped = str(auto_map.get("AutoTokenizer", ""))
        return tok_class == "Qwen4Tokenizer" or "tokenization_qwen4" in mapped
    except Exception:
        return False


def _get_slow_tokenizer(root: str):
    with _SLOW_LOCK:
        tok = _SLOW_TOKENIZERS.get(root)
        if tok is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
            _SLOW_TOKENIZERS[root] = tok
        return tok


def _has_special_or_nontext(obj, specials: tuple[str, ...]) -> bool:
    if obj is None:
        return False
    if isinstance(obj, str):
        return any(s in obj for s in specials if s)
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _has_special_or_nontext(k, specials) or _has_special_or_nontext(v, specials):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_special_or_nontext(v, specials) for v in obj)
    return not isinstance(obj, (int, float, bool))


def _strip_chat_template_kwarg(kwargs: dict[str, Any]) -> dict[str, Any]:
    # The official Qwen4Tokenizer.apply_chat_template ignores chat_template
    # (it uses its Python segment encoder); drop it to avoid warning noise.
    if "chat_template" in kwargs:
        kwargs = dict(kwargs)
        kwargs.pop("chat_template", None)
    return kwargs


def _complete_reserved_vocab(tok, root: str) -> None:
    """Add any missing reserved Qwen4 vocab slots in-memory (no file changes)."""
    expected = _model_vocab_size(root)
    vocab = tok.get_vocab()
    if not vocab:
        return
    max_id = max(vocab.values())
    if max_id + 1 >= expected:
        return
    # Qwen4 reserved slots are contiguous after the known added tokens.
    missing = [
        f"<|reserved_token_{i}|>" for i in range(max_id + 1, expected)
    ]
    added = tok.add_tokens(missing, special_tokens=False)
    new_vocab = tok.get_vocab()
    got_max = max(new_vocab.values()) if new_vocab else -1
    logger.info(
        "qwen4_musa: added %s reserved vocab slots to fast tokenizer "
        "(vocab_size=%d max_id=%d)",
        added,
        len(new_vocab),
        got_max,
    )


def _build_fast_tokenizer_for_root(
    cls,
    path_or_repo_id,
    *args,
    trust_remote_code: bool = False,
    revision: str | None = None,
    download_dir: str | None = None,
    **kwargs,
):
    root = os.path.abspath(str(path_or_repo_id))
    if not _is_qwen4_root(root):
        return None
    from transformers import AutoTokenizer
    from vllm.tokenizers.hf import get_cached_tokenizer

    compat_dir = os.path.join(root, "tokenizer-compat")
    fast_kwargs = dict(kwargs)
    # vLLM passes the root model config; compat tokenizer defines TokenizersBackend
    # itself and does not need it (avoids Qwen4MoeConfig class mismatch warnings).
    fast_kwargs.pop("config", None)
    fast_kwargs.pop("use_fast", None)
    fast_kwargs.pop("tokenizer_type", None)
    fast_kwargs.pop("mistral_format", None)
    tok = AutoTokenizer.from_pretrained(
        compat_dir,
        *args,
        trust_remote_code=False,
        revision=revision,
        cache_dir=download_dir,
        **fast_kwargs,
    )
    if not getattr(tok, "is_fast", False):
        logger.warning(
            "qwen4_musa: tokenizer-compat did not load as fast tokenizer; "
            "falling back to official slow tokenizer"
        )
        return None
    try:
        _complete_reserved_vocab(tok, root)
    except Exception:
        logger.exception(
            "qwen4_musa: failed to add reserved vocab slots to fast "
            "tokenizer; continuing with base vocab"
        )

    mode = _mode()
    if mode == "hybrid":
        # Eagerly load the official slow tokenizer used only for
        # apply_chat_template delegation, so the first request does not pay
        # the ~1.4s load latency.
        try:
            _get_slow_tokenizer(root)
        except Exception:
            logger.exception(
                "qwen4_musa: failed to preload slow tokenizer for hybrid "
                "apply_chat_template; falling back to official slow tokenizer"
            )
            return None
    base_cls = tok.__class__
    base_apply = getattr(base_cls, "apply_chat_template")

    # Special-token list from compat config for fast-mode safety guard.
    try:
        with open(os.path.join(compat_dir, "tokenizer_config.json")) as f:
            _cfg = json.load(f)
        known_added = {
            int(k): (v.get("content", "") if hasattr(v, "get") else str(v))
            for k, v in (_cfg.get("added_tokens_decoder") or {}).items()
        }
        special_set = {
            v for v in known_added.values() if v
        } | set(_cfg.get("additional_special_tokens") or [])
        max_added_id = max(known_added) if known_added else 0
        expected = _model_vocab_size(root)
        # Reserved slots are recognized by the slow tiktoken tokenizer when
        # allowed_special='all'; include them in the fast-mode fallback guard.
        reserved_names = {
            f"<|reserved_token_{i}|>" for i in range(max_added_id + 1, expected)
        }
        specials = tuple(sorted(special_set | reserved_names))
    except Exception:
        known_added = {}
        specials = ()

    class Qwen4FastTokenizer(base_cls):  # type: ignore[misc, valid-type]
        _qwen4_model_root = root
        _qwen4_template_mode = mode
        _qwen4_specials = specials
        _qwen4_added_token_ids = known_added

        @property
        def vocab_size(self):
            return len(self)

        @property
        def added_token_ids(self):
            # Keep vLLM FastIncrementalDetokenizer's special-token spacing set
            # identical to the official tokenizer (33 known added tokens, not
            # the 243 non-special reserved vocab slots).
            return dict(self._qwen4_added_token_ids)

        def get_added_tokens_decoder(self):
            # PreTrainedTokenizer API needed by vLLM FastIncrementalDetokenizer
            # when skip_special_tokens=False.
            return dict(getattr(self, "_added_tokens_decoder", {}) or {})

        def apply_chat_template(self, conversation=None, *args, **kwargs):
            use_slow = self._qwen4_template_mode != "fast"
            if not use_slow:
                if self._qwen4_specials and _has_special_or_nontext(
                    conversation, self._qwen4_specials
                ):
                    use_slow = True
                elif kwargs.get("tools") is not None:
                    if _has_special_or_nontext(kwargs.get("tools"), self._qwen4_specials):
                        use_slow = True
                elif args:
                    use_slow = True
            if use_slow:
                slow = _get_slow_tokenizer(self._qwen4_model_root)
                slow_kwargs = _strip_chat_template_kwarg(kwargs)
                return slow.apply_chat_template(conversation, *args, **slow_kwargs)
            return base_apply(self, conversation, *args, **kwargs)

    try:
        tok.__class__ = Qwen4FastTokenizer
    except TypeError:
        logger.warning(
            "qwen4_musa: could not rebind fast tokenizer class; using slow"
        )
        return None
    out = get_cached_tokenizer(tok)
    logger.warning(
        "qwen4_musa: using Rust fast tokenizer from %s "
        "(slow_tokenizer=False, mode=%s, root=%s)",
        compat_dir,
        mode,
        root,
    )
    return out


def install() -> bool:
    global _INSTALLED, _ORIG_FROM_PRETRAINED
    if _INSTALLED:
        return True
    if not _enabled():
        logger.info(
            "qwen4_musa: %s not set; fast tokenizer hook not installed", _ENV
        )
        return False
    try:
        from vllm.tokenizers.hf import CachedHfTokenizer

        orig_func = CachedHfTokenizer.from_pretrained.__func__

        def _patched_from_pretrained(
            cls,
            path_or_repo_id,
            *args,
            trust_remote_code: bool = False,
            revision: str | None = None,
            download_dir: str | None = None,
            **kwargs,
        ):
            try:
                if args:
                    return orig_func(
                        cls,
                        path_or_repo_id,
                        *args,
                        trust_remote_code=trust_remote_code,
                        revision=revision,
                        download_dir=download_dir,
                        **kwargs,
                    )
                fast_tok = _build_fast_tokenizer_for_root(
                    cls,
                    path_or_repo_id,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    download_dir=download_dir,
                    **kwargs,
                )
                if fast_tok is not None:
                    return fast_tok
            except Exception:
                logger.exception(
                    "qwen4_musa: fast tokenizer load failed for %r; "
                    "falling back to official slow tokenizer",
                    path_or_repo_id,
                )
            return orig_func(
                cls,
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                download_dir=download_dir,
                **kwargs,
            )

        _ORIG_FROM_PRETRAINED = orig_func
        CachedHfTokenizer.from_pretrained = classmethod(_patched_from_pretrained)
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: installed %s fast tokenizer hook (mode=%s)",
            _ENV,
            _mode(),
        )
        return True
    except Exception:
        logger.exception("qwen4_musa: failed to install fast tokenizer hook")
        return False


def uninstall() -> None:
    global _INSTALLED, _ORIG_FROM_PRETRAINED
    if not _INSTALLED or _ORIG_FROM_PRETRAINED is None:
        return
    try:
        from vllm.tokenizers.hf import CachedHfTokenizer

        CachedHfTokenizer.from_pretrained = classmethod(_ORIG_FROM_PRETRAINED)
    finally:
        _INSTALLED = False
        _ORIG_FROM_PRETRAINED = None
