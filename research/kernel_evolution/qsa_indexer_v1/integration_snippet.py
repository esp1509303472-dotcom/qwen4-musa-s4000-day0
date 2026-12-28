# SPDX-License-Identifier: Apache-2.0
"""Integration entry point for dynamic QSA indexer GPU-dynamic QSA indexer.

Call this ONCE after the plugin / QSA short-KV / patch_qsa_fast patches have
installed (QSAIndexer.forward must still be the previous implementation).
The module is read-only w.r.t. vLLM and shared plugin files.
"""
from __future__ import annotations

import os
import sys

TRACK_DIR = "/workspace/qwen4_moe_plugin/track_j1_qsa_indexer"


def install_dynamic_indexer(env_default: bool = True) -> bool:
    if env_default and "QWEN4_QSA_DYNAMIC_INDEXER" not in os.environ:
        os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
    if TRACK_DIR not in sys.path:
        sys.path.insert(0, TRACK_DIR)
    import qsa_dynamic_indexer  # noqa: WPS433

    return qsa_dynamic_indexer.install()


# Recommended environment (do not modify shared env files; export in launcher):
#   export QWEN4_QSA_DYNAMIC_INDEXER=1
#   export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
#   unset  QWEN4_QSA_IDX_SHORT_MIN      # superseded by this module
# Keep existing QWEN4_QSA_SHORT_FAST / QWEN4_QSA_SHARED_KV for the rest of the
# plugin stack if needed; our install() replaces QSAIndexer.forward and
# neutralizes patch_qsa_fast's CPU max_seq>2051 graph->eager dispatch guard.
#
# Integration point inside qwen4_moe_plugin_impl/__init__.py:register(),
# immediately after the QSA short-KV block (after lines installing
# patch_qsa_shared_kv / qsa_idx_short_min):
#
#   if os.environ.get("QWEN4_QSA_DYNAMIC_INDEXER", "0").lower() in ("1","true","yes","on"):
#       try:
#           import sys as _sys
#           _j1 = "/workspace/qwen4_moe_plugin/track_j1_qsa_indexer"
#           if _j1 not in _sys.path:
#               _sys.path.insert(0, _j1)
#           import qsa_dynamic_indexer as _j1_idx
#           _j1_idx.install()
#       except Exception:
#           logger.exception("qwen4_moe_plugin: failed to install dynamic QSA indexer dynamic QSA indexer")
