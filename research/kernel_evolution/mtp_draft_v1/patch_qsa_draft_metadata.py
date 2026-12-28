"""In-place QSA draft-decode metadata refresh (Track D).

Implements ``supports_draft_decode_metadata_update = True`` and a capture-safe,
pure static-tensor in-place ``update_draft_decode_metadata`` for
``vllm.models.qwen4_exp.common.qsa_cache.QSAMetadataBuilder`` (the
``QWEN4_EXP_EXP_QSA_STATE`` backend).  This removes the speculator eager
rebuild warning at ``speculator.py:318`` and lets TargetDependentARSpeculator
record the fused multi-step draft decode loop into one FULL graph.

What changes between draft steps
--------------------------------
The draft speculator advances ``positions``/``seq_lens`` in its persistent
``InputBuffers`` and rewrites ``block_tables.slot_mappings`` in place.  QSA
metadata built for step 1 holds:

* persistent views: ``seq_lens``, ``query_start_loc``, ``block_table``,
  ``_qsa_main_slot_mapping`` (the main slot-mapping row view);
* builder-owned persistent buffers: ``token_to_req`` (constant across draft
  steps because query_start_loc is constant), ``logical_positions``,
  ``visible_blocks``, ``slot_mapping`` (circular/compressed) and
  ``k_work_metadata``.

``update_draft_decode_metadata`` recomputes the builder-owned buffers from the
persistent views using exactly the formulas in ``_build_qsa_metadata_torch``
and ``circular_qsa_slot_mapping`` / ``compressed_qsa_slot_mapping``.  It emits
only device ops writing into existing metadata tensors (no host sync, no
metadata reallocation), so it is safe inside a MUSA/CUDA graph capture.

Environment
-----------
``QWEN4_QSA_INPLACE_DRAFT_METADATA``
    Default "1" when ``install()`` is called.  Set "0"/off/false/no/none/
    disabled to leave ``supports_draft_decode_metadata_update`` False and keep
    the original eager metadata rebuild fallback.

Verification
------------
Run ``test_patch_qsa_draft_metadata_cpu.py`` (same directory) which compares
fresh ``build()`` output against in-place updated metadata for circular
(compress_ratio=1) and compressed (compress_ratio=4, with k_work metadata)
QSA state caches across multiple draft steps.

Integration
-----------
In qwen4_moe_plugin_impl/__init__.py register()::

    try:
        from . import patch_qsa_draft_metadata as _qsa_md
        _qsa_md.install()
    except Exception:
        logger.exception("qwen4_moe_plugin: failed to install QSA draft metadata patch")
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger("qwen4_moe_plugin.track_d.qsa_draft_metadata")

ENV_ENABLE = "QWEN4_QSA_INPLACE_DRAFT_METADATA"
_OFF = ("", "0", "off", "false", "no", "none", "disabled")

_LOCK = threading.Lock()
_INSTALLED = False
_QC = None
_TORCH = None
_PAD_SLOT_ID = -1


def _env_enabled(default=True):
    raw = os.environ.get(ENV_ENABLE)
    if raw is None:
        return default
    return raw.strip().lower() not in _OFF


def _update_k_work_metadata(builder, metadata, compress_ratio):
    torch = _TORCH
    k_work = metadata.k_work_metadata
    if k_work is None or k_work.numel() == 0:
        return
    query_start_loc = metadata.query_start_loc
    seq_lens = metadata.seq_lens
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    chunk_starts = seq_lens - query_lens
    num_work_per_request = (
        seq_lens // compress_ratio - chunk_starts // compress_ratio
    )
    num_work_per_request = torch.where(
        query_lens > 0, num_work_per_request.clamp_min(1), 0
    )
    num_reqs = int(query_lens.shape[0])
    scratch = getattr(builder, "_qsa_update_k_start_loc", None)
    if (
        scratch is None
        or scratch.device != query_start_loc.device
        or scratch.shape[0] < num_reqs + 1
    ):
        k_start_loc = torch.empty(
            num_reqs + 1, dtype=torch.int32, device=query_start_loc.device
        )
    else:
        k_start_loc = scratch[: num_reqs + 1]
    k_start_loc[0] = 0
    torch.cumsum(num_work_per_request, 0, out=k_start_loc[1:])
    work_scratch = getattr(builder, "_qsa_update_work", None)
    max_work = int(k_work.shape[0])
    if (
        work_scratch is None
        or work_scratch.device != query_start_loc.device
        or int(work_scratch.numel()) < max_work
    ):
        work = torch.arange(max_work, device=query_start_loc.device)
    else:
        work = work_scratch[:max_work]
    requests = torch.searchsorted(k_start_loc[1:], work, right=True)
    active = work < k_start_loc[-1]
    work_in_request = work - k_start_loc[requests.clamp_max(num_reqs - 1)]
    k_work[:, 0].copy_(torch.where(active, requests, -1).to(torch.int32))
    k_work[:, 1].copy_(torch.where(active, work_in_request, -1).to(torch.int32))


def _update_qsa_metadata(builder, metadata):
    torch = _TORCH
    if not getattr(metadata, "_qsa_inplace_update_ready", False):
        raise RuntimeError(
            "qwen4_moe_plugin: QSA draft metadata was not built through the "
            "patched QSAMetadataBuilder.build; cannot update in place. "
            "Set QWEN4_QSA_INPLACE_DRAFT_METADATA=0 to use eager rebuilds."
        )
    if int(getattr(metadata, "num_prefills", 0)) != 0:
        raise RuntimeError(
            "qwen4_moe_plugin: update_draft_decode_metadata called on "
            "prefill QSA metadata; fused draft decode expects decode-only metadata"
        )
    num_tokens = int(metadata.num_actual_tokens)
    if num_tokens <= 0:
        return
    compress_ratio = int(metadata.compress_ratio)
    num_mapped = int(getattr(metadata, "_qsa_num_mapped_tokens", num_tokens))
    logical = metadata.logical_positions
    device = logical.device

    # logical_positions: identical to qsa_cache._logical_positions() for the
    # mapped tokens; padding tokens keep -1 as in the torch builder.
    if num_mapped > 0:
        requests = metadata.token_to_req[:num_mapped].long()
        query_lens = torch.diff(metadata.query_start_loc)
        arange = torch.arange(num_mapped, device=device, dtype=torch.int64)
        within_query = arange - metadata.query_start_loc.index_select(
            0, requests
        ).long()
        new_logical = (
            metadata.seq_lens.index_select(0, requests).long()
            - query_lens.index_select(0, requests).long()
            + within_query
        )
        logical[:num_mapped].copy_(new_logical)
    if num_mapped < num_tokens:
        logical[num_mapped:].fill_(-1)

    # visible_blocks: exact formula from _build_qsa_metadata_torch.
    row_seq_lens = metadata.seq_lens.index_select(0, metadata.token_to_req.long())
    metadata.visible_blocks.copy_(
        torch.minimum(
            (logical + 1) // compress_ratio,
            row_seq_lens // compress_ratio,
        )
        .clamp_min_(0)
        .to(torch.int32)
    )

    # QSA side-cache slot mapping.
    is_circular = bool(getattr(metadata, "_qsa_is_circular_buffer", compress_ratio == 1))
    if is_circular:
        circular_size = int(
            getattr(
                metadata,
                "_qsa_circular_buffer_size",
                metadata.storage_block_size,
            )
        )
        _QC.circular_qsa_slot_mapping(
            metadata.block_table,
            metadata.token_to_req,
            logical,
            circular_size,
            query_start_loc=metadata.query_start_loc,
            out=metadata.slot_mapping,
        )
    elif compress_ratio == 1:
        # No custom slot buffer: metadata.slot_mapping aliases the persistent
        # main slot-mapping view, which compute_slot_mappings already updated.
        pass
    else:
        _QC.compressed_qsa_slot_mapping(
            metadata.block_table,
            metadata.token_to_req,
            logical,
            int(metadata.storage_block_size),
            compress_ratio,
            out=metadata.slot_mapping,
        )
        main_slot = getattr(metadata, "_qsa_main_slot_mapping", None)
        if main_slot is not None:
            metadata.slot_mapping.masked_fill_(main_slot[:num_tokens] < 0, -1)

    # Pre-indexer work metadata (compressed cache only).
    if metadata.k_work_metadata is not None and metadata.k_work_metadata.numel() > 0:
        _update_k_work_metadata(builder, metadata, compress_ratio)


def _patch_builder_classes():
    global _QC, _TORCH
    import torch
    from vllm.models.qwen4_exp.common import qsa_cache as qc

    _QC = qc
    _TORCH = torch
    cls = qc.QSAMetadataBuilder
    if getattr(cls, "_qwen4_inplace_update_patched", False):
        return True
    orig_init = cls.__init__
    orig_build = cls.build

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            device = self.device
            max_reqs = int(self.vllm_config.scheduler_config.max_num_seqs)
            self._qsa_update_k_start_loc = torch.empty(
                max_reqs + 2, dtype=torch.int32, device=device
            )
            k_work_buf = getattr(self, "k_work_metadata_buffer", None)
            k_work_size = int(k_work_buf.shape[0]) if k_work_buf is not None else 0
            if k_work_size > 0:
                self._qsa_update_work = torch.arange(
                    k_work_size, dtype=torch.int64, device=device
                )
            else:
                self._qsa_update_work = torch.empty(
                    0, dtype=torch.int64, device=device
                )
        except Exception:
            logger.exception(
                "qwen4_moe_plugin: failed to allocate QSA in-place update scratch"
            )

    def patched_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = orig_build(self, common_prefix_len, common_attn_metadata, fast_build)
        try:
            num_tokens = int(common_attn_metadata.num_actual_tokens)
            metadata._qsa_is_circular_buffer = bool(self.is_circular_buffer)
            metadata._qsa_circular_buffer_size = (
                int(self.kv_cache_spec.block_size)
                if self.is_circular_buffer
                else 0
            )
            metadata._qsa_main_slot_mapping = common_attn_metadata.slot_mapping[
                :num_tokens
            ]
            metadata._qsa_num_mapped_tokens = int(
                common_attn_metadata.query_start_loc_cpu[-1]
            )
            metadata._qsa_inplace_update_ready = True
        except Exception:
            metadata._qsa_inplace_update_ready = False
            logger.exception(
                "qwen4_moe_plugin: failed to attach QSA in-place update state"
            )
        return metadata

    def update_draft_decode_metadata(self, metadata):
        return _update_qsa_metadata(self, metadata)

    patched_init._qwen4_inplace_update_patched = True
    cls.__init__ = patched_init
    cls.build = patched_build
    cls.update_draft_decode_metadata = update_draft_decode_metadata
    cls.supports_draft_decode_metadata_update = True
    return True


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _env_enabled(default=True):
        logger.warning(
            "qwen4_moe_plugin: %s=0; QSA draft metadata in-place update disabled",
            ENV_ENABLE,
        )
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            _patch_builder_classes()
        except Exception:
            logger.exception(
                "qwen4_moe_plugin: failed to install QSA draft metadata patch"
            )
            return False
        _INSTALLED = True
        logger.warning(
            "qwen4_moe_plugin: enabled in-place QSA draft decode metadata update "
            "(supports_draft_decode_metadata_update=True)"
        )
        return True


__all__ = ["ENV_ENABLE", "install"]
