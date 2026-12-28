"""MUSA-graph-capture-safe in-place QSA draft-decode metadata refresh (MTP draft).

Drop-in replacement for ``qwen4_musa/patch_qsa_draft_metadata.py``.

Root cause fixed
----------------
MUSA stream capture forbids host-to-device memcpy/copy.  The previous patch
executed ``k_start_loc[0] = 0`` inside ``_update_k_work_metadata``.  On MUSA,
scalar ``__setitem__`` lowers to a host->device copy; during graph capture
``musaMemcpyAsync`` fails with "operation not permitted when stream is
capturing".  ``torch_musa``'s error check then invokes
``c10_retrieve_device_side_assertion_info()`` (printing the harmless-looking
"not implemented now" warning) and raises.  vLLM's ``profile_cudagraph_memory``
swallows the RuntimeError on MUSA, but the aborted capture leaves the stream
flagged as capturing, so ``_teardown_profiling_state``'s
``torch.accelerator.synchronize()`` aborts startup with the reported
``RuntimeError: MUSA error: operation not permitted when stream is capturing``.

The replacement removes every host->device scalar store and handles runtime
padding on device:

* For uniform q=1 draft decode (the captured draft-decode shape), derive
  ``token_to_req`` and ``logical_positions`` elementwise on device:
  ``token_to_req = where(arange < query_start_loc[-1], arange, 0)`` and
  ``logical = where(arange < query_start_loc[-1], seq_lens - 1, -1)``.
  Because ``(seq_len//4 - (seq_len-1)//4).clamp_min(1) == 1``, each active
  request has exactly one pre-indexer work item, so ``k_start_loc`` equals the
  live ``query_start_loc`` and ``k_work`` is filled purely elementwise:
  ``(w, 0)`` for ``w < query_start_loc[-1]`` else ``(-1, -1)``.  The entire
  captured path therefore contains no ``__setitem__``, ``cumsum`` or
  ``torch.searchsorted``.
* Padding matches a fresh ``QSAMetadataBuilder.build`` even when a FULL graph
  captured at ``max_num_seqs`` is replayed with fewer active requests (padded
  rows get ``token_to_req=0, logical_positions=-1, visible_blocks=0,
  slot=-1``).
* ``visible_blocks``, circular/compressed ``slot_mapping`` are refreshed with
  the same formulas as ``_build_qsa_metadata_torch`` using only device ops
  writing into existing buffers (no host sync, no host->device copy, no
  metadata reallocation).  A generic non-q1 fallback keeps the old formulas
  capture-safe (device ``k_start_loc[:1].fill_(0)``) without affecting the
  captured uniform-q1 path.
* On MUSA/CUDA the captured uniform-q1 path can run as one static-buffer
  Triton kernel (``_qsa_update_uniform_q1_kernel``), updating all metadata
  buffers in a single launch with zero temporary allocations (disable with
  ``QWEN4_QSA_UPDATE_TRITON=0`` to use the elementwise torch fallback).
  The kernel is warmed during vLLM's pre-capture warmup; if it is not ready
  inside a capture it falls back to the elementwise path.

Environment
-----------
``QWEN4_QSA_INPLACE_DRAFT_METADATA``
    Default "1" when ``install()`` is called.  Set "0"/off/false/no/none/
    disabled to leave ``supports_draft_decode_metadata_update`` False and keep
    the original eager metadata rebuild fallback.

Integration
-----------
Replace ``qwen4_musa/patch_qsa_draft_metadata.py`` with this file
(or import it explicitly and call ``install()`` in
``qwen4_musa/__init__.py register()`` before models are built)::

    try:
        from . import patch_qsa_draft_metadata as _qsa_md
        _qsa_md.install()
    except Exception:
        logger.exception("qwen4_musa: failed to install QSA draft metadata patch")

The patch must be installed before ``init_attn_backend`` constructs the QSA
metadata builders (it is class-level and idempotent, so plugin ``register()``
in each process is early enough).

Verification
------------
``test_patch_qsa_draft_metadata_cpu.py`` and
``test_patch_qsa_draft_metadata_gpu2.py`` in this directory compare fresh
``build()`` against in-place graph-captured updates for circular and compressed
QSA caches, including padded FULL-graph replay shapes.
"""

from __future__ import annotations

import logging
import os
import threading

try:
    from vllm.triton_utils import HAS_TRITON as _HAS_TRITON
    from vllm.triton_utils import tl as _TL
    from vllm.triton_utils import triton as _TRITON
except Exception:  # pragma: no cover - CPU-only / test environments
    _HAS_TRITON = False
    _TL = None
    _TRITON = None

logger = logging.getLogger("qwen4_musa.track_d.qsa_draft_metadata")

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


def _is_uniform_q1(metadata, num_tokens):
    try:
        return (
            int(getattr(metadata, "decode_query_len", 0)) == 1
            and int(getattr(metadata, "max_query_len", 0)) == 1
            and int(metadata.seq_lens.shape[0]) >= num_tokens
            and int(metadata.query_start_loc.shape[0]) == num_tokens + 1
        )
    except Exception:
        return False


def _update_k_work_metadata(builder, metadata, compress_ratio, uniform_q1=False):
    torch = _TORCH
    k_work = metadata.k_work_metadata
    if k_work is None or k_work.numel() == 0:
        return
    query_start_loc = metadata.query_start_loc
    max_work = int(k_work.shape[0])
    if uniform_q1:
        # Uniform q=1 draft decode: each active request contributes exactly one
        # work item because
        #   (seq_len // 4 - (seq_len - 1) // 4).clamp_min(1) == 1
        # and zero-length padded requests contribute 0.  Hence k_start_loc is
        # exactly query_start_loc and for work item w:
        #   w < query_start_loc[-1] -> (request=w, work_in_request=0)
        #   otherwise               -> (-1, -1)
        # Pure elementwise device ops: no cumsum/searchsorted/setitem in the
        # captured path.
        arange = torch.arange(max_work, device=query_start_loc.device, dtype=torch.int32)
        active = arange < query_start_loc[-1]
        active_i32 = active.to(torch.int32)
        k_work[:, 0].copy_(active_i32 * (arange + 1) - 1)
        k_work[:, 1].copy_(active_i32 - 1)
        return
    # Generic path (non-uniform q>1 or fallback): kept capture-safe (device
    # fill, no host->device scalar copy) but not used by uniform draft decode.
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
    k_start_loc[:1].fill_(0)
    torch.cumsum(num_work_per_request, 0, out=k_start_loc[1:])
    work_scratch = getattr(builder, "_qsa_update_work", None)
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



#
# Single-launch static-buffer update for the captured uniform-q=1 draft path.
#
_ENV_UPDATE_TRITON = "QWEN4_QSA_UPDATE_TRITON"
_TRITON_UPDATE_FAILED = False
_TRITON_UPDATE_READY = False
_TOK_BLOCK = 128


def _triton_update_enabled():
    raw = os.environ.get(_ENV_UPDATE_TRITON)
    if raw is None:
        return True
    return raw.strip().lower() not in _OFF


def _current_stream_capturing():
    for mod_name in ("musa", "cuda"):
        mod = getattr(_TORCH, mod_name, None) if _TORCH is not None else None
        fn = getattr(mod, "is_current_stream_capturing", None)
        if fn is not None:
            try:
                return bool(fn())
            except Exception:
                return False
    return False


if _HAS_TRITON and _TRITON is not None and _TL is not None:

    @_TRITON.jit
    def _qsa_update_uniform_q1_kernel(
        qsl_ptr,
        seq_ptr,
        bt_ptr,
        t2r_ptr,
        logical_ptr,
        visible_ptr,
        slot_ptr,
        kwork_ptr,
        main_slot_ptr,
        num_tokens,
        num_reqs,
        max_work,
        bt_stride0,
        bt_stride1,
        num_bt_rows,
        num_bt_cols,
        compress_ratio,
        storage_block_size,
        circular_size,
        MODE: _TL.constexpr,
        HAS_WORK: _TL.constexpr,
        HAS_MAIN: _TL.constexpr,
        TOKEN_BLOCK: _TL.constexpr,
    ):
        pid = _TL.program_id(0)
        offs = pid * TOKEN_BLOCK + _TL.arange(0, TOKEN_BLOCK)
        qsl_last = _TL.load(qsl_ptr + num_reqs)
        tmask = offs < num_tokens
        mapped = offs < qsl_last
        req = _TL.where(mapped, offs, 0)
        seq = _TL.load(seq_ptr + offs, mask=tmask, other=0).to(_TL.int64)
        logical = _TL.where(mapped, seq - 1, -1)
        row_seq = _TL.load(seq_ptr + req, mask=tmask, other=0).to(_TL.int64)
        vis = _TL.minimum(
            (logical + 1) // compress_ratio,
            row_seq // compress_ratio,
        )
        vis = _TL.maximum(vis, 0)
        _TL.store(t2r_ptr + offs, req.to(_TL.int32), mask=tmask)
        _TL.store(logical_ptr + offs, logical, mask=tmask)
        _TL.store(visible_ptr + offs, vis.to(_TL.int32), mask=tmask)

        if MODE != 0:
            if MODE == 1:
                valid = mapped & (logical >= 0) & (req >= 0) & (req < num_bt_rows)
                safe_req_bt = _TL.minimum(
                    _TL.maximum(req, 0), _TL.maximum(num_bt_rows - 1, 0)
                )
                phys = _TL.load(
                    bt_ptr + safe_req_bt.to(_TL.int64) * bt_stride0,
                    mask=tmask & valid,
                    other=0,
                ).to(_TL.int64)
                valid = valid & (phys > 0)
                safe_req_q = _TL.minimum(
                    _TL.maximum(req, 0), _TL.maximum(num_reqs - 1, 0)
                )
                request_end = _TL.load(
                    qsl_ptr + (safe_req_q + 1).to(_TL.int64),
                    mask=tmask,
                    other=0,
                ).to(_TL.int64)
                keep = (
                    (req >= 0)
                    & (req < num_reqs)
                    & ((offs.to(_TL.int64) + circular_size) >= request_end)
                )
                valid = valid & keep
                pos_safe = _TL.where(valid, logical, 0)
                slot = phys * circular_size + (pos_safe % circular_size)
                slot = _TL.where(valid, slot, -1)
            else:
                cpos = _TL.maximum(logical, 0) // compress_ratio
                lblk = cpos // storage_block_size
                valid = (
                    mapped
                    & (logical >= 0)
                    & (((logical + 1) % compress_ratio) == 0)
                    & (req >= 0)
                    & (req < num_bt_rows)
                    & (lblk < num_bt_cols)
                )
                safe_req = _TL.minimum(
                    _TL.maximum(req, 0), _TL.maximum(num_bt_rows - 1, 0)
                )
                safe_blk = _TL.minimum(
                    _TL.maximum(lblk, 0), _TL.maximum(num_bt_cols - 1, 0)
                )
                phys = _TL.load(
                    bt_ptr
                    + safe_req.to(_TL.int64) * bt_stride0
                    + safe_blk.to(_TL.int64) * bt_stride1,
                    mask=tmask & valid,
                    other=-1,
                ).to(_TL.int64)
                valid = valid & (phys >= 0)
                slot = phys * storage_block_size + (cpos % storage_block_size)
                slot = _TL.where(valid, slot, -1)
                if HAS_MAIN:
                    ms = _TL.load(main_slot_ptr + offs, mask=tmask, other=-1)
                    slot = _TL.where(ms < 0, -1, slot)
            _TL.store(slot_ptr + offs, slot, mask=tmask)

        if HAS_WORK:
            wmask = offs < max_work
            active = offs < qsl_last
            w0 = _TL.where(active, offs, -1)
            w1 = _TL.where(active, 0, -1)
            _TL.store(kwork_ptr + offs.to(_TL.int64) * 2, w0.to(_TL.int32), mask=wmask)
            _TL.store(
                kwork_ptr + offs.to(_TL.int64) * 2 + 1,
                w1.to(_TL.int32),
                mask=wmask,
            )

else:
    _qsa_update_uniform_q1_kernel = None


def _run_triton_uniform_update(metadata, compress_ratio, is_circular):
    """Return True if the fused uniform-q1 metadata kernel was launched."""
    global _TRITON_UPDATE_FAILED, _TRITON_UPDATE_READY
    if (
        _TRITON_UPDATE_FAILED
        or not _triton_update_enabled()
        or _qsa_update_uniform_q1_kernel is None
        or _TRITON is None
    ):
        return False
    try:
        qsl = metadata.query_start_loc
        seq = metadata.seq_lens
        t2r = metadata.token_to_req
        logical = metadata.logical_positions
        visible = metadata.visible_blocks
        slot = metadata.slot_mapping
        bt = metadata.block_table
        num_tokens = int(metadata.num_actual_tokens)
        num_reqs = int(qsl.shape[0] - 1)
        if num_tokens <= 0 or num_reqs <= 0:
            return False
        dev = logical.device
        if dev.type not in ("musa", "cuda") or seq.device != dev:
            return False
        for t in (qsl, seq, t2r, logical, visible, slot, bt):
            if t.device != dev:
                return False
        if (
            qsl.stride(0) != 1
            or seq.stride(0) != 1
            or t2r.stride(0) != 1
            or logical.stride(0) != 1
            or visible.stride(0) != 1
            or slot.stride(0) != 1
        ):
            return False
        if qsl.dtype != _TORCH.int32 or seq.dtype != _TORCH.int32:
            return False
        if t2r.dtype != _TORCH.int32 or visible.dtype != _TORCH.int32:
            return False
        if logical.dtype != _TORCH.int64 or slot.dtype != _TORCH.int64:
            return False
        if int(seq.numel()) < num_tokens or int(qsl.numel()) < num_reqs + 1:
            return False
        if bt.ndim != 2 or bt.dtype != _TORCH.int32 or bt.stride(1) != 1:
            return False
        bt_rows, bt_cols = int(bt.shape[0]), int(bt.shape[1])
        if bt_rows <= 0 or bt_cols <= 0:
            return False

        mode = 1 if is_circular else (2 if compress_ratio != 1 else 0)
        kwork = metadata.k_work_metadata
        has_work = kwork is not None and int(kwork.numel()) > 0
        max_work = 0
        kwork_arg = visible
        if has_work:
            if (
                kwork.dtype != _TORCH.int32
                or kwork.device != dev
                or kwork.ndim != 2
                or kwork.shape[1] != 2
                or kwork.stride(0) != 2
                or kwork.stride(1) != 1
            ):
                return False
            max_work = int(kwork.shape[0])
            kwork_arg = kwork

        main_slot = getattr(metadata, "_qsa_main_slot_mapping", None)
        has_main = False
        main_arg = t2r
        if mode == 2:
            if (
                not isinstance(main_slot, _TORCH.Tensor)
                or main_slot.device != dev
                or main_slot.dtype != _TORCH.int64
                or main_slot.stride(0) != 1
                or int(main_slot.numel()) < num_tokens
            ):
                return False
            has_main = True
            main_arg = main_slot

        capturing = _current_stream_capturing()
        if capturing and not _TRITON_UPDATE_READY:
            return False

        grid = (_TRITON.cdiv(max(num_tokens, max_work), 128),)
        try:
            _qsa_update_uniform_q1_kernel[grid](
                qsl,
                seq,
                bt,
                t2r,
                logical,
                visible,
                slot,
                kwork_arg,
                main_arg,
                num_tokens,
                num_reqs,
                max_work,
                int(bt.stride(0)),
                int(bt.stride(1)),
                bt_rows,
                bt_cols,
                int(compress_ratio),
                int(metadata.storage_block_size),
                int(
                    getattr(
                        metadata,
                        "_qsa_circular_buffer_size",
                        metadata.storage_block_size,
                    )
                ),
                MODE=mode,
                HAS_WORK=has_work,
                HAS_MAIN=has_main,
                TOKEN_BLOCK=_TOK_BLOCK,
                num_warps=1,
            )
        except Exception:
            if capturing:
                raise
            _TRITON_UPDATE_FAILED = True
            logger.exception(
                "qwen4_musa: fused QSA metadata update kernel failed; "
                "falling back to device elementwise update"
            )
            return False
        _TRITON_UPDATE_READY = True
        return True
    except Exception:
        if _current_stream_capturing():
            raise
        logger.exception(
            "qwen4_musa: fused QSA metadata update precheck failed; "
            "falling back to device elementwise update"
        )
        return False


def _update_qsa_metadata(builder, metadata):
    torch = _TORCH
    if not getattr(metadata, "_qsa_inplace_update_ready", False):
        raise RuntimeError(
            "qwen4_musa: QSA draft metadata was not built through the "
            "patched QSAMetadataBuilder.build; cannot update in place. "
            "Set QWEN4_QSA_INPLACE_DRAFT_METADATA=0 to use eager rebuilds."
        )
    if int(getattr(metadata, "num_prefills", 0)) != 0:
        raise RuntimeError(
            "qwen4_musa: update_draft_decode_metadata called on "
            "prefill QSA metadata; fused draft decode expects decode-only metadata"
        )
    num_tokens = int(metadata.num_actual_tokens)
    if num_tokens <= 0:
        return
    compress_ratio = int(metadata.compress_ratio)
    logical = metadata.logical_positions
    device = logical.device
    query_start_loc = metadata.query_start_loc
    seq_lens = metadata.seq_lens
    num_reqs = int(query_start_loc.shape[0] - 1)
    if num_reqs <= 0:
        raise RuntimeError(
            "qwen4_musa: QSA draft metadata has no requests to update"
        )

    # Device-side token->request mapping from the live query_start_loc.
    # A captured FULL graph fixes Python ints/shapes at capture time, while a
    # replay may carry fewer active requests in trailing padded rows (zero-length
    # queries, seq_lens=0).  Deriving token_to_req and the mapped mask on device
    # reproduces a fresh build for both full and padded replays.
    uniform_q1 = _is_uniform_q1(metadata, num_tokens)
    is_circular = bool(
        getattr(metadata, "_qsa_is_circular_buffer", compress_ratio == 1)
    )
    if uniform_q1 and _run_triton_uniform_update(metadata, compress_ratio, is_circular):
        return
    arange_i32 = torch.arange(num_tokens, device=device, dtype=torch.int32)
    qsl_end = query_start_loc[-1]
    mapped = arange_i32 < qsl_end
    if uniform_q1:
        # Uniform q=1 draft decode (the only captured draft-decode shape):
        # query_start_loc is [0, 1, ..., num_active, num_active, ...], so
        # request(t) = t for active tokens and 0 for padding; logical position
        # is seq_lens[t] - 1.  Pure elementwise device ops, no searchsorted.
        metadata.token_to_req.copy_(torch.where(mapped, arange_i32, 0))
        logical.copy_(
            torch.where(mapped, seq_lens[:num_tokens].long() - 1, -1)
        )
    else:
        arange = torch.arange(num_tokens, device=device, dtype=torch.int64)
        qsl_end_i64 = qsl_end.to(torch.int64)
        mapped64 = arange < qsl_end_i64
        requests = torch.searchsorted(query_start_loc[1:], arange, right=True)
        safe_requests = requests.clamp_max(num_reqs - 1)
        metadata.token_to_req.copy_(
            torch.where(mapped64, requests, 0).to(torch.int32)
        )
        # logical_positions: exact formula from qsa_cache._logical_positions
        # for the mapped tokens; padding tokens keep -1 as in the builder.
        query_lens = query_start_loc[1:] - query_start_loc[:-1]
        within_query = arange - query_start_loc.index_select(0, safe_requests).long()
        new_logical = (
            seq_lens.index_select(0, safe_requests).long()
            - query_lens.index_select(0, safe_requests).long()
            + within_query
        )
        logical.copy_(torch.where(mapped64, new_logical, -1))
    req_long = metadata.token_to_req.long()

    # visible_blocks: exact formula from _build_qsa_metadata_torch.
    row_seq_lens = seq_lens.index_select(0, req_long)
    metadata.visible_blocks.copy_(
        torch.minimum(
            (logical + 1) // compress_ratio,
            row_seq_lens // compress_ratio,
        )
        .clamp_min_(0)
        .to(torch.int32)
    )

    # QSA side-cache slot mapping.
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
            query_start_loc=query_start_loc,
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
        _update_k_work_metadata(builder, metadata, compress_ratio, uniform_q1)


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
                "qwen4_musa: failed to allocate QSA in-place update scratch"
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
                "qwen4_musa: failed to attach QSA in-place update state"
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
            "qwen4_musa: %s=0; QSA draft metadata in-place update disabled",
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
                "qwen4_musa: failed to install QSA draft metadata patch"
            )
            return False
        global _TRITON_UPDATE_FAILED, _TRITON_UPDATE_READY
        _TRITON_UPDATE_FAILED = False
        _TRITON_UPDATE_READY = False
        _INSTALLED = True
        logger.warning(
            "qwen4_musa: enabled in-place QSA draft decode metadata update "
            "(supports_draft_decode_metadata_update=True)"
        )
        return True


__all__ = ["ENV_ENABLE", "install"]
