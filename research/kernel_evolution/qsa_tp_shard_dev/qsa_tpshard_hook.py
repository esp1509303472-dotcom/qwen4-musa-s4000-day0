# SPDX-License-Identifier: Apache-2.0
"""Env-gated TP auto-configuration + hardened graph-safe sharded gather for WMMA dynamic QSA indexer.

Drop-in hook that sits ON TOP of /workspace/qwen4_moe_plugin/track_j3_indexer
(read-only; no shared files edited).  It:

  1. Detects the TP group lazily after distributed/TP init (first QSAIndexer
     forward, or before ModelCudaGraphManager.capture) and calls
     ``configure_tp_sharding(group=get_tp_group().device_group, rank=..., world_size=...)``
     on every rank.  Until TP init it pins the sharder to a world=1 sentinel so
     WMMA dynamic QSA indexer cannot fall back to the default (possibly DP-wide) process group.
  2. Hardens ``_launch_dynamic_sharded``: block_indices are all-gathered with
     ``torch.distributed.all_gather_into_tensor`` into a dedicated, static,
     preallocated ``[M, 512]`` int32 buffer (``shard_ws["gather_bi"]``), never
     into the aliased non-sharded workspace buffer.  Shape/dtype/contiguity and
     non-aliasing are checked at launch (Python-time, graph-capture safe).
  3. Preallocates full + shard workspaces, Triton select workspace, and the
     static gather buffer before graph capture for M in {64,192,256} and
     q_len in {1..4} (all valid M%q==0 shapes), warming both sharded (when
     num_reqs % TP == 0) and non-sharded (exact uneven-num_reqs fallback) paths.

Env gates:
  QWEN4_QSA_TP_AUTOCONFIG=1   master gate for this module (default off)
  QWEN4_QSA_FAST_TP_SHARD     row-sharding gate (default; auto-set to 1 if unset,
                              install() returns False if explicitly 0/off)
  QWEN4_QSA_TP_WARMUP         pre-capture shape warmup (default 1)
  QWEN4_QSA_TP_PAGE_SIZE      production page size (default 144)
  QWEN4_QSA_TP_TABLE_WIDTH    block-table width (default 122 -> columns 17568)
  QWEN4_QSA_TP_COLUMNS        optional explicit columns override
  QWEN4_QSA_TP_WARM_QLENS     default "1,2,3,4"
  QWEN4_QSA_TP_WARM_MS        default "64,192,256"

Integration (after the existing J3 install block in qwen4_moe_plugin_impl/__init__.py
or in the launcher/sitecustomize after plugin register()):
    import sys as _sys
    _sys.path.insert(0, "/workspace/qwen4_moe_plugin/wave6_j3_tpshard")
    import qsa_tpshard_hook as _j3tp
    _j3tp.install()

Every rank must run the same env/config and enter capture in lockstep because the
pre-capture warmup performs eager all_gather collectives in a deterministic order.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from functools import wraps

logger = logging.getLogger("qsa_tpshard_hook")

TRACK_J3_DIR = "/workspace/qwen4_moe_plugin/track_j3_indexer"
_ENV_AUTO = "QWEN4_QSA_TP_AUTOCONFIG"
_ENV_SHARD = "QWEN4_QSA_FAST_TP_SHARD"
_ENV_WARM = "QWEN4_QSA_TP_WARMUP"
DEFAULT_PAGE_SIZE = 144
DEFAULT_TABLE_WIDTH = 122
DEFAULT_QLENS = (1, 2, 3, 4)
DEFAULT_MS = (64, 192, 256)
_BLOCK_TOPK = 512

_LOCK = threading.RLock()
_STATE = {
    "installed": False,
    "configured": False,
    "resolved_world": 0,
    "warm_done": set(),
    "warmed_shapes": None,
    "gather_calls": 0,
}


def _truthy(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _auto_enabled() -> bool:
    return _truthy(_ENV_AUTO, False)


def _import_j3():
    if TRACK_J3_DIR not in sys.path:
        sys.path.insert(0, TRACK_J3_DIR)
    import qsa_dynamic_indexer_fast as qdi
    return qdi


def _get_tp_group_info():
    """Return dict(group, rank, world) for the TP group or None if not ready."""
    try:
        from vllm.distributed import parallel_state as ps
    except Exception as exc:
        logger.debug("qsa_tpshard_hook: vllm parallel_state unavailable: %r", exc)
        return None
    try:
        tp = ps.get_tp_group()
    except Exception as exc:
        logger.debug("qsa_tpshard_hook: get_tp_group not ready: %r", exc)
        return None
    try:
        world = int(getattr(tp, "world_size", 0))
        rank = getattr(tp, "rank_in_group", None)
        if rank is None:
            rank = getattr(tp, "rank", -1)
        rank = int(rank)
        group = getattr(tp, "device_group", None)
        if world > 1 and group is None:
            logger.warning(
                "qsa_tpshard_hook: TP group world=%d has no device_group; "
                "refusing unsafe default-group fallback", world,
            )
            return None
        return {
            "group": group,
            "rank": rank,
            "world": world,
            "unique_name": getattr(tp, "unique_name", None),
            "rank_global": getattr(tp, "rank", None),
            "ranks": getattr(tp, "ranks", None),
        }
    except Exception:
        logger.exception("qsa_tpshard_hook: failed to read TP group attributes")
        return None


def _pin_sentinel(qdi) -> None:
    """Explicitly disable sharding (world=1) until a real TP group is found.

    Prevents WMMA dynamic QSA indexer's _get_tp_context() fallback to torch.distributed's
    default group, which with DP>1 could wrongly shard across DP ranks.
    """
    ctx = getattr(qdi, "_TP_CTX", None)
    if isinstance(ctx, dict) and int(ctx.get("world", 1)) > 1 and not ctx.get("_qsa_tpshard_disabled"):
        return  # user/previous explicit configuration wins
    qdi._TP_CTX = {
        "rank": 0,
        "world": 1,
        "group": None,
        "_qsa_tpshard_disabled": True,
    }


def configure_from_tp_group(force: bool = False):
    """Detect the TP group and bind WMMA dynamic QSA indexer sharding. Safe to call repeatedly."""
    qdi = _import_j3()
    if not _auto_enabled():
        return getattr(qdi, "_TP_CTX", None)
    with _LOCK:
        ctx = getattr(qdi, "_TP_CTX", None)
        if isinstance(ctx, dict) and int(ctx.get("world", 1)) > 1 and not ctx.get("_qsa_tpshard_disabled"):
            _STATE["configured"] = True
            _STATE["resolved_world"] = int(ctx.get("world", 1))
            return ctx
        if _STATE.get("resolved_world") == 1 and not force:
            return ctx
        info = _get_tp_group_info()
        if info is None:
            _pin_sentinel(qdi)
            logger.info("qsa_tpshard_hook: TP group not initialized yet; sharding pinned off")
            return None
        world = int(info["world"])
        if world <= 1:
            qdi._TP_CTX = {
                "rank": 0,
                "world": 1,
                "group": None,
                "_qsa_tpshard_disabled": True,
            }
            _STATE["configured"] = False
            _STATE["resolved_world"] = 1
            logger.warning("qsa_tpshard_hook: TP world=1; row sharding disabled")
            return qdi._TP_CTX
        ctx = qdi.configure_tp_sharding(
            group=info["group"], rank=int(info["rank"]), world_size=world
        )
        _STATE["configured"] = True
        _STATE["resolved_world"] = world
        logger.warning(
            "qsa_tpshard_hook: TP sharding configured rank=%d world=%d group=%s ranks=%s",
            int(info["rank"]), world, info.get("unique_name"), info.get("ranks"),
        )
        return ctx


def configure_sim_tp(rank: int, world: int, all_gather=None):
    """Test helper: bind a simulated TP context without torch.distributed/MCCL.

    ``all_gather(full, local, group)`` may be a graph-safe callable; when None
    the hardened launcher takes the real dist.all_gather_into_tensor branch.
    """
    qdi = _import_j3()
    ctx = {
        "rank": int(rank),
        "world": int(world),
        "group": None,
        "_qsa_tpshard_sim": True,
    }
    if all_gather is not None:
        ctx["all_gather"] = all_gather
    qdi._TP_CTX = ctx
    _STATE["configured"] = True
    _STATE["resolved_world"] = int(world)
    return ctx


def _patch_shard_workspace(qdi):
    if getattr(qdi._get_shard_workspace, "_qwen4_tp_gather_buf", False):
        return
    orig = qdi._get_shard_workspace

    def _get_shard_workspace(device, M, M_local, columns):
        ws = orig(device, M, M_local, columns)
        if ws is None:
            return ws
        if "gather_bi" not in ws:
            if qdi._is_capturing():
                raise RuntimeError(
                    "qsa_tpshard_hook: shard gather buffer not preallocated before "
                    f"capture device={device} M={M} local={M_local} cols={columns}"
                )
            g = __import__("torch").empty(
                (int(M), _BLOCK_TOPK), dtype=__import__("torch").int32, device=device
            )
            ws["gather_bi"] = g
            ws["gather_bytes"] = int(g.numel() * 4)
            ws["bytes"] = int(ws.get("bytes", 0)) + ws["gather_bytes"]
            logger.info(
                "qsa_tpshard_hook: gather buffer M=%d local=%d shape=%s bytes=%.3fMB",
                int(M), int(M_local), tuple(g.shape), ws["gather_bytes"] / 1e6,
            )
        return ws

    _get_shard_workspace._qwen4_tp_gather_buf = True
    _get_shard_workspace._qwen4_tp_orig = orig
    qdi._get_shard_workspace = _get_shard_workspace


def _patch_sharded_launcher(qdi):
    if getattr(qdi._launch_dynamic_sharded, "_qwen4_tp_static_gather", False):
        return
    import torch
    import torch.distributed as dist

    def _launch_dynamic_sharded(args) -> None:
        M = int(args["M"])
        q_len = int(args["q_len"])
        columns = int(args["columns"])
        out = args["out"]
        local_M = int(args["local_M"])
        local_reqs = int(args["local_reqs"])
        rank = int(args["tp_rank"])
        world = int(args.get("tp_world", 1))
        req0 = rank * local_reqs
        r0 = req0 * q_len
        r1 = r0 + local_M
        sws = args["shard_ws"]
        q_buf_local = sws["q_buf"]
        logits_local = sws["logits"]
        bi_local = sws["block_indices"]
        gather_bi = sws.get("gather_bi")
        if gather_bi is None:
            raise RuntimeError(
                "qsa_tpshard_hook: shard workspace has no static gather_bi buffer"
            )
        if (tuple(gather_bi.shape) != (M, _BLOCK_TOPK)
                or gather_bi.dtype != torch.int32
                or gather_bi.device != bi_local.device
                or not gather_bi.is_contiguous()
                or not bi_local.is_contiguous()):
            raise RuntimeError(
                "qsa_tpshard_hook: invalid gather buffers shape=%s local=%s "
                f"dtype={gather_bi.dtype} contig={gather_bi.is_contiguous()}/"
                f"{bi_local.is_contiguous()}",
                tuple(gather_bi.shape), tuple(bi_local.shape),
            )
        if int(gather_bi.numel()) != int(bi_local.numel()) * world:
            raise RuntimeError(
                "qsa_tpshard_hook: gather size mismatch "
                f"M={M} local={local_M} world={world}"
            )
        if r1 > M or r0 < 0:
            raise RuntimeError(
                f"qsa_tpshard_hook: invalid shard rows [{r0}:{r1}] for M={M}"
            )

        pqk_local = args["projected_qk"][r0:r1]
        comp_pos_local = args["comp_pos"][r0:r1]
        positions_local = args["positions"][r0:r1]
        visible_local = args["visible"][r0:r1]
        comp_bt_local = args["comp_bt"][req0:req0 + local_reqs]

        qdi._qsa_q_prepare_kernel[(local_M,)](
            pqk_local,
            comp_pos_local,
            positions_local,
            args["cos_sin_cache"],
            args["q_weight"],
            q_buf_local,
            pqk_local.stride(0),
            comp_pos_local.stride(0),
            positions_local.stride(0),
            q_buf_local.stride(0),
            args["cos_sin_cache"].stride(0),
            args["cache_rows"],
            args["q_eps"],
            HEADS=qdi._INDEX_HEADS,
            HEAD_DIM=qdi._INDEX_HEAD_DIM,
            SHORT_SEQ=qdi._SHORT_SEQ,
            num_warps=2,
            num_stages=1,
        )
        qdi._fast_score.qsa_score_paged_decode_wmma(
            q_buf_local,
            args["comp_cache"],
            comp_bt_local,
            visible_local,
            logits_local,
            q_len,
            columns=columns,
            short_pos=comp_pos_local,
            short_seq=qdi._SHORT_SEQ,
        )
        qdi._fast_topk.qsa_select_blocks_fast(
            logits_local,
            visible_local,
            bi_local,
            block_topk=qdi._BLOCK_TOPK,
            kmax=columns,
            short_pos=comp_pos_local,
            short_seq=qdi._SHORT_SEQ,
        )
        ctx = args["tp_ctx"]
        ag_fn = ctx.get("all_gather") if isinstance(ctx, dict) else None
        group = ctx.get("group") if isinstance(ctx, dict) else None
        if ag_fn is not None:
            ag_fn(gather_bi, bi_local, group)
        else:
            # Static preallocated [M,512] int32 output; no allocation inside
            # capture, no aliasing with the local slice.
            dist.all_gather_into_tensor(gather_bi, bi_local, group=group)
        _STATE["gather_calls"] += 1
        qdi._fast_topk.expand_qsa_block_indices_musa(
            gather_bi,
            args["comp_pos"],
            args["visible"],
            qdi._COMPRESS_RATIO,
            qdi._TOKEN_TOPK,
            out,
            short_seq=qdi._SHORT_SEQ,
        )

    _launch_dynamic_sharded._qwen4_tp_static_gather = True
    qdi._launch_dynamic_sharded = _launch_dynamic_sharded


def _ensure_before_forward():
    if not _auto_enabled():
        return
    qdi = _import_j3()
    with _LOCK:
        ctx = getattr(qdi, "_TP_CTX", None)
        if isinstance(ctx, dict) and int(ctx.get("world", 1)) > 1 and not ctx.get("_qsa_tpshard_disabled"):
            _STATE["configured"] = True
            return
        if _STATE.get("resolved_world") == 1 and isinstance(ctx, dict) and ctx.get("_qsa_tpshard_disabled"):
            return
        if qdi._is_capturing():
            raise RuntimeError(
                "qsa_tpshard_hook: TP sharding was not configured before graph "
                "capture; call configure_from_tp_group() or install pre-capture warmup"
            )
        configure_from_tp_group(force=True)


def _patch_forward(qdi):
    orig_dyn = qdi._dynamic_forward
    if getattr(orig_dyn, "_qwen4_tp_hook", False):
        return
    try:
        from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    except Exception:
        QSAIndexer = None

    @wraps(orig_dyn)
    def hooked_dynamic_forward(self, projected_qk, positions, out=None, *,
                               attn, qkv=None, slot_mapping=None):
        try:
            _ensure_before_forward()
        except Exception:
            logger.exception("qsa_tpshard_hook: pre-forward TP configure failed")
            if _import_j3()._is_capturing():
                raise
        return orig_dyn(self, projected_qk, positions, out=out, attn=attn,
                        qkv=qkv, slot_mapping=slot_mapping)

    hooked_dynamic_forward._qwen4_qsa_dynamic = True  # type: ignore[attr-defined]
    hooked_dynamic_forward._qwen4_qsa_dynamic_orig = getattr(
        orig_dyn, "_qwen4_qsa_dynamic_orig", None
    )  # type: ignore[attr-defined]
    hooked_dynamic_forward._qwen4_tp_hook = True  # type: ignore[attr-defined]
    qdi._dynamic_forward = hooked_dynamic_forward
    if QSAIndexer is not None:
        cur = getattr(QSAIndexer, "forward", None)
        if cur is orig_dyn or getattr(cur, "_qwen4_qsa_dynamic", False):
            QSAIndexer.forward = hooked_dynamic_forward  # type: ignore[assignment]


def _detect_device():
    import torch
    try:
        if hasattr(torch, "musa") and torch.musa.is_available():
            return torch.device("musa", torch.musa.current_device())
    except Exception:
        pass
    try:
        return torch.device("cuda", torch.cuda.current_device())
    except Exception:
        return torch.device("cpu")


def _parse_int_tuple(name: str, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return tuple(default)
    out = []
    for part in raw.replace(" ", "").split(","):
        if not part:
            continue
        out.append(int(part))
    return tuple(out) if out else tuple(default)


def warmup_capture_shapes(device=None, page_size=None, table_width=None,
                          columns=None, q_lens=None, Ms=None, world=None,
                          non_sharded=True, use_env=True):
    """Preallocate workspaces/gather buffers and warm kernels before capture.

    Covers M in {64,192,256} and q_len in {1,2,3,4} (skip M%q!=0). For each
    valid shape warms the sharded path when num_reqs % world == 0 (with an
    eager all_gather collective; all TP ranks must call in lockstep) and the
    non-sharded exact path for uneven-batch fallback. Returns a result dict.
    """
    qdi = _import_j3()
    if device is None:
        device = _detect_device()
    dev_s = str(device)
    if use_env:
        page = int(page_size if page_size is not None else
                   os.environ.get("QWEN4_QSA_TP_PAGE_SIZE", DEFAULT_PAGE_SIZE))
        tw = int(table_width if table_width is not None else
                 os.environ.get("QWEN4_QSA_TP_TABLE_WIDTH", DEFAULT_TABLE_WIDTH))
        cols_env = os.environ.get("QWEN4_QSA_TP_COLUMNS")
        cols = int(columns if columns is not None else
                   (cols_env if cols_env else page * tw))
        qs = tuple(q_lens) if q_lens is not None else _parse_int_tuple("QWEN4_QSA_TP_WARM_QLENS", DEFAULT_QLENS)
        ms = tuple(Ms) if Ms is not None else _parse_int_tuple("QWEN4_QSA_TP_WARM_MS", DEFAULT_MS)
    else:
        page = int(page_size or DEFAULT_PAGE_SIZE)
        tw = int(table_width or DEFAULT_TABLE_WIDTH)
        cols = int(columns or page * tw)
        qs = tuple(q_lens or DEFAULT_QLENS)
        ms = tuple(Ms or DEFAULT_MS)
    if world is None:
        ctx = getattr(qdi, "_TP_CTX", None)
        world = int(ctx.get("world", 1)) if isinstance(ctx, dict) else 1
        if ctx is None or int(ctx.get("world", 1)) <= 1:
            info = _get_tp_group_info()
            if info is not None:
                world = int(info["world"])
    world = int(world)
    res = {"device": dev_s, "page_size": page, "table_width": tw, "columns": cols,
           "world": world, "sharded": [], "non_sharded": [], "skipped": [], "errors": []}
    for M in sorted(ms):
        for q in sorted(qs):
            if q <= 0 or M <= 0 or M % q != 0:
                res["skipped"].append((M, q, "M%q!=0"))
                continue
            num_reqs = M // q
            if world > 1 and num_reqs % world == 0:
                try:
                    ok = qdi.warmup_sharded_dynamic(
                        device=dev_s, M=M, columns=cols, page_size=page,
                        table_width=tw, q_len=q, num_rows_requests=num_reqs,
                    )
                    if ok:
                        res["sharded"].append((M, q, num_reqs))
                    else:
                        res["skipped"].append((M, q, "warmup_sharded_dynamic=False"))
                except Exception as exc:
                    logger.exception("qsa_tpshard_hook: sharded warmup failed M=%d q=%d", M, q)
                    res["errors"].append((M, q, "sharded", repr(exc)))
            elif world > 1:
                res["skipped"].append((M, q, f"num_reqs={num_reqs} not divisible by {world}"))
            if non_sharded:
                try:
                    qdi.warmup_dynamic(
                        device=dev_s, M=M, columns=cols, page_size=page,
                        table_width=tw, q_len=q, num_rows_requests=num_reqs,
                    )
                    res["non_sharded"].append((M, q, num_reqs))
                except Exception as exc:
                    logger.exception("qsa_tpshard_hook: non-sharded warmup failed M=%d q=%d", M, q)
                    res["errors"].append((M, q, "non_sharded", repr(exc)))
    qs_key = tuple(sorted(qs))
    ms_key = tuple(sorted(ms))
    key = (dev_s, page, tw, cols, world, qs_key, ms_key)
    _STATE["warmed_shapes"] = res
    _STATE["warm_done"].add(key)
    logger.warning(
        "qsa_tpshard_hook: warmup done page=%d table_width=%d cols=%d world=%d "
        "sharded=%d non_sharded=%d skipped=%d errors=%d",
        page, tw, cols, world, len(res["sharded"]), len(res["non_sharded"]),
        len(res["skipped"]), len(res["errors"]),
    )
    return res


def _pre_capture(manager):
    if not _auto_enabled():
        return
    qdi = _import_j3()
    ctx = configure_from_tp_group(force=True)
    world = int(ctx.get("world", 1)) if isinstance(ctx, dict) else 1
    if world <= 1:
        return
    if not _truthy(_ENV_WARM, True):
        return
    page = os.environ.get("QWEN4_QSA_TP_PAGE_SIZE")
    tw = os.environ.get("QWEN4_QSA_TP_TABLE_WIDTH")
    cols = os.environ.get("QWEN4_QSA_TP_COLUMNS")
    qs = tuple(sorted(_parse_int_tuple("QWEN4_QSA_TP_WARM_QLENS", DEFAULT_QLENS)))
    ms = tuple(sorted(_parse_int_tuple("QWEN4_QSA_TP_WARM_MS", DEFAULT_MS)))
    dev = _detect_device()
    key = (str(dev), int(page or DEFAULT_PAGE_SIZE),
           int(tw or DEFAULT_TABLE_WIDTH),
           int(cols or (int(page or DEFAULT_PAGE_SIZE) * int(tw or DEFAULT_TABLE_WIDTH))),
           world, qs, ms)
    if key in _STATE["warm_done"]:
        return
    warmup_capture_shapes(device=dev, world=world, use_env=True)


def _patch_capture_class(cls):
    orig = getattr(cls, "capture", None)
    if orig is None or getattr(orig, "_qwen4_j3_tp_hook", False):
        return
    @wraps(orig)
    def capture(self, *args, **kwargs):
        try:
            _pre_capture(self)
        except Exception:
            logger.exception("qsa_tpshard_hook: pre-capture configure/warmup failed")
        return orig(self, *args, **kwargs)
    capture._qwen4_j3_tp_hook = True
    cls.capture = capture


def install() -> bool:
    """Install TP auto-config + hardened sharded gather + capture warmup hooks."""
    if not _auto_enabled():
        logger.info("qsa_tpshard_hook skipped (set %s=1)", _ENV_AUTO)
        return False
    shard_env = os.environ.get(_ENV_SHARD, "").strip().lower()
    if shard_env in ("0", "false", "no", "off"):
        logger.warning("qsa_tpshard_hook skipped: %s explicitly disabled", _ENV_SHARD)
        return False
    if not shard_env:
        os.environ[_ENV_SHARD] = "1"
    qdi = _import_j3()
    if not getattr(qdi, "_INSTALLED", False):
        if not qdi.install():
            logger.warning("qsa_tpshard_hook: WMMA dynamic QSA indexer install() returned False")
            return False
    with _LOCK:
        _patch_shard_workspace(qdi)
        _patch_sharded_launcher(qdi)
        _patch_forward(qdi)
        if not _STATE["installed"]:
            try:
                from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
                _patch_capture_class(ModelCudaGraphManager)
            except Exception:
                logger.exception("qsa_tpshard_hook: failed to wrap ModelCudaGraphManager")
            try:
                from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
                    SpeculatorCudaGraphManager,
                )
                _patch_capture_class(SpeculatorCudaGraphManager)
            except Exception:
                logger.debug("qsa_tpshard_hook: SpeculatorCudaGraphManager unavailable")
            _STATE["installed"] = True
        # Try immediately if TP group is already initialized.
        configure_from_tp_group(force=False)
    logger.warning(
        "qsa_tpshard_hook installed (TP auto-config=%s, shard=%s, warmup=%s)",
        os.environ.get(_ENV_AUTO), os.environ.get(_ENV_SHARD),
        os.environ.get(_ENV_WARM, "1"),
    )
    return True


def state():
    qdi = _import_j3()
    ctx = getattr(qdi, "_TP_CTX", None)
    return {
        "installed": _STATE["installed"],
        "configured": _STATE["configured"],
        "resolved_world": _STATE["resolved_world"],
        "tp_ctx": dict(ctx) if isinstance(ctx, dict) else None,
        "gather_calls": _STATE["gather_calls"],
        "warmed_shapes": _STATE["warmed_shapes"],
        "shard_workspaces": {
            k: {kk: (tuple(vv.shape) if hasattr(vv, "shape") else vv)
                for kk, vv in v.items() if kk in ("q_buf", "logits", "block_indices", "gather_bi", "bytes", "gather_bytes")}
            for k, v in getattr(qdi, "_SHARD_WORKSPACES", {}).items()
        },
        "workspaces": sorted(str(k) for k in getattr(qdi, "_WORKSPACES", {}).keys()),
    }


__all__ = [
    "install",
    "configure_from_tp_group",
    "configure_sim_tp",
    "warmup_capture_shapes",
    "state",
]
