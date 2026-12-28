"""Runtime entry point for the Qwen4-35B-A3B Moore Threads MTT S4000 vLLM plugin.

Moore Threads' v0.32.0 MUSA image registers Qwen4 under the pre-release name
``qwen4_exp`` / ``Qwen4ExpForConditionalGeneration``, while released checkpoints
use ``qwen4_moe`` / ``Qwen4MoeForConditionalGeneration``. This plugin registers
the runtime aliases and installs optional env-gated MUSA mp_22 kernel hooks
without modifying vLLM site-packages or model checkpoint files.
"""
from __future__ import annotations

import logging
import os
import tempfile

try:
    import torch as _torch_threadcap
    try:
        _torch_threadcap.set_num_threads(1)
    except Exception:
        pass
    try:
        _torch_threadcap.set_num_interop_threads(1)
    except Exception:
        pass
except Exception:
    pass

logger = logging.getLogger("qwen4_musa")

_ALIAS_ARCHS = {
    "Qwen4MoeForConditionalGeneration": "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "vllm.models.qwen4_exp:Qwen4ExpForCausalLM",
    "Qwen4MoeMTP": "vllm.models.qwen4_exp:Qwen4ExpMTP",
}

_REGISTERED = False
_PLE_UVA_PATCHED = False
_PLE_INT8_PATCHED = False
_PLE_PINNED_PATCHED = False
_PLE_SYNC_PATCHED = False
_MP22_DISABLED = False
_MTP_PREFILL_CAPTURE_PATCHED = False
_QWEN4_IN_CAPTURE = False
_QSA_SPARSE_WARMED: set = set()


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "", "0", "off", "false", "no", "none", "disabled"
    )


def _install_per_pid_tmpdir() -> None:
    """Isolate TMPDIR per worker to avoid Triton/MUSA .mubin link races."""
    if not _env_on("QWEN4_TMPDIR_PER_PID", "1"):
        return
    try:
        base = os.environ.get("QWEN4_TMPDIR_BASE") or os.path.join(tempfile.gettempdir(), "qwen4_musa_tmp")
        pid_dir = os.path.join(base, f"pid_{os.getpid()}")
        os.makedirs(pid_dir, exist_ok=True)
        os.environ["TMPDIR"] = pid_dir
        tempfile.tempdir = None
    except Exception as exc:
        logger.warning("qwen4_musa: per-pid TMPDIR setup failed: %s", exc)


_install_per_pid_tmpdir()

try:
    from transformers.models.qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )

    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

        def __post_init__(self, **kwargs):
            super().__post_init__(**kwargs)
            self.model_type = "qwen4_exp_text"

    class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        model_type = "qwen4_moe_vision"

        def __post_init__(self, **kwargs):
            super().__post_init__(**kwargs)
            self.model_type = "qwen4_exp_vision"

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"
        # AutoModel.from_config checks the concrete sub-config class, so keep Qwen4Exp*.
        sub_configs = {
            "vision_config": Qwen4ExpVisionConfig,
            "text_config": Qwen4ExpTextConfig,
        }

        def __post_init__(self, **kwargs):
            super().__post_init__(**kwargs)
            self.model_type = "qwen4_exp"
            if hasattr(self.text_config, "model_type"):
                self.text_config.model_type = "qwen4_exp_text"
            if hasattr(self.vision_config, "model_type"):
                self.vision_config.model_type = "qwen4_exp_vision"
except Exception:
    logger.exception("qwen4_musa: failed to define transformers config aliases")
    Qwen4MoeConfig = Qwen4MoeTextConfig = Qwen4MoeVisionConfig = None


def _ple_int8_enabled() -> bool:
    return _env_on("QWEN4_PLE_INT8_CACHE", "0")


def _quantize_ple_weight_to_gpu(weight):
    """Per-row int8 symmetric cache for a CPU PLE shard on the current MUSA device."""
    import time
    import torch

    dev = torch.device("musa", torch.musa.current_device())
    rows, dim = int(weight.shape[0]), int(weight.shape[1])
    q = torch.empty((rows, dim), dtype=torch.int8, device=dev)
    s = torch.empty((rows,), dtype=torch.float32, device=dev)
    chunk = 262144
    t0 = time.time()
    for st in range(0, rows, chunk):
        en = min(rows, st + chunk)
        x = weight[st:en].to(device=dev, dtype=torch.float32)
        scale = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-8)
        qi = torch.round(x / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        q[st:en].copy_(qi)
        s[st:en].copy_(scale)
        del x, scale, qi
    logger.info(
        "qwen4_musa: quantized PLE shard %dx%d -> int8 cache (%.3f GiB) in %.2fs",
        rows, dim, (q.numel() + s.numel() * 4) / 2**30, time.time() - t0,
    )
    return q, s


def _sync_ple_host_uva_views(model) -> int:
    """Refresh MUSA pageable-host PLE snapshots created before weight loading.

    On MUSA, get_accelerator_view_from_cpu_tensor() over pageable host memory
    allocates a device-side snapshot during __init__, before checkpoint rows are
    populated. Copying after load_weights prevents zeroed PLE lookups.
    """
    import torch

    synced = 0
    for mod in model.modules():
        uva = getattr(mod, "_uva_weight", None)
        weight = getattr(mod, "weight", None)
        if isinstance(uva, torch.Tensor) and isinstance(weight, torch.Tensor):
            if uva.device.type != "cpu" and tuple(uva.shape) == tuple(weight.shape):
                if uva.data_ptr() == weight.data_ptr():
                    continue
                if _ple_int8_enabled() and weight.device.type == "cpu" and weight.dtype == torch.bfloat16:
                    try:
                        q, s = _quantize_ple_weight_to_gpu(weight)
                        mod._w6_ple_q = q
                        mod._w6_ple_s = s
                        mod._uva_weight = None
                        synced += 1
                        continue
                    except Exception:
                        logger.exception("qwen4_musa: PLE int8 cache failed; falling back to UVA copy")
                uva.copy_(weight)
                synced += 1
    return synced


def _patch_ple_int8_cache() -> None:
    global _PLE_INT8_PATCHED
    if _PLE_INT8_PATCHED or not _ple_int8_enabled():
        return
    try:
        from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding

        orig_lookup = Qwen4ExpPLEPinnedHostEmbedding._lookup
        if getattr(orig_lookup, "_qwen4_int8", False):
            _PLE_INT8_PATCHED = True
            return

        def _lookup_int8(self, input_ids, output=None):
            import torch

            q = getattr(self, "_w6_ple_q", None)
            s = getattr(self, "_w6_ple_s", None)
            if q is None or s is None or tuple(q.shape[1:]) != (self.embedding_dim,) or self.weight.dtype != torch.bfloat16:
                return orig_lookup(self, input_ids, output)
            expected_shape = (*input_ids.shape, self.embedding_dim)
            if output is None:
                output = torch.empty(expected_shape, dtype=self.weight.dtype, device=input_ids.device)
            elif tuple(output.shape) != expected_shape or output.dtype != self.weight.dtype or output.device != input_ids.device:
                raise ValueError("PLE prefetch output must match input shape/device/dtype")
            if input_ids.numel() == 0:
                return output
            flat = input_ids.reshape(-1).to(torch.long)
            start = int(self.shard_indices.org_vocab_start_index)
            end = int(self.shard_indices.org_vocab_end_index)
            in_range = (flat >= start) & (flat < end)
            local_idx = torch.where(in_range, flat - start, torch.zeros_like(flat)).clamp_(0, q.shape[0] - 1)
            vals = q.index_select(0, local_idx).to(torch.float32) * s.index_select(0, local_idx).unsqueeze(1)
            out = torch.where(in_range.unsqueeze(1), vals.to(self.weight.dtype), torch.zeros_like(vals.to(self.weight.dtype)))
            output.copy_(out.view(expected_shape))
            return output

        _lookup_int8._qwen4_int8 = True
        Qwen4ExpPLEPinnedHostEmbedding._lookup = _lookup_int8
        _PLE_INT8_PATCHED = True
        logger.info("qwen4_musa: installed PLE int8 GPU-cache lookup")
    except Exception:
        logger.exception("qwen4_musa: failed to install PLE int8 GPU-cache lookup")


def _patch_ple_host_uva_sync() -> None:
    if not (os.environ.get("MUSA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")):
        return
    global _PLE_UVA_PATCHED
    if _PLE_UVA_PATCHED:
        return
    try:
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

        orig_load_weights = Qwen4ExpForConditionalGeneration.load_weights

        def load_weights(self, weights):
            loaded = orig_load_weights(self, weights)
            try:
                synced = _sync_ple_host_uva_views(self)
                if synced:
                    logger.info("qwen4_musa: refreshed %d PLE host-table view(s)", synced)
            except Exception:
                logger.exception("qwen4_musa: failed to refresh PLE host-table views")
            return loaded

        load_weights._qwen4_ple_uva_sync = True
        Qwen4ExpForConditionalGeneration.load_weights = load_weights
        _PLE_UVA_PATCHED = True
    except Exception:
        logger.exception("qwen4_musa: failed to install PLE host-table refresh")


def _patch_ple_pinned_host() -> None:
    global _PLE_PINNED_PATCHED
    if not _env_on("QWEN4_PLE_PINNED", "0") or _PLE_PINNED_PATCHED:
        return
    try:
        import torch
        from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding

        def allocate_embedding_weight(self, num_embeddings, embedding_dim, dtype):
            return torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="cpu", pin_memory=True)

        Qwen4ExpPLEPinnedHostEmbedding.allocate_embedding_weight = allocate_embedding_weight
        _PLE_PINNED_PATCHED = True
        logger.info("qwen4_musa: enabled pinned-host PLE allocation")
    except Exception:
        logger.exception("qwen4_musa: failed to install pinned-host PLE patch")


def _patch_ple_sync_lookup() -> None:
    if not (os.environ.get("MUSA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")):
        return
    global _PLE_SYNC_PATCHED
    if not _env_on("QWEN4_PLE_SYNC_LOOKUP", "0") or _PLE_SYNC_PATCHED:
        return
    try:
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding

        def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
            embedding = self.ngram_embedding
            ngram_ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            embeddings = embedding.sync_lookup(ngram_ids).flatten(-2) if hasattr(embedding, "sync_lookup") else embedding(ngram_ids).flatten(-2)
            return embeddings if not self.use_sequence_parallel else self._sp_shard_embeddings(embeddings)

        def start_prefetch(self, *args, **kwargs):
            return None

        Qwen4ExpNGramEmbedding.forward = forward
        Qwen4ExpNGramEmbedding.start_prefetch = start_prefetch
        _PLE_SYNC_PATCHED = True
        logger.info("qwen4_musa: enabled synchronous PLE lookup")
    except Exception:
        logger.exception("qwen4_musa: failed to install synchronous PLE lookup")


def _maybe_disable_mp22_fused_moe() -> None:
    global _MP22_DISABLED
    import sys

    if not _env_on("QWEN4_DISABLE_MP22_FUSED_MOE", "0") or _MP22_DISABLED:
        return
    sys.modules["S4000_ops"] = None
    try:
        import vllm.model_executor.layers.fused_moe.fused_moe as _fm
        import vllm.model_executor.layers.fused_moe.experts.triton_moe as _tm

        _fm.use_mp22_fused_moe = False
        _tm.use_mp22_fused_moe = False
        _MP22_DISABLED = True
        logger.info("qwen4_musa: disabled S4000_ops fused_moe")
    except Exception:
        logger.exception("qwen4_musa: failed to disable S4000_ops fused_moe")


def _rebuild_candidates_from_capture_descs(self) -> None:
    from itertools import groupby
    from vllm.config.compilation import CUDAGraphMode

    self._candidates.clear()
    for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
        descs = self._capture_descs.get(mode, [])
        if not descs:
            continue
        mode_descs = tuple(sorted(descs, key=lambda d: d.num_tokens))
        for num_active_loras in getattr(self, "lora_capture_cases", [0]):
            lora_descs = [d for d in mode_descs if getattr(d, "num_active_loras", 0) == num_active_loras]
            start = 0
            for num_tokens, group in groupby(lora_descs, lambda d: d.num_tokens):
                matching = list(group)
                for i in range(start, num_tokens + 1):
                    self._candidates.setdefault((i, num_active_loras), []).extend(matching)
                start = num_tokens + 1


def _prune_intermediate_mtp_descs(self) -> None:
    q = getattr(self, "decode_query_len", 1) or 1
    max_reqs = getattr(self, "max_num_reqs", 0)
    if q <= 1 or not max_reqs:
        return
    removed = []
    for mode, descs in list(self._capture_descs.items()):
        kept = []
        for d in descs:
            if getattr(d, "num_reqs", None) in (1, max_reqs):
                kept.append(d)
            else:
                removed.append(d)
        self._capture_descs[mode] = kept
    if removed:
        _rebuild_candidates_from_capture_descs(self)
        logger.info("qwen4_musa: pruned %d intermediate MTP graph(s) (kept num_reqs in {1, %d})", len(removed), max_reqs)


def _patch_speculator_prefill_capture() -> None:
    """Keep only num_reqs=1 and max_num_reqs draft-prefill graphs to save pool memory."""
    global _MTP_PREFILL_CAPTURE_PATCHED
    if _MTP_PREFILL_CAPTURE_PATCHED:
        return
    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import SpeculatorCudaGraphManager
    except Exception:
        return
    orig_capture = SpeculatorCudaGraphManager.capture
    if getattr(orig_capture, "_qwen4_prefill_pruned", False):
        _MTP_PREFILL_CAPTURE_PATCHED = True
        return

    def capture(self, forward_fn, *args, **kwargs):
        global _QWEN4_IN_CAPTURE
        try:
            _prune_intermediate_mtp_descs(self)
        except Exception:
            logger.exception("qwen4_musa: draft-prefill graph prune failed")
        prev = _QWEN4_IN_CAPTURE
        _QWEN4_IN_CAPTURE = True
        try:
            return orig_capture(self, forward_fn, *args, **kwargs)
        finally:
            _QWEN4_IN_CAPTURE = prev

    capture._qwen4_prefill_pruned = True
    SpeculatorCudaGraphManager.capture = capture
    _MTP_PREFILL_CAPTURE_PATCHED = True


def _patch_mtp_target_graph_prune() -> None:
    try:
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    except Exception:
        return
    orig = ModelCudaGraphManager.capture
    if getattr(orig, "_qwen4_target_pruned", False):
        return

    def capture(self, *args, **kwargs):
        global _QWEN4_IN_CAPTURE
        try:
            _prune_intermediate_mtp_descs(self)
        except Exception:
            logger.exception("qwen4_musa: target graph prune failed")
        prev = _QWEN4_IN_CAPTURE
        _QWEN4_IN_CAPTURE = True
        try:
            return orig(self, *args, **kwargs)
        finally:
            _QWEN4_IN_CAPTURE = prev

    capture._qwen4_target_pruned = True
    ModelCudaGraphManager.capture = capture


def _patch_qsa_rope_pos_cache_disabled() -> None:
    """LM-only text MRoPE repeats the same position across all 3 axes."""
    if not _env_on("QWEN4_QSA_DISABLE_ROPE_POS_CACHE", "0"):
        return
    try:
        from vllm.models.qwen4_exp.common.qsa_cache import QSAKeyStateCache

        orig = QSAKeyStateCache.__init__
        if getattr(orig, "_qwen4_rope_pos_off", False):
            return

        def patched_init(self, *args, **kwargs):
            if "cache_rope_positions" in kwargs:
                kwargs["cache_rope_positions"] = False
            return orig(self, *args, **kwargs)

        patched_init._qwen4_rope_pos_off = True
        QSAKeyStateCache.__init__ = patched_init
        logger.info("qwen4_musa: disabled redundant QSA rope-position cache")
    except Exception:
        logger.exception("qwen4_musa: failed to disable QSA rope-position cache")


def _patch_skip_dummy_sampler() -> None:
    """Skip profile_run's dummy full-vocab sort (saves ~8 GiB/rank workspace)."""
    if not _env_on("QWEN4_SKIP_DUMMY_SAMPLER", "0"):
        return
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        if getattr(GPUModelRunner, "_qwen4_dummy_sampler_skipped", False):
            return
        if hasattr(GPUModelRunner, "_dummy_sampler_run"):
            GPUModelRunner._dummy_sampler_run = lambda self, hidden_states: None
            GPUModelRunner._qwen4_dummy_sampler_skipped = True
            logger.info("qwen4_musa: skipped profile_run dummy sampler")
    except Exception:
        logger.exception("qwen4_musa: failed to patch _dummy_sampler_run")


def _patch_profile_cleanup() -> None:
    if not _env_on("QWEN4_PROFILE_CLEANUP", "0"):
        return
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        orig = getattr(GPUModelRunner, "profile_run", None)
        if orig is None or getattr(orig, "_qwen4_cleanup", False):
            return

        def wrapped(self, *a, **kw):
            ret = orig(self, *a, **kw)
            try:
                import gc
                import torch

                torch.musa.synchronize()
                gc.collect()
                torch.musa.empty_cache()
            except Exception:
                logger.exception("qwen4_musa: profile_run cleanup failed")
            return ret

        wrapped._qwen4_cleanup = True
        GPUModelRunner.profile_run = wrapped
    except Exception:
        logger.exception("qwen4_musa: failed to install profile cleanup")


def _patch_skip_profile_run() -> None:
    if not _env_on("QWEN4_SKIP_PROFILE_RUN", "0"):
        return
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        if getattr(GPUModelRunner, "_qwen4_profile_skipped", False):
            return
        if getattr(GPUModelRunner, "profile_run", None) is not None:
            GPUModelRunner.profile_run = lambda self, *a, **kw: None
            GPUModelRunner._qwen4_profile_skipped = True
            logger.warning("qwen4_musa: skipped GPUModelRunner.profile_run")
    except Exception:
        logger.exception("qwen4_musa: failed to patch profile_run skip")


def _patch_musa_graph_sync() -> None:
    if os.environ.get("QWEN4_MUSA_GRAPH_SYNC", "1") != "0":
        return
    try:
        from functools import wraps
        from vllm.v1.worker.gpu import cudagraph_utils as cg

        orig = cg.CudaGraphManager.run_fullgraph
        if getattr(orig, "_qwen4_no_musa_sync", False):
            return

        @wraps(orig)
        def run_fullgraph(self, desc):
            assert desc.cg_mode == cg.CUDAGraphMode.FULL
            assert desc in self.graphs, f"No cudagraph for {desc}"
            cg.get_offloader().sync_prev_onload()
            self.graphs[desc].replay()

        run_fullgraph._qwen4_no_musa_sync = True
        cg.CudaGraphManager.run_fullgraph = run_fullgraph
        logger.info("qwen4_musa: disabled per-replay MUSA stream synchronize")
    except Exception:
        logger.exception("qwen4_musa: failed to patch MUSA graph sync")


def _install_qsa_sparse_warmup_hook() -> None:
    if not _env_on("QWEN4_QSA_SPARSE_KV", "0"):
        return
    try:
        from functools import wraps
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import SpeculatorCudaGraphManager
        from .patches import qsa_sparse_patch as _qsa_patch

        def _wrap(cls):
            orig = cls.capture
            if getattr(orig, "_qwen4_qsa_sparse_warm", False):
                return

            @wraps(orig)
            def capture(self, *args, **kwargs):
                try:
                    import torch

                    dev = torch.device("musa", torch.musa.current_device())
                    q = int(getattr(self, "decode_query_len", 1) or 1)
                    max_reqs = int(getattr(self, "max_num_reqs", 0) or 0)
                    cfg = getattr(self, "vllm_config", None)
                    cache_dtype = str(getattr(getattr(cfg, "cache_config", None), "cache_dtype", "auto") or "auto").lower()
                    is_fp8 = cache_dtype in ("fp8", "fp8_e4m3")
                    ps = int(getattr(getattr(cfg, "cache_config", None), "block_size", 0) or 0)
                    if ps < 16 or ps % 16:
                        ps = 576 if is_fp8 else 288
                    shapes = [(q, q), (q, q * max_reqs)] if q > 0 and max_reqs > 0 else []
                    key = (str(dev), tuple(shapes), ps, bool(is_fp8))
                    if shapes and key not in _QSA_SPARSE_WARMED:
                        _qsa_patch.warmup_shapes(
                            device=str(dev),
                            decode_shapes=tuple(shapes),
                            page_sizes=(int(ps),),
                            is_fp8=bool(is_fp8),
                            prefill_rows=(),
                            sync=False,
                        )
                        _QSA_SPARSE_WARMED.add(key)
                except Exception:
                    logger.exception("qwen4_musa: QSA sparse warmup failed")
                return orig(self, *args, **kwargs)

            capture._qwen4_qsa_sparse_warm = True
            cls.capture = capture

        _wrap(ModelCudaGraphManager)
        _wrap(SpeculatorCudaGraphManager)
    except Exception:
        logger.exception("qwen4_musa: failed to install QSA sparse warmup hook")


def register() -> None:
    """Entry point registered under ``vllm.general_plugins``."""
    global _REGISTERED
    _maybe_disable_mp22_fused_moe()
    if _REGISTERED:
        return

    if Qwen4MoeConfig is not None:
        from transformers import AutoConfig

        for mt, cls in (
            ("qwen4_moe", Qwen4MoeConfig),
            ("qwen4_moe_text", Qwen4MoeTextConfig),
            ("qwen4_moe_vision", Qwen4MoeVisionConfig),
        ):
            AutoConfig.register(mt, cls, exist_ok=True)

    try:
        from vllm.model_executor.models.registry import ModelRegistry

        for arch, target in _ALIAS_ARCHS.items():
            ModelRegistry.register_model(arch, target)
    except Exception:
        logger.exception("qwen4_musa: failed to register vLLM model aliases")

    try:
        from vllm.model_executor.models import config as models_config

        models_config.MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"] = models_config.Qwen4ExpForConditionalGenerationConfig
        models_config.MODELS_CONFIG_MAP["Qwen4MoeForCausalLM"] = models_config.Qwen4ExpForCausalLMConfig
        models_config.MODELS_CONFIG_MAP["Qwen4MoeMTP"] = models_config.Qwen4ExpMTPConfig
    except Exception:
        logger.exception("qwen4_musa: failed to register vLLM config verifiers")

    try:
        from vllm.config import engram as engram_config

        engram_config._NGRAM_LAYER_FIELDS["Qwen4MoeForConditionalGeneration"] = "ple_layer_ids"
        engram_config._NGRAM_LAYER_FIELDS["Qwen4MoeForCausalLM"] = "ple_layer_ids"
    except Exception:
        logger.exception("qwen4_musa: failed to register Engram aliases")

    try:
        import vllm.config.vllm as vllm_config_mod

        vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset(
            set(vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES) | set(_ALIAS_ARCHS)
        )
        vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()
    except Exception:
        logger.exception("qwen4_musa: failed to register cudagraph defaults")

    _patch_ple_int8_cache()
    _patch_ple_host_uva_sync()
    _patch_skip_dummy_sampler()
    _patch_profile_cleanup()
    _patch_skip_profile_run()
    _patch_qsa_rope_pos_cache_disabled()
    _patch_ple_pinned_host()
    _patch_ple_sync_lookup()

    def _safe_install(env_name: str, mod_path: str, fn_name: str = "install", default: str = "0") -> None:
        if not _env_on(env_name, default):
            return
        try:
            import importlib

            mod = importlib.import_module(mod_path)
            getattr(mod, fn_name)()
        except Exception:
            logger.exception("qwen4_musa: failed to install %s (%s)", mod_path, env_name)

    _safe_install("QWEN4_SHARE_QSA_TOPK_BUFFER", "qwen4_musa.patches.qsa_shared_buf")
    _safe_install("QWEN4_LOCAL_ARGMAX", "qwen4_musa.patches.lmhead_greedy")
    _patch_speculator_prefill_capture()
    _patch_mtp_target_graph_prune()

    if _env_on("QWEN4_TRITON_PLE_NGRAM") or _env_on("QWEN4_FUSED_GEMMA_NORM"):
        _safe_install("QWEN4_TRITON_PLE_NGRAM", "qwen4_musa.patches.ple_norm", default="1") if _env_on("QWEN4_TRITON_PLE_NGRAM") else _safe_install("QWEN4_FUSED_GEMMA_NORM", "qwen4_musa.patches.ple_norm", default="1")

    _safe_install("QWEN4_S4000_W4A16", "qwen4_musa.patches.s4000_w4a16")
    _safe_install("QWEN4_QSA_KV8BIT", "qwen4_musa.patches.qsa_kv8bit_patch")
    _safe_install("QWEN4_FAST_GDN", "qwen4_musa.patches.gdn_decode_patch")
    _safe_install("QWEN4_QSA_INPLACE_DRAFT_METADATA", "qwen4_musa.patches.qsa_draft_meta")
    _safe_install("QWEN4_FAST_TOKENIZER", "qwen4_musa.patches.fast_tokenizer")
    _safe_install("QWEN4_TRACK_I_FUSED_SMALL", "qwen4_musa.patches.shared_expert_patch")
    _safe_install("QWEN4_LOCAL_ARGMAX_1D", "qwen4_musa.patches.local_argmax_1d")
    _safe_install("QWEN4_TRACK_W_ROUTER_FUSION", "qwen4_musa.patches.router_fusion_patch")

    if _env_on("QWEN4_TRACKF_HC_FUSED") or _env_on("QWEN4_TRACKF_QSA_EPILOGUE"):
        _safe_install("QWEN4_TRACKF_HC_FUSED", "qwen4_musa.patches.qsa_epilogue_patch", default="1") if _env_on("QWEN4_TRACKF_HC_FUSED") else _safe_install("QWEN4_TRACKF_QSA_EPILOGUE", "qwen4_musa.patches.qsa_epilogue_patch", default="1")

    if _env_on("QWEN4_QSA_SPARSE_KV"):
        _safe_install("QWEN4_QSA_SPARSE_KV", "qwen4_musa.patches.qsa_sparse_patch")
        _install_qsa_sparse_warmup_hook()
        # Native vLLM FP8 QSA warmup fails ld.lld on MUSA (non-PIC helper symbol).
        try:
            import vllm.models.qwen4_exp.nvidia.ops.qsa as _qsa_ops_mod

            orig_warm = getattr(_qsa_ops_mod, "warmup_qsa_sparse_paged_attention", None)
            if orig_warm is not None and not getattr(orig_warm, "_qwen4_skip_warm", False):
                def _skip_warm(*args, **kwargs):
                    return ()

                _skip_warm._qwen4_skip_warm = True
                _qsa_ops_mod.warmup_qsa_sparse_paged_attention = _skip_warm
        except Exception:
            logger.exception("qwen4_musa: failed to skip native QSA sparse warmup")

    _safe_install("QWEN4_QSA_DYNAMIC_INDEXER", "qwen4_musa.patches.qsa_indexer_fast")
    _safe_install("QWEN4_QSA_SPARSE_WMMA", "qwen4_musa.patches.qsa_sparse_wmma_patch")
    _patch_musa_graph_sync()

    _safe_install("QWEN4_MTP_DRAFT_W4A16", "qwen4_musa.patches.mtp_draft_w4a16")
    _safe_install("QWEN4_MTP_DRAFT_FC_LOCAL", "qwen4_musa.patches.mtp_draft_fc_local")

    if os.environ.get("QWEN4_MUSA_GRAPH_SYNC_MODE", "").strip().lower() == "target_only":
        _safe_install("QWEN4_MUSA_GRAPH_SYNC_MODE", "qwen4_musa.patches.graph_sync", default="1")

    _safe_install("QWEN4_QSA_TP_AUTOCONFIG", "qwen4_musa.patches.qsa_tp_shard")
    _safe_install("QWEN4_W6_DUMMY_SMEM", "qwen4_musa.patches.barrier_align")
    _safe_install("QWEN4_WAVE6_EPILOGUE", "qwen4_musa.patches.moe_epilogue_patch")
    _safe_install("QWEN4_DRAFT_FUSED_PRENORM", "qwen4_musa.patches.mtp_draft_prenorm")

    _REGISTERED = True
    logger.info("qwen4_musa: registered Qwen4Moe aliases and runtime hooks")
