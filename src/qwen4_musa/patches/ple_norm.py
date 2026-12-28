"""Runtime patches for Qwen4Exp on MUSA: Triton PLE n-gram ids and fused Gemma RMSNorm.

Two independent, environment-gated optimizations are exposed through install():

* QWEN4_TRITON_PLE_NGRAM=1
  Replaces Qwen4ExpNGramEmbedding.compute_ngram_ids on MUSA devices with a
  single registered Triton custom op (qwen4_exp_musa_ple_ngram_ids) that calls
  vllm.models.qwen4_exp.common.ops.ple.ple_ngram_ids.  A non-persistent static
  int64 output buffer of shape (max_total_tokens, ngram_heads) is kept on the
  model device; it is allocated during module init when the target device is
  already MUSA, or lazily on the first non-capture call.  Explicit output
  buffers passed by Qwen4ExpNGramEmbedding.start_prefetch are validated and
  used in place.  Existing prefetch and sync_lookup lookup paths are preserved.

* QWEN4_FUSED_GEMMA_NORM=1
  Provides fused Triton Gemma-RMSNorm and fused residual-add + Gemma-RMSNorm
  custom ops for MUSA and routes GemmaRMSNorm.forward_native through them.
  Native GemmaRMSNorm semantics are preserved: variance is computed in fp32,
  normalization and the (1 + weight) affine multiply happen in fp32, and the
  result/residual are cast back to the input dtype.  The optional vLLM IR
  provider qwen4_musa_gemma is also registered for callers that prefer
  --ir-op-priority dispatch; the monkeypatch works without any CLI flag.

The module has no import-time torch/vLLM/Triton imports or device calls and is
safe to import from CPU-only/tokenizer processes.
"""

import logging
import os

logger = logging.getLogger("qwen4_musa")

IR_OP_PROVIDER_NAME = "qwen4_musa_gemma"

# Lazily populated with vllm.triton_utils.tl / triton inside
# _install_fused_gemma_norm().  Triton resolves kernel globals through the
# defining function's __globals__, so these names must live in this module's
# namespace even though the kernels are created lazily inside install().
tl = None
triton = None

_PLE_INSTALLED = False
_PLE_FALLBACK_LOGGED = False
_PLE_ORIG_COMPUTE = None

_GEMMA_INSTALLED = False
_GEMMA_FALLBACK_LOGGED = False


def recommended_ir_op_priority_cli_args() -> list[str]:
    """Return an optional CLI flag pair for IR-provider dispatch.

    The runtime monkeypatch installed by QWEN4_FUSED_GEMMA_NORM=1 does not
    require this flag; it is only an optional alternative if the caller wants
    the registered qwen4_musa_gemma IR provider to handle ir.ops.rms_norm and
    ir.ops.fused_add_rms_norm calls with fp32 weights.
    """
    return [
        "--ir-op-priority",
        (
            '{"rms_norm": ["qwen4_musa_gemma", "native"], '
            '"fused_add_rms_norm": ["qwen4_musa_gemma", "native"]}'
        ),
    ]


def _is_stream_capturing() -> bool:
    try:
        import torch
    except Exception:
        return False
    musa_module = getattr(torch, "musa", None)
    if musa_module is not None:
        fn = getattr(musa_module, "is_current_stream_capturing", None)
        if fn is not None:
            try:
                return bool(fn())
            except Exception:
                pass
    cuda_module = getattr(torch, "cuda", None)
    if cuda_module is not None and cuda_module is not musa_module:
        fn = getattr(cuda_module, "is_current_stream_capturing", None)
        if fn is not None:
            try:
                return bool(fn())
            except Exception:
                pass
    return False


def install() -> None:
    """Install the enabled MUSA runtime patches.

    Only parts whose environment variable is exactly "1" are activated:
    QWEN4_TRITON_PLE_NGRAM and QWEN4_FUSED_GEMMA_NORM.  Failures are logged and
    never propagate into CPU-only/tokenizer startup paths.
    """
    if os.environ.get("QWEN4_TRITON_PLE_NGRAM") == "1":
        try:
            _install_triton_ple_ngram()
        except Exception:
            logger.exception(
                "qwen4_musa: failed to install Triton PLE n-gram ids patch"
            )
    if os.environ.get("QWEN4_FUSED_GEMMA_NORM") == "1":
        try:
            _install_fused_gemma_norm()
        except Exception:
            logger.exception(
                "qwen4_musa: failed to install fused Gemma RMSNorm patch"
            )


def _install_triton_ple_ngram() -> None:
    global _PLE_INSTALLED, _PLE_FALLBACK_LOGGED, _PLE_ORIG_COMPUTE
    if _PLE_INSTALLED:
        return
    try:
        import torch
        from vllm.platforms import current_platform

        if not current_platform.is_musa():
            logger.info(
                "qwen4_musa: QWEN4_TRITON_PLE_NGRAM skipped "
                "(current platform is not MUSA)"
            )
            _PLE_INSTALLED = True
            return

        from vllm.models.qwen4_exp.common.ops.ple import (
            ple_ngram_ids as _triton_ple_ngram_ids,
        )
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
            Qwen4ExpNGramEmbedding,
        )
        from vllm.utils.torch_utils import direct_register_custom_op

        def _ple_ngram_ids_op(
            input_ids: torch.Tensor,
            query_start_loc: torch.Tensor,
            ngram_context: torch.Tensor,
            layer_multipliers: torch.Tensor,
            ngram_heads_vocab_sizes: torch.Tensor,
            ngram_heads_offsets: torch.Tensor,
            output: torch.Tensor,
            eos_token_id: int,
            heads_per_ngram: int,
        ) -> None:
            _triton_ple_ngram_ids(
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                layer_multipliers=layer_multipliers,
                ngram_heads_vocab_sizes=ngram_heads_vocab_sizes,
                ngram_heads_offsets=ngram_heads_offsets,
                eos_token_id=eos_token_id,
                heads_per_ngram=heads_per_ngram,
                output=output,
            )

        def _ple_ngram_ids_op_fake(
            input_ids: torch.Tensor,
            query_start_loc: torch.Tensor,
            ngram_context: torch.Tensor,
            layer_multipliers: torch.Tensor,
            ngram_heads_vocab_sizes: torch.Tensor,
            ngram_heads_offsets: torch.Tensor,
            output: torch.Tensor,
            eos_token_id: int,
            heads_per_ngram: int,
        ) -> None:
            return None

        try:
            _ple_op_exists = hasattr(torch.ops.vllm, "qwen4_exp_musa_ple_ngram_ids")
        except Exception:
            _ple_op_exists = False
        if not _ple_op_exists:
            direct_register_custom_op(
                op_name="qwen4_exp_musa_ple_ngram_ids",
                op_func=_ple_ngram_ids_op,
                mutates_args=["output"],
                fake_impl=_ple_ngram_ids_op_fake,
            )

        if getattr(Qwen4ExpNGramEmbedding, "_qwen4_triton_ngram_patched", False):
            _PLE_INSTALLED = True
            return

        original_init = Qwen4ExpNGramEmbedding.__init__
        original_compute = Qwen4ExpNGramEmbedding.compute_ngram_ids
        _PLE_ORIG_COMPUTE = original_compute

        def _allocate_ple_buffer(module, capacity, ngram_heads, device):
            buffer = torch.empty(
                (capacity, ngram_heads), dtype=torch.int64, device=device
            )
            try:
                module.register_buffer(
                    "_qwen4_ple_ngram_ids_buf", buffer, persistent=False
                )
            except Exception:
                module._qwen4_ple_ngram_ids_buf = buffer
            return buffer

        def _acquire_ple_buffer(module, num_tokens, ngram_heads, device):
            buffer = getattr(module, "_qwen4_ple_ngram_ids_buf", None)
            if (
                isinstance(buffer, torch.Tensor)
                and buffer.dtype == torch.int64
                and buffer.device == device
                and buffer.dim() == 2
                and buffer.shape[1] == ngram_heads
                and buffer.shape[0] >= num_tokens
            ):
                return buffer[:num_tokens]
            if _is_stream_capturing():
                raise RuntimeError(
                    "qwen4_musa: static PLE ngram-id output buffer for "
                    f"({num_tokens}, {ngram_heads}) on {device} was not "
                    "allocated before graph capture"
                )
            try:
                needed = int(num_tokens)
            except Exception as exc:
                raise RuntimeError(
                    "qwen4_musa: cannot size static PLE ngram-id buffer "
                    "for a symbolic token count"
                ) from exc
            max_total_tokens = getattr(module, "_qwen4_ple_max_total_tokens", 0)
            try:
                max_total_tokens = int(max_total_tokens)
            except Exception:
                max_total_tokens = 0
            if max_total_tokens <= 0:
                embedding = getattr(module, "ngram_embedding", None)
                prefetch_rows = getattr(embedding, "_prefetch_rows", 0)
                etp_dp = getattr(embedding, "etp_data_parallel_size", 1) or 1
                try:
                    max_total_tokens = int(prefetch_rows) // int(etp_dp)
                except Exception:
                    max_total_tokens = 0
            existing_rows = 0
            if isinstance(buffer, torch.Tensor) and buffer.dim() == 2:
                try:
                    existing_rows = int(buffer.shape[0])
                except Exception:
                    existing_rows = 0
            capacity = max(max_total_tokens, existing_rows, needed, 1)
            new_buffer = _allocate_ple_buffer(module, capacity, ngram_heads, device)
            return new_buffer[:num_tokens]

        def _validate_ple_output(output, num_tokens, ngram_heads, device):
            if not isinstance(output, torch.Tensor):
                raise ValueError(
                    "qwen4_musa: PLE ngram-id output must be a torch.Tensor"
                )
            if output.dtype != torch.int64:
                raise ValueError(
                    "qwen4_musa: PLE ngram-id output must have dtype "
                    f"torch.int64, got {output.dtype}"
                )
            if (
                output.dim() != 2
                or output.shape[0] != num_tokens
                or output.shape[1] != ngram_heads
            ):
                raise ValueError(
                    "qwen4_musa: PLE ngram-id output must have shape "
                    f"({num_tokens}, {ngram_heads}), got {tuple(output.shape)}"
                )
            if output.device != device:
                raise ValueError(
                    "qwen4_musa: PLE ngram-id output must be on device "
                    f"{device}, got {output.device}"
                )
            if not output.is_contiguous():
                raise ValueError(
                    "qwen4_musa: PLE ngram-id output must be contiguous"
                )

        def _resolve_output(module, num_tokens, ngram_heads, device, output):
            if output is not None:
                _validate_ple_output(output, num_tokens, ngram_heads, device)
                return output
            try:
                return _acquire_ple_buffer(module, num_tokens, ngram_heads, device)
            except RuntimeError:
                if torch.compiler.is_compiling():
                    return None
                raise

        def _is_musa_ple_eligible(module, input_ids, query_start_loc, ngram_context):
            try:
                if not (
                    isinstance(input_ids, torch.Tensor)
                    and isinstance(query_start_loc, torch.Tensor)
                    and isinstance(ngram_context, torch.Tensor)
                ):
                    return False
                if input_ids.device.type != "musa":
                    return False
                device = input_ids.device
                if query_start_loc.device != device or ngram_context.device != device:
                    return False
                if input_ids.dtype not in (torch.int32, torch.int64):
                    return False
                if query_start_loc.dtype not in (torch.int32, torch.int64):
                    return False
                if ngram_context.dtype not in (torch.int32, torch.int64):
                    return False
                if query_start_loc.dim() != 1 or query_start_loc.numel() < 2:
                    return False
                if ngram_context.dim() != 2:
                    return False
                ngram_size = int(getattr(module, "ngram_size", 0))
                heads_per_ngram = int(getattr(module, "heads_per_ngram", 0))
                ngram_heads = int(getattr(module, "ngram_heads", 0))
                if ngram_size < 2 or heads_per_ngram <= 0:
                    return False
                if ngram_heads != (ngram_size - 1) * heads_per_ngram:
                    return False
                if ngram_context.shape[1] != ngram_size - 1:
                    return False
                num_reqs = query_start_loc.numel() - 1
                if ngram_context.shape[0] < num_reqs:
                    return False
                multipliers = getattr(module, "layer_multipliers", None)
                sizes = getattr(module, "ngram_heads_vocab_sizes", None)
                offsets = getattr(module, "ngram_heads_offsets", None)
                for tensor in (multipliers, sizes, offsets):
                    if not isinstance(tensor, torch.Tensor):
                        return False
                    if tensor.device != device or tensor.dtype != torch.int64:
                        return False
                    if tensor.dim() != 1:
                        return False
                if multipliers.shape[0] != ngram_size:
                    return False
                if sizes.shape[0] != ngram_heads or offsets.shape[0] != ngram_heads:
                    return False
                return True
            except Exception:
                return False

        def _patched_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            try:
                max_total_tokens = kwargs.get("max_total_tokens")
                if max_total_tokens is None and len(args) >= 4:
                    max_total_tokens = args[3]
                if max_total_tokens is None:
                    embedding = getattr(self, "ngram_embedding", None)
                    prefetch_rows = getattr(embedding, "_prefetch_rows", 0)
                    etp_dp = getattr(embedding, "etp_data_parallel_size", 1) or 1
                    try:
                        max_total_tokens = int(prefetch_rows) // int(etp_dp)
                    except Exception:
                        max_total_tokens = 0
                try:
                    max_total_tokens = max(0, int(max_total_tokens))
                except Exception:
                    max_total_tokens = 0
                self._qwen4_ple_max_total_tokens = max_total_tokens
                ngram_heads = int(getattr(self, "ngram_heads", 0))
                self._qwen4_ple_ngram_heads = ngram_heads
                device = None
                prefetch_ids = getattr(self, "_prefetch_ids", None)
                if (
                    isinstance(prefetch_ids, torch.Tensor)
                    and prefetch_ids.device.type == "musa"
                ):
                    device = prefetch_ids.device
                if device is None:
                    embedding = getattr(self, "ngram_embedding", None)
                    if embedding is not None:
                        for attr_name in ("_uva_weight", "weight"):
                            candidate = getattr(embedding, attr_name, None)
                            if (
                                isinstance(candidate, torch.Tensor)
                                and candidate.device.type == "musa"
                            ):
                                device = candidate.device
                                break
                if (
                    device is not None
                    and max_total_tokens > 0
                    and ngram_heads > 0
                ):
                    _allocate_ple_buffer(
                        self, max_total_tokens, ngram_heads, device
                    )
            except Exception:
                logger.exception(
                    "qwen4_musa: failed to initialize static PLE "
                    "ngram-id output buffer metadata"
                )

        def _patched_compute_ngram_ids(
            self,
            input_ids: torch.Tensor,
            query_start_loc: torch.Tensor,
            ngram_context: torch.Tensor,
            output: torch.Tensor | None = None,
        ) -> torch.Tensor:
            global _PLE_FALLBACK_LOGGED
            if not _is_musa_ple_eligible(
                self, input_ids, query_start_loc, ngram_context
            ):
                return _PLE_ORIG_COMPUTE(
                    self, input_ids, query_start_loc, ngram_context, output
                )
            flat_ids = input_ids.reshape(-1)
            num_tokens = flat_ids.shape[0]
            ngram_heads = int(self.ngram_heads)
            out = _resolve_output(
                self, num_tokens, ngram_heads, flat_ids.device, output
            )
            if out is None:
                return _PLE_ORIG_COMPUTE(
                    self, input_ids, query_start_loc, ngram_context, output
                )
            if num_tokens == 0:
                return out
            try:
                torch.ops.vllm.qwen4_exp_musa_ple_ngram_ids(
                    flat_ids,
                    query_start_loc,
                    ngram_context,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    out,
                    int(self.eos_token_id),
                    int(self.heads_per_ngram),
                )
            except Exception:
                if _is_stream_capturing():
                    raise
                if not _PLE_FALLBACK_LOGGED:
                    _PLE_FALLBACK_LOGGED = True
                    logger.exception(
                        "qwen4_musa: Triton PLE ngram-id op failed; "
                        "using original compute_ngram_ids"
                    )
                return _PLE_ORIG_COMPUTE(
                    self, input_ids, query_start_loc, ngram_context, output
                )
            return out

        Qwen4ExpNGramEmbedding.__init__ = _patched_init
        Qwen4ExpNGramEmbedding.compute_ngram_ids = _patched_compute_ngram_ids
        Qwen4ExpNGramEmbedding._qwen4_triton_ngram_patched = True
        _PLE_INSTALLED = True
        logger.info(
            "qwen4_musa: enabled Triton PLE n-gram ids "
            "(qwen4_exp_musa_ple_ngram_ids) on MUSA"
        )
    except Exception:
        logger.exception(
            "qwen4_musa: failed to install Triton PLE n-gram ids patch"
        )


def _install_fused_gemma_norm() -> None:
    global _GEMMA_INSTALLED, _GEMMA_FALLBACK_LOGGED, tl, triton
    if _GEMMA_INSTALLED:
        return
    try:
        import torch
        from torch import Tensor
        from vllm import ir
        from vllm.platforms import current_platform

        if not current_platform.is_musa():
            logger.info(
                "qwen4_musa: QWEN4_FUSED_GEMMA_NORM skipped "
                "(current platform is not MUSA)"
            )
            _GEMMA_INSTALLED = True
            return

        from vllm.model_executor.layers.layernorm import GemmaRMSNorm
        from vllm.triton_utils import tl as _tl_module
        from vllm.triton_utils import triton as _triton_module
        from vllm.utils.torch_utils import direct_register_custom_op

        tl = _tl_module
        triton = _triton_module

        @triton.jit
        def _gemma_rms_norm_kernel(
            x_ptr,
            w_ptr,
            out_ptr,
            x_s0,
            x_s1,
            x_d1,
            eps,
            H: tl.constexpr,
            BLOCK_H: tl.constexpr,
            ADD_ONE: tl.constexpr,
        ):
            pid = tl.program_id(0).to(tl.int64)
            i0 = pid // x_d1
            i1 = pid - i0 * x_d1
            x_base = i0 * x_s0 + i1 * x_s1
            out_base = pid * H
            sum_sq = tl.zeros([1], dtype=tl.float32)
            for off in tl.static_range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                xv = tl.load(
                    x_ptr + x_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                sum_sq += tl.sum(tl.where(mask, xv * xv, 0.0))
            inv_rms = tl.rsqrt(sum_sq / H + eps)
            out_dtype: tl.constexpr = out_ptr.dtype.element_ty
            for off in tl.static_range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                xv = tl.load(
                    x_ptr + x_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ADD_ONE:
                    wv = wv + 1.0
                yv = xv * inv_rms * wv
                tl.store(
                    out_ptr + out_base + cols,
                    yv.to(out_dtype),
                    mask=mask,
                )

        @triton.jit
        def _gemma_fused_add_rms_norm_kernel(
            x_ptr,
            res_ptr,
            w_ptr,
            out_ptr,
            res_out_ptr,
            x_s0,
            x_s1,
            x_d1,
            r_s0,
            r_s1,
            r_d1,
            eps,
            H: tl.constexpr,
            BLOCK_H: tl.constexpr,
            ADD_ONE: tl.constexpr,
        ):
            pid = tl.program_id(0).to(tl.int64)
            xi0 = pid // x_d1
            xi1 = pid - xi0 * x_d1
            x_base = xi0 * x_s0 + xi1 * x_s1
            ri0 = pid // r_d1
            ri1 = pid - ri0 * r_d1
            r_base = ri0 * r_s0 + ri1 * r_s1
            out_base = pid * H
            sum_sq = tl.zeros([1], dtype=tl.float32)
            for off in tl.static_range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                xv = tl.load(
                    x_ptr + x_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                rv = tl.load(
                    res_ptr + r_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                sv = xv + rv
                sum_sq += tl.sum(tl.where(mask, sv * sv, 0.0))
            inv_rms = tl.rsqrt(sum_sq / H + eps)
            out_dtype: tl.constexpr = out_ptr.dtype.element_ty
            res_out_dtype: tl.constexpr = res_out_ptr.dtype.element_ty
            for off in tl.static_range(0, H, BLOCK_H):
                cols = off + tl.arange(0, BLOCK_H)
                mask = cols < H
                xv = tl.load(
                    x_ptr + x_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                rv = tl.load(
                    res_ptr + r_base + cols, mask=mask, other=0.0
                ).to(tl.float32)
                sv = xv + rv
                tl.store(
                    res_out_ptr + out_base + cols,
                    sv.to(res_out_dtype),
                    mask=mask,
                )
                wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ADD_ONE:
                    wv = wv + 1.0
                yv = sv * inv_rms * wv
                tl.store(
                    out_ptr + out_base + cols,
                    yv.to(out_dtype),
                    mask=mask,
                )

        def _row_layout(tensor: torch.Tensor, hidden: int):
            if tensor.dim() == 0:
                return None
            if int(tensor.shape[-1]) != hidden:
                return None
            if int(tensor.stride(-1)) != 1:
                return None
            if tensor.dim() == 1:
                return (1, 1, 0, 0)
            if tensor.dim() == 2:
                return (int(tensor.shape[0]), 1, int(tensor.stride(0)), 0)
            if tensor.dim() == 3:
                d0 = int(tensor.shape[0])
                d1 = int(tensor.shape[1])
                s0 = int(tensor.stride(0))
                s1 = int(tensor.stride(1))
                if d0 == 0 or d1 == 0:
                    return (0, 1, 0, 0)
                if s0 == d1 * s1:
                    return (d0 * d1, 1, s1, 0)
                return (d0 * d1, d1, s0, s1)
            if tensor.is_contiguous():
                return (int(tensor.numel()) // hidden, 1, hidden, 0)
            return None

        def _launch_gemma_rms_norm(
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> torch.Tensor:
            hidden = int(x.shape[-1])
            if hidden <= 0:
                raise ValueError("Gemma RMSNorm hidden dimension must be positive")
            if weight.dim() != 1 or int(weight.shape[0]) != hidden:
                raise ValueError("Gemma RMSNorm weight shape mismatch")
            if int(weight.stride(0)) != 1:
                raise ValueError("Gemma RMSNorm weight must be contiguous")
            layout = _row_layout(x, hidden)
            if layout is None:
                raise ValueError("Unsupported Gemma RMSNorm input layout")
            rows, x_d1, x_s0, x_s1 = layout
            out = x.new_empty(x.shape)
            if rows == 0:
                return out
            block_h = min(triton.next_power_of_2(hidden), 2048)
            _gemma_rms_norm_kernel[(rows,)](
                x,
                weight,
                out,
                x_s0,
                x_s1,
                x_d1,
                eps,
                H=hidden,
                BLOCK_H=block_h,
                ADD_ONE=bool(add_one),
                num_warps=4,
            )
            return out

        def _launch_fused_add_gemma_rms_norm(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            hidden = int(x.shape[-1])
            if hidden <= 0:
                raise ValueError("Gemma RMSNorm hidden dimension must be positive")
            if residual.shape != x.shape:
                raise ValueError("Gemma RMSNorm residual shape mismatch")
            if residual.dtype != x.dtype:
                raise ValueError("Gemma RMSNorm residual dtype mismatch")
            if weight.dim() != 1 or int(weight.shape[0]) != hidden:
                raise ValueError("Gemma RMSNorm weight shape mismatch")
            if int(weight.stride(0)) != 1:
                raise ValueError("Gemma RMSNorm weight must be contiguous")
            x_layout = _row_layout(x, hidden)
            r_layout = _row_layout(residual, hidden)
            if x_layout is None or r_layout is None:
                raise ValueError("Unsupported Gemma RMSNorm residual layout")
            rows, x_d1, x_s0, x_s1 = x_layout
            r_rows, r_d1, r_s0, r_s1 = r_layout
            if rows != r_rows:
                raise ValueError("Gemma RMSNorm residual row count mismatch")
            out = x.new_empty(x.shape)
            residual_out = x.new_empty(x.shape)
            if rows == 0:
                return out, residual_out
            block_h = min(triton.next_power_of_2(hidden), 2048)
            _gemma_fused_add_rms_norm_kernel[(rows,)](
                x,
                residual,
                weight,
                out,
                residual_out,
                x_s0,
                x_s1,
                x_d1,
                r_s0,
                r_s1,
                r_d1,
                eps,
                H=hidden,
                BLOCK_H=block_h,
                ADD_ONE=bool(add_one),
                num_warps=4,
            )
            return out, residual_out

        def _gemma_rms_norm_op(
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> torch.Tensor:
            return _launch_gemma_rms_norm(x, weight, eps, add_one)

        def _fused_add_gemma_rms_norm_op(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _launch_fused_add_gemma_rms_norm(
                x, residual, weight, eps, add_one
            )

        def _gemma_rms_norm_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> torch.Tensor:
            return x.new_empty(x.shape)

        def _fused_add_gemma_rms_norm_fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            add_one: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return x.new_empty(x.shape), x.new_empty(x.shape)

        for op_name, op_func, fake_impl in (
            (
                "qwen4_exp_musa_gemma_rms_norm",
                _gemma_rms_norm_op,
                _gemma_rms_norm_fake,
            ),
            (
                "qwen4_exp_musa_fused_add_gemma_rms_norm",
                _fused_add_gemma_rms_norm_op,
                _fused_add_gemma_rms_norm_fake,
            ),
        ):
            try:
                exists = hasattr(torch.ops.vllm, op_name)
            except Exception:
                exists = False
            if not exists:
                direct_register_custom_op(
                    op_name=op_name,
                    op_func=op_func,
                    mutates_args=[],
                    fake_impl=fake_impl,
                )

        def _tensor_layout_supported(tensor: torch.Tensor) -> bool:
            if tensor.dim() < 1:
                return False
            if tensor.shape[-1] == 0:
                return False
            if tensor.stride(-1) != 1:
                return False
            if tensor.dim() > 3 and not tensor.is_contiguous():
                return False
            return True

        def _supports_gemma_inputs(
            x: torch.Tensor,
            weight: torch.Tensor | None,
            residual: torch.Tensor | None,
        ) -> bool:
            if not isinstance(x, torch.Tensor):
                return False
            if x.device.type != "musa":
                return False
            if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                return False
            if not _tensor_layout_supported(x):
                return False
            if not isinstance(weight, torch.Tensor):
                return False
            if weight.device != x.device:
                return False
            if weight.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                return False
            if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
                return False
            if not weight.is_contiguous():
                return False
            if residual is not None:
                if not isinstance(residual, torch.Tensor):
                    return False
                if residual.device != x.device:
                    return False
                if residual.dtype != x.dtype or residual.shape != x.shape:
                    return False
                if not _tensor_layout_supported(residual):
                    return False
            return True

        def _supports_ir_rms_norm(x, weight, epsilon, variance_size=None):
            if variance_size is not None:
                return False
            if not isinstance(x, torch.Tensor):
                return False
            if not isinstance(weight, torch.Tensor):
                return False
            if x.device.type != "musa" or weight.device != x.device:
                return False
            if x.dtype not in (torch.bfloat16, torch.float16):
                return False
            if weight.dtype != torch.float32:
                return False
            if x.dim() < 1 or x.dim() > 3:
                return False
            if x.shape[-1] == 0 or x.stride(-1) != 1:
                return False
            if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
                return False
            if not weight.is_contiguous():
                return False
            return True

        def _supports_ir_fused_add_rms_norm(
            x, x_residual, weight, epsilon, variance_size=None
        ):
            if not _supports_ir_rms_norm(x, weight, epsilon, variance_size):
                return False
            if not isinstance(x_residual, torch.Tensor):
                return False
            if x_residual.device != x.device:
                return False
            if x_residual.dtype != x.dtype or x_residual.shape != x.shape:
                return False
            if x_residual.dim() < 1 or x_residual.dim() > 3:
                return False
            if x_residual.stride(-1) != 1:
                return False
            return True

        try:
            if IR_OP_PROVIDER_NAME not in ir.ops.rms_norm.impls:

                @ir.ops.rms_norm.register_impl(
                    IR_OP_PROVIDER_NAME,
                    supports_args=_supports_ir_rms_norm,
                    supported=current_platform.is_musa(),
                )
                def _ir_musa_rms_norm(
                    x: Tensor,
                    weight: Tensor | None,
                    epsilon: float,
                    variance_size: int | None = None,
                ) -> Tensor:
                    if variance_size is not None or weight is None:
                        raise RuntimeError(
                            "qwen4_musa_gemma rms_norm requires weight and no "
                            "variance_size"
                        )
                    return torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
                        x, weight, epsilon, False
                    )

            if IR_OP_PROVIDER_NAME not in ir.ops.fused_add_rms_norm.impls:

                @ir.ops.fused_add_rms_norm.register_impl(
                    IR_OP_PROVIDER_NAME,
                    supports_args=_supports_ir_fused_add_rms_norm,
                    supported=current_platform.is_musa(),
                )
                def _ir_musa_fused_add_rms_norm(
                    x: Tensor,
                    x_residual: Tensor,
                    weight: Tensor | None,
                    epsilon: float,
                    variance_size: int | None = None,
                ) -> tuple[Tensor, Tensor]:
                    if variance_size is not None or weight is None:
                        raise RuntimeError(
                            "qwen4_musa_gemma fused_add_rms_norm requires weight "
                            "and no variance_size"
                        )
                    return torch.ops.vllm.qwen4_exp_musa_fused_add_gemma_rms_norm(
                        x, x_residual, weight, epsilon, False
                    )
        except Exception:
            logger.warning(
                "qwen4_musa: optional IR provider %s registration failed; "
                "GemmaRMSNorm monkeypatch remains active",
                IR_OP_PROVIDER_NAME,
                exc_info=True,
            )

        if getattr(GemmaRMSNorm, "_qwen4_fused_gemma_patched", False):
            _GEMMA_INSTALLED = True
            return

        original_forward_native = GemmaRMSNorm.forward_native

        def _patched_gemma_forward_native(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            global _GEMMA_FALLBACK_LOGGED
            weight = getattr(self, "weight", None)
            try:
                if _supports_gemma_inputs(x, weight, residual):
                    eps = float(self.variance_epsilon)
                    if residual is None:
                        return torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
                            x, weight, eps, True
                        )
                    return torch.ops.vllm.qwen4_exp_musa_fused_add_gemma_rms_norm(
                        x, residual, weight, eps, True
                    )
            except Exception:
                if not _GEMMA_FALLBACK_LOGGED:
                    _GEMMA_FALLBACK_LOGGED = True
                    logger.exception(
                        "qwen4_musa: fused Gemma RMSNorm failed; "
                        "falling back to native GemmaRMSNorm"
                    )
            return original_forward_native(self, x, residual)

        _patched_gemma_forward_native._qwen4_fused_gemma_wrapper = True
        GemmaRMSNorm.forward_native = _patched_gemma_forward_native
        GemmaRMSNorm._qwen4_fused_gemma_patched = True
        _GEMMA_INSTALLED = True
        logger.info(
            "qwen4_musa: enabled fused Triton Gemma RMSNorm on MUSA "
            "(optional IR provider %s; CLI: %s)",
            IR_OP_PROVIDER_NAME,
            " ".join(recommended_ir_op_priority_cli_args()),
        )
    except Exception:
        logger.exception(
            "qwen4_musa: failed to install fused Gemma RMSNorm patch"
        )
