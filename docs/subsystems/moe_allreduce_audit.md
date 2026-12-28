# Shared + routed MoE all-reduce audit (Qwen4Exp, MUSA, TP4, `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`)

## Verdict

**Already a single all-reduce per MoE layer.** There is no double all-reduce to
merge in the live configuration. No runtime patch is required (no-op module
`patch_moe_allreduce.py` records/guards this invariant). Expected saving from
the hypothetical merge is **0** (would have been 40 fewer ARs/step if double:
40 MoE layers x 1 AR/layer = 40/step, currently already 40 not 80).

## Live launch facts (read-only inspection)

- `/proc/59402/cmdline`: TP=4 (`--tensor-parallel-size 4`), DP=1, no
  `--enable-expert-parallel`, no `--enable-hc-sp`, `--disable-custom-all-reduce`.
- `/proc/59402/environ`: `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`,
  `WORLD_SIZE/TP` etc.
- Therefore:
  - `ParallelConfig.use_sequence_parallel_moe` is false: requires
    `enable_expert_parallel and tensor_parallel_size>1 and data_parallel_size>1`
    (`config/parallel.py:766-783`).
  - `is_hc_sequence_parallel_enabled()` is false: requires TP>1 and
    (`enable_hc_sp` or `use_sequence_parallel_moe`)
    (`models/qwen4_exp/nvidia/model.py:108-113`).
  - `enable_hc_sp=False` is default (`config/parallel.py:186`).

## Exact call chain (installed vLLM source)

1. `Qwen4ExpDecoderLayer.__init__` (`models/qwen4_exp/nvidia/model.py:210-281`)
   creates `self.mlp = Qwen4ExpSparseMoeBlock(..., reduce_results=not self.use_hc_sequence_parallel)`
   -> **reduce_results=True** (lines 277-281).
2. `Qwen4ExpSparseMoeBlock` (`model.py:190-207`) inherits
   `Qwen3NextSparseMoeBlock`; its only override is:
   `if self.replicate_shared_expert and not self.is_sequence_parallel:
   self.experts.moe_config.skip_final_all_reduce = False` (lines 202-205).
   Here `replicate_shared_expert` is false:
   - `is_fused_shared_expert_enabled` uses ROCm AITER FSE
     (`resolve_layer_fused_shared_expert`, fused_moe/utils.py:56-128),
     `rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()` is false on MUSA;
   - `get_quark_ocp_mx_group_size(None, ...)` is None ->
     `_should_replicate_misaligned_shared_expert` returns False
     (`models/qwen3_next.py:99-128`).
3. `Qwen3NextSparseMoeBlock.__init__` (`models/qwen3_next.py:131-245`):
   - `self.shared_expert = Qwen3NextMLP(... reduce_results=False,
     expert_gate=self.shared_expert_gate, ...)` (lines 205-221);
   - `self.experts = FusedMoEFactory(shared_experts=self.shared_expert,
     reduce_results=reduce_results, fuse_shared_experts=False,
     n_shared_experts=None, shared_expert_gate=None, ...)` (lines 223-245).
   - `Qwen3NextMLP` is `Qwen2MoeMLP` (`qwen3_next.py:61`,
     `models/qwen2_moe.py:76-123`).
     - `down_proj = RowParallelLinear(..., reduce_results=reduce_results)` gets
       **False** (`qwen2_moe.py:99-107`), so no all-reduce inside shared expert.
     - `forward()` applies `F.sigmoid(self.expert_gate(x)[0]) * out` (lines
       115-123): the `sigmoid(shared_expert_gate) * shared_out` multiply is
       **already fused inside the shared MLP**; no extra fusion needed.
4. `RowParallelLinear.forward` (`layers/linear.py:1762-1788`):
   all-reduce only when `self.reduce_results and self.tp_size > 1`
   (lines 1780-1783). Shared `down_proj` has `reduce_results=False` -> no AR.
5. `FusedMoEFactory` (`layers/fused_moe/layer.py:88-441`):
   - `skip_final_all_reduce = not reduce_results and ...` (lines 240-246);
     with `reduce_results=True` this is **False**.
   - Passes `shared_experts=self.shared_expert` into `MoERunner` (lines 421-439).
6. `Qwen3NextSparseMoeBlock.forward` (`qwen3_next.py:247-277`):
   `replicated_shared_output` is None (replicate false); calls
   `self.experts(hidden_states=hidden_states, router_logits=hidden_states)`
   once (lines 260-267).
7. `MoERunner._apply_quant_method` (`layers/fused_moe/runner/moe_runner.py:598-651`):
   - `self._maybe_apply_shared_experts(shared_experts_input,
     SharedExpertsOrder.NO_OVERLAP)` (lines 616-618) runs the shared MLP once.
     With `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`, `SharedExperts._stream=None`
     (`runner/shared_experts.py:64-66`) and order resolves to NO_OVERLAP
     (`shared_experts.py:101-121`); `SharedExperts.forward` calls
     `self._layer(shared_experts_input)` once (lines 160-173).
   - MUSA unquantized MoE backend is `TRITON` (`oracle/unquantized.py:89-90`
     `elif current_platform.is_musa(): [TRITON]`), not monolithic; returns
     `(shared_output, fused_out)` (moe_runner.py:648-651).
8. On MUSA TP4/DP1/EP1, `maybe_make_prepare_finalize`
   (`layers/fused_moe/all2all_utils.py:182-223`) takes the
   `not use_all2all_kernels` + `dp_size==1` branch ->
   `make_moe_prepare_and_finalize_no_dp_ep(use_monolithic=False)`
   (`prepare_finalize/no_dp_ep.py:142-149`).
   `MoEPrepareAndFinalizeNoDPEPModular.output_is_reduced()` returns **False**
   (`no_dp_ep.py:59-60`; monolithic also False at 122-123).
   Therefore `MoERunner._fused_output_is_reduced` is **False**
   (`moe_runner.py:422-427`).
   S4000_ops `fused_moe` (used when `use_mp22_fused_moe=True`) is a per-projection
   GEMM writing `C` in place (`/usr/local/lib/python3.10/dist-packages/S4000_ops/__init__.py`,
   `fused_moe` docstring/signature; `experts/triton_moe.py:329-476, 602-629`)
   and performs no TP collective; `moe_sum` reduces top-k locally.
9. Single combine + one AR:
   - `MoERunner.forward` (`moe_runner.py:688-797`) unpacks
     `shared_output, fused_output` (line 758);
   - `_maybe_reduce_shared_expert_output` (`moe_runner.py:429-451`) does nothing
     because `fused_output_is_reduced=False`;
   - `if shared_output is not None: result = shared_output + fused_output`
     (lines 788-791);
   - `_maybe_reduce_final_output` (`moe_runner.py:483-517`) has
     `skip_final_all_reduce=False`, `is_sequence_parallel=False`, `tp_size=4`,
     `output_is_reduced=False` -> executes exactly one
     `tensor_model_parallel_all_reduce(states)` (lines 509-515).

Result: 1 AR per MoE layer -> 40 MoE-layer ARs per forward step (40 layers).

## When a double-AR could appear (not current)

- If `self._quant_method.moe_kernel.output_is_reduced()` were True (a kernel
  whose combine already did the TP all-reduce, e.g. some EP/DP prepare-finalize
  paths), `_maybe_reduce_shared_expert_output` would all-reduce `shared_output`
  separately (moe_runner.py:445-451) while the routed output was reduced inside
  the kernel -> 2 collectives. Current MUSA no-DP/no-EP Triton path returns
  False, so this branch is not taken.
- If `enable_hc_sp` or sequence-parallel MoE were enabled, MoE would skip the
  final AR (`skip_final_all_reduce=True`) and the decoder layer would use
  `sp_reduce_scatter` instead (model.py:354-372); still not 2 MoE ARs.

## Expected savings / recommendation

- Merge patch: **not needed; do not enable.** Savings 0 because already 1/layer.
- If profiling later shows 80 shared+routed collectives, check
  `moekernel.output_is_reduced()` and `replicate_shared_expert`; then the
  optional guard in `patch_moe_allreduce.py` logs which precondition changed.
