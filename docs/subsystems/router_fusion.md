# router fusion — Fuse router softmax + top-k into shared-expert post-GEMM (CPU-side work + GPU test script)

## vLLM router semantics (Qwen4 runtime)
- Qwen4 config: `num_experts=256`, `num_experts_per_tok=8`, no `norm_topk_prob` ->
  `Qwen3NextSparseMoeBlock` builds `FusedMoEFactory(renormalize=getattr(cfg,"norm_topk_prob",True))`,
  `scoring_func="softmax"`, `routed_scaling_factor=1.0`, no bias/correction.
  Router class is `FusedTopKRouter(top_k=8, global_num_experts=256, renormalize=True)`.
- `runner.router.select_experts` -> `FusedTopKRouter._compute_routing` -> `fused_topk` ->
  `vllm_topk_softmax` -> `ops.topk_softmax` -> MUSA `topkGatingKernelLauncher<...,bf16,SCORING_SOFTMAX>`
  -> `topkGating<VPT=8, EXPERTS=256, WARPS_PER_CTA=4, BYTES_PER_LDG=16, WARP_SIZE=32, int, bf16, Softmax>`
  (dispatched via `topkGatingLauncherHelper<256,4,32,16,...>`).
- Exact arithmetic/tie semantics implemented in `router_fusion_kernels.mu`:
  - output weights fp32 `[M,k]`, ids int32 `[M,k]`; input router logits bf16 `[M,256]`.
  - block/grid layout `dim3(32,4)`, grid `ceil(M/4)`; one 32-lane subgroup per row;
    lane `t` owns contiguous experts `[8t, 8t+8)`.
  - fp32 softmax: local max over slots 0..7 -> XOR butterfly max masks 16,8,4,2,1 ->
    `expf(x - max)` -> local sum slots 0..7 -> XOR butterfly sum same mask order ->
    `recip = 1.0f / sum` -> `prob = exp * recip` -> clamp NaN/Inf to `0`.
  - top-k loop: local strict-`>` argmax (ties keep lower expert) -> XOR butterfly argmax with
    `(other > best) || (other == best && other_expert < best_expert)` -> winner slot set
    to `-10000.0f` for next round; `selected_sum` accumulated in selection order on lane 0.
  - final weight = `prob * (1.0f / (selected_sum > 0 ? selected_sum : 1.0f))`
    (renormalize=True; supported renormalize=False too), no per-element division.
  - optional padding mask (`forward_context().is_padding` when `VLLM_MOE_SKIP_PADDING`):
    weights unchanged, ids = -1 for padding rows (matches topkGating).
- `renormalize=False` and `k` in `[1,8]` (covers MTP draft router `QWEN4_MTP_DRAFT_TOPK=3`)
  are natively supported.

## Implementation
- `router_fusion_kernels.mu`: new kernel `fused_post_gemm_router_kernel` + launcher
  `qwen4_track_w_router_post_gemm_launch` (ABI 1). Computes shared-expert post-GEMM outputs
  (`router_out` optional, `act_out` SwiGLU, `gate_out`) plus router top-k weights/ids
  in one launch; SwiGLU math copied bit-exact from shared-expert. Build:
  `mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC` -> `build/libqwen4_track_w_router.so`
  (`./build.sh`, already built; compiled CPU-side).
- `router_fusion_small.py`: ctypes wrapper (`post_gemm_router`, shape/dtype/padding validation).
- `fused_router_patch.py`: env-gated overlay patching
  `fused_small_expert_patch._fused_forward_impl` at runtime (shared-expert files untouched).
  Persistent scratch cache keyed `(device,M,E,I,H,k)`; weights reused via shared-expert
  `_get_weights`; epilogue via shared-expert `track_i_small.epilogue`.
- Fallback to shared-expert original (`runner.router.select_experts`) unless:
  router MRO has `FusedTopKRouter`, `scoring_func=="softmax"`, renormalize bool,
  `top_k in [1,8]`, `global_num_experts==256` & E=256, no EPLB/capture_fn/
  `_routing_replay_out`/bias_vl/custom/hash/bias, `topk_indices_dtype in (None,int32)`,
  padding mask layout valid, kernel available.
- `integration_snippet.py`: plugin hook placement after shared-expert block.

## Validation
- CPU mock (`router_topk_mock.py`, `test_router_topk_cpu.py`): pure torch CPU,
  7 test groups PASS — exact ties (lowest-index ids, uniform weights), ULP near-ties,
  -inf/NaN/+inf, magnitudes 1e-3..1e30 with row offsets, k=1/3/8, renormalize True/False,
  padding mask, M=64/192/256; vectorized mock bit-exact vs scalar float32 loop reference.
- CPU guard test (`test_overlay_guards_cpu.py`): eligibility/fallback/scratch shapes PASS.
- GPU script (`test_router_fusion_gpu.py`): NOT run by router fusion; main ran it on free GPU2:
  all direct/overlay/graph tests PASS bit-exact (including vLLM `vllm_topk_softmax`
  weights bit-exact, padding ids -1, 50 graph replays). Log: `logs/test_router_fusion_gpu.log`.

## Measured performance (main GPU run, synthetic routed linear, eager)
- M=64: full layer shared-expert base 210.42us -> fused 206.53us (`+3.89 us/layer`, `~0.16 ms/41L`);
  isolated `post_gemm=14.67us`, `post_gemm_router=40.51us`, `select_experts=34.75us`
  (`mixed_delta=+8.91 us/layer`).
- M=192: full layer 224.54us -> 217.26us (`+7.27 us/layer`, `~0.30 ms/41L`);
  isolated `post_gemm=16.65us`, `post_gemm_router=40.70us`, `select_experts=34.91us`
  (`mixed_delta=+10.86 us/layer`).
- Expected steady-state graph gain: **~0.2–0.45 ms/step across 41 layers** (not the
  Track P 1–3 ms estimate; the fused kernel still pays the ~24us topkGating math and
  eager-only Python/allocation savings disappear under graph replay). Isolated mixed
  delta is the best eager proxy; graph replay keeps kernel launch + router roundtrip savings.
- Optional out-of-scope faster layout (not implemented/validated): assign SwiGLU/gate
  to separate helper warps in the same block (256 threads = 4 rows x (32 router + 32 helper))
  so SwiGLU overlaps router top-k instead of running sequentially in lanes 0..15.

## Integration snippet
Add after the `QWEN4_TRACK_I_FUSED_SMALL` block in `qwen4_moe_plugin_impl/__init__.py::register()`:

```python
if os.environ.get("QWEN4_TRACK_I_FUSED_SMALL", "0").strip().lower() in ("1","true","yes","on"):
    ... existing shared-expert install ...

if os.environ.get("QWEN4_TRACK_W_ROUTER_FUSION", "0").strip().lower() in ("1","true","yes","on"):
    try:
        import sys as _sys
        _wdir = "/workspace/qwen4_moe_plugin/track_w_router_fusion"
        if _wdir not in _sys.path:
            _sys.path.insert(0, _wdir)
        import fused_router_patch as _tw_router
        _tw_router.install()
        logger.warning("qwen4_moe_plugin: installed router fusion fused router softmax+top-k overlay")
    except Exception:
        logger.exception("qwen4_moe_plugin: failed to install router fusion router fusion overlay")
```

Env: `QWEN4_TRACK_I_FUSED_SMALL=1` (required), `QWEN4_TRACK_W_ROUTER_FUSION=1`.
Rollback: unset `QWEN4_TRACK_W_ROUTER_FUSION` (shared-expert path unchanged).
GPU validation later: `MUSA_VISIBLE_DEVICES=<free> python3 test_router_fusion_gpu.py`.
