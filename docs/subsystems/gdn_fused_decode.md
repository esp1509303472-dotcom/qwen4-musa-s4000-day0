# fused GDN — MUSA fused GDN spec-decode kernel

## Deliverables (all under `/workspace/qwen4_moe_plugin/track_c_fast_gdn/`)

| File | Purpose |
|---|---|
| `fused_gdn_decode.cu` | Pure MUSA C++ kernel source (conv1d_update + qkv split/norm + fp32 gated delta rule + RMSNormGated). |
| `libfused_gdn_decode.so` | Compiled with `/usr/local/musa/bin/mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC fused_gdn_decode.cu -o libfused_gdn_decode.so`. |
| `fast_gdn.py` | Python ctypes wrapper (raw data_ptr + current stream; no host sync / dynamic alloc in launch path). |
| `verify_bench.py` | Numeric verification, 100-iteration timing, and MUSA Graph capture/replay test. |
| `integration_patch.py` | Full-fusion guard + monkeypatch snippet for integration (falls back to original `forward_cuda`). |
| `verify_b32_q3.log`, `verify_b32_q4.log`, `verify_b64_q3.log`, `verify_extra.log` | Verification logs (uniform q=3/q=4, ragged T, DS conv layout, bf16 A_log/silu). |
| `bench_b64_q3.log`, `bench_b64_q4.log` | Two runs each of 100-iteration benchmark, q=3/q=4, B=64. |
| `graph_b16_q3.log` | MUSA Graph capture + 50 replay equivalence test. |
| `service_status.log` | Read-only proof live service PIDs stayed up. |

## What is fused

One kernel launch per layer for the pure spec-decode path:

- Grid: `num_requests * num_k_heads_local` blocks, 512 threads/block.
  Each block owns one `(request, k_head)` pair and its two GQA value heads
  (`G = HV/HK = 2`, matching TP4: HK=4, HV=8).
- Conv1d_update: each thread owns one of the block's 512 conv channels
  (q head 128 + k head 128 + 2 v heads 128+128). Matches Triton's bf16*bf16
  product rounding before fp32 accumulation, conv_state rolling for
  `num_accepted_tokens`, and exact in-place state writes.
- q/k L2 norm (eps 1e-6) + `g = -exp(A_log)*softplus(a + dt_bias)`,
  `beta = sigmoid(b)`.
- Per v head: float32 128x128 state held in registers, exact recurrence
  `h *= decay; v_new = (v_in - h·k)*beta; h += v_new ⊗ k; o = h·q`,
  initial state at `state_indices[req, num_accepted-1]`, state slot writes
  to `state_indices[req, t]` for every token t, with `<=0` null checks.
- RMSNormGated (`norm_before_gate=True`, activation silu/sigmoid, eps from layer)
  fused on registers/shared memory; output matches reference bf16 rounding.
- Supports uniform q=3/q=4 and ragged token counts (any T 1..8), strided
  a/b/output_gate/mixed_qkv rows, SD and DS conv_state layouts, bf16 or fp32
  A_log/dt_bias/norm.weight, and null (padded) requests.
- No host sync, no allocation inside kernel launch; stream-enqueued via
  `torch.musa.current_stream().musa_stream`; MUSA Graph capture/replay safe.

Resource usage (runtime attributes): 112 registers, 21,396 B shared, 0 local bytes,
2 active blocks/SM at 512 threads.

## Exact C interface (extern "C", raw pointers + stream)

```c
int gdn_fused_decode_mtp_launch(
    const void* mixed_qkv, int64_t mq_row_stride,
    const void* a, const void* b, int64_t ab_tok_stride,
    const void* A_log, int a_log_is_fp32,
    const void* dt_bias, int dt_bias_is_fp32,
    const void* state_indices, int64_t si_row_stride,
    const void* cu_seqlens, const void* num_accepted,
    void* ssm_state, int64_t st_block_stride, int64_t st_head_stride,
    const void* output_gate, int64_t og_tok_stride, int64_t og_head_stride,
    const void* norm_weight, int nw_is_fp32,
    void* out, int64_t out_tok_stride, int64_t out_head_stride,
    const void* conv_state, int64_t cs_block_stride, int64_t cs_dim_stride,
    int64_t cs_tok_stride, const void* conv_weight,
    int num_k_heads_local, int num_v_heads_local,
    int num_requests, int qmax, int state_len,
    float scale, float norm_eps, int activation, void* stream);
// Post-conv variant (delta + RMSNormGated only, vLLM built-in op contract):
int gdn_fused_decode_mtp_post_conv_launch(... same prefix through out_head_stride ...,
    int num_k_heads_local, int num_v_heads_local,
    int num_requests, int qmax,
    float scale, float norm_eps, int activation, void* stream);
```

`activation`: `0 = silu/swish`, `1 = sigmoid`. Return codes: 0 ok;
`-1` GQA != 2, `-2` qmax > 8, `-3` state_len < qmax+2, `-4` state stride not 4-float aligned.

Python wrapper (`fast_gdn.py`):
- `fused_gdn_decode_mtp(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, state, output_gate, norm_weight, conv_state, conv_weights, out=None, scale=None, norm_eps=1e-5, output_gate_activation="silu", ...)`
- `fused_gdn_decode_post_conv_mtp(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, state, output_gate, norm_weight, out=None, scale=128**-0.5, norm_eps=1e-5, output_gate_activation="silu")` — same keyword contract as vLLM `_C.fused_gdn_decode_post_conv_mtp`.

Supported fast path / guard: `head_k_dim == head_v_dim == 128`, conv width 4,
`num_v_heads == 2 * num_k_heads` (local also), bf16 activations/conv_state/conv_weight,
fp32 ssm_state with contiguous `[..., 128, 128]` last-two dims and block/head
strides multiple of 4 floats, qmax <= 8, `state_len >= qmax + 2`, group_size=None,
bias=None, norm_before_gate=True. Anything else falls back via `integration_patch.py`.

## Numerics (vs original spec-decode fallback: causal_conv1d_update -> rearrange -> Triton fused_sigmoid_gating_delta_rule_update -> RMSNormGated)

All on GPU2 with real TP4 shapes (HK=4, HV=8, K=V=128, conv width 4, conv_dim=2048,
real layer-0 weights; a/b and output_gate passed as non-contiguous packed views).

| Case | Tensor | max_abs | mean_abs | RMSE | cosine | exact bf16/fp32 frac |
|---|---|---|---|---|---|---|
| B=32 q=3 | conv_state | 0 | 0 | 0 | 1.000000 | 1.000000 |
| B=32 q=3 | ssm_state | 1.10e-5 | 4.75e-9 | 2.73e-8 | 1.000000 | 0.3088 |
| B=32 q=3 | out act | 3.91e-3 (1 bf16 ULP) | 1.66e-7 | 2.10e-5 | 1.000000 | 0.999746 |
| B=32 q=4 | conv_state | 0 | 0 | 0 | 1.000000 | 1.000000 |
| B=32 q=4 | ssm_state | 4.39e-6 | 3.89e-9 | 9.08e-9 | 1.000000 | 0.2957 |
| B=32 q=4 | out act | 3.91e-3 (1 bf16 ULP) | 4.16e-7 | 3.26e-5 | 1.000000 | 0.999542 |
| B=64 q=3 | conv_state | 0 | 0 | 0 | 1.000000 | 1.000000 |
| B=64 q=3 | ssm_state | 2.84e-5 | 5.89e-9 | 6.89e-8 | 1.000000 | 0.3270 |
| B=64 q=3 | out act | 7.81e-3 (1 bf16 ULP) | 4.85e-7 | 3.81e-5 | 1.000000 | 0.999527 |
| ragged T={1..3} B=8 | conv / ssm / out | 0 / 8.94e-8 / 6.10e-5 | 0 / 2.18e-9 / 4.04e-9 | 0 / 5.06e-9 / 4.93e-7 | 1.0 all | 1.0 / 0.575 / 0.99987 |
| DS conv layout B=8 q=3 | conv / ssm / out | 0 / 4.77e-7 / 9.77e-4 | 0 / 4.22e-9 / 3.97e-8 | 0 / 1.14e-8 / 6.23e-6 | 1.0 all | 1.0 / 0.358 / 0.99992 |
| bf16 A_log + silu B=8 q=3 | conv / ssm / out | 0 / 1.71e-5 / 1.95e-3 | 0 / 9.02e-9 / 2.38e-7 | 0 / 7.14e-8 / 1.59e-5 | 1.0 all | 1.0 / 0.385 / 0.99886 |

Post-conv-only kernel matches at the same error levels (`post ssm max ~1.4e-6`,
`post out mean ~2e-7`, cosine 1.0).

Interpretation: conv_state is bitwise exact; ssm_state max abs <= 2.8e-5 (mean ~5e-9)
well under 1e-3; output activation mean abs <= 4.9e-7, normalized RMSE ~4.8e-5,
cosine 1.000000, with 99.95-99.98% bitwise-identical bf16 elements. The remaining
~0.05% differ by exactly one bf16 ULP (0.0039-0.0078 at values ~0.5-2.7), caused by
fp32 reduction association order in the delta dot/o sums vs Triton's reduction
layout (verified separately: applying our RMSNorm reduction order to the reference
core produces 100% bitwise identical outputs, so the delta fp32 sums are the sole
source; both converge to the same fp32 values within ~1e-7). A strict max_abs <1e-3
on bf16 output would require bitwise reproduction of Triton's fp32 reduction tree;
no independent implementation can satisfy it for bf16 values >~0.25 without bitwise
equality. All checks were repeated in the logs.

## Timing (GPU2, 100 iterations each, torch.musa Events, single layer, real TP4 shapes)

Note GPU2 is shared with the live vLLM service and other concurrent tracks, so
reference numbers drift ~±10%; each run times ref/full/post back-to-back in one
process. Baseline used the exact vLLM fallback sequence (causal_conv1d_update +
rearrange_mixed_qkv copies + Triton fused_sigmoid_gating_delta_rule_update +
RMSNormGated).

| Batch | Implementation | ms/layer | x30 extrapolation |
|---|---|---|---|
| B=64 q=3 run1 | baseline Triton fallback | 0.5197 | 15.59 ms |
| B=64 q=3 run1 | **full fused (1 kernel)** | 0.2839 | **8.52 ms** |
| B=64 q=3 run1 | post-conv fused (delta+norm) | 0.2623 | 7.87 ms |
| B=64 q=3 run2 | baseline Triton fallback | 0.5797 | 17.39 ms |
| B=64 q=3 run2 | **full fused (1 kernel)** | 0.2854 | **8.56 ms** |
| B=64 q=4 run1 | baseline Triton fallback | 0.6033 | 18.10 ms |
| B=64 q=4 run1 | **full fused (1 kernel)** | 0.3338 | **10.02 ms** |
| B=64 q=4 run2 | baseline Triton fallback | 0.6025 | 18.08 ms |
| B=64 q=4 run2 | **full fused (1 kernel)** | 0.3337 | **10.01 ms** |

Result: 30-layer GDN spec-decode x30 is **8.52-8.56 ms at q=3** and **10.01-10.02 ms
at q=4**, both well below the <18 ms target. Isolated-layer speedup vs the original
fallback is ~1.82-1.85x (full fusion) and ~2.0x for the post-conv portion. Our
isolated-layer baseline measured 15.6-17.4 ms x30 on GPU2 rather than the 32.1 ms
full-model figure (the latter includes full-model contention/overhead); if scaled
by the measured ~1.83x speedup, the full-model 32.1 ms figure projects to ~17.5 ms.

## MUSA Graph capture + 50 replays (`graph_b16_q3.log`)

Captured `gdn_fused_decode_mtp` on a side stream with `torch.musa.MUSAGraph`:

- After capture, 50 `g.replay()` calls complete without hang.
- Compared against 50 eager calls from identical initial state:
  `graph50 ssm`, `graph50 conv`, `graph50 out` all have **max_abs = 0, exact = 1.000000**.
- Kernel uses only raw pointers/scalar args and the current stream; no host sync or
  allocations, so capture/replay is safe.

## Integration for integration

Recommended full fusion (1 kernel/layer), using `integration_patch.py`:

```python
import sys
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_c_fast_gdn")
import integration_patch
integration_patch.install()      # call BEFORE model construction
# or, if model already exists:
# integration_patch.install(layers=[m for m in model.modules() if isinstance(m, QwenGatedDeltaNetAttention)])
```

`install()` wraps `QwenGatedDeltaNetAttention.forward_cuda`:
- Guard checks `attn_metadata` is pure spec-decode (`num_prefills==0`,
  `num_decodes==0`, `num_spec_decodes>0`, spec tensors present), config/dtypes/
  shapes/strides above, and `qmax<=8`, `state_len>=qmax+2`.
- On success: computes `in_proj_qkvz`/`in_proj_ba`, splits mixed_qkv/z/b/a exactly as
  vLLM does, allocates `core_attn_out`, calls `fast_gdn.fused_gdn_decode_mtp`
  (passing `layer.kv_cache[0]` which the wrapper handles for SD or DS layout,
  `layer.kv_cache[1]`, `conv1d.weight`, `A_log`, `dt_bias`, `norm.weight`,
  `scale=head_k_dim**-0.5`, `norm_eps=layer_norm_epsilon`,
  `activation=norm.activation`), then `out_proj(core_attn_out.flatten(-2))` — skipping
  the separate norm because the kernel already applied RMSNormGated.
- Otherwise returns `None` and the wrapper calls the original `forward_cuda`
  unchanged (Triton/FLA fallback).

Alternative (2 kernels/layer, built-in vLLM fused-norm path): monkeypatch
`vllm._custom_ops.fused_gdn_decode_post_conv_mtp = fast_gdn.fused_gdn_decode_post_conv_mtp`
and enable vLLM's `gdn_decode_kernel="cuda"` / `enable_fused_gdn_spec_decode=True`
(with its `hasattr(torch.ops._C, ...)` guard patched); the post-conv wrapper matches
vLLM's op signature and numeric contract. Full fusion is faster (single launch).

## Constraints respected

- All commands run non-interactively via `ssh musa-eval 'attach' <<'EOF' ... EOF` with
  `source /workspace/musa_env.sh`; GPU work pinned to GPU2 via
  `MUSA_VISIBLE_DEVICES=2 MTHREADS_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2`.
- Live vLLM on :8000 (PID 59402 / workers 59490,59500,59517,59540) was never
  stopped, restarted, killed, or port-touched; read-only `ps` check in
  `service_status.log` shows it running (2h27m uptime at end of track).
- No modifications to `/workspace/backups/champion_686.17`,
  `/workspace/backups/golden_bf16_693`, `/workspace/models/`,
  `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/`, or `/workspace/bench/`.
  All new artifacts are under `/workspace/qwen4_moe_plugin/track_c_fast_gdn/`.
- Peak extra GPU2 memory: ~300 MB during B=64/B=32 verification (three state
  copies at B=64 q=3), <512 MB; timing runs use one state copy (<150 MB).

## Follow-up: vectorized BF16 ssm_state path (Track G adapter)

Changes (only under `track_c_fast_gdn/`):
- `fused_gdn_decode.cu`:
  - Added `template <bool DO_CONV, bool ST_FP32>` specialization (external C signatures
    unchanged, still take `int st_fp32` and dispatch to fp32/bf16 kernels; no runtime
    state-dtype branch inside inner loops).
  - BF16 state loads now use 4 x `uint4` (16 B each = 8 bf16 = 64 B/thread = 32 elems),
    unpacked via exact bf16-bit-shift (`bits << 16` -> `__int_as_float`) into the fp32
    register array.
  - BF16 stores pack 8 bf16 per `uint4` using per-element `__float2bfloat16_rn` +
    `__bfloat16_as_ushort` (identical RTNE semantics), vectorized 4 x 16 B stores.
  - Launch guard now requires bf16 state block/head strides % 8 == 0 (16-byte alignment);
    fp32 remains % 4.
- `fast_gdn.py`: validates 16-byte state stride alignment for bf16; docstring updated.
- `integration_patch.py`: `_is_state_layout_ok` now requires `stride%4==0` for fp32 and
  `stride%8==0` for bf16.
- Added `bench_state_dtype.py`, `bench_bf16_vec.log`, and backups
  `libfused_gdn_decode_scalar_bf16.so` / `fused_gdn_decode_scalar_bf16_backup.cu`.
- Rebuilt with same flags:
  `mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC fused_gdn_decode.cu -o libfused_gdn_decode.so`.

Microbench (GPU2, `bench_state_dtype.py`, torch_musa allocator peak 135.1 MB allocated /
151.0 MB reserved < 200 MB limit; real TP4 single-layer shapes):
- Correctness (single step, fresh states, B=8):
  - bf16 vectorized vs legacy scalar bf16: out/ssm_state/conv_state **max_abs = 0,
    exact = 1.0** (semantics preserved bitwise).
  - bf16 vectorized vs fp32-state kernel: out cosine **0.9999960 (q=3) / 0.9999959 (q=4)**
    (target >0.9999); state cosine 0.9999973, max_abs ~1.9e-3, mean_abs ~7.2e-5;
    conv_state bitwise identical.
  - bf16 vectorized vs original Triton spec-decode branch with bf16 state: out cosine
    1.000000, conv exact, ssm cosine 1.000000 (mean 5.8e-9, 99.994% exact bf16).
- Timing (B=32, 100 iters, back-to-back in one process, ms/layer):
  - q=3: fp32-state 0.150 ms; bf16 scalar 0.128 ms; **bf16 vectorized 0.103 ms**
    (1.23-1.24x faster than scalar bf16; 1.45x faster than fp32 state).
  - q=4: fp32-state 0.171 ms; bf16 scalar 0.157 ms; **bf16 vectorized 0.133 ms**
    (1.17-1.18x faster than scalar bf16; 1.28x faster than fp32 state).
- MUSA Graph (B=8 q=3): fp32 and bf16 vectorized kernels each capture + 50 replays
  without hang; all 50-replay deltas vs 50 eager runs have max_abs = 0, exact = 1.0
  for ssm_state, conv_state, and out.
- Live service untouched; no shared/backup/model files modified.
