# fused GDN `libqwen4_fast_gdn.so` BF16 recurrent-state adapter specification

## 1. Layout / shape / strides (must match vLLM `QwenGatedDeltaNetAttention.kv_cache[1]`)

Per GDN linear-attention layer, vLLM allocates `ssm_state` (`self.kv_cache[1]`) from
`MambaStateShapeCalculator.gated_delta_net_state_shape` (installed vLLM
`model_executor/layers/mamba/mamba_utils.py:280-301`):

- dtype: `torch.float32` or `torch.bfloat16` (selected by `mamba_ssm_cache_dtype`)
  - default HF config `mamba_ssm_dtype="float32"` -> fp32
  - override `--mamba-ssm-cache-dtype bfloat16` or
    `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'` -> bf16
- rank 4, contiguous: `[num_state_blocks, HV_local, head_v_dim, head_k_dim]`
  - `HV_local = linear_num_value_heads // tp_size = 32 // 4 = 8`
  - `head_v_dim = head_k_dim = 128`
  - `st_block_stride = ssm_state.stride(0)` (elements) = `HV_local * 128 * 128 = 131072`
  - `st_head_stride  = ssm_state.stride(1)` (elements) = `128 * 128 = 16384`
  - row stride = 128 elements, last-dim stride = 1
- `num_state_blocks` is the pool size from prefix-caching align mode
  (per request `2 + num_speculative_blocks + num_prefill_checkpoint_blocks`; ~5)
- element byte size: 4 for fp32, 2 for bf16. Byte address of
  `[block, hv, row, kcol]` = `((block * st_block_stride + hv * st_head_stride
  + row * 128 + kcol) * element_size)` bytes.

Conv state is unchanged and always bf16 in this deployment:
`[num_state_blocks, state_len, 2048]` (SD layout; fused GDN may transpose to
`(blocks, dim, state_len)`), `state_len = conv_kernel - 1 + num_spec = 3 + 2 = 5`.

`state_indices` is `int32 [num_requests_or_cached_B, qmax]` with
`qmax = num_spec + 1 = 3`; row stride `state_indices.stride(0)` elements.
`0` is the NULL block id (invalid); fused GDN already skips it.

## 2. Kernel changes required (`fused_gdn_decode.cu`)

### 2.1 Kernel signature

Replace `float* __restrict__ ssm_state` with:

```c++
void* __restrict__ ssm_state, int st_fp32,
```

### 2.2 Initial state load (currently lines 227-233)

```c++
float h[32];
if (st_fp32) {
    const float* st = reinterpret_cast<const float*>(ssm_state);
    #pragma unroll
    for (int j4 = 0; j4 < 8; ++j4) {
        const float4 v = *reinterpret_cast<const float4*>(
            st + sbase + k_start + j4 * 4);
        h[j4 * 4 + 0] = v.x; h[j4 * 4 + 1] = v.y;
        h[j4 * 4 + 2] = v.z; h[j4 * 4 + 3] = v.w;
    }
} else {
    const __mt_bfloat16* st = reinterpret_cast<const __mt_bfloat16*>(ssm_state);
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        h[j] = __bfloat162float(st[sbase + k_start + j]);
    }
}
```

`h[32]` remains fp32 in registers; all recurrence math (decay, delta rule,
dot products) stays fp32, identical to fp32 cache path.

### 2.3 Per-token state store (currently lines 270-274)

```c++
if (final_idx > 0) {
    const int64_t fbase = (int64_t)final_idx * st_block_stride
                        + (int64_t)hv * st_head_stride
                        + (int64_t)row * HD;
    if (st_fp32) {
        float* st = reinterpret_cast<float*>(ssm_state);
        #pragma unroll
        for (int j4 = 0; j4 < 8; ++j4) {
            const float4 v = make_float4(h[j4 * 4 + 0], h[j4 * 4 + 1],
                                         h[j4 * 4 + 2], h[j4 * 4 + 3]);
            *reinterpret_cast<float4*>(st + fbase + k_start + j4 * 4) = v;
        }
    } else {
        __mt_bfloat16* st = reinterpret_cast<__mt_bfloat16*>(ssm_state);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            st[fbase + k_start + j] = __float2bfloat16_rn(h[j]);
        }
    }
}
```

Do **not** reload state between accepted tokens inside the kernel: the
register-resident `h[32]` stays fp32 across `T <= qmax` tokens; only cache
checkpoint writes are bf16. This matches official Triton kernel
`fused_sigmoid_gating_delta_rule_update_kernel` (`fused_sigmoid_gating.py:102-170`)
which also keeps `b_h` fp32 in registers for all `T` tokens and stores
`b_h.to(p_ht.dtype.element_ty)` at each accepted-token checkpoint.

### 2.4 Conversion semantics

- read: `__bfloat162float` (exact widening; Triton `.to(tl.float32)`).
- write: `__float2bfloat16_rn` (round-to-nearest-even; Triton default
  `fp_downcast_rounding="rtne"`, torch `.to(torch.bfloat16)`).
- bias/gate/A_log/dt_bias/norm/activation/conv handling unchanged.

### 2.5 Launch ABI / validation

In both `gdn_fused_decode_mtp_launch` and
`gdn_fused_decode_mtp_post_conv_launch`:

- add `int st_fp32` after `int64_t st_head_stride` (before `output_gate`),
  matching Python wrapper order below;
- validation:
  ```c++
  if (st_fp32) {
      if ((st_block_stride % 4) != 0 || (st_head_stride % 4) != 0) return -4;
  } else {
      if ((st_block_stride % 2) != 0 || (st_head_stride % 2) != 0) return -4;
  }
  ```
  (`%4` fp32 preserves float4 alignment; `%2` bf16 preserves 2-byte element
  alignment. For Qwen4 TP4 default layout both strides 131072/16384 satisfy all.)
- pass `ssm_state, st_fp32` into `gdn_decode_kernel<...>`.
- optionally add a capability symbol for runtime detection:
  ```c++
  extern "C" int gdn_state_bf16_supported(void) { return 1; }
  ```

### 2.6 Python wrapper (`fast_gdn.py`)

- ctypes signature: insert `_I32` after the two state-stride `_I64`s in both
  argtypes lists (prefix item 16 in `_prefix` ordering: currently
  `_P, _I64, _P, ...`; add `_I32` after `st_head_stride` `_I64`).
- `_check_inputs`: replace `if state.dtype != torch.float32: raise ...` with:
  ```python
  if state.dtype not in (torch.float32, torch.bfloat16):
      raise ValueError("ssm state must be float32 or bfloat16")
  if state.stride(-1) != 1 or state.stride(-2) != 128:
      raise ValueError("ssm state must be contiguous [.., 128, 128]")
  ```
- `_fill_common_args`: after `ctypes.c_int64(state.stride(1))`, append
  `ctypes.c_int(1 if state.dtype == torch.float32 else 0)`.
- fallback in integration hook: before calling fused GDN, check
  `state.dtype in (torch.float32, torch.bfloat16)` and, if available,
  `hasattr(lib, "gdn_state_bf16_supported")` / `gdn_state_bf16_supported() == 1`
  for bf16. If unsupported/mismatch, fall back to vLLM's Triton GDN path
  (`QwenGatedDeltaNetAttention` default) rather than casting the full state pool
  to fp32 (a full-pool cast would double memory and add bandwidth).

## 3. Accuracy expectations (single-layer GPU3 test, random trained-like params)

From `test_gdn_bf16_state_gpu3.py` (T_prefill=512, 64 decode steps, HK=4,
HV=8, K=V=128):
- prefill output/final-state diff only from bf16 initial-state read:
  output max_abs=2.44e-4, rmse=2.6e-6, cosine=0.99999993.
- decode fp32-cache vs bf16-cache output RMSE relative ~0.26%-0.60%
  (mean 0.49%), cosine >= 0.999986; state cosine 0.999988, max_abs ~7.5e-3
  on state rms ~0.11.
- memory: per-layer page 532 KiB fp32 -> 276 KiB bf16 (48.1% saving);
  30 linear layers x ~5 state blocks/request: 81.7 MB -> 42.4 MB per request;
  64 concurrent: 5.23 GB/card -> 2.71 GB/card (2.52 GB/card saved).
