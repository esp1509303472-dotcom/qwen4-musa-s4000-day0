# Track G final report — GDN BF16 state, MoE all-reduce, fast tokenizer, Triton MoE JSON

Host: remote MUSA S4000 container; installed vLLM
`0.32.1.dev77+g56e3396cea` (`/usr/local/lib/python3.10/dist-packages/vllm`).
Live service was never modified or restarted: PID 59402 on `:8000` (TP4,
MTP=2, prefix caching enabled, `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`,
`QWEN4_DISABLE_MP22_FUSED_MOE` not set, so `use_mp22_fused_moe=True`).
All new files live under:
`/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/`.

## Priority summary

| # | Item | Verdict / expected gain | Risk / recommendation |
|---|------|--------------------------|-----------------------|
| 1 | GDN state BF16 (`mamba_ssm_dtype`) | **Supported end-to-end natively.** Recurrent cache halves: per-layer page 532 KiB -> 276 KiB (48.1%); 30 layers x ~5 blocks/req 81.7 MB -> 42.4 MB/req; 64 concurrent 5.23 GB -> 2.71 GB/card (**-2.52 GB/card**). State read/write traffic of touched blocks halves (potential ~half of GDN state bandwidth floor, ~10 ms/step at 64 concurrent if state-bound). GPU3 single-layer test: 64-step decode output rel RMSE mean 0.49%, cosine >= 0.999986; state cosine 0.999988. | Quality risk moderate for long context/quality-sensitive workloads and MTP acceptance; validate 2048/32K quality before production. Prefer native `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'` (or `--mamba-ssm-cache-dtype bfloat16`); env hook fallback ready. |
| 2 | Fast tokenizer | Slow tokenizer warning/`SlowIncrementalDetokenizer` fixed by env hook; **45.6x incremental detokenization speedup** (42.58 ms -> 0.93 ms for 875 tokens; 48.7 -> 1.1 us/token), 100% identity on eval suite (256/384/512/1024/32768) and edge-safe hybrid default. Prompt render time unchanged (9.0 -> 9.2 ms at 32K; avoiding fast Jinja path which is 90 ms at 32K). | Low risk; hybrid default delegates `apply_chat_template` to official tokenizer so bit-exact for control-token data. Startup adds ~1.4 s slow-tokenizer preload + fast load; test with server integration. |
| 3 | Shared+routed MoE all-reduce | **Already one all-reduce/layer (40/step); no double AR; merge patch is a documented no-op (0 saving).** | No change recommended. `sigmoid(shared_expert_gate)*shared_out` is already fused inside `Qwen2MoeMLP`. |
| 4 | Triton MoE fallback JSON | `E=256,N=128,device_name=MTT_S4000.json` created (18 batch entries, `BLOCK_SIZE_M=16`, `num_warps=4<=8`, `BLOCK_N=32`, `BLOCK_K=64`, `GROUP=1`, `num_stages=3`), validated through native `VLLM_TUNED_CONFIG_FOLDER` and plugin hook. | Only affects Triton fallback (`QWEN4_DISABLE_MP22_FUSED_MOE=1` or S4000_ops absent); **do not enable by default** until A/B shows Triton > S4000_ops; untuned heuristic config. |

---

# Task 1 — GDN state BF16 bandwidth reduction

## 1.1 Source-verified support chain

### Config parsing / CLI / hook wiring

- Installed `CacheConfig` exposes `mamba_ssm_cache_dtype: MambaDType = "auto"`:
  `/usr/local/lib/python3.10/dist-packages/vllm/config/cache.py:185-188`,
  with `MambaDType = Literal["auto","float32","float16","bfloat16"]`
  (`cache.py:62`).
- CLI flag is wired directly:
  `--mamba-ssm-cache-dtype` at `engine/arg_utils.py:1395-1396`, field at
  `arg_utils.py:797`, kwargs at `arg_utils.py:2280`.
- HF model config key `mamba_ssm_dtype` is copied into
  `cache_config.mamba_ssm_cache_dtype` by
  `Qwen3_5ForConditionalGenerationConfig.verify_and_update_config`:
  `model_executor/models/config.py:853-877` (`if cache_config.mamba_ssm_cache_dtype == "auto": cache_config.mamba_ssm_cache_dtype = mamba_ssm_dtype`).
- Qwen4 uses that verifier:
  `Qwen4ExpForConditionalGenerationConfig(Qwen3_5ForConditionalGenerationConfig)`
  at `models/config.py:929-936` calls
  `Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)`;
  registered in `MODELS_CONFIG_MAP` at `models/config.py:1128-1130`
  (`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP`),
  and plugin registers public aliases `Qwen4MoeForConditionalGeneration` etc. in
  `qwen4_moe_plugin_impl/__init__.py:625-637`.
  Verifier is invoked from `VllmConfig.try_verify_and_update_config()`
  (`config/vllm.py:2629-2661`, called at `config/vllm.py:1443`).
- `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'` is
  supported: dict overrides are separated in `config/model.py:605-619`,
  applied via `_apply_dict_overrides` / `_update_nested`
  (`config/model.py:544-559`, `516-542`), recursing into `hf_config.text_config`
  (a `PreTrainedConfig`), and assigned to `hf_text_config`
  (`config/model.py:680-682`). Flat `hf_overrides_kw` is applied in
  `transformers_utils/config.py:927-932`.
- Note the shipped model config at
  `/workspace/models/Qwen4-35B-A3B/config.json` has
  `text_config.mamba_ssm_dtype = "float32"`; do not edit the model dir.

### Dtype resolution and cache allocation

- GDN state dtype is `(conv_state_dtype, recurrent_state_dtype)` from
  `MambaStateDtypeCalculator.gated_delta_net_state_dtype`:
  `model_executor/layers/mamba/mamba_utils.py:121-130` and `_mamba_state_dtype`
  at `mamba_utils.py:98-110`:
  - `conv_state_dtype = get_kv_cache_torch_dtype("auto", model_dtype)` = bf16;
  - when `mamba_ssm_cache_dtype == "auto"`, temporal dtype inherits conv dtype;
    when explicit, `STR_DTYPE_TO_TORCH_DTYPE[mamba_ssm_cache_dtype]`.
- `GatedDeltaNetAttention.get_state_dtype()` passes the two cache fields
  (`model_executor/layers/mamba/gdn/base.py:53-57`).
- Qwen4 exposes both model-level specs:
  - `get_gdn_mamba_state_dtype_from_config` and shape:
    `models/qwen4_exp/nvidia/model.py:830-860`;
  - `MambaSpec(shapes=(conv, recurrent), dtypes=get_gdn_mamba_state_dtype_from_config(...), block_size=-1)`
    at `model.py:898-919`, plus separate PLE short-conv spec.
- State shapes (`model_executor/layers/mamba/mamba_utils.py:280-301`):
  - conv: `(conv_dim / tp, conv_kernel-1 + num_spec)` = `(2048, 5)` for
    conv_kernel=4, num_spec=2 (SD layout default; bf16 = 20 KiB);
  - recurrent: `(linear_num_value_heads/tp, head_v_dim, head_k_dim)`
    = `(8, 128, 128)` (131072 elements) = 512 KiB fp32 / 256 KiB bf16.
- `MambaSpec` dtypes/page size: `v1/kv_cache_interface.py:1036-1071`;
  align-mode per-request blocks `2 + num_speculative_blocks +
  num_prefill_checkpoint_blocks` (`kv_cache_interface.py:1077-1083`);
  in live config this is ~5 blocks/request, 30 GDN layers (40 total layers,
  `full_attention_interval=4`), giving exact footprint below.

### Kernels: BF16 cache read/write with FP32 recurrence

- Decode (non-spec + spec/MTP):
  `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py`:
  - initial state loaded `.to(tl.float32)` into `b_h` fp32 (lines 102-120);
  - recurrence updates `b_h` in fp32 (lines 143-153);
  - store converts `b_h.to(p_ht.dtype.element_ty)` (lines 154-170), so
    `ssm_state.dtype = bfloat16` stores BF16 with RTNE while recurrence stays
    FP32 in registers. Supports `IS_SPEC_DECODING` (`num_accepted_tokens`) and
    `ssm_state_indices` (continues-batching block-table states).
- Packed recurrent decode (if `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1`):
  `fused_recurrent.py:299-340` loads `h0` `.to(tl.float32)` and stores
  `b_h.to(p_ht.dtype.element_ty)`; same support.
- Prefill chunk path (MUSA active backend = Triton/FLA; live log line 137:
  `Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128)`):
  - `chunk_delta_h.py:123-138` loads `h0` `.to(tl.float32)`;
  - `chunk_delta_h.py:312-315` allocates intermediate `h` in activation dtype
    and `final_state` in `torch.float32`; stores final state with
    `b_h.to(p_ht.dtype.element_ty)` (`chunk_delta_h.py:262-277`);
  - `qwen_gdn_linear_attn.py:1627` casts prefill final state
    `ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)`.
  - `qwen_gdn_linear_attn.py:1183-1219` prefill warmup allocates dummy state
    using `self.get_state_dtype()`, so it follows BF16 too.
- `FUSED_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16)` at
  `qwen_gdn_linear_attn.py:97`; MUSA live log line 138 says
  `torch.ops._C.fused_gdn_decode_post_conv_mtp is not built`, fallback to
  Triton spec decode path, which supports BF16 directly.
- Conv state path unchanged (conv state stays BF16; activations BF16).

### Prefix caching / MTP compatibility

- Prefix caching enables Mamba `align` mode by default:
  `MambaModelConfig.verify_and_update_config` (`models/config.py:672-710`),
  live log line 29: `Mamba cache mode is set to 'align'`.
- No dtype restriction found for prefix caching or MTP; grep over
  `v1/`, `config/`, `models/config.py` found no float32 assertions/warnings.
- State copy kernels explicitly handle 2-byte and 4-byte elements:
  `v1/worker/mamba_utils.py:285-296` (`if state_elem_size == 2: ... elif == 4:`),
  and state metadata uses `state.stride(0) * state.element_size()` and
  `copy_spec.num_elements * state.element_size()` (`mamba_utils.py:1012-1023`,
  `1050-1078`, `1381`). BF16 prefix-cache checkpoints work unchanged.
- MTP state indexing includes `num_spec` in conv shape (`conv_kernel-1+num_spec`)
  and `MambaSpec.max_memory_usage_bytes` includes `num_speculative_blocks`;
  spec decode path uses the same `ssm_state` tensor and the BF16-capable
  `fused_sigmoid_gating_delta_rule_update` kernel. MTP draft layer itself is
  full-attention (`mtp.layer_types=["full_attention"]`), target GDN layers use
  BF16 cache.

## 1.2 Native override recommendation

Preferred (no warning, keeps HF config as source of truth):

```bash
# Add to the live vLLM serve args (do not restart from this workspace)
--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'
```

Equivalent explicit cache flag (accepted, but because model config says
float32, the Qwen3.5 verifier logs one warning `Qwen3.5 model specifies
mamba_ssm_dtype='float32' ... Using the user-specified value`):

```bash
--mamba-ssm-cache-dtype bfloat16
```

Do not pass both (both end at bfloat16; harmless but no need). Leave
`--hf-overrides` JSON valid; nested dict is applied through
`ModelConfig._apply_dict_overrides`.

### Safe env-switchable fallback hook (if overrides are ignored)

Module: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/patch_gdn_state_bf16.py`

Integration in `qwen4_moe_plugin_impl/__init__.py` `register()` (after existing
patches; integration to integrate):

```python
if os.environ.get("QWEN4_GDN_STATE_BF16") == "1":
    try:
        from patch_gdn_state_bf16 import install as _install_gdn_bf16
        _install_gdn_bf16()
    except Exception:
        logger.exception("qwen4_moe_plugin: failed to install GDN BF16-state hook")
```

When `QWEN4_GDN_STATE_BF16=1`:
- wraps `Qwen4ExpForConditionalGenerationConfig.verify_and_update_config` to
  force `cache_config.mamba_ssm_cache_dtype="bfloat16"` after the native hook;
- wraps `MambaStateDtypeCalculator.gated_delta_net_state_dtype` to return
  `(original_conv_dtype, torch.bfloat16)` (conv dtype preserved);
- logs a warning; no change to weights/kernels/activations.
- Default off (`unset`/`0` verified no-op). Unit test on CPU verified:
  `(bf16, float32)` default -> `(bf16, bf16)` with hook;
  fake `vllm_config.cache_config.mamba_ssm_cache_dtype` forced from
  `'float32'` to `'bfloat16'`.

## 1.3 Accuracy / memory validation (GPU3 single layer)

Script: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/test_gdn_bf16_state_gpu3.py`
Log: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/gdn_bf16_state_gpu3.log`
Run bound to GPU3 only (`MUSA_VISIBLE_DEVICES=3 MTHREADS_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3`), random trained-like params, Qwen4 TP4 local GDN shape
`HK=4, HV=8, K=V=128`, prefill T=512, 64 decode steps.

Key results:
- Prefill output (bf16 initial-state read vs fp32): max_abs 2.44e-4, RMSE
  2.60e-6, cosine 0.99999993 (reference RMS 0.00986).
- Decode fp32 cache vs bf16 cache after 64 steps:
  - output rel RMSE min 0.00258, mean 0.00487, max 0.00602; cosine 0.999986;
  - state cosine 0.9999885, max_abs 7.51e-3 on state RMS 0.108.
  - error saturates rather than diverging in this test (no drift growth after
    step ~15).
- Memory:
  - per-layer page fp32 532.00 KiB (conv 20 + recurrent 512) -> bf16 276.00 KiB
    (recurrent 256); saving 48.1%;
  - 30 layers x 5 blocks/req: 81.72 MB/req fp32 -> 42.39 MB/req bf16,
    saving 39.32 MB/req;
  - 64 concurrent: 5.230 GB/card -> 2.713 GB/card, saving **2.517 GB/card**.
  - (Matches task baseline ~86 MB/req / 5.5 GB/card; exact block count can vary
    with `num_prefill_checkpoint_blocks`.)
- Note: test process peak `torch.cuda.max_memory_allocated` reported 280.8 MB
  (includes Triton/autotune allocations); state tensors themselves are ~1 MB.

### Long-context (2048/32K) smoke quality risk

Forward path is dtype-correct and prefix-cache/MTP compatible, but BF16 state
quantizes the recurrent state at every boundary (each decode step / each
accepted-token checkpoint). The single-layer test shows ~0.5% output RMSE after
64 steps; over 2K/32K tokens, accumulated state quantization can alter long
reasoning/retrieval fidelity and MTP draft acceptance. The current eval suite
tests determinism/latency/throughput but does **not** measure task quality.
Before enabling on production:
1. A/B the same 2048-token and 32K-token prompts (greedy temp=0 and sampled)
   with fp32 vs bf16 state, compare outputs/logprobs and any downstream
   quality eval; verify MTP acceptance rate does not regress.
2. If regression appears, revert via omitting flags / setting
   `QWEN4_GDN_STATE_BF16=0` (default fp32) rather than changing weights.

## 1.4 fused GDN `libqwen4_fast_gdn.so` BF16-state adapter

Spec: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/gdn_bf16_state_adapter_spec.md`
Patch: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/track_c_fast_gdn_bf16_state.patch`
(patch dry-run/applied cleanly to temp copies of `fused_gdn_decode.cu` and
`fast_gdn.py`; fused GDN files were not modified).

Contract summary:
- `ssm_state`: contiguous 4-D `[num_blocks, HV_local=8, V=128, K=128]`,
  element strides `st_block_stride=131072`, `st_head_stride=16384`,
  `row_stride=128`; element size 4 (fp32) or 2 (bf16),
  `ssm_state.dtype` chooses path.
- `state_indices`: int32 `[B, qmax=3]`, row stride `si_row_stride`; 0 invalid;
  conv state remains bf16 `[blocks, state_len=5, 2048]`.
- Kernel changes: pass `st_fp32` flag through launch ABI; load initial state
  with `float4` for fp32 or `__bfloat162float` for bf16 into register `float
  h[32]`; keep all recurrence math FP32 in registers/SMEM; store each
  accepted-token checkpoint with `float4` or `__float2bfloat16_rn` (RTNE,
  matching Triton/torch cast). Do not reload between accepted tokens.
- Python wrapper: accept `state.dtype in (fp32, bf16)`, pass `st_fp32` flag
  after state strides, validate stride alignment (`%4` fp32, `%2` bf16), expose
  `gdn_state_bf16_supported() -> 1` for capability check.
- Fallback: if state dtype unsupported or lib capability missing, fall back to
  vLLM Triton GDN path; do not full-pool cast to fp32 (double memory/bandwidth).
  Apply patch from repo root: `patch -p1 < track_g.../track_c_fast_gdn_bf16_state.patch`.

---

# Task 2 — Shared + routed MoE all_reduce audit

Full proof: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/moe_allreduce_audit.md`.

**Verdict: already exactly 1 TP all-reduce per MoE layer (40/step), not 2/layer
(80/step). No runtime merge patch is required; `patch_moe_allreduce.py` is a
no-op audit guard. Saving from hypothetical merge = 0.**

Live facts (read-only):
- PID 59402 cmdline: TP=4, DP=1, no EP, no `--enable-hc-sp`,
  `--disable-custom-all-reduce`.
- `/proc/59402/environ`: `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`.
- `use_sequence_parallel_moe` requires EP + DP>1 (`config/parallel.py:766-783`)
  -> false; `is_hc_sequence_parallel_enabled` requires `enable_hc_sp` or
  seq-parallel MoE (`models/qwen4_exp/nvidia/model.py:108-113`) -> false.

Source chain:
1. `Qwen4ExpDecoderLayer` builds `Qwen4ExpSparseMoeBlock(...,
   reduce_results=not use_hc_sequence_parallel)` -> True
   (`models/qwen4_exp/nvidia/model.py:277-281`).
2. `Qwen4ExpSparseMoeBlock` (`model.py:190-207`) inherits
   `Qwen3NextSparseMoeBlock`; `replicate_shared_expert` false (ROCm AITER FSE
   unavailable `fused_moe/utils.py:56-128`; Quark MX group_size None ->
   `_should_replicate_misaligned_shared_expert` false `models/qwen3_next.py:99-128`).
3. `Qwen3NextSparseMoeBlock` (`models/qwen3_next.py:205-245`) builds shared
   `Qwen3NextMLP = Qwen2MoeMLP` with `reduce_results=False` and
   `expert_gate=self.shared_expert_gate`, then passes it as
   `FusedMoEFactory(shared_experts=self.shared_expert, reduce_results=True,
   fuse_shared_experts=False, n_shared_experts=None, shared_expert_gate=None)`.
4. `Qwen2MoeMLP` (`models/qwen2_moe.py:76-123`): down_proj is
   `RowParallelLinear(reduce_results=False)` -> no AR in shared expert; gate
   multiply `F.sigmoid(self.expert_gate(x)[0]) * out` is already fused (lines
   120-121).
5. `RowParallelLinear.forward` (`layers/linear.py:1762-1788`) ARs only if
   `self.reduce_results and self.tp_size > 1`; shared down_proj has False.
6. `FusedMoEFactory` (`layers/fused_moe/layer.py:88-441`): `skip_final_all_reduce
   = not reduce_results ...` -> False; passes shared module to `MoERunner`
   (lines 421-439).
7. `Qwen3NextSparseMoeBlock.forward` (`qwen3_next.py:247-277`): shared replicated
   branch skipped; calls `self.experts(...)` once.
8. `MoERunner._apply_quant_method` (`runner/moe_runner.py:598-651`) runs shared
   MLP once with `NO_OVERLAP` (with `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`,
   `SharedExperts._stream=None`, `runner/shared_experts.py:64-66,101-121`).
   MUSA unquantized backend = TRITON (`oracle/unquantized.py:89-90`); returns
   `(shared_output, fused_out)`.
9. MUSA TP4/DP1/EP1 uses `make_moe_prepare_and_finalize_no_dp_ep`
   (`all2all_utils.py:182-223`); its `output_is_reduced()` returns False
   (`prepare_finalize/no_dp_ep.py:59-60`, 122-123), so
   `_fused_output_is_reduced=False` (`moe_runner.py:422-427`).
   S4000_ops `fused_moe` is a per-projection GEMM writing `C` in place
   (`/usr/local/lib/python3.10/dist-packages/S4000_ops/__init__.py:65-99`) with
   no TP collective.
10. `MoERunner.forward` (`moe_runner.py:688-797`): shared not separately
    reduced (`_maybe_reduce_shared_expert_output`, lines 429-451 no-op);
    `result = shared_output + fused_output` (lines 788-791); one
    `tensor_model_parallel_all_reduce(states)` in `_maybe_reduce_final_output`
    (lines 483-517).

Only if a future backend reports `moe_kernel.output_is_reduced()==True` would
shared take a separate AR (2 collectives) — not current MUSA path. If
`enable_hc_sp`/seq-parallel MoE is enabled, MoE skips final AR and decoder uses
`sp_reduce_scatter` (`model.py:354-372`); still not double.

No-op module integration (only logs invariant if env set; no numerical change):

```python
if os.environ.get("QWEN4_MOE_AR_AUDIT") == "1":
    from patch_moe_allreduce import install as _install_moe_ar_audit
    _install_moe_ar_audit()
```

---

# Task 3 — Slow tokenizer fix (Rust fast tokenizer)

## 3.1 Root cause

- Warning source: `vllm/tokenizers/registry.py:273-277` checks
  `if not tokenizer.is_fast`.
- `CachedHfTokenizer.from_pretrained` (`vllm/tokenizers/hf.py:169-224`) calls
  `AutoTokenizer.from_pretrained(root, trust_remote_code=True)`.
- Root `/workspace/models/Qwen4-35B-A3B/tokenizer_config.json` has
  `tokenizer_class="Qwen4Tokenizer"`, `auto_map.AutoTokenizer =
  tokenization_qwen4.Qwen4Tokenizer`; root has no `tokenizer.json`. It is a
  `PreTrainedTokenizer` (slow, tiktoken encode/decode), `is_fast=False`.
- `tokenizer-compat/` contains `tokenizer.json`, `vocab.json`, `merges.txt`,
  `tokenizer_config.json` (`tokenizer_class="TokenizersBackend"`), and
  `chat_template.jinja`; loading `subfolder="tokenizer-compat"` yields a Rust
  `TokenizersBackend` (`is_fast=True`).
- Slow detokenizer: `vllm/v1/engine/detokenizer.py:26-28,61-66` uses
  `FastIncrementalDetokenizer` only for `isinstance(tokenizer, TokenizersBackend)`;
  otherwise `SlowIncrementalDetokenizer` calls `detokenize_incrementally`
  (`tokenizers/detokenizer_utils.py:176-277`) per token, Python string ops per
  token. Live warnings at `APIServer` line 21 and `EngineCore` line 298.

## 3.2 Hook implementation

Module: `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/patch_fast_tokenizer.py`
Test/results:
`/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/test_tokenizer_identity.py`,
`tokenizer_identity.log`, `tokenizer_identity_results.json`.

Design:
- Env-switchable: `QWEN4_FAST_TOKENIZER=1` enables; default off.
  `QWEN4_FAST_TOKENIZER_MODE=hybrid|fast` (default **hybrid**).
- Patches only `vllm.tokenizers.hf.CachedHfTokenizer.from_pretrained`
  (not `transformers.AutoTokenizer`), so the eval script loading AutoTokenizer
  directly remains on the official tokenizer.
- For a Qwen4 root (tokenizer_config tokenizer_class Qwen4Tokenizer/auto_map
  tokenization_qwen4 + `tokenizer-compat/tokenizer.json`), loads the Rust
  `TokenizersBackend` from `tokenizer-compat` and wraps it in a subclass:
  - adds 243 missing reserved vocab slots in memory
    (`<|reserved_token_248077|>`..`<|reserved_token_248319|>`, non-special) so
    `len=248320`, `vocab_size=248320`, decode/encode of every valid id match
    the official tokenizer;
  - adds `get_added_tokens_decoder()` and `added_token_ids` property (33 known
    added tokens, matching official) for vLLM `FastIncrementalDetokenizer`
    compatibility when `skip_special_tokens=False`;
  - defaults `apply_chat_template` to delegation to the official slow
    tokenizer's Python segment encoder (lazily/eagerly cached per root;
    eager preload for hybrid to avoid first-request latency), stripping the
    ignored `chat_template` kwarg. This guarantees bit-exact chat template
    tokenization for **all** inputs (including control delimiters in user data)
    and is actually faster than the fast tokenizer's Jinja path at 32K;
  - optional mode `fast`: uses Rust/Jinja `apply_chat_template` for safe text
    prompts (no added/reserved special strings, no non-text/media), falling
    back to slow encoder otherwise (guard);
  - falls back to original `CachedHfTokenizer.from_pretrained` on any error,
    and on `tokenizer_mode=="hf"` vLLM sets `name_or_path` as before.

Integration in plugin `register()`:

```python
if os.environ.get("QWEN4_FAST_TOKENIZER") == "1":
    try:
        from patch_fast_tokenizer import install as _install_fast_tokenizer
        _install_fast_tokenizer()
    except Exception:
        logger.exception("qwen4_moe_plugin: failed to install fast tokenizer hook")
```

Recommended launch env: `QWEN4_FAST_TOKENIZER=1` (hybrid default); do not set
`fast` mode unless A/B confirms no special-token prompts.

## 3.3 Identity + speed results (CPU, eval suite)

- Interface parity with official slow tokenizer:
  `len=248320`, `vocab_size=248320`, `len(get_vocab())=248320`,
  `all_special_ids` and `all_special_tokens` identical; `added_token_ids=33`.
- Eval prompt suite (`eval_qwen4.PromptBuilder`, `reasoning_effort="off"`):

| target tokens | built | target diff | slow len | hook len | raw fast-Jinja len | hook ids eq | raw fast-Jinja ids eq | hook render eq | raw fast-Jinja render eq | alignment ok |
|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|
| 256 | 256 | 0 | 256 | 256 | 256 | True | True | True | True | True |
| 384 | 384 | 0 | 384 | 384 | 384 | True | True | True | True | True |
| 512 | 512 | 0 | 512 | 512 | 512 | True | True | True | True | True |
| 1024 | 1024 | 0 | 1024 | 1024 | 1024 | True | True | True | True | True |
| 32768 | 32768 | 0 | 32768 | 32768 | 32768 | True | True | True | True | True |

- Extra prompts: smoke math/detailed, system+user, multi-turn, Unicode,
  reserved-token text — hybrid hook exact on all; fast-Jinja also exact except
  reserved token literal. Edge cases literal `<think>` and `<tool_call>`:
  hybrid hook exact (`slow==hook`), raw fast-Jinja differs (as documented
  README); `fast` mode hook falls back to slow and is exact (verified for
  `<think>` and reserved token).
- Direct encode/decode: 6 samples exact with `add_special_tokens` True/False;
  decode equal `skip_special_tokens=True/False` including reserved/special ids.
- Incremental detokenization (875 tokens, Unicode/multibyte):
  slow 42.58 ms (48.7 us/token) vs fast DecodeStream 0.93 ms (1.1 us/token),
  **45.6x speedup**, concatenated text 100% identical (3815 chars).
- Prompt path speed:
  - hybrid apply_chat_template equals slow within noise: 0.49 vs 0.49 ms (256),
    0.57 vs 0.55 ms (512), 0.70 vs 0.69 ms (1024), 9.22 vs 9.01 ms (32768);
  - raw fast-Jinja apply_chat_template is slower: 0.83 ms (256), 2.66 ms
    (1024), **90.39 ms (32768)** (Tokenizers regex slower than tiktoken);
  - raw encode (add_special_tokens=False): slow HF path 0.86/1.84/3.68/118.91
    ms vs fast Rust 0.51/1.07/2.31/99.32 ms (256/512/1024/32768);
    hybrid layer keeps tiktoken segment apply path for fast chat rendering.
- Core eval script remains unaffected: only vLLM `CachedHfTokenizer` patched;
  integration should ensure env switch is only used for server processes if
  desired (or leave on; eval uses transformers AutoTokenizer directly).

Residual risks: structured-output xgrammar hook `Qwen4Tokenizer.init_xgrammar`
is absent on fast tokenizer (not exercised by eval; xgrammar will use generic
fast-tokenizer integration); added reserved tokens are non-special (intentional
to match slow skip behavior); startup loads compat fast + root slow (~1.4 s
each) in processes that call `from_pretrained`. Because hybrid keeps
`apply_chat_template` exact and detok identity tested, risk is low. Expected
gain: removes slow warning and ~46x detokenization CPU overhead; throughput
gain only visible if API/EngineCore detokenization CPU is on critical path
(measure A/B throughput/ttft; prompt render latency unchanged).

---

# Task 4 — Triton MoE JSON fallback config (`E=256,N=128,MTT_S4000`)

Files:
- `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/moe_configs/E=256,N=128,device_name=MTT_S4000.json`
- `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/patch_moe_triton_json.py`
- `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/validate_moe_json.py`
- log: `moe_json_validation.log`

Loader facts (installed vLLM):
- `get_config_file_name(E,N,dtype,block_shape)` at
  `model_executor/layers/fused_moe/fused_moe.py:1103-1114` builds
  `E={E},N={N},device_name={device_name}[,dtype=...].json`.
- `get_device_name_as_file_name()` (`utils/platform_utils.py:69-74`) replaces
  spaces/slashes with `_`; MUSA `get_device_name` returns `torch.cuda.get_device_name`
  = `"MTT S4000"` -> `MTT_S4000`.
- For unquantized bf16, `FusedMoEQuantConfig.config_name()` returns None
  (`fused_moe/config.py:42-71,435-447`) -> no `dtype=` suffix. Exact filename:
  `E=256,N=128,device_name=MTT_S4000.json` (E=256 experts, N=512/4=128
  intermediate per TP4; matches model config).
- `get_moe_configs` (`fused_moe.py:1118-1178`) checks user folder first:
  `envs.VLLM_TUNED_CONFIG_FOLDER` (envs.py:281,1991), then
  `<vllm>/.../fused_moe/configs/`; picks nearest batch-size key
  (`try_get_optimal_moe_config`, `fused_moe.py:1429-1458`).
- On live MUSA, `use_mp22_fused_moe=True`; `triton_moe.py:329-333` overwrites
  BLOCK_SIZE_M/N/K/GROUP to 32/32/64/1 for `num_tokens>=32` before calling
  S4000_ops, so this JSON does not change S4000 MUTLASS path. To make Triton
  kernel consume it, use `QWEN4_DISABLE_MP22_FUSED_MOE=1` (existing plugin
  switch) or when S4000_ops is unavailable. Do not enable by default.

Config: 18 batch grid keys `1,2,4,8,16,24,32,48,64,96,128,256,512,1024,1536,2048,3072,4096`;
all entries:
`BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=1,
num_warps=4, num_stages=3` (num_warps<=8 and BLOCK_SIZE_M=16 per constraints;
BN=32/BK=64/group=1 align with S4000 MUSA S4000_ops 32x32x64 tiling while
halving M tile; `num_warps<=8` also matches MUSA Triton runtime warning from
GPU3 test: "QY1/QY2 has 128 threads per warp, one should limit number of warps
not exceed 8"). `triton_version="3.2.0"` metadata.

Validation (`validate_moe_json.py` log):
- JSON schema/keys/types valid; all BLOCK_SIZE_M==16; max num_warps=4;
- `get_config_file_name(256,128,None)` returns exact
  `E=256,N=128,device_name=MTT_S4000.json` (with MTT S4000 device-name patch);
- native `VLLM_TUNED_CONFIG_FOLDER=<track_g>/moe_configs` loaded 18 entries,
  M=1 -> `{BLOCK_SIZE_M:16, BLOCK_SIZE_N:32, BLOCK_SIZE_K:64, GROUP_SIZE_M:1,
  num_warps:4, num_stages:3}`;
- plugin `patch_moe_triton_json.install()` loaded 18 entries as well.

Usage (preferred native env, no code):
```bash
export VLLM_TUNED_CONFIG_FOLDER=/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/moe_configs
# only for A/B Triton fallback kernel (S4000_ops remains default otherwise):
export QWEN4_DISABLE_MP22_FUSED_MOE=1
```
Plugin hook alternative integration:
```python
if os.environ.get("QWEN4_MOE_TRITON_JSON") == "1":
    from patch_moe_triton_json import install as _install_moe_json
    _install_moe_json()
```
Risk: values are heuristic/untuned on S4000; benchmark Triton fallback vs
S4000_ops before enabling. No change to live configs.

---

# File manifest / integration checklist

Under `/workspace/qwen4_moe_plugin/track_g_moe_gdn_tokenizer/`:
- `REPORT.md` (this report)
- `gdn_bf16_state_adapter_spec.md` — fused GDN BF16 state adapter spec
- `track_c_fast_gdn_bf16_state.patch` — validated unified diff for fused GDN
- `patch_gdn_state_bf16.py` — env-switchable GDN BF16 fallback hook
- `test_gdn_bf16_state_gpu3.py`, `gdn_bf16_state_gpu3.log` — GPU3 validation
- `moe_allreduce_audit.md` — full source proof
- `patch_moe_allreduce.py` — no-op audit guard (already single AR)
- `patch_fast_tokenizer.py` — Rust fast tokenizer hook (hybrid default)
- `test_tokenizer_identity.py`, `tokenizer_identity.log`,
  `tokenizer_identity_results.json` — CPU identity/speed results
- `moe_configs/E=256,N=128,device_name=MTT_S4000.json` — fallback config
- `patch_moe_triton_json.py` — JSON loader hook
- `validate_moe_json.py`, `moe_json_validation.log` — JSON/loader validation

No shared live files, model files, backups, existing `qwen4_moe_plugin_impl`
files, or `/workspace/bench` files were modified. Live vLLM PID 59402 on :8000
was not touched/restarted; GPU3 test was the only GPU use.
