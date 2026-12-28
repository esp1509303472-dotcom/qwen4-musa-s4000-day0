# Track V — CPU/static audit: Qwen4-35B-A3B TP4 QSA KV sizing, 69632 context, and FP8 KV

Scope: CPU/static only; no GPU/MUSA jobs; no edits to shared plugin/vLLM/models/bench/services.
Sources inspected in the container: `vllm` v0.32.1.dev77 installed under
`/usr/local/lib/python3.10/dist-packages/vllm/`, model checkpoints under `/workspace/models/`,
plugin guards under `/workspace/qwen4_moe_plugin/`, and existing logs under `/workspace/bench/`
and `/workspace/logs/`. Deliverables in this directory:
- `kv_audit_calculator.py` — pure-stdlib exact layout/capacity calculator (validated against step14/step15 logs)
- `log_kv_audit.txt` — calculator output
- `log_static_checks.txt` — captured line references / guard snippets
- `recommended_overrides.sh` — exact CLI/env override snippet (integration applies; not executed)

## 1. Executive findings

1. **Per-rank QSA main KV accounting (TP4, 11 QSA owners = 10 target + 1 MTP draft):**
   - Local KV heads = `max(1, 2 // 4) = 1`; `head_dim = 256`; K+V = 512 elems/token/layer.
   - **BF16:** `11 layers × 1024 B/token = 11,264 B/token/rank` (`11.0 KiB/token`).
   - **FP8-e4m3 (`--kv-cache-dtype fp8_e4m3`):** `11 × 512 B = 5,632 B/token/rank`.
   - **Compressed indexer side cache** (11 layers, 128 dims, one state per 4 tokens):
     `11 × 64 B/token = 704 B/token` BF16 (default), or `352 B/token` only if
     `--attention-config.indexer_kv_dtype fp8` is explicitly set. **`--kv-cache-dtype`
     does not change side-cache dtype.**
   - **Raw indexer-key ring** (11 layers, BF16 always): capacity 8 rows/layer/request;
     `22,528 B/request` with 1-D RoPE (`--language-model-only`, MRoPE stripped) or
     `24,640 B/request` if MRoPE positions are kept. Per-request, not per-token.
   - **Scale tensors:** `set_default_quant_scales(..., register_buffer=True)` registers 4
     scalar float32 buffers per QSA layer (`_k_scale`, `_v_scale`, `_q_scale`, `_prob_scale`)
     plus host floats `_k_scale_float/_v_scale_float` and `_k_scale_cpu/_v_scale_cpu`.
     The checkpoint has **zero** `*scale*` keys; all scales stay `1.0`. QSA forward uses
     the host floats; there is no per-head/per-token scale tensor. If a future checkpoint
     ships non-1.0 scales, `_remap_qsa_cache_scale_name` only remaps the buffers and QSA
     does not update `_k_scale_float/_v_scale_float` from them — that would need a hook.

2. **Mamba state (not affected by `--kv-cache-dtype`):**
   - BF16 (required `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'`;
     without it the HF config's `mamba_ssm_dtype: float32` doubles SSM state):
     GDN state = `2048*(4-1+2) + 8*128*128 = 141,312` elems = **282,624 B/layer/request**
     (conv 20,480 + recurrent 262,144). 30 layers = **8,478,720 B/request**.
   - PLE short-conv state = 8192×11 BF16 = **180,224 B/request**.
   - **Real state at 64 concurrent requests:** GDN-only = **0.5054 GiB** with
     `num_spec=2` (exactly **0.4907 GiB** when `num_spec=0`, matching the user's
     "~0.49 GiB"); GDN+PLE = 0.5161 GiB (spec=2) / 0.4995 GiB (spec=0).
   - **vLLM pool charge is larger** because align mode reserves `2 + num_spec = 4` blocks
     per Mamba group per request and all groups draw from the shared block pool at
     `bytes_per_block`: fixed 17 blocks/request (12 GDN + 4 PLE + 1 ring) cost
     **3.49 GiB at 64 req** in the BF16 layout (`17 × 3,446,784 × 64`), or 3.69 GiB at
     the fp8 layout (`17 × 3,649,536 × 64`). The exact capacity model accounts for this.

3. **Hybrid block sizing and group layout (BF16 vs FP8):**
   - BF16 main + BF16 Mamba: platform `_align_hybrid_block_size` raises `--block-size 32`
     to **288** tokens (`32 * cdiv(282,624, 32*1024)`), pads Mamba page 282,624→294,912 B
     (+4.35%). Group block sizes `(288, 288, 288, 288, 8, 288)`; 6 groups = 1 packed
     QSA main+compressed bucket (11+11 layers), 3 GDN groups of 10, 1 PLE, 1 raw ring.
     `bytes_per_block = 11*(294,912 + 18,432) = 3,446,784 B`.
   - FP8 main + BF16 Mamba: block raises to **576** tokens
     (`32 * cdiv(282,624, 32*512)`). **Main attention page stays 294,912 B/layer**
     (`576*512`), Mamba padding remains 4.35%; compressed page doubles from 18,432 B to
     **36,864 B** (BF16 side cache at block 576), so
     `bytes_per_block = 11*(294,912+36,864) = 3,649,536 B` (+5.88% vs BF16). Per-request
     blocks halve (121 vs 242 at L=69632), which is where the capacity gain comes from.
   - `--block-size` matters: if the user starts from `--block-size 16` instead of 32, the
     FP8 layout aligns to **560** tokens (page 286,720 B, Mamba padding 1.45%),
     `bytes_per_block=3,548,160`, bpr 142, capacity 3,914,593 tokens at util0.90/no pin
     (nearly identical but not the validated 576). Keep `--block-size 32`.
   - BPF/FP32 SSM (no override): block becomes **544** (BF16) or **1088** (FP8);
     `bytes_per_block` 6,510,592 / 6,893,568; capacity collapses (see table). Always keep
     the `mamba_ssm_dtype=bfloat16` override.

4. **FP8 support status on MUSA S4000 — code says yes, upstream native kernels do not run:**
   - Model code accepts `fp8`/`fp8_e4m3` in `Qwen4ExpQSAFlashAttentionBackend.supported_kv_cache_dtypes`
     and `Qwen4ExpQSAFlashAttentionImpl`; cache storage dtype resolves to **`torch.uint8`**
     (`STR_DTYPE_TO_TORCH_DTYPE["fp8_e4m3"] = torch.uint8`) and is `.view(torch.float8_e4m3fn)`
     at attention time. `qsa.py` validates BF16 or uint8 storage, applies per-tensor host
     scales (`softmax_scale = head_dim**-0.5 * k_scale`, `output_scale = v_scale`), and has
     an `IS_FP8` branch in `ops/qsa.py`.
   - **However** FP8 QSA KV's static/GPU probe shows the upstream Triton FP8 path fails at
     `ld.lld` on MUSA: `R_MTGPU_REL32_DWORD cannot be used against symbol
     '__mt_tt_f32_to_e4m3'; recompile with -fPIC` at `ops/qsa.py:147,156`
     (`/workspace/qwen4_moe_plugin/track_k_8bit_kv/log_test_native_qsa_fp8.txt`), and the
     same failure occurs in Triton sparse QSA (`log_test_j2_compat.txt`). `torch_musa` casts to/from
     `torch.float8_e4m3fn` are also broken. Therefore `--kv-cache-dtype fp8_e4m3` alone is
     **not runnable** with stock kernels on this build; it requires FP8 QSA KV's
     `QWEN4_QSA_KV8BIT=1` hook (`qsa_kv8bit.py`: bitwise e4m3↔fp32/bf16 codec, uint8 store via
     Triton or native `reshape_and_cache_flash`, and uint8 sparse paged attention kernel).
   - **QSA short-KV fast kernel compatibility:** `patch_qsa_shared_kv._try_fast_path` explicitly
     rejects FP8 at line 124 (`kv_cache_dtype not in ("auto","bfloat16")`) and line 215
     (`key_cache.dtype != torch.bfloat16`), so it always falls back for fp8. Its dynamic
     `page_size` guard (`page_size >= 16 and page_size % 16 == 0`, lines 225-227) **would
     accept 576** (and 560/544/288), and `qsa_shared_kv.py:433` accepts any multiple of 16;
     the warmup fallback (`_resolve_warm_page_sizes`, lines 362-380) only guesses `[544,288]`,
     so adapting QSA short-KV to FP8 needs an explicit 576 warmup and uint8/e4m3 decode with
     scale folding (QSA short-KV kernel hardcodes BF16 loads/WMMA). dynamic QSA indexer/J2 indexer kernels
     also assume BF16 caches (`qsa_idx_short_min.py:307-316`, `test_j2_compat.py`); side
     caches should stay BF16. HC/QSA QSA epilogue writes BF16 KV and must be unset.

5. **Exact capacity at 4×48 GB, util 0.90, W4A16 weights 16.33 GiB, BF16 Mamba state:**
   - Calibrated non-KV memory from step14 log with weights 16.33 GiB + 0.39 GiB peak
     activation: `non_kv_min = 17,961,321,185 B = 16.7278 GiB` (includes ~0.008 GiB block
     flooring; step15 min-rank consumed 16.35/16.37 GiB gave 6418 blocks / 1,643,008 tokens
     / 40.11x; calculator reproduces both logs exactly).
   - Available KV pool at util 0.90: **26.38 GiB** without PLE pin, **35.92 GiB** with
     `QWEN4_PLE_PINNED=1` (removes 9.5370 GiB/card PLE UVA device snapshot).
   - Target `64 × 69,632 = 4,456,448 tokens` (also `64 × (65536+1536) = 4,292,608`):

     | Scenario (L=69632 unless noted) | block | bytes/block | bpr | blocks | max conc | tokens | meets 64x? |
     |---|---:|---:|---:|---:|---:|---:|:---:|
     | BF16 main+side, util0.90, no pin | 288 | 3,446,784 | 259 | 8,218 | 31.73x | 2,209,404 | NO |
     | BF16 main+side, util0.90, PLE_PINNED | 288 | 3,446,784 | 259 | 11,189 | 43.20x | 3,008,156 | NO (needs util 1.261) |
     | FP8 main + BF16 side, util0.90, no pin | 576 | 3,649,536 | 138 | 7,762 | 56.25x | 3,916,547 | NO (-539,901) |
     | **FP8 main + BF16 side, util0.90, PLE_PINNED** | 576 | 3,649,536 | 138 | 10,567 | **76.57x** | **5,331,893** | **YES** (min util 0.7768) |
     | FP8 main + FP8 side, util0.90, no pin | 576 | 3,446,784 | 138 | 8,218 | 59.55x | 4,146,636 | NO |
     | FP8 main + FP8 side, util0.90, PLE_PINNED | 576 | 3,446,784 | 138 | 11,189 | 81.08x | 5,645,742 | YES (not recommended: MUSA side fp8 fails) |
     | FP8 main + BF16 side, util0.92, no pin | 576 | 3,649,536 | 138 | 8,043 | 58.28x | 4,058,334 | NO |
     | FP8 main + BF16 side, util0.90, no pin, L=65536 | 576 | 3,649,536 | 131 | 7,762 | 59.25x | 3,883,133 | NO |
     | FP8 main + BF16 side, util0.90, PLE_PINNED, L=65536 | 576 | 3,649,536 | 131 | 10,567 | 80.66x | 5,286,403 | YES |
     | FP8 main + BF16 side, util0.80, PLE_PINNED, L=69632 | 576 | 3,649,536 | 138 | 9,158 | 66.36x | 4,620,940 | YES |
     | BF16 + FP32 SSM (no override), util0.90, no pin | 544 | 6,510,592 | 145 | 4,351 | 30.01x | 2,089,440 | NO |
     | FP8 main + BF16 side, `--block-size 16`, util0.90, no pin | 560 | 3,548,160 | 142 | 7,983 | 56.22x | 3,914,593 | NO |

   - **Bottom line:** with `--kv-cache-dtype fp8_e4m3` + BF16 side caches alone at util0.90,
     capacity is 3.92M tokens / 56.25x — **below** the ~4.5M / 64x target (needs util
     0.976, impractical). Adding `QWEN4_PLE_PINNED=1` unlocks 5.33M / 76.57x and meets the
     target with margin. BF16 main KV falls far short at every feasible utilization
     (2.21M no pin, 3.01M with pin; needs >100% utilization to reach 64×69632).
   - **PLE_PINNED vs util:** PLE pin buys 9.54 GiB (~36% more KV pool); raising util from
     0.90 to 0.92 buys only ~0.96 GiB and remains short. Caveat: TP4 `pinned=True` has not
     yet appeared in TP4 logs (TP1 pinned log exists), so verify coherent pinned-host lookup
     on TP4 before relying on the 9.54 GiB saving.

6. **`--max-model-len 69632` impact and places requiring ≥69632:**
   - `qsa.py:455-460` builds RoPE with `max_position=config.max_position_embeddings`
     (`1,048,576`), not `max_model_len`; cos/sin cache is already 1M-long and shared across
     QSA layers via `_ROPE_DICT`. No change needed for 69632 (shape `[1,048,576, 64]`,
     BF16 ≈128 MiB shared if `cos_sin_cache` dtype BF16). `_strip_qwen4_exp_mrope` removes
     MRoPE for `--language-model-only`, so target QSA/indexer use 1-D positions; MTP draft
     inherits target max len (`speculative.py:1670` overrides draft 1M→69632).
   - Block tables: `v1/worker/gpu/model_runner.py:620-650` sizes each group's
     `max_num_blocks_per_req` from `max_model_len`, then aligns with
     `get_block_table_width` (`token_alignment=128` for attention, none for Mamba/ring).
     Widths at L=69632: fp8 QSA group `ceil(69632/576)=121`; Mamba align groups
     `ceil(69632/576)+2=123`; raw ring 1. Block-table buffers are
     `[max_num_reqs, width] int32` per group (`v1/worker/gpu/block_table.py:54-58`), tiny
     (<1 MiB). No hardcoded 40960 in production code; occurrences are only tests/profiling
     helpers (`track_b_fast_qsa/profile_indexer.py`, `layout_harness.py`, etc.).
   - Metadata buffers: `QSAMetadataBuilder` (`common/qsa_cache.py:631-656`) sizes
     token arrays by `scheduler_config.max_num_batched_tokens` (4096), not `max_model_len`;
     `QSAForwardMetadata.max_seq_len` carries the live bound. `topk_indices_buffer`
     (`qsa.py:541-555`) is `[max_tokens, packed_output_width=2052] int32` per QSA layer =
     33.6 MB/layer, ~369 MB/rank at 4096; doubling to 8192 costs +~369 MB/rank and reduces
     KV budget. `k_work_metadata` = `(max_tokens+3*max_requests)//4` rows — tiny.
   - Prefill chunking / indexer workspace: chunked prefill enabled automatically;
     `max_num_batched_tokens=4096` splits a 69632 prompt into 17 chunks.
     `qsa_select_paged_prefill` (`ops/qsa_indexer.py:817-927`) sets
     `logits_width = round_up64(cdiv(max_seq_len,4)) = 17,408` at 69632, and chunks rows by
     `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (rows/chunk≈1927; transient logits+masked
     workspace ~270 MB during prefill). At 65536 width=16,384; memory is dominated by the
     128 MB env budget, not L. Keep `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (lowering cuts
     peak, more chunks).
   - `max_num_scheduled_tokens` warning (`config/vllm.py:2254-2290`): with speculation it
     defaults to `max_num_batched_tokens=4096` and warns `<8192`; does not require >=69632.
   - **Max-seq guards (important):**
     * `patch_qsa_fast.py:27,106-116,223-231`: `_FAST_LIMIT=2051`; short fast fill only when
       batch `max_seq_len <= 2051`, and `_guard_requires_eager()` routes decode batches with
       `max_seq_len > 2051` to **eager** (no FULL graph). `plugin_impl/__init__.py:568-598`
       additionally clears `decode_graph_eligible` when `max_seq > 2035`. Long-context
       decode (64K) therefore loses graph replay unless a long-context kernel path is added.
     * `track_b_fast_qsa/patch_qsa_shared_kv.py:51,188-195`: `_FAST_MAX_SEQ=2048`;
       `qsa_idx_short_min.py:51,358-366`: `_MAX_SHORT_SEQ=2048`. Both short kernels are
       BF16-only and fall back to original QSA for >2048 or fp8. No code requires raising
       these constants for 69632 correctness, but long-context performance will be eager/
       original path.
   - `--kv-cache-dtype-skip-layers` is supported in `qsa_kv_cache_dtype` (`qsa.py:159-163`)
     and `_align_padded_spec_page_size` (`platforms/interface.py:840-941`), but using skip
     layers with fp8 changes block alignment and needs per-layer scale handling; not used
     in the recommended config.

## 2. Pitfalls / gotchas

- **Native FP8 QSA does not compile/run on MUSA** (`__mt_tt_f32_to_e4m3` lld relocation;
  torch_musa float8 casts broken). Must use FP8 QSA KV `QWEN4_QSA_KV8BIT=1` hook; keep side
  caches BF16 and do NOT set `--attention-config.indexer_kv_dtype fp8`.
- **`--kv-cache-dtype` only affects QSA main KV**, not Mamba state and not the raw/compressed
  indexer caches. Side caches remain BF16 unless explicitly changed (and changing them
  fails on MUSA).
- **Keep `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'`**: default HF
  config says `float32`; losing the override doubles GDN state to 544,768 B/layer and
  changes block size 288→544 (BF16) / 576→1088 (FP8), halving capacity.
- **Keep `--block-size 32`**: starting from 16 gives FP8 block 560 instead of 576
  (slightly different page/bytes-per-block); starting from >32 or skip-layers changes
  alignment/padding. All dynamic kernels/warmups must use the resolved block size (576),
  not hardcoded 544/288.
- **Hybrid block=576 compatibility checks** (pass): QSA backend `MultipleOf(16)`;
  compressed cache `576 % 4 == 0` (144 states); raw ring `576 % 8 == 0` (capacity 8);
  Mamba `mamba_block_size=576` is a multiple of 8; main page 294,912 B == padded Mamba
  page. QSA short-KV's dynamic page guard accepts any multiple of 16 (576 OK), but its dtype
  guard rejects fp8 and its default warmup list only has 544/288 — set
  `QWEN4_QSA_SHARED_KV=0` until adapted.
- **Do not leave HC/QSA QSA epilogue enabled with fp8**: `QWEN4_TRACKF_QSA_EPILOGUE`
  writes BF16 KV cache; unset it. QSA short-KV shared-KV/indexer short-min kernels are BF16-only;
  keep them off (`QWEN4_QSA_SHARED_KV=0`, `QWEN4_QSA_IDX_SHORT_MIN=0`) or rely on their
  fallback. Triton sparse QSA FP8 branches fail the same lld error; it needs uint8 bitwise decode
  (`qsa_kv8bit.qsa8_sparse_attention_j2_compat`).
- **Scale tensors**: checkpoint has no `*scale*` weights; all scales default 1.0. Per-tensor
  e4m3 with scale 1.0 gives ~3.6–4% relative error (FP8 QSA KV microbench), acceptable for KV
  but not bit-exact. If non-unit scales are ever introduced, QSA uses `_k_scale_float/
  _v_scale_float` host floats, which are not auto-synced from loaded buffers in this build.
- **Mamba state number vs pool reservation**: user's ~0.49 GiB corresponds to real GDN BF16
  state at 64 requests with `num_spec=0`; with `num_spec=2` real GDN is 0.505 GiB
  (GDN+PLE 0.516 GiB), while vLLM's align-mode shared block pool reserves 17 full blocks/
  request (~3.5–3.7 GiB at 64). The capacity calculator charges the pool reservation.
- **Long-context performance**: 69632 decode crosses the 2048/2051 short-context guards,
  forcing eager/original QSA paths (no FULL graph) and 17 prefill chunks at 4096 batched
  tokens. This does not affect correctness or KV capacity but will affect 64K latency/
  throughput; raising `max_num_batched_tokens` to 8192 reduces chunks but costs ~369 MB/rank
  in `topk_indices_buffer` and slightly lowers KV capacity.
- **MTP draft layer is the 11th QSA owner**: accounting 10 QSA layers instead of 11
  undercounts `bytes_per_block` by ~9% (3,133,440 vs 3,446,784) and would not reproduce the
  logged 6428 blocks / 1,645,568 tokens.
- **PLE_PINNED risk**: the +9.54 GiB saving assumes `QWEN4_PLE_PINNED=1` yields coherent
  pinned-host lookup instead of a device `_uva_weight` snapshot; TP1 logs show `pinned=True`,
  but TP4 at util0.90 needs live verification. Without it, fp8 still falls short of 4.5M.

## 3. Validation and log evidence

- `kv_audit_calculator.py` reproduces step14 log exactly: block 288,
  groups (288,288,288,288,8,288), bytes/block 3,446,784, bpr 160 (143+12+4+1),
  blocks 6428, tokens 1,645,568, concurrency 40.17x. Step15 (min-rank consumed 16.35/16.37
  GiB) gives 6418 blocks / 1,643,008 tokens / 40.11x, matching
  `/workspace/bench/phase2_step15_server.log:528-535`.
- Native fp8 failure evidence: `/workspace/qwen4_moe_plugin/track_k_8bit_kv/log_test_native_qsa_fp8.txt`
  and `log_test_j2_compat.txt`; FP8 QSA KV MUSA-safe codec/adapter:
  `/workspace/qwen4_moe_plugin/track_k_8bit_kv/qsa_kv8bit.py` and `patch_qsa_kv8bit.py`,
  overrides in `launch_config_override.sh`. FP8 QSA KV's capacity calculator independently
  agrees with ours on the headline rows (except its raw-ring width assumes MRoPE 140;
  negligible for `bytes_per_block`).
- Key source references: `qsa.py:159-190,261-287,323-356,455-460,488-495,575-583`;
  `common/qsa_cache.py:606-656,734-763,818-884`; `nvidia/indexer_qsa.py:161-194,300-416`;
  `ops/qsa.py:605-660,740-890`; `ops/qsa_prepare.py:84-101,228-230`;
  `ops/qsa_indexer.py:653-712,817-927`; `platforms/interface.py:840-1130`;
  `v1/core/kv_cache_utils.py:804-905,1140-1227,1588-1687,1860-1994,2159-2253`;
  `v1/kv_cache_interface.py:512-575,687-755,910-947,1036-1109,1226-1305`;
  `model_executor/models/config.py:853-878,913-997`;
  `model_executor/layers/mamba/abstract.py:65-84`;
  `nvidia/model.py:798-919`; `nvidia/mtp.py:131-240`;
  `track_b_fast_qsa/patch_qsa_shared_kv.py:124,188-227,362-409`;
  `track_b_fast_qsa/qsa_idx_short_min.py:248-416`;
  `qwen4_moe_plugin_impl/patch_qsa_fast.py:27,106-116,223-231,510-739`.
