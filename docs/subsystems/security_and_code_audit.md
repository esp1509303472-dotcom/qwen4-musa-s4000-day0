# Track L — Full Static Audit of Long-Context / >2048 / Eager-Fallback Cliffs
## MUSA Qwen4 stack (plugin + QSA short-KV/C/F + vLLM qwen4_exp / sparse-indexer metadata paths)

Audit date: 2026-12-28
Scope: **CPU/static read-only audit**. No MUSA jobs were launched, no GPU work was performed, no shared plugin/backup/model/bench/service files were modified. Only this directory (`/workspace/qwen4_moe_plugin/track_l_audit/`) was written.

Files inspected:
- `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/*.py`
- `/workspace/qwen4_moe_plugin/track_b_fast_qsa/*.py`
- `/workspace/qwen4_moe_plugin/track_c_fast_gdn/*.py`, `*.cu`
- `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/*.py`, `*.mu`
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/` (common/, nvidia/, ops/, mtp.py, model.py, qsa.py)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/` (model_runner.py, cudagraph_utils.py, attn_utils.py, dp_utils.py, input_batch.py, block_table.py, states.py, model_states/mamba_hybrid.py, mm/rope.py, spec_decode/*)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/attention/backends/{flash_attn.py,utils.py,mla/indexer.py}`, `v1/attention/backend.py`, `v1/kv_cache_interface.py`, `platforms/interface.py`, `model_executor/layers/{sparse_attn_indexer.py,sparse_mqa_indexer.py,indexer_topk.py}`, `envs.py`
- Live/config evidence: `/workspace/models/Qwen4-35B-A3B/config.json`, `/workspace/bench/run_bf16_best_tp4.sh`, `/workspace/bench/run_phase2_w4a16_step14_numa.sh`, `/workspace/backups/step14_1024/server.log`, layout harness log.

---

## 0. Executive Summary

The current production path (`run_bf16_best_tp4.sh`) only enables `QWEN4_QSA_SHORT_FAST=1`; it does **not** install the QSA short-KV shared-KV or short-min paths, and `_patch_qsa_long_context_eager` is **dead/unwired** because `register()` never calls `_patch_qsa_short_circuit()` (`__init__.py:407,564,773-778`). The only active long-context guard is `patch_qsa_fast.py` around `_FAST_LIMIT = 2051` plus the dispatch wrappers.

The highest-risk issues for contexts >2048 / 32K / 64K are:

1. **QSA short-KV shared-KV path lacks an independent `side.max_seq_len` check** (`patch_qsa_shared_kv.py:188-195`): it relies only on a host thread-local guard that can be `None`. If `None`, a >2048 request executes dense full-context attention instead of QSA top-k (2048), silently changing attention semantics.
2. **The documented 2035 eager guard is dead code** and the constants are fragmented: 2035 (`__init__.py:590`), 2048 (`patch_qsa_shared_kv.py:51`, `qsa_idx_short_min.py:51`), 2051 (`patch_qsa_fast.py:27`, `patch_qsa_dense.py:20`, `__init__.py:404`). `QWEN4_QSA_FAST_MAX_SEQ` only feeds the dead path; active patch ignores it.
3. **`--max-model-len 40960` is a hard cap** (`run_bf16_best_tp4.sh:18`, `run_phase2_w4a16_step14_numa.sh:20`, scheduler `scheduler.py:703-721`, speculator position clamps `speculator.py:844-848,940-948`). A 68K prompt needs at least ~69,632 + output/spec headroom; 69,632 is exactly 128 × 544 (or 242 × 288 rounded to 69,696 for 288-block configs).
4. **QSA decode indexer sizes its logits/masked buffers from the full `max_model_len` block-table width**, not from the batch's actual sequence length (`ops/qsa_indexer.py:747-748, 786-794`). At 69,632 / 544-block this is 17,408 columns/row; 192 rows (64 req × q=3) allocate ~25.5 MiB/layer/step across logits+masked, plus split-K partials ~6.3 MiB/layer/step, in eager long-context decode. This grows with `max_model_len` even for 4K-context requests.
5. **QSA prefill indexer work is O(context²)** in both chunks and mask/topk width (`ops/qsa_indexer.py:850-927`). At `max_num_batched_tokens=4096` and `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`, the last 68K chunk splits into 963-row sub-chunks (5 sub-chunks per 4096 chunk), giving ~850 layer-launches for a 69,632 prompt vs ~160 for 32,768 (~5.3×), with `logits_width` up to 17,408 vs 8,192.
6. **Raising `max_num_batched_tokens` to 69,632 is memory-prohibitive**: `topk_indices_buffer` alone is 11 QSA layers × 69,632 × 2,052 × int32 ≈ **5.86 GiB per GPU rank** (plus MTP hidden buffer ~1.06 GiB). Keep `max_num_batched_tokens` modest (4096; 8192 only with headroom).
7. **QSA short-KV/Capture warmup assumes page sizes {544, 288} and shapes {1,max_reqs}** (`__init__.py:674-675`, `patch_qsa_shared_kv.py:362-409`). If a non-warmed page size/shape reaches capture (e.g., 1088 observed in a TP1 log), `_try_fast_path` returns `None` **inside capture**, falling back to the original QSA path that allocates/workspaces/JITs inside the MUSA graph capture.
8. **MUSA QSA metadata builder still contains a host-to-device scalar store** `k_start_loc[0] = 0` (`common/qsa_cache.py:550`) on the forced torch metadata path (`qsa_cache.py:575-579`); the MTP draft replacement already fixed this pattern to `k_start_loc[:1].fill_(0)` (`patch_qsa_draft_metadata.py:157`). With `QWEN4_QSA_INPLACE_DRAFT_METADATA=0` (step14, `server.log:504`), vLLM rebuilds draft metadata eagerly and logs `QWEN4_EXP_EXP_QSA_STATE cannot update draft decode metadata in place`, re-running this scalar store/allocs on the metadata rebuild path.

---

## 1. Ranked Finding Table

| Rank | ID | Severity | Location | Core issue |
|---|---|---|---|---|
| 1 | L-01 | P0 correctness | `track_b_fast_qsa/patch_qsa_shared_kv.py:51,188-195` | `side.max_seq_len` read but never checked; guard `None` allows dense attention >2048 |
| 2 | L-02 | P0 correctness/process | `qwen4_moe_plugin_impl/__init__.py:404,407,435,564,568-598,773-778` | `_patch_qsa_long_context_eager` dead/unwired; 2035/2048/2051 thresholds fragmented; env knob ineffective |
| 3 | L-03 | P0 correctness | `patch_qsa_fast.py:27,114-116,510-622,625-740` | Graph replay protection depends only on host `_GUARD`; missed dispatch path replays truncated fast-fill/dense/short-min captures >2051 |
| 4 | L-04 | P0 config/blocker | `run_bf16_best_tp4.sh:18`, `run_phase2_w4a16_step14_numa.sh:20`, `scheduler.py:716-721`, `speculator.py:199-202,844-848,940-948` | `max_model_len=40960` rejects/clamps 68K; positions/slot/block sizing must be raised |
| 5 | L-05 | P1 perf/memory | `ops/qsa_indexer.py:747-748,786-794,19-43,86-171`, `ops/qsa.py:688-702` | Decode logits/masked/partials sized by `max_model_len`, allocated every layer/step for >2051 eager |
| 6 | L-06 | P1 perf/memory | `ops/qsa_indexer.py:850-927,551-616`, `envs.py:62,1107-1108` | Prefill logits width O(max_seq_len), chunk loops O(context²), `MAX_LOGITS_MB` sizing cliff |
| 7 | L-07 | P1 memory | `qsa.py:541-555`, `model.py:495-505,1037-1045`, `qsa_cache.py:631-656` | Buffers sized by `max_num_batched_tokens`: 5.86 GiB topk + 1.06 GiB MTP hidden at 69,632 |
| 8 | L-08 | P1 capture-safety | `__init__.py:674-675`, `patch_qsa_shared_kv.py:232-241,362-409`, `qsa_shared_kv.py:313-366,440-444` | Page-size {544,288} / capture-shape warmup assumptions; unwarmed capture falls back to allocating path inside graph capture |
| 9 | L-09 | P1 capture-safety/perf | `common/qsa_cache.py:545-550,575-579`, `patch_qsa_draft_metadata.py:111-291,365-390`, `spec_decode/speculator.py:307-322,587-601` | MUSA metadata rebuild still has host scalar `k_start_loc[0]=0` + per-build allocs; in-place draft metadata disabled by current env |
| 10 | L-10 | P2 integration/capture | `patch_qsa_dense.py:20,66-96,111-289` | `install()` never wired; page split by 16 expands full block table width (4,352 cols at 68K) every call; capture alloc risk |
| 11 | L-11 | P2 perf | `track_f_hc_qsa_epilogue/hc_fused.py:33-34,132-154,380-416`, `patch_hc_qsa_fused.py:5-8,183-268`, `qsa_epilogue.py:58-135` | HC fast path max M=1024 (prefill chunks M=4096 fall back); QSA epilogue no M cap + per-call allocations; cos rows unchecked |
| 12 | L-12 | P2 capture/perf | `track_c_fast_gdn/integration_patch.py:32,50-126,129-194`, `fast_gdn.py:9-11,56-90` | No context threshold; pure-spec guard; `torch.zeros` output allocation per call; mixed prefill batch falls back |
| 13 | L-13 | P2 config drift | `qsa_idx_short_min.py:51,273-276,358-366,471-499`, `patch_qsa_fast.py:27,204-231` | Hardcoded 2048/2051/out_width=2051/cos rows 40960; if `indexer_budget`/block size changes, warmup/JIT and threshold drift |
| 14 | L-14 | P3 info | `sparse_attn_indexer.py:476,856`, `sparse_mqa_indexer.py:124`, `mla/indexer.py:920-930,1506` | Generic vLLM sparse indexer uses same `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` and `max_model_len` workspace scaling; not on Qwen4 path, but shared env |
| 15 | L-15 | P3 correctness note | `indexer_qsa.py:47-48`, `qsa.py:455-460`, `model_states/mamba_hybrid.py:256-261`, `qsa_epilogue.mu:109-110` | `max_position_embeddings=1,048,576` makes rotary/cos cache safe for 68K; any override below 68K causes OOB. Capture metadata `max_seq_len=max_model_len` requires guards to exempt capture dummies |

---

## 2. Detailed Findings

### L-01 — QSA short-KV dense shared-KV guard omits `side.max_seq_len` (P0)
**Location:** `/workspace/qwen4_moe_plugin/track_b_fast_qsa/patch_qsa_shared_kv.py:51, 188-195`; kernel docs/behavior `track_b_fast_qsa/qsa_shared_kv.py:4-13, 96-150`.
**Condition:** `_try_fast_path` reads `max_seq_len = int(side.max_seq_len)` at line 188, then never uses it. The only rejection is lines 189-195:
```python
guard_len = _qf_guard._guard_get()
if guard_len is not None and int(guard_len) > _FAST_MAX_SEQ:
    return None
```
`_FAST_MAX_SEQ = 2048` (line 51). If `_guard_get()` returns `None`, the guard is skipped entirely. It is `None` for dummy/capture runs by design, after the `execute_model` wrapper resets `_GUARD` (`patch_qsa_fast.py:669-675`) if `gather_batch_req_state` is not reached, or for any direct benchmark/forward call outside `GPUModelRunner`.
**Symptom:**
- Context `<=2048` (and `<=2051` mathematically): dense causal attention equals QSA full-visible selection. OK.
- Context `>2048` (e.g., 2,049, 32K, 64K) with `guard_len is None`: kernel runs **dense causal over all visible KV** instead of sparse top-2048 selection. Silent semantic divergence; no exception. Also allocates/uses `_skv` workspace for full sequence.
- Context `2049..2051`: even with guard correctly set, QSA short-KV rejects because `_FAST_MAX_SEQ=2048` (conservative vs actual full-visible threshold `token_topk + compress_ratio - 1 = 2051`), causing a perf fallback bandwidth cliff while `patch_qsa_fast` still treats it as short-context.
**Safe fix proposal (review only; do not apply here):**
- Derive max short length from indexer config: `token_topk + compress_ratio - 1` (2051 current), or keep 2048 explicitly as a documented conservative cap.
- In `_try_fast_path`, require both:
  - if `capturing` (or `guard_len is None and _is_capturing()`): allow, because capture metadata deliberately has `max_seq_len=max_model_len` (`model_states/mamba_hybrid.py:257-259`);
  - if not capturing: reject unless `guard_len is not None` and `guard_len <= max_short`; also reject if `side.max_seq_len > max_short` when `side.max_seq_len` is a real live value (careful: capture dummy has max_model_len, so only apply this check when `not capturing` and `guard_len is not None`).
- Do not reject capture dummy solely on `side.max_seq_len`; that would disable shared-KV during warmup/capture and force fallback allocations inside capture.
**Graph capture safe:** Yes, as a host-side guard that performs no allocation and is evaluated only in Python; changing it to reject unwarmed capture would be capture-unsafe (see L-08), so preserve capture exemption.

---

### L-02 — `_patch_qsa_long_context_eager` is dead/unwired; fragmented thresholds (P0)
**Location:** `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py:404, 407-598` (especially 435, 531, 564, 568-598), `register()` at `773-778`.
**Condition:**
- `_patch_qsa_long_context_eager()` is defined at 568 and called only at 564 inside `_patch_qsa_short_circuit()`.
- `_patch_qsa_short_circuit()` (407) is **never called by `register()`** and has no call site anywhere in `/workspace/qwen4_moe_plugin` or `/workspace` non-backup Python/shell files. `register()` calls `patch_qsa_fast.install()` at 773-776 instead.
- Therefore the `decode_graph_eligible = False` + `uniform = None` guard for `max_seq > (_QWEN4_QSA_FAST_MAX_SEQ - 16)` (default 2035, line 590) is dead in production.
- `QWEN4_QSA_FAST_MAX_SEQ` (line 435) is read only by the dead function. Active `patch_qsa_fast._FAST_LIMIT` is hardcoded 2051 (`patch_qsa_fast.py:27`); QSA short-KV/short-min hardcode 2048.
- If someone manually calls `_patch_qsa_short_circuit()` after `patch_qsa_fast.install()`, it wraps `QSAIndexer.forward` a second time, wraps `ops_mod.qsa_select_paged_decode/prefill/expand` with a non-thread-local global `_QWEN4_QSA_FAST_ACTIVE`, and installs a 2035 guard that conflicts with the active 2051 dispatch guard.
**Symptom:**
- Current production: `decode_graph_eligible=False` is never triggered; graph suppression for long contexts relies exclusively on `patch_qsa_fast._guard_requires_eager()` (>2051) and dispatch wrappers. No 2035 cliff because that code never runs, but any operator assuming `decode_graph_eligible=False` >2035 is wrong.
- If wired as-is: contexts 2036..2051 go eager (wasted graph avoidance margin, and QSA short-KV short-min 2048 rejects 2049..2051 so they fall to slow native path), while `QWEN4_QSA_FAST_MAX_SEQ` settings below/above 2051 create inconsistent active/dead behavior.
- `_patch_qsa_short_circuit` also uses `_QWEN4_IN_CAPTURE` set only by the prune wrappers (lines 287-315, 383-394); if disabled, capture eligibility behavior differs.
**Safe fix proposal:**
- Choose one canonical `QSA_FULL_VISIBLE_MAX = token_topk + compress_ratio - 1` computed from model/indexer config (currently 2051); remove hardcoded 2035/2048/2051 drift.
- Either wire `_patch_qsa_long_context_eager()` unconditionally in `register()` (before graph capture) and remove dead duplicate `_patch_qsa_short_circuit`, or explicitly delete the dead path to avoid future accidental activation.
- If retaining `decode_graph_eligible=False`, recompute from the same numpy `num_computed_tokens_np[idx] + scheduled` upper bound (as it does at 585-591) and use `> full_visible_max` (or documented safety margin) without clobbering `uniform` unless intended; verify this does not break spec decode uniform dispatch.
- Make `QWEN4_QSA_FAST_MAX_SEQ` feed both `patch_qsa_fast` and QSA short-KV/short-min (or remove the env knob and document derived constant).
**Graph capture safe:** Host batch-state post-processing before dispatch; no GPU ops/capture mutations. Safe if kept out of capture; note `_patch_qsa_short_circuit` also wraps global ops which is racy under multi-thread/ubatch; avoid.

---

### L-03 — Active long-context graph-replay protection relies on host `_GUARD` reach (P0 correctness)
**Location:** `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_fast.py:27, 106-116, 145-231, 410-425, 482-622, 625-740`.
**Condition:**
- Active fast-fill eligibility (`_qsa_fast_fill_enabled`, 204-231): true if `max_seq_len <= 2051`, or `_is_capturing_context()`. During graph capture, `max_seq_len` metadata is `max_model_len` (see L-15 and `mamba_hybrid.py:256-261`), so capture uses `_is_capturing_context()` path and runs `_qsa_short_visible_fill_kernel`, which writes columns `0..min(pos,2030..)` and enforces `count = min(pos+1, OUT_WIDTH=output_width=2051)`. For actual position `p >= 2051` (context >2051), replaying that captured kernel would select tokens 0..2050 instead of top-2048 sparse blocks — silently wrong.
- Replay protection at runtime:
  - `gather_batch_req_state` wrapper (`636-660`) computes host numpy max `self.req_states.num_computed_tokens_np[idx] + scheduled`; sets `_GUARD.max_seq_len` (thread-local `_GUARD`, line 42/106-111).
  - `execute_model` wrapper (`669-678`) resets `_GUARD` to `None` before `original_execute`; correct only because `gather_batch_req_state` is called later inside `original_execute` (`model_runner.py:1754`) before dispatch (`1783`).
  - speculator `propose` wrapper (`681-740`) computes draft max from `input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item() + num_spec`, capped at `max_model_len`; sets `_GUARD` for both draft prefill and decode dispatch calls (`speculator.py:258,327`).
  - dispatch wrappers (`510-622`): `CudaGraphManager.dispatch` converts FULL descriptor to `CUDAGraphMode.NONE` if `_guard_requires_eager()` (>2051); `dp_utils.dispatch_cg_and_sync_dp` sets `need_eager=True`, `allow_ubatching=False`. Rebinding loop at 611-621 only updates modules already imported with attribute `dispatch_cg_and_sync_dp`.
- If a path bypasses those wrappers (module imported/rebound after install with `from dp_utils import dispatch_cg_and_sync_dp`, another runner/ubatch/speculator path, direct call to `run_fullgraph`, or a context where `_GUARD` is `None` for a real batch), the captured fast-fill/dense/short-min kernel replays at long context with wrong/truncated selection.
- `patch_qsa_fast._launch_short_fill` capture safety: if `_KERNEL_READY` is False during stream capture (173-180), it returns `False`; `_qsa_indexer_forward_short_fast` then falls into native path (427-476) allocating `block_indices = torch.empty(...)` and potentially workspace/topk inside capture. Normally capture warmup (inside `graph_capture` before `torch.cuda.graph`) compiles it because `_CAPTURE_DEPTH` makes eligibility true while stream isn't capturing; this relies on `CudaGraphManager.capture` wrapper (`482-507`) and the fact `ModelCudaGraphManager.capture`/`SpeculatorCudaGraphManager.capture` call `super().capture` (`cudagraph_utils.py:770`, `spec_decode/target_dependent_ar/cudagraph_utils.py:117`).
**Symptom:**
- With working guard: contexts >2051 run eager (slow) but correct; contexts <=2051 replay graph correctly.
- If guard lost: context >2051 silently wrong (top-k replacement with prefix [0..2050]); at 32K/64K severe quality corruption, no crash. `_qsa_fast_fill_enabled` also defaults missing metadata max_seq_len to 0 (`getattr(..., "max_seq_len", 0)` lines 223-224), which would classify long context as <=2051 if a custom/older metadata object lacks the field.
- If fast kernel not warmed before capture: MUSA capture may abort with `operation not permitted when stream is capturing` or capture graph-pool allocations/native workspace; MTP draft docstring documents this failure mode (`patch_qsa_draft_metadata.py:5-17`).
**Safe fix proposal:**
- Centralize threshold; add conservative check inside `_qsa_indexer_forward_short_fast`/`_qsa_fast_fill_enabled`: require metadata max_seq_len explicitly present and `<= output_width` for eager; do not treat missing attr as 0.
- For graph replay, retain dispatch guard but also add a device-visible safe path or assert at capture time / instrument `run_fullgraph` to reject when guard > threshold; wrap/replace module-bound `dispatch_cg_and_sync_dp` and any speculator dispatch calls (verify all `sys.modules` names, plus `run_fullgraph` callers).
- Ensure all capture shapes are warmed (pre-warm fast-fill kernel in plugin or explicit warmup before capture) and fail closed (skip capture/short path) rather than allocating/JITing inside capture.
**Graph capture safe:** Host guard/dispatch code is capture-safe; the capture-unsafe part is falling back to native allocating path inside capture if kernel/warmup/guard missing. Keep threshold math on CPU/numpy; never `.item()` a GPU tensor inside capture.

---

### L-04 — `max_model_len=40960` hard cap vs 68K requirements (P0 config)
**Location:**
- `/workspace/bench/run_bf16_best_tp4.sh:18` (`--max-model-len 40960`), `/workspace/bench/run_phase2_w4a16_step14_numa.sh:20`
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/core/sched/scheduler.py:703-721` (caps `num_new_tokens <= max_model_len - num_computed_tokens - num_sampled_tokens_per_step`)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:199-202,844-848,940-948` (draft max and position clamp `min(position+1, max_model_len-1)`)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/mm/rope.py:44-54` (`prefill_positions [max_num_reqs*num_dims, max_model_len]`)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/states.py:32-42` (`all_token_ids [max_num_reqs, max_model_len]`, UVA)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/model_runner.py:616-650` (block table widths `max_num_blocks_per_req(vllm_config, max_model_len)`)
- `/workspace/models/Qwen4-35B-A3B/config.json:76` (`max_position_embeddings=1048576`), `:21-24` (`indexer_budget=2048`, `compress_ratio=4`)
**Condition:** `max_model_len=40960` is below a 68K context. Scheduler rejects/limits request tokens; draft positions clamp at `max_model_len-1`; `RopeState.prefill_positions` is only wide enough for 40,960 token positions; block tables allocate 76 pages (544) / 143 pages (288). `max_position_embeddings` is 1,048,576 so **rotary/cos_sin_cache is not the limiting factor for 68K** (`qsa.py:455-460` builds rope to `max_position_embeddings`; `_compute_cos_sin_cache` in `rotary_embedding/base.py:94-100`); however `qsa_cache`/QSA RoPE indexing `cache[positions]` (`indexer_qsa.py:47-48`), HC/QSA `cos_sin_cache[pos]` (`qsa_epilogue.mu:109-110`), and `qsa_idx_short_min.py:193-196` would read OOB if anyone lowers `max_position_embeddings` below 68K.
**Symptom:**
- Inputs >40,960 rejected/truncated; cannot serve 68K. If bypassed by config mismatch, position clamp gives wrong RoPE/draft positions and block table capacity errors (`block_table.py:122-127` raises if exceeds row capacity).
- At 69,632: 69,632 / 544 = 128 exactly (main/compressed block tables 128 pages; compressed columns 128×136=17,408). With W4A16 step14 `--hf-overrides mamba_ssm_dtype=bfloat16` the log shows `Setting attention block size to 288` (`server.log:486-492`), so 69,632 needs 242 pages (242×288=69,696; use a multiple of 288 as `max_model_len`, e.g. 69,696, or accept 242-page rounded columns 17,424).
- Slot buffers: slot mapping is int64; max slot ~num_blocks×544, fits; QSA block table int32; no 68K overflow. Top-k buffer width is fixed by `packed_output_width=2052`, independent of `max_model_len` (sized by `max_num_batched_tokens`).
**Safe fix proposal:**
- Raise `--max-model-len` to at least `69632 + max_output_tokens + num_speculative_tokens` (and choose a multiple of the resolved block size: 69,632 for 544; 69,696 or 73,440/73,984 for 288). Keep `max_num_batched_tokens=4096` unless memory plan in L-07 allows more.
- Verify `max_position_embeddings` remains >= max_model_len (currently 1M), keep `-1` / token clamp behavior reviewed; update any launch scripts/docs; recalculate KV capacity (see L-07/config).
- Add a startup assertion in a review patch that `model_config.max_model_len <= hf_config.max_position_embeddings` and that block table widths cover it.
**Graph capture safe:** Config/capture unchanged; block table width increase is outside graph (persistent tensor); no capture mutation. Raising max_model_len increases block table column width used as constexpr `PAGE_TABLE_WIDTH` in QSA kernels (`ops/qsa_indexer.py:768,737`; `ops/qsa.py:737`) — **requires recomputation/warmup of those Triton specializations at startup**; `qsa_select_paged_decode` grid/columns constexpr changes with max_model_len, so restart/recompile is required (not in-place graph replay).

---

### L-05 — Long-context decode: per-layer/step allocation and O(max_model_len) logits/mask work (P1)
**Location:**
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py:86-171` (`_qsa_topk_musa`, mask kernel 19-43), `714-814` (`qsa_select_paged_decode`: `columns` 747, `torch.empty logits` 748, MUSA workspaces 786-794), `443-451` (`_decode_tiles_per_program`).
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py:490-602` (`_select_config`), `688-702` (split-K partial allocation), `735-747` (constexpr `TOPK/PAGE_SIZE/PAGE_TABLE_WIDTH`).
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/indexer_qsa.py:435-441` (`block_indices = torch.empty`), `423-431` (`out` allocation in non-buffer path).
**Condition:** For any context >2051, `patch_qsa_fast._qsa_fast_fill_enabled` disables fast fill and dispatch guard forces eager (`CUDAGraphMode.NONE`). `QSAIndexer.forward` calls `qsa_select_paged_decode` for each QSA layer. `columns = page_table.shape[1] * k_cache.shape[1]` uses the **maximum block-table width** (544-block: 76×136=10,336 at 40,960; 128×136=17,408 at 69,632. 288-block: 143×72=10,296 at 40,960; 242×72=17,424 at 69,696).
Each call allocates:
- `logits [rows, columns] fp32` (line 748)
- MUSA `musa_masked_workspace [rows, columns] fp32` (786) and `torch.topk` over masked logits (142-155 / 119 mask kernel covers all `num_columns`)
- `musa_scores_workspace [rows, block_topk] fp32`, `musa_indices_workspace [rows, block_topk] int64` (789-794)
- `qsa_sparse_paged_attention` if `num_splits > 1`: for 64 req × q=3 (192 rows), `base_programs = 192 * 1` ≤ 256 → `target_splits=8` (`ops/qsa.py:593-595`; num_tiles=ceil(2051/32)=65 → splits 8), allocates `partial_output [8,192,4,256] fp32` ≈6.29 MiB + `partial_lse` per layer per call (`ops/qsa.py:688-702`).
**Symptom:**
- 64×q=3 decode:
  - 40,960/544: logits+masked ≈2×7.57=15.1 MiB per layer; at 69,632/544 ≈2×12.75=25.5 MiB per layer. Across 10 target QSA layers + 1 draft layer per step (eager) ~**170 MiB/step at 40K, ~285 MiB/step at 68K** of allocation/free traffic from logits/masked alone, plus split-K partials ~**69 MiB/step** at decode q=3.
  - Mask kernel (`_qsa_mask_logits_musa_kernel`, grid rows×ceil(num_columns/256)) and `torch.topk` operate over **full 17,408 columns for every row even if the request's actual context is 4K**; a single 68K request in a 64-request batch makes every row pay 17,408 columns per layer/step (because columns is derived from max_model_len/block_table width, not batch max_seq_len).
  - At 40K→68K this is ~1.68× more columns and allocations in every eager long-context decode step.
- This is distinct from the QSA sparse attention top-k width (fixed 2051); the cost is the indexer logits/mask path, which scales with configured max_model_len.
**Safe fix proposal (review proposal):**
- Pass `compressed_metadata.max_seq_len` (available at `indexer_qsa.py:474` / metadata) into `qsa_select_paged_decode` and set effective columns to `min(page_table_width*page_size, cdiv(max_seq_len, compress_ratio) rounded to 64)` (matching prefill's `logits_width` logic). Use batch actual max seq, not max_model_len; keep page_table width for indexing safety.
- Replace per-call `torch.empty` workspaces on MUSA with persistent per-layer/per-builder buffers (keyed by device, rows, columns, block_topk) preallocated before graph capture; reuse across layers/steps. Ensure slices passed to `torch.topk` are contiguous (see `_qsa_topk_musa` comment lines 113-117) or allocate exact-width buffers.
- Preallocate/merge `qsa_sparse_paged_attention` split-K partials for fixed decode shapes; or choose `num_splits=1` when `TOPK=2051` / memory constrained (config trade-off), or reuse workspace owned by metadata/layer.
- For eager long-context, consider chunking visible columns or a dedicated long-context decode kernel that avoids materializing [rows, max_model_len/4] masked logits.
**Graph capture safe:** Current allocations are eager (long-context graph disabled); however any fallback to this path inside capture (unwarmed fast/shared/track path; see L-03/L-08) is capture-unsafe on MUSA because of allocations/JIT. Preallocated workspace fix improves both safety and performance; no host scalar/sync inside kernels.

---

### L-06 — Long-context QSA prefill logits/workspace and chunking cliff (P1)
**Location:** `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py:817-927` (logits_width 853-854, bytes 858-859, MUSA cap 861-870, workspace 872-893, loop 902-927), `551-616` (`_prefill_logits`), `vllm/envs.py:62,1107-1108` (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` default 512).
**Condition:** Prefill chunk `max_seq_len` is `seq_lens_cpu_upper_bound.max()` from `model_states/mamba_hybrid.py:256-261` / `model_runner.py:1497-1504`; for chunked prefill it grows with the prompt chunk end (chunk 4096, 8192, …, 69,632). `logits_width = ceil(ceil(max_seq_len/4)/64)*64`, capped by `page_table_width*page_size`. For chunked prefill with `max_num_batched_tokens=4096`:
- 32,768: widths 1024..8192, 8 chunks, rows/chunk 4096; `rows_per_chunk = 64 MiB/(8192*4) = 2048` → 2 indexer subchunks/chunk/layer.
- 69,632: widths 1024..17408, 17 chunks; `rows_per_chunk = 64 MiB/(17408*4) = 963` → 5 subchunks/chunk/layer.
Total prefill indexer launches across 10 QSA layers: 32K ≈ 8×2×10 = **160**; 68K ≈ 17×5×10 = **850** (~5.3×). Total `max_seq_len`-weighted mask/topk columns scale ~O(context²): ~4.25× from 32K→68K.
**Memory:**
- With current `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`: `logits_workspace = 64 MiB fp32`; MUSA masked workspace `[963, 17408] fp32 ≈ 64.0 MiB`; scores/indices `[963,512]` fp32/int64 ≈5.6 MiB; ~134 MiB temporary allocation per prefill call/layer at 68K (at 40K: 1638 rows, ~137.6 MiB; at 32K: 2048 rows, ~140 MiB). Note `rows_per_chunk` scales inversely with width, so workspace stays ~`MAX_LOGITS_MB` while number of chunks grows.
- If env left at default **512** at 68K/4096 chunk: `rows_per_chunk=7710` → `chunk_rows=4096`; masked workspace `[4096,17408] fp32 = 272 MiB`, `logits_workspace=512 MiB`, scores/indices ~24 MiB → **~808 MiB per prefill call/layer**; high OOM/fragmentation risk alongside weights/KV. At 40K/512: ~696 MiB.
- If `max_num_batched_tokens` raised to 69,632 (unchunked): one chunk `max_seq_len=69632` gives width 17,408 for all 69,632 rows; mask/topk runs over full width per row (worse than chunked), plus huge metadata/topk buffers (L-07). Keep chunking or bucket queries by visible span.
**Symptom:** TTFT grows superlinearly with context; 68K prefill indexer work ~4–5× 32K and ~850 kernel/subchunk loops across layers, with large transient allocations. `max_seq_len`/`logits_width` is used as Triton constexpr in several kernels; changing max_model_len/width at startup requires fresh warmup; it is not a runtime graph replay issue (prefill is eager/chunked, but chunked prefill may reuse captured? no—prefill not FULL graph).
**Safe fix proposal:**
- Compute `logits_width` from actual `visible_blocks.max()` within the current chunk (or bucket prefill queries by max visible block range) rather than the chunk's end position; for chunk at context start, this preserves early-chunk savings while avoiding full max width for unrelated long requests in a batch.
- Explicitly set `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (or 32 for tighter memory) for 68K; document that default 512 can allocate ~0.8 GiB per prefill indexer call at 68K.
- Reuse preallocated masked/scores/indices buffers across prefill chunks/layers where shapes permit; avoid `q.new_empty` per call; keep `torch.topk` contiguous slices.
- To reduce launch count at 68K, consider a fused prefill indexer / larger `rows_per_chunk` only after memory budget, or a dedicated sparse top-k kernel over compressed blocks that skips fully masked columns instead of materializing them.
- Re-warm all prefill QSA kernels when max_model_len/block_size changes (they are constexpr specialized).
**Graph capture safe:** Prefill chunk path is eager; allocations are outside graph capture. If a fixed-size captured prefill is ever enabled (currently only decode FULL_DECODE_ONLY), preallocated workspaces are required.

---

### L-07 — `max_num_batched_tokens` GPU buffer explosion at 68K (P1 memory/config)
**Location:**
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:541-555` (`topk_indices_buffer [max_tokens, packed_output_width] int32`, `packed_output_width=2052` from `indexer_qsa.py:196-209`)
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/model.py:495-505` (`_mtp_hidden_buffer [max_tokens, hc_count*hidden_size] = [max_tokens,8192]` bf16), `1037-1045` (deepstack buffers if vision enabled; `--language-model-only` avoids)
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/common/qsa_cache.py:631-656` (QSA metadata builder buffers sized max_tokens: token_to_req 4B + slot 8B + logical 8B + visible 4B =24B/token per builder; k_work buffer `(max_tokens + 3*max_requests)//4 × 2 int32` for compressed builders)
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/block_table.py:78-83` (`slot_mappings [num_groups, max_tokens] int64`), `input_batch.py:20-34` (`input_ids/positions/etc [max_tokens]`), `mm/rope.py:52-54` (`positions [3, max_tokens+1] int64`)
**Condition/sizing:** Qwen4 target has 10 QSA layers (`num_hidden_layers=40`, full_attention_interval=4) and MTP draft has 1 QSA layer (num_mtp_layers=1). Every TP rank allocates its own registered `topk_indices_buffer` (not tensor-parallel sharded).
- Per QSA layer per token: `2052 × 4 = 8,208 B`. 11 QSA layers = **90,288 B/token per GPU rank**.
- At 4,096 tokens: ~**370 MB** (11 layers); at 8,192: ~740 MB; at 16,384: ~1.48 GiB; at **69,632: ~5.86 GiB per GPU rank** (≈6.29 GB; ×4 ranks ≈23.4 GiB total).
- `_mtp_hidden_buffer`: `8192 × 2 =16,384 B/token`; 4,096 =64 MiB; 69,632 = **1.06 GiB per GPU rank**.
- QSA metadata buffers: ~24 B/token × builders (~tens of MB at 69,632) + k_work tiny; `RopeState.positions` 3×8=24B/token; block slot mappings ~6×8=48B/token; input buffers ~small.
- `deepstack_input_embeds` (`model.py:1037-1045`) adds `deepstack_num_level × max_tokens × 2048` (bf16/fp? default dtype) if vision path enabled; current `--language-model-only` avoids.
**Symptom:** Raising `--max-num-batched-tokens` to 69,632 (e.g., to do unchunked 68K prefill) steals ~7 GiB/GPU (topk + MTP hidden, plus metadata/activation/Vision if enabled), likely OOM with current `gpu_memory_utilization=0.78` and KV pool; raising only `max_model_len` does not grow these buffers (they are max_tokens-sized), which is why keeping 4096 is important. Conversely, `topk_indices_buffer` is sized max_tokens even though decode graphs only use ≤192 rows (and 4096 prefill rows are needed for chunked prefill), so a split decode/prefill buffer design can reclaim memory if needed.
**Safe fix proposal:**
- For 68K, keep `--max-num-batched-tokens 4096` (or modest 8192/16384 only after explicit memory math); do **not** set it to 69632.
- Optionally review/implement split sizing: topk buffer rows required = max(max_cudagraph_capture_size, max_num_batched_tokens for prefill) — currently both 4096/192; with 4096 prefill it is already bounded. If unchunked prefill is desired, allocate topk per layer only for actual max prefill chunk and consider streaming/ringing per chunk; same for `_mtp_hidden_buffer`.
- Keep `cudagraph_capture_sizes` ≤ `max_num_batched_tokens` (currently [3,64,192] ≤4096; validate at startup).
- Set `--language-model-only` to avoid deepstack buffers; account for `RopeState.all_token_ids` host UVA memory (`states.py:32-42`: 64×max_model_len×4B = 17.8 MiB host at 69,632; `prefill_positions` 64×3×69,632×4B = 53.4 MiB host; not GPU).
**Graph capture safe:** Buffer sizes are compile/capture-time constants; increasing max_tokens requires re-capture/recompile (not hot mutable). No capture mutation at runtime. Note topk buffer row count is used as tensor shape in captured graphs; changing max_num_batched_tokens requires restart/recapture.

---

### L-08 — QSA short-KV page-size {544,288} and capture-shape warmup assumptions (P1 capture-safety)
**Location:**
- `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py:631-697` (warmup hook: `page_sizes=(544,288)` 674-675; shapes `((q,q,1),(q,q*max_reqs,max_reqs))` 678-682; `warmup_indexer_short_min` 683-687)
- `/workspace/qwen4_moe_plugin/track_b_fast_qsa/patch_qsa_shared_kv.py:362-409` (`_resolve_warm_page_sizes` fallback `[544, 288]` 380; `warmup_shapes`)
- `/workspace/qwen4_moe_plugin/track_b_fast_qsa/qsa_shared_kv.py:313-366` (warm key includes page_size; `warmup_qsa_shared_kv` block_table width 8 at 358; `warmup_qsa_shared_kv` creates small cache), `440-444` (raise if capturing and not warmed)
- `/usr/local/lib/python3.10/dist-packages/vllm/platforms/interface.py:944-1105` (hybrid block alignment; actual block size can be 288, 544, 1088 depending mamba page/dtype/config; logs show 288 in step14 `server.log:486-492`, 544 in BF16 logs, 1088 in `/workspace/logs/vllm_w4a16_tp1_pinned_e0.log:161`)
**Condition:** `_try_fast_path` requires actual `page_size` == a pre-warmed kernel specialization (`is_qsa_shared_kv_ready`, line 234-239). Warmup hook:
- reads `active_ps` from `qsa_shared_kv.get_active_page_size()`, else warms `(544,288)`.
- only warms shapes `((q, q, 1), (q, q*max_reqs, max_reqs))`, relying on `_patch_mtp_target_graph_prune`/`_patch_speculator_prefill_capture` (`__init__.py:263-397`) keeping only `num_reqs in {1,max_reqs}` graph descriptors (target/target prefill capture sizes [3,64,192], decode_query_len=3; intermediate 66-token/22-req descriptor is pruned). If a page size is not in {544,288} (e.g., 1088) or an intermediate capture shape survives, `_try_fast_path` sees `capturing=True` and not ready and **returns None at line 241**, causing original `forward_qsa` to execute inside the MUSA graph capture.
**Symptom:**
- Non-warmed page/shape: no crash during warmup/run normally, but inside capture the fallback calls QSA native path (`qsa_sparse_paged_attention` → `torch.empty` partial/logits; QSAIndexer native path → `torch.empty block_indices`/workspaces). On MUSA stream capture this can produce `operation not permitted when stream is capturing`/aborted capture (documented in `patch_qsa_draft_metadata.py:5-17`) or capture graph-pool allocations and later wrong/static buffer contents.
- At 68K with block size 288 (step14 W4A16 config uses `mamba_ssm_dtype=bfloat16` → 288; current BF16 config uses 544), the page size remains one of warmed 544/288 so normal path is fine; any future config with 1088/other block size breaks capture warmup. Also warming 544 at 68K uses block_table width 128 in actual runs vs 8 in warmup; kernel has `table_width` in `do_not_specialize` (`qsa_shared_kv.py:21-28`) so no recompile for 128, but if specialization is tightened, 68K breaks.
**Safe fix proposal:**
- Derive page size list from the actual `cache_config.block_size`/KV cache spec (and/or from the first bound cache tensor before capture) rather than hardcoded {544,288}; include block-size variants (288/544/1088) in warmup or at least the resolved one.
- Warm shapes for every capture descriptor that `CudaGraphManager._capture_descs` will actually capture (derive from manager `_capture_descs` after pruning), not just `(q,1)` and `(q,max_reqs)`; assert readiness before capture and fail/disable QSA short-KV cleanly instead of falling back inside capture.
- Add explicit `assert not capturing or ready` guard with a clear error/log in `_try_fast_path`; in production, skip `orig` fallback during capture by pre-warming.
- Keep `QWEN4_QSA_SHARED_KV` gated by env (currently `register()` only installs QSA short-KV if env truthy at 794-810; `QSA_SHORT_FAST` alone does not).
**Graph capture safe:** Warmup allocations happen before `orig_capture` (`_install_qsa_shared_warmup_hook` wraps `capture` and runs before `prune_wrapper`/`orig_capture`) — good. The fallback-to-original inside capture is the capture-unsafe path; pre-warming is the safe mitigation.

---

### L-09 — MUSA QSA metadata rebuild/scalar store and draft in-place metadata (P1)
**Location:**
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/common/qsa_cache.py:468-567` (`_build_qsa_metadata_torch`; `int(query_start_loc_cpu[-1])` 483, `torch.empty` 545, **`k_start_loc[0] = 0` 550**, `torch.arange` 552, `searchsorted` 556, `k_work` copy 561-566), `570-579` (`build_qsa_metadata = _build_qsa_metadata_torch` on MUSA), `631-656` builder buffers, `658-731` build/max_seq_len 728.
- `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_draft_metadata.py:111-173` (`_update_k_work_metadata`; device-safe uniform q1 118-133; generic fallback 134-172), `175-291` (`_update_qsa_metadata`; uniform q1 207-219; visible_blocks 241-250; slots 252-287), `294-362` (class patch), `365-390` (install; env `QWEN4_QSA_INPLACE_DRAFT_METADATA`).
- `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py:824-829` (register only installs if env truthy), `run_phase2_w4a16_step14_numa.sh:14` sets `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`.
- `/usr/local/lib/python3.10/dist-packages/vllm/v1/worker/gpu/spec_decode/speculator.py:307-322` (`_configure_decode_metadata_update`; log message), `587-601` (`_update_draft_decode_metadata`); `/workspace/backups/step14_1024/server.log:504` logs `Attention backend(s) QWEN4_EXP_EXP_QSA_STATE cannot update draft decode metadata in place; falling back to rebuilding attention metadata eagerly.`
**Condition:** On MUSA, `build_qsa_metadata_torch` is always selected. `k_start_loc[0] = 0` is a scalar `__setitem__` on a GPU tensor which lowers to host->device memcpy on MUSA; per `patch_qsa_draft_metadata.py:5-17`, this is invalid during stream capture and can abort capture/startup. In current production, metadata build generally runs outside `torch.cuda.graph` during capture setup, but:
- draft decode with `supports_draft_decode_metadata_update=False` (`QWEN4_QSA_INPLACE_DRAFT_METADATA=0` in step14, and default register gate) takes `_multi_step_decode`/eager rebuild path (`speculator.py:318-322`, `587-601`), rebuilding QSA metadata per draft step. For MTP k=2 this is at least one rebuild per propose; for k≥3 every draft step; each rebuild runs `k_start_loc[0]=0`, allocates `torch.empty` + `arange` per compressed builder (10 target draft? draft QSA layers) and runs `searchsorted`/cumsum.
- If any metadata build occurs inside a captured region (e.g., future fused capture path or before/within `torch.cuda.graph`), the scalar store becomes a capture failure (`operation not permitted when stream is capturing`).
- `patch_qsa_draft_metadata.py` fixes the scalar store (`k_start_loc[:1].fill_(0)` 157) and uses device-only uniform q1 ops; however it doesn't refresh `metadata.max_seq_len` Python int (see L-13 below), and current env disables it.
**Symptom:** Current long-context/draft steps: extra metadata builds/allocs and host->device scalar copies per compressed layer per step; capture abort risk if build enters capture. At 68K, metadata builds also pass massive `max_seq_len` and allocate logical/visible buffers (max_tokens-sized, fixed) — main cost is rebuild frequency/host copy, not context-length proportional except `max_seq_len` field.
**Safe fix proposal (upstream/patch review only):**
- Replace `k_start_loc[0] = 0` with `k_start_loc[:1].fill_(0)` in `qsa_cache.py:550`; reuse `k_start_loc`/`work` scratch buffers on builder (as `patch_qsa_draft_metadata.py:311-324` does); replace host-side `int(query_start_loc_cpu[-1])` with a precomputed device/cpu value from metadata to avoid extra Python scalar work where possible (CPU tensor `.item()` is not a GPU sync, but still per-build).
- Enable `patch_qsa_draft_metadata.install()` in a reviewed startup path if the capture-safe in-place update is desired; ensure it is installed before `init_attn_backend` constructs QSA builders (`patch_qsa_draft_metadata.py:50-64`). Note register currently gates on env; step14 sets 0.
- Verify uniform q1 in-place path covers `num_reqs_padded`/padding (it does device `where`; tests in track D2), and add `max_seq_len` device-side or conservative handling.
**Graph capture safe:** Current scalar store is **capture-unsafe** by design; `patch_qsa_draft_metadata.py` path is capture-safe for uniform q1 (no `__setitem__`/host sync; only device elementwise copies). Generic path uses device fill/cumsum/searchsorted; verify MUSA supports these under capture if ever used.

---

### L-10 — `patch_qsa_dense` unwired; page-split block table expansion at 68K (P2)
**Location:** `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_dense.py:20, 66-96, 111-289` (install 111-289; eligibility 178-200; dense forward 221-284; strided page view 66-96).
**Condition:**
- `register()` never imports/calls `patch_qsa_dense.install()`; no non-self call sites found. Environment `QWEN4_QSA_DENSE` is unsets in current scripts (`run_bf16_best_tp4.sh:13`, `restore.sh:23`), so this path is currently inert. If enabled externally:
  - `_FAST_LIMIT=2051`; `dense = _capturing() or max_seq <= 2051` (200). Long-context eager uses original sparse path (safe fallback), but capture captures dense FlashAttention and relies on dispatch guard to prevent long-context replay.
  - `_install_strided_page_view` (`_get_new_kv_cache_strided`) splits old page size by `new_p_size=16` (requires old page divisible by 16; 544/288/1088 are). It expands the **entire** block table: `old_page_ids.to(long)`, `torch.arange(pages_per_old_page)`, `expanded_page_ids.reshape(batch, -1)` at lines 91-94. At `max_model_len=69,632`, old block table width 128 (544) → new width `128*34=4,352` (288: 242*18=4,356), allocated/reshaped every forward even when actual context <=2051 uses only 4 pages. This allocation happens on the dense path; if dense path is captured (short-context graph), it is inside capture.
  - `patch_qsa_dense` uses `FlashAttentionImpl.forward` with original `attn_metadata.block_table` shape? It returns `new_block_table` through `vi._get_new_kv_cache`; verify FlashAttention expects original vs expanded width. At 68K, expanded table is large and D2D/alloc overhead.
  - `_install_lbnhc_layout` changes QSAStateBackend supported layouts to LBNHC when `QWEN4_KV_LAYOUT_LBNHC=1`; current layout in layout_harness is BLNHC; not context related but config coupling.
**Symptom:** If wired at 68K: extra block-table expansion allocation (~64×4,352×4B =1.1 MiB per call, plus temporary long/arange) per QSA layer per forward; potential capture graph-pool allocation; dense replay >2051 would be wrong if guard missed (see L-03). If left unwired: no effect, but `QWEN4_QSA_DENSE=1` silently does nothing.
**Safe fix proposal:**
- Decide whether to keep or delete; if wiring, install in register before capture and document ordering.
- Slice block table to `cdiv(max_seq_len, page_size)` needed pages before expanding; compute expanded table into a preallocated buffer or as_strided view; avoid per-forward allocations inside capture.
- Add `max_seq_len <= output_width` check in eager; keep dispatch guard; do not rely on `_capturing()` alone.
**Graph capture safe:** Current dense path with per-call `torch.empty`/`arange` inside capture is risky; preallocate/slice before capture. Host eligibility checks are safe.

---

### L-11 — HC/QSA HC M>1024 fallback and QSA epilogue per-call allocations (P2)
**Location:**
- `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/hc_fused.py:29-36` (`_MAX_M_SMALL=8`, `_MAX_M_LARGE=1024`), `132-154` (`hc_supported` rejects `M > max_m`), `380-416` (`hc_fused_site_cached`; per-call `torch.empty` for block_input/hidden_out/inj_out lines 398-400; cached xn/lora/gate 361-367), `428-437` workspace bytes.
- `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/patch_hc_qsa_fused.py:5-8` doc M<=1024, `80-100` guard, `183-268` `_fast_project_qkv_gate` (allocates q_out/gate_out/k_out/v_out lines 239-240,255-256; no M cap), `293-316` install.
- `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/qsa_epilogue.py:58-135` (`qsa_supported`; `max_m: int | None = None`, only checks shapes, **not** `cos_sin_cache.shape[0] > max position`), `138-293` (per-call outputs).
- `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/qsa_epilogue.mu:55-146` (`norm_rope_head`, cos_sin_cache index `pos*stride+lane` 109-110), `148-245` kernel (runtime kv_block_size, slot bounds 179-189), `247-288` launcher.
**Condition/symptom:**
- HC fused path accepted only `M <= 1024`. Long-context prefill with `max_num_batched_tokens=4096` has `M=4096` per chunk, so **all prefill chunks fall back to original HC kernels** (no fusion for TTFT). Decode M=192/64/3 works for any context (context independent), but if long context eager disables graphs, HC still runs fused with per-call allocations; fine for latency, not wrong.
- QSA epilogue has **no M cap**: it runs during prefill at M=4096 (and at M=69,632 if unchunked) allocating `q_out` + `gate_out` for all M tokens per QSA layer (`M*4*256*2` bytes each; at 4096 ≈8.4 MiB each, ~16.8 MiB/layer; at 69,632 ≈285 MiB/layer), plus kv write. These allocations are per QSA layer per prefill chunk; if capture ever includes them (short-context decode capture M=192: ~0.4 MiB each, okay), and if long-context M grows they increase churn/OOM risk.
- `qsa_epilogue.mu` reads `cos_sin_cache[pos...]`; config `max_position_embeddings=1,048,576` makes 68K safe, but if max position is overridden lower, OOB read (same for `indexer_qsa.apply_qsa_rope` and short-min kernel). `qsa_supported` doesn't check `cos_sin_cache.shape[0]`.
- HC/QSA is gated by `QWEN4_TRACKF_HC_FUSED`/`QWEN4_TRACKF_QSA_EPILOGUE` (`__init__.py:878-891`); step14 enables HC only, unsets QSA epilogue; current best BF16 script does not enable HC/QSA.
**Safe fix proposal:**
- Raise/parameterize HC `max_m` if a larger M kernel is validated; otherwise document prefill fallback and keep decode fusion. Preallocate outputs per shape or provide `_into` variants in `patch_hc_qsa_fused` for capture safety.
- For HC/QSA QSA epilogue, either cap `max_m` to validated capture/decode sizes (fallback for prefill) or preallocate/reuse q/gate/k/v buffers per shape; add `cos_sin_cache.shape[0] >= model_config.max_position_embeddings` (or max position) guard.
- Add `max_model_len`/cos rows sanity check in plugin startup.
**Graph capture safe:** HC kernel itself is capture-safe per report/test, but `torch.empty` inside `hc_fused_site_cached` and QSA epilogue outputs are graph-pool allocations; on MUSA currently test `test_qsa_epilogue.py` exercises alloc-inside-capture, but safe design is preallocation. Prefill is eager; no graph capture issue if not captured. No host scalar sync in normal path.

---

### L-12 — fused GDN GDN fast path has no context threshold; check allocation/capture nuance (P2)
**Location:** `/workspace/qwen4_moe_plugin/track_c_fast_gdn/integration_patch.py:32` (`MAX_T=8`), `35-47` (`_is_state_layout_ok`), `50-126` (`can_use_full_fusion`), `129-194` (`try_full_fused_forward`; `core_attn_out = torch.zeros` lines 178-182), `197-219` install; `/workspace/qwen4_moe_plugin/track_c_fast_gdn/fast_gdn.py:9-11,56-90,115-180` (qmax/state layout checks).
**Condition:** Guard requires pure spec-decode metadata (`num_prefills==0`, `num_decodes==0`, `num_spec_decodes>0`), fixed head/conv/state shapes, `qmax<=8`, `state_len >= qmax+2`, 16-byte state stride alignment. **No sequence-length threshold**, so long-context decode (>2048/32K/64K) continues to use fused GDN when target/draft fall back to eager; this is good and not a cliff. Context-dependent fallback is only when a batch contains prefills (`num_prefills != 0`), which happens for mixed prefill/decode batches or long-context prefill chunks; then original GDN runs (prefill path, TTFT).
**Symptom:**
- No incorrectness at 68K; only graph/eager difference: when QSA guards force eager for >2051, GDN still runs fused GDN per layer in eager mode. `torch.zeros` allocation per layer per call (~192×hv×128×2 bytes; hv=2 local TP4 => ~98 KiB/layer; 30 layers ~3 MiB/step) is small but per-step allocator traffic; if GDN fast path runs during MUSA graph capture (dummy spec-decode capture metadata has num_spec_decodes>0), `torch.zeros` is inside capture.
- If `num_speculative_tokens` raised >8 or conv state `state_len < qmax+2`, guard falls back cleanly (no crash) — relevant if changing MTP config.
**Safe fix proposal:**
- Replace `torch.zeros` with a preallocated/reused output buffer (or `torch.empty` plus kernel writes; kernel writes all output rows/heads? verify) and warm pre-capture; preserve fallback for MUSA capture if allocation not graph-safe.
- Keep `MAX_T=8` consistent with `num_speculative_tokens` limits; add explicit log/metric when guard falls back due to `num_prefills` or shape so long-context mixed batches are observable.
- Ensure install order before model construction/forward; `integration_patch.install()` monkeypatches `QwenGatedDeltaNetAttention.forward_cuda` (`197-213`), which is independent of QSA patch order.
**Graph capture safe:** Kernel is reported capture-safe (`REPORT.md:146-154`); output allocation should be hoisted/verified before capture. No host scalar sync in hot path besides Python shape checks.

---

### L-13 — Hardcoded thresholds/warmup vs model/indexer budget config (P2 drift)
**Location:** `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_fast.py:27, 204-231`; `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/__init__.py:404,435,530-531,590`; `/workspace/qwen4_moe_plugin/track_b_fast_qsa/qsa_idx_short_min.py:51,248-416,471-499`; `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_dense.py:20`.
**Condition:** Current model config has `indexer_budget=2048`, `compress_ratio=4`, `indexer_head_dim=128`, `head_dim=256`, `indexer_n_heads=4`, `indexer_kv_heads=1`, `max_position_embeddings=1048576`. Several constants hardcode derived values:
- `patch_qsa_fast._FAST_LIMIT=2051`; `_qsa_fast_fill_enabled` rejects if `out_width < _FAST_LIMIT` (213) and uses 2051 threshold (229), not `output_width`; `_qsa_indexer_forward_short_fast` passes `int(self.output_width)` to `_launch_short_fill` (416), so if `token_topk` changes (e.g., increased for 68K quality), `max_seq_len` threshold stays 2051 and `out_width` changes; short-context full-visible range becomes wrong/incomplete. If `token_topk` reduced below 2048, `out_width<2051` disables fast fill entirely.
- `qsa_idx_short_min.warmup_indexer_short_min` hardcodes `cos_cache (40960,64)`, `out (1,2052)`, `out_width=2051`, `raw_page=8`, `comp_page=136`, `ROTARY_HALF=32`, `HEAD_DIM=128` (lines 476-496). Runtime `short_min_eligible` accepts any `token_topk %4 ==0`, `compress_ratio==4`, `index_head_dim==128`, and computes `out_width=token_topk+3` (273); if `token_topk` changes, the Triton kernel `OUT_WIDTH` constexpr differs from warmed kernel → JIT during capture or fallback; also `_MAX_SHORT_SEQ=2048` not derived from output_width.
- `qsa_idx_short_min` requires both `QWEN4_QSA_SHORT_FAST=1` and `QWEN4_QSA_IDX_SHORT_MIN=1` (`_env_enabled` 221-227); register only installs it inside QWEN4_QSA_SHARED_KV truthy block (`__init__.py:794-810`). Setting IDX_SHORT_MIN alone (or with SHARED_KV=0) does nothing.
- `QWEN4_QSA_FAST_MAX_SEQ` env (init.py:435) is dead; all active paths ignore it (L-02).
**Symptom:** Current config (2048/4) works; any config change to indexer budget/ratio/head dimensions or block size (e.g., trying bigger top-k for 68K or future model) silently uses stale 2051 threshold, wrong `out_width` warmup, or JIT inside graph capture. `page_size=128/256?` short-min runtime checks `head_dim==128`, raw_page>=4, comp_page>=1; okay for current 544/288 but warmup values fixed.
**Safe fix proposal:**
- Derive `full_visible_max = token_topk + compress_ratio - 1` from model config and pass as runtime/kernel constexpr consistently; warm kernels for actual `output_width` (and optionally `raw_page/comp_page` though `do_not_specialize` covers them).
- Make `_qsa_fast_fill_enabled` compare `max_seq_len <= out_width` and `out_width >= max_seq_len` rather than fixed 2051; use `out_width` in eligibility and guard.
- If indexer budget can change for 68K, update `topk_indices_buffer` width automatically (already via `packed_output_width`), and re-warm `qsa_idx_short_min`/fast-fill kernels for the new `OUT_WIDTH`.
- Update docs/tests (`test_idx_short_min*.py`, `layout_harness.py`) to use config-derived thresholds.
**Graph capture safe:** Constants affect kernel compilation/grid; any change requires recompile/warmup before capture. Avoid Triton JIT inside capture by warming actual output_width.

---

### L-14 — Generic vLLM sparse-indexer metadata/config notes (P3)
**Location:** `/usr/local/lib/python3.10/dist-packages/vllm/model_executor/layers/sparse_attn_indexer.py:410-485, 582-661, 856, 889-899`; `sparse_mqa_indexer.py:124`; `v1/attention/backends/mla/indexer.py:920-930, 1316-1410, 1506`; `envs.py:62,1107-1108`.
**Findings:**
- `sparse_attn_indexer` profiling dummy reserves `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` bytes (line 476-478); actual path chunks logits by same budget; decode paged logits passes `max_model_len` (856); `topk_indices_buffer` is max_num_batched_tokens-sized. `sparse_mqa_indexer.py:124` also uses budget.
- `mla/indexer.py:920-930` computes workspace as `max_model_len * factor`, i.e., grows with max_model_len (for other MLA models; not Qwen4Exp custom QSA).
- Qwen4Exp uses custom `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` and `common/qsa_cache.py`, **not** these generic sparse indexer layers. Setting `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (currently in scripts) globally reduces both Qwen4 QSA prefill workspace and any generic sparse-indexer workspace; if future models use generic sparse indexer at 68K, review their workspace factor and top-k buffer sizing separately.
**Symptom:** If generic sparse indexer were used at 68K with default 512 MB budget and large max_num_batched_tokens, logits/workspace may allocate hundreds of MB/GB; not observed on current Qwen4 path. `sparse_attn_indexer.py` `topk_indices_buffer` rows scaling is same max_num_batched_tokens memory rule as L-07.
**Safe fix proposal:** Keep `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (or lower for memory) in 68K profiles; if enabling generic sparse MLA, budget workspace separately and audit `max_model_len` scaling. No action needed for Qwen4 unless code path changes.
**Graph capture safe:** Generic paths allocate workspaces; follow same pre-warm/preallocate rule; not active in Qwen4 QSA FULL graphs.

---

### L-15 — Rotary/cos cache and capture metadata `max_seq_len` cautions (P3)
**Location:** `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/indexer_qsa.py:47-48` (`cache[positions]`), `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/qsa.py:455-460` (`get_rope(max_position=config.max_position_embeddings)`), `rotary_embedding/base.py:94-100` (`_compute_cos_sin_cache` arange(max_position_embeddings)`), `v1/worker/gpu/model_states/mamba_hybrid.py:256-261` (`for_capture: max_seq_len=self.max_model_len`), `default.py:196-201`.
**Findings:**
- `max_position_embeddings=1,048,576` in `config.json:76`; cos/sin cache covers 68K; size 1,048,576×64 bf16 =128 MiB (shared via `_ROPE_DICT` cache in `get_rope` across layers with same key). **No rotary/cos_sin_cache size change is required for 68K** as long as this config stays >= max_model_len. If deployment uses an hf override reducing max_position below 68K, QSA RoPE (`indexer_qsa.py:47-48`), HC/QSA (`qsa_epilogue.mu:109-110`), and short-min (`qsa_idx_short_min.py:193-196`) read OOB.
- **Capture metadata `max_seq_len = self.max_model_len`** for dummy capture (`mamba_hybrid.py:257-259`, `default.py:197-199`; speculator capture uses max_model_len in `draft_max_seq_len` initial `speculator.py:120` and `_build_uniform_attn_metadata` max_seq_len 392). This is why any eager check `side.max_seq_len <=2048` or `max_seq_len <=2051` must have an explicit `capturing` exemption; otherwise capture would take native/sparse path and allocate/JIT inside graph. Document this invariant for all future patches.
- `patch_qsa_fast` guard threshold uses `computed+scheduled` upper bound from numpy; good. Speculator guard `upper[:num_reqs].max().item()` is on CPU tensor (`seq_lens_cpu_upper_bound`) so no GPU sync; `.item()` still host Python overhead, outside graph. Do not move this to GPU tensors without redesign.
- `mrope` positions: model returns `positions` expanded [3, ...] (`model.py:927-933`); `RopeState.prefill_positions` width max_model_len must cover 68K; positions tensor [3,max_tokens+1] int64 sized max_tokens; QSA cache `logical_positions` int64; no int32 overflow at 68K (`int32` max 2.1B).
**Safe fix proposal:** Keep `max_position_embeddings >= 69632`; add startup guard comparing max_model_len/rotary cache rows; document capture exemption; keep CPU upper-bound computation outside graph.
**Graph capture safe:** Rotary/cache reads are device kernels with runtime position values; no host scalar ops. Capture metadata high max_seq_len is safe as long as capture uses device-dependent path and dispatch guard prevents replay at long context.

---

## 3. Buffer Sizing / Block Arithmetic at 40K vs 68K

| Item | Formula / location | 40,960 (BF16 544 block) | 69,632 (544 block) | 69,696 (W4A16 288 block) |
|---|---|---|---|---|
| Main/compressed block-table pages | `cdiv(max_model_len, block_size)` (`model_runner.py:640-650`) | 76 | 128 | 242 |
| Compressed states/page | `block_size / tokens_per_state(4)` (`qsa_cache.py:851-883`) | 136 | 136 | 72 |
| QSA decode logits columns (`page_table_width × page_size`) | `ops/qsa_indexer.py:747` | 10,336 | 17,408 | 17,424 |
| Decode logits `[192, cols]` fp32 + MUSA masked same | `748`, `786` | 2×7.57=15.1 MiB/layer | 2×12.75=25.5 MiB/layer | 2×12.76=25.5 MiB/layer |
| Decode split-K partial `[8,192,4,256]` fp32/layer | `ops/qsa.py:688-702`, config 593-595 | 6.29 MiB | 6.29 MiB | 6.29 MiB |
| Prefill `logits_width` | `ceil(ceil(max_seq/4)/64)*64` (`qsa_indexer.py:853`) | 10,240 | 17,408 | 17,472 |
| `rows_per_chunk` at `MAX_LOGITS_MB=64` | `64MiB/(width*4)` (`858-859`) | 1,638 | 963 | 959 |
| MUSA masked workspace/chunk (chunk_rows=min(4096,rows_per_chunk)) | `877-879` | 64.0 MiB | 63.9 MiB | 63.9 MiB |
| Prefill `logits_workspace` (budget = max(MB, page row*4)) | `872-873` | 64 MiB | 64 MiB | 64 MiB |
| Total prefill temp at MB=64 (masked+ws+scores/idx) | | ~137.6 MiB | ~133.6 MiB | ~133.6 MiB |
| Total prefill temp at default MB=512 (chunk_rows=4096) | | ~696 MiB | ~808 MiB | ~808 MiB |
| Prefill subchunk launches (chunks × ceil(4096/rows_per_chunk) × 10 layers) | `qsa_indexer.py:902-927` | 10 chunks × 3 × 10 = 300 per prompt | 17 × 5 × 10 = 850 per prompt | 17 × 5 × 10 = 850 per prompt |
| `topk_indices_buffer` 11 QSA layers | `11 × max_tokens × 2052 × 4 B` (`qsa.py:541-555`) | 352.7 MiB @4096 | 5.86 GiB @69632 | 5.86 GiB @69632 |
| MTP hidden buffer | `max_tokens × 8192 × 2 B` (`model.py:501-505`) | 64 MiB @4096 | 1.06 GiB @69632 | 1.06 GiB @69632 |
| QSA metadata builder buffers | ~24 B/token/builders (`qsa_cache.py:631-656`) | few MiB | tens MiB | tens MiB |
| Host `all_token_ids` UVA | `64 × max_model_len × 4 B` (`states.py:37-42`) | 10.5 MiB | 17.8 MiB | 17.8 MiB |
| Host `RopeState.prefill_positions` | `64×3 × max_model_len × 4 B` (`mm/rope.py:44-54`) | 31.5 MiB | 53.4 MiB | 53.4 MiB |
| Main+side KV capacity per request (full 68K) | ~128 blocks × block stride (layout log ~6.51 MB/block for 10GiB/1649 blocks) | ~76 blocks (~0.49 GiB) | 128 blocks (~0.83 GiB) | 242 blocks? block size 288 layout differs; must size with accurate KV config |

Notes:
- 32K prefill: width 8,192; `rows_per_chunk` at 64 MB = 2,048; 8 chunks; ~16 subchunk launches/layer.
- 68K prefill: width 17,408; `rows_per_chunk` 963; 17 chunks (4096 exactly); 85 subchunk launches/layer → **5.3× launches**, and O(N²) mask/topk column work.
- W4A16 step14 `--hf-overrides mamba_ssm_dtype=bfloat16` halves mamba state page → block size 288 (`server.log:486-492`); BF16 config mamba_ssm_dtype float32 → block size 544. Both 544 and 288 are deliberately warmed by QSA short-KV; other configs (e.g., 1088 in `vllm_w4a16_tp1_pinned_e0.log:161`) are not.
- `max_model_len=69632` is exact multiple of 544 (128 pages); for block 288, use 69696 (242×288) or accept next page rounding; for `max_model_len` with output headroom, choose next multiple accordingly (73984=136×544; 73728=256×288; ensure >= prompt+max_tokens+spec).

---

## 4. vLLM Config Knobs for 68K Contexts

| Knob | Current | Needed / Recommendation for 68K | Notes / risk |
|---|---|---|---|
| `--max-model-len` | 40960 (`run_bf16_best_tp4.sh:18`, `run_phase2_w4a16_step14_numa.sh:20`) | **>= 69632 + output max + speculative headroom**; e.g., 69,632 if prompt ≤~69,630 and block 544; 69,696 (242×288) for W4A16/288; 73,984 (136×544) / 73,728 (256×288) for prompt+output headroom | Hard scheduler cap (`scheduler.py:716-721`), spec position clamp (`speculator.py:844-848,940-948`). Restart/recompile because block-table width and Triton `PAGE_TABLE_WIDTH` constexpr change. |
| `--max-num-batched-tokens` | 4096 | **Keep 4096** for 68K; consider 8192/16384 only if memory math allows (see L-07) | Raising to 69,632 adds ~5.86 GiB topk + 1.06 GiB MTP hidden per GPU; also increases metadata/input buffers. Chunked prefill path at 4096 already yields 17 chunks; QSA prefill O(N²) work remains. |
| `--max-num-seqs` | 64 | Keep 64 for decode throughput; for 68K long request workloads, accept lower concurrency/preemption or reduce | At 68K each request needs ~128 main/compressed pages; KV pool capacity (`num_blocks` ~1649 at 10GiB layout) may not hold 64 full 68K requests (~128×64=8192 blocks needed); scheduler will preempt/queue. |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 64 (scripts line 9/10) | **Keep 64** (or consider 32 for memory margin) for 68K | Default 512 (`envs.py:62,1107-1108`) yields ~808 MiB temp per prefill indexer call at 68K/4096; also affects generic sparse indexer paths (`sparse_attn_indexer.py:476`, `sparse_mqa_indexer.py:124`). |
| `--block-size` (user) | 32 | Keep 32; rely on platform hybrid alignment to 544 (BF16/fp32 mamba) or 288 (W4A16/mamba bf16); do not override to non-multiple-of-16 | Effective page size determines QSA logits columns and QSA short-KV warmup specialization (`interface.py:1091-1105`; layout/server logs). QSA short-KV warms only 544/288; 1088 config needs additional warmup. |
| `--gpu-memory-utilization` | 0.78 | Re-measure with longer max_model_len block tables/KV; may need lowering for KV headroom or W4A16 | max_model_len grows host UVA buffers only ~24 MiB; runtime long-context logits/sparse workspaces and KV demand are bigger factors. |
| `--max-position-embeddings` / hf override | config 1,048,576 | Keep ≥ max_model_len; do not override downward | Safe for 68K currently; cos_sin cache ~128 MiB shared via `_ROPE_DICT`. |
| `--language-model-only` | set | Keep set to avoid `deepstack_input_embeds` max_tokens scaling (`model.py:1037-1045`) and vision tower | |
| `cudagraph_capture_sizes` | [3,64,192], max 192 | Keep [3,64,192] ≤ max_num_batched_tokens; do not increase for prefill | Capture shapes are token counts; increase only if decode MTP config changes; block table/Triton width changes require recapture/recompile. |
| `QWEN4_QSA_FAST_MAX_SEQ` | dead in active patch; default2051 | Either wire to patch_qsa_fast/QSA short-KV/short-min or remove; derive from `indexer_budget+compress_ratio-1` | Currently only read by dead `_patch_qsa_short_circuit` (L-02). |
| `QWEN4_QSA_SHARED_KV` / `QWEN4_QSA_IDX_SHORT_MIN` | best BF16 script unset; step14=1/1 | Long-context >2048 is unaffected (these are short-context only); ensure guard behavior fixed per L-01/L-08 before using at 68K | These paths are bypassed >2048/2051 by guard; risk is if guard lost or capture dummy not exempt. |
| `QWEN4_QSA_INPLACE_DRAFT_METADATA` | 0 in step14; default register gate | Enable only after verifying capture-safe patch; otherwise expect eager metadata rebuild log (`server.log:504`) and `qsa_cache.py:550` scalar store per draft step | Ideally apply scalar-store fix in vLLM metadata builder too. |
| `--speculative-config num_speculative_tokens` | 2 | Keep 2 unless testing; increasing beyond 4 can change raw ring capacity (`qsa_cache.py:851-869`: span=ratio+k; capacity must divide block_size; e.g., k=5 → capacity12 fails 544%12) and GDN qmax>8 guard | Additional memory/capture shapes; at 68K keep k=2 for headroom. |

Additional config/launch considerations:
- `QWEN4_MUSA_GRAPH_SYNC` / `MUSA_ENABLE_LLC_OPT` etc do not address long-context correctness; current best script uses `QWEN4_MUSA_GRAPH_SYNC=${...:-0}` which disables per-replay stream sync; if changing graph/capture paths for 68K, re-validate graph replay and consider `QWEN4_MUSA_GRAPH_SYNC=1` for safety debugging.
- `QWEN4_QSA_DENSE`, `QWEN4_QSA_FUSED_QKNORM` are unset in current scripts; QSA dense install is not wired (L-10); fused QKNORM installs via `patch_qsa_fast` if env set, but on MUSA `use_fused_pre_indexer=False` (`indexer_qsa.py:74-82`) so `use_fused_qsa_prepare` remains False; HC/QSA QSA epilogue expects unfused path (`patch_hc_qsa_fused.py:189-190`).

---

## 5. Integration Order & Dependencies (Review / Future Patch Landing)

Current `qwen4_moe_plugin_impl/__init__.py:register()` order:
1. `_maybe_disable_mp22_fused_moe()` 703
2. Aliases: transformers AutoConfig (707-716), vLLM ModelRegistry (718-725), models config verifiers (727-739), Engram aliases (741-748), breakable cudagraph arch defaults (750-760)
3. PLE patches: UVA sync (762), pinned host (763), sync lookup (764)
4. Local argmax (765-770)
5. Speculator prefill graph prune (771) → sets `_QWEN4_IN_CAPTURE` in capture wrapper; target graph prune (772)
6. QSA fast patch install (773-778): capture flag (CudaGraphManager.capture), `QSAIndexer.forward` replacement, dispatch/runner/speculator guards. Must run before any model capture/runner execution; it wraps `CudaGraphManager.capture`, so it must run before any graph manager capture (prune wrappers call original Model/Speculator capture which calls `super().capture` dynamically and therefore picks up patched base capture; verified).
7. PLE/norm (779-784), W4A16 (786-791)
8. QSA short-KV block (794-812): only if `QWEN4_QSA_SHARED_KV` truthy; imports `patch_qsa_shared_kv.install()` (wraps `Qwen4ExpQSAFlashAttentionImpl.forward_qsa`), installs warmup capture hook (`_install_qsa_shared_warmup_hook`, wraps `ModelCudaGraphManager.capture` and `SpeculatorCudaGraphManager.capture` **outside** prune wrappers), then if `QWEN4_QSA_IDX_SHORT_MIN` truthy installs `qsa_idx_short_min.install()` (wraps current `QSAIndexer.forward`, which is patch_qsa_fast's forward). Order matters: shared-KV install before warmup hook; short-min after QSA forward replacement.
9. fused GDN (813-823): `integration_patch.install()` patches `QwenGatedDeltaNetAttention.forward_cuda`; independent of QSA order, should be before model construction/forward. 
10. Draft metadata (824-829): installs class-level patch on `QSAMetadataBuilder`; **must run before `init_attn_backend` constructs QSA metadata builders** (`patch_qsa_draft_metadata.py:50-64`). Current register does it after QSA/TrackB/C but before engine/model init in practice; if any plugin import/init moves model construction earlier, this order breaks. Note current env default gate means it is skipped unless env set.
11. MTP draft topk (830-835), fast tokenizer (836-841), fused local argmax (842-848), shared-expert small (849-859), shared-expert 1D (860-870), Draft EOS mask (871-877)
12. HC/QSA (878-891): installs GatedResidual mix/combine_and_mix hooks and Qwen4ExpQSAAttention._project_qkv_gate/forward + do_kv_cache_update hooks. Must be after model/QSA classes importable (`_install_qsa` imports model first); before model forward/capture. If combined with patch_qsa_fast, HC/QSA `_fast_project_qkv_gate` checks `use_fused_qsa_prepare` (false on MUSA) and writes KV cache in epilogue; ensure hook ordering with QSA short-KV shared-KV (shared KV reads KV cache in `forward_qsa` after epilogue write; okay) and QSA draft metadata (HC/QSA is forward runtime, independent).
13. Profiler (892-897), MUSA graph sync (898), MTP draft draft W4A16/FC/sync mode (899-932).

**Recommendation for a reviewed patch series (no edits made):**
- Land L-01/L-03/L-02 guard unification first (central derived `full_visible_max`, capture-exempt QSA short-KV check, dispatch coverage assertion), then L-04 config/startup validation, then L-05/L-06 performance/memory workspace changes, then L-08/L-09 capture warmup/metadata, then HC/QSA/C optional tuning. Each patch must preserve `register()` ordering above; do not move `patch_qsa_fast.install()` after any graph capture; keep `patch_qsa_draft_metadata` before builder construction.

---

## 6. Verification Plan (CPU/static now; GPU later, not executed here)

Static/CPU checks:
- Assert every path deriving short threshold uses one function of `(token_topk, compress_ratio)`; grep for `2048|2035|2051` should leave no unexplained constants (except documented conservative policy/tests).
- Unit-test `_qsa_fast_fill_enabled` with missing `max_seq_len`, 0, 2048, 2051, 2052, 40960 and capture flag on/off.
- Unit-test QSA short-KV `_try_fast_path` guard matrix: guard None/2048/2049/2051/40960 × capturing True/False × side.max_seq_len short/long; ensure non-capturing None rejects; capturing dummy allowed.
- Verify `_patch_qsa_long_context_eager` either reachable from `register()` or absent (no dead code/asset expectation).
- Inspect `_capture_descs` after prune for target/target prefill/draft decode managers and compare to warmup shapes; assert every `(q_len,num_rows,max_reqs)` warmed.
- Verify config check `max_model_len <= max_position_embeddings`, `max_model_len` alignment vs resolved block size, `max_num_batched_tokens` memory estimate <= GPU budget, `cudagraph_capture_sizes <= max_num_batched_tokens`.
- Static arithmetic script (CPU) for 69,632: logits columns/workspace bytes, topk/mtp/vit buffers; print table.
- Check `QSAForwardMetadata.max_seq_len` refresh/invariance for in-place draft metadata; simulate padded FULL replay.

Future GPU (explicitly outside Track L; schedule separately):
- Startup/capture test at `max_model_len=69632` (544) and `69696` (288) with QSA short-KV off/on, verify no `operation not permitted when stream is capturing`, no QSA shared/short fallback logs during capture; verify long-context eager >2051 uses native sparse path, <=2051 uses fast/shared; verify quality/TTFT at 32K/68K.
- Memory regression for `topk_indices_buffer`/MTP hidden at 4096 vs attempted larger tokens; test `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` vs default.

---

## 7. Notes / Non-Actions
- No files outside `/workspace/qwen4_moe_plugin/track_l_audit/` were modified; no plugin/backups/models/bench/service edits; no MUSA jobs/GPU usage.
- `max_model_len`/rotary: current checkpoint `max_position_embeddings=1,048,576`, so no rotary cache enlargement is needed for 68K; only launcher `--max-model-len` and dependent block tables/positions need raising.
- The 2035 value in `__init__.py:590` is dead; do not treat it as active. The active short/full-visible boundary for the current indexer (`token_topk=2048`, `compress_ratio=4`, `output_width=2051`) is 2051; QSA short-KV/short-min conservatively use 2048.
- All fix proposals are advisory for a future review patch; no static runtime mutations were applied.
