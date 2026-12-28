# dynamic QSA indexer — QSA Indexer GPU-dynamic short/long path (MUSA S4000, GPU0)

Files (all under `/workspace/qwen4_moe_plugin/track_j1_qsa_indexer/`):

| file | role |
|---|---|
| `qsa_dynamic_indexer.py` | env-gated replacement `QSAIndexer.forward` + Triton kernels |
| `integration_snippet.py` | one-call installer + env/integration snippet |
| `test_qsa_dynamic.py` | correctness vs original non-graph reference + graph capture/replays |
| `test_extra.py` | page_size 288/544/576, prefill>2048 fallback, M=256 env budget, skip_topk |
| `bench_qsa_dynamic.py` | per-layer + 10-layer captured-graph timing, component breakdown |
| `test_66560.py` | focused 3072/32768/66560 exactness check |
| `log_*.txt` | captured test/bench logs |

## Root causes found

1. `qwen4_moe_plugin_impl/patch_qsa_fast.py::_qsa_fast_fill_enabled` treats
   `_is_capturing_context()` as True for every captured decode, so MUSA graph
   capture records the short dense-fill only (no scoring/selection). Its
   `_install_dispatch_guard` / `dp_utils.dispatch_cg_and_sync_dp` wrappers call
   `_guard_requires_eager()` built from CPU `max_seq_len` (guard > 2051) and
   force eager on long context. `_install_runner_guards` and
   `_install_speculator_guard` compute the guard from host metadata
   (`num_computed_tokens_np`, `seq_lens_cpu_upper_bound`).
2. `qwen4_moe_plugin_impl/__init__.py::_patch_qsa_short_circuit` /
   `_patch_qsa_long_context_eager` (lines 407-598) branch on host
   `max_seq_len`/`computed+scheduled` and set `decode_graph_eligible=False`,
   `uniform=None` for `max_seq > threshold` (dead code in current register path
   but the same host-guard design; our install unwraps `_qwen4_long_guard` if
   present and replaces `patch_qsa_fast._guard_requires_eager` with False).
3. QSA short-KV `track_b_fast_qsa/patch_qsa_shared_kv.py` dense shared-KV guard uses
   host `_guard_get()` only; during capture dummy run the guard is `None`, so a
   short-captured graph records the dense shared-KV attention kernel, which is
   wrong on long replay (>2048 sparse required). This module fixes the
   **indexer/topk buffer** side only; attention must use Triton sparse QSA's GPU-dynamic
   sparse reader (or another GPU-side dense/sparse switch) so the same graph is
   valid for both.
4. vLLM `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`:
   - `qsa_select_paged_decode` allocates `logits`, `masked`, `scores`,
     `indices` every call on MUSA; `_qsa_topk_musa` uses torch.topk over the
     full padded `page_table_width * page_size` columns (not truncated to
     `visible_blocks`), costing ~1.17 ms/layer at 64K.
   - `_qsa_mqa_paged_uniform_kernel` uses `tl.dot(keys, query)` with
     N=16 (`DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED`) on MUSA; measured
     6.48 ms/layer at 64K (only ~50 GB/s vs ~660 GB/s load-only), while the
     elementwise path reaches ~1.1 ms/layer.
   - `qsa_select_paged_prefill` has CPU `max_seq_len` logits_width/chunk logic;
     left on the original fallback for prefill (verified 66560 prefill works
     with `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`).

## Implementation (`qsa_dynamic_indexer.py`)

Env gate: `QWEN4_QSA_DYNAMIC_INDEXER=1`. `install()` snapshots the previous
`QSAIndexer.forward`, replaces it, and neutralizes patch_qsa_fast's host guard.
Eligibility is shape/layout-only (no host `max_seq_len` read, no `.item()`, no
host sync): uniform decode only (`num_prefills==0`, uniform
`decode_query_len in 1..5`, `num_decodes*q_len==M`), unfused prepare, BF16
side caches, indexer 4 heads/1 kv/128 dim, token_topk=2048, compress_ratio=4,
neox rotary_dim=64 BF16 cos cache, `rope_position_cache is None`. Everything
else falls back to the previous forward (prefill / unsupported layouts).

Single captured graph launches, per layer (same kernels for all seq lengths;
GPU predicates select short vs long per row):

1. `_qsa_cache_update_kernel` (per token row): bit-exact raw ring store +
   compressed group average + k RMSNorm + first-position RoPE + compressed
   cache store (same arithmetic as QSA short-KV `qsa_idx_short_min`, verified
   bit-exact against original unfused path).
2. `_qsa_q_prepare_kernel` (per token row): **only if** comp logical position
   >= 2048; Gemma RMSNorm + partial neox RoPE for 4 Q heads; short rows return
   immediately. Pairwise/tree head sum in score kernel matches original
   `tl.sum` bit-for-bit.
3. `_qsa_score_kernel` (grid `(num_reqs, cdiv(columns, BN))`): short requests
   return before scoring; long requests read each compressed key tile once
   and produce scores for all `q_len` token rows (`max(dot,0)` per head,
   `(h0+h1)+(h2+h3)` head tree sum), storing request-relative scores into
   persistent `logits [M, columns]` f32. All page/table/stride dims are
   **constexpr** (runtime scalars caused a 20x slowdown on MUSA: 26ms -> 1.20ms).
4. `_qsa_radix_pass_kernel` ×4 (`shift=28,24,20,16`): all-GPU 4-bit radix
   select of the 512th-largest monotonic float key per row; 16-bin
   comparison histogram (Triton `tl.histogram` crashes on this MUSA build).
   Short rows (pos<2048) return immediately.
5. `_qsa_collect_sort_kernel`: collects candidates with `key >= prefix16`
   into persistent 1024-slot buffer (normal count ~512-530), packs
   `(monotonic_key, ~col)` into int64, `tl.sort(descending=True)`, writes
   `block_indices [M,512]` int32. No `torch.topk`, no allocation, no host sync.
6. `_qsa_expand_dynamic_kernel`: GPU branch per row: short rows write dense
   causal fill `[0..pos]` (count min(pos+1,2051)); long rows run the exact
   original expand math (512 blocks expanded + open-group causal tail) into
   `topk_indices_buffer`.

`skip_topk=True` (MTP reuse): launch only cache-update, leave `out` untouched,
return `(out, None)` (verified caches bit-exact).

Workspace is persistent per `(device, M, columns)`; allocated on the eager
warmup forward of vLLM's CudaGraphManager capture (capture calls
`forward_fn(warmup=True)` first). No allocation/JIT inside capture; if a shape
is captured without warmup the forward raises a clear RuntimeError instead of
silently capturing the wrong path. `warmup_dynamic()` is also exported.

## `topk_indices_buffer` layout for Triton sparse QSA (sparse attention reader)

Per layer `Qwen4ExpQSAAttention.topk_indices_buffer`: shape
`[max_tokens, 2052]` **int32** (packed_output_width = token_topk 2048 +
compress_ratio 4 - 1 = 2051 index columns + 1 trailing count column).
Selected view for step: `topk_indices_buffer[:M]`, row layout
`row = request * decode_query_len + query_offset` (request-major contiguous
decode rows, `token_to_req[row]`), same as existing sparse kernel contract.

- Columns `[0, 2050]`: packed token indices, invalid/padding = `-1`.
  Values are **request-relative logical token indices** in `[0, seq_len)`
  (the same space the existing `qsa_sparse_paged_attention` consumes; it
  maps token -> page via `block_table[token_to_req[row], token // page_size]`
  with KV cache page size, not the compressed indexer page size).
- Column `2051`: **valid entry count** for the row (never an index), the
  sparse attention kernel's tile-loop bound.
- Short rows (`logical_pos < 2048`): dense ascending fill
  `[0, 1, ..., count-1, -1, ...]`, `count = min(max(pos+1,0), 2051)`,
  column 2051 = `count`. Set equals full-visibility original selection;
  order is dense (attention-invariant).
- Long rows (`logical_pos >= 2048`): leading `complete_blocks*4` entries are
  top-512 compressed blocks (score-descending) expanded as
  `block*4 + offset`, followed by `tail_count = (pos+1)%4` causal tail tokens
  of the open group, remaining columns `-1`; column 2051 =
  `min(visible,512)*4 + tail_count` (<=2051). With >=2048 visible non-tied
  scores this equals the non-graph reference selection exactly; only
  exact-equal-score ties may permute (our order is lower-column-first,
  MUDNN topk tie order is non-monotonic; selected set/count identical).

## Verification (GPU0, MUSA_VISIBLE_DEVICES=0)

Reference = original unpatched vLLM `QSAIndexer.forward` (non-graph), same
seed/caches/metadata.

- `test_qsa_dynamic.py`:
  - seq=1500: raw/comp caches bit-exact (max 0), dense fill exact, count+set
    equal reference, short_bad=0.
  - seq=3072: caches bit-exact, long mismatch rows 0, tie swaps 0.
  - seq=32768: caches bit-exact, long mismatch rows 0, tie swaps 7 (equal-score
    block permutations only; verified scores bit-identical.
  - seq=66560: caches bit-exact, long mismatch rows 0, tie swaps 4.
  - mixed 64 requests (1500/3072/32768/66560): caches bit-exact, long mismatch
    rows 0, tie swaps 7 (exact-score tie permutations only), short_bad=0.
  - Graph capture with M=192 (q_len=3,64 reqs) and M=64 (q_len=1,64 reqs):
    captured while all requests short (1500), then replayed in place across
    1500/2040/3072/mixed/66560 and back to all-short; every replay caches
    bit-exact and outputs matched reference (modulo equal-score ties); graph
    replays all ok True for both M=192 and M=64.
- `test_extra.py`: page_size 288/544/576 (ptw 29/16/15, cols 8352/8704/8640)
  mixed seq up to 32768 all exact; prefill 66560 fallback succeeded; M=256
  68K workspace 20.71 MB <= 128 MB budget; skip_topk caches bit-exact & out
  untouched.
- `bench_qsa_dynamic.py` (captured-graph replay, 64 reqs):

| case | per layer | 10L captured | breakdown (ms/layer) |
|---|---|---|---|
| M192 q3 short1500 | 0.165 | 1.45 | cache .041 qprep .029 score .087 select .039 expand .038 |
| M192 q3 8K | 2.24 | 22.18 | |
| M192 q3 32K | 2.31 | 22.95 | score 1.13 select 1.07 |
| M192 q3 64K | 2.44 | 24.18 | score 1.20 select 1.12 cache .04 qprep .03 expand .05 |
| M192 q3 mixed | 1.96 | 19.41 | |
| M64 q1 short1500 | 0.153 | 1.34 | |
| M64 q1 32K | 1.16 | 11.40 | |
| M64 q1 64K | 1.30 | 12.76 | score .62 select .58 |
| M64 q1 mixed | 1.03 | 10.05 | |

Baseline vLLM MUSA decode select at M=192/q3/64K was 7.25 ms/layer graph
(score 6.48 + topk 1.17); 10L ~72ms. Current dynamic path 2.44ms/layer
(10L 24.2ms, 3x better) and short path 0.165ms/layer (10L 1.45ms).
Perf gap to tighter 10L<=7ms target: scoring is SIMT-bound at ~1.20ms/layer
(3.2 GFLOP / 1.2ms ~2.7 TFLOPS; Triton `tl.dot` on this MUSA build measured
4.9ms/layer, ~0.7 TFLOPS, so rejected; elementwise with constexpr dims is best
Triton path found). Topk radix is 1.12ms/layer; fast top-k GPU1 kernel can be
swapped into `_qsa_collect_sort_kernel`/selection phase when ready. HBM load
floor for keys is ~0.43ms/layer measured; reaching <=0.4-0.6ms/layer scoring
needs MUSA tensor-core C++/intrinsic kernel or improved Triton MMA lowering.

## Env / integration

Recommended:
```
export QWEN4_QSA_DYNAMIC_INDEXER=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
# unset QWEN4_QSA_IDX_SHORT_MIN (superseded)
```
`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` is exact recommendation/verified for
M=192/256 x 68K: workspace for M=192/cols=17408 is 15.5MB, M=256 is 20.71MB
(checked per workspace; default 128MB). Lower values can reject workspace if
`M*columns*4 > budget` (falls back to original path).

Install after plugin/QSA short-KV patches (see `integration_snippet.py`):
```python
import sys
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import qsa_dynamic_indexer as _j1
_j1.install()   # QWEN4_QSA_DYNAMIC_INDEXER=1
```
`install()` calls `_neutralize_eager_guards()`: sets
`patch_qsa_fast._guard_requires_eager = lambda: False` and unwraps
`GPUModelRunner.gather_batch_req_state._qwen4_long_guard` if present, so long
decode batches remain graph-replayable. It does NOT alter QSA short-KV shared-KV
attention; integration must use Triton sparse QSA sparse attention reader (or disable
QSA short-KV dense path) for captured graphs that replay >2048.

## Caveats / limits

- Only production QSA indexer config (4/1/128, topk2048, ratio4) uniform
  decode, unfused prepare, BF16 side caches, no rope-position cache; fallback
  otherwise.
- Prefill uses original vLLM path (works at 66560; verified). Long prefill
  memory still governed by original `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.
- Exact equal-score ties selected in stable column order; MUDNN torch.topk tie
  order differs, so `topk_indices_buffer` can differ only by equal-score block
  permutations (selected set/count/scores identical; attention output invariant
  up to FP sum order).
- constexpr specialization keys: page_size, table_width, columns, cache
  blocks, strides, QLEN; fixed per model/process. Warmup during capture's
  eager forward compiles all variants used by that graph.
