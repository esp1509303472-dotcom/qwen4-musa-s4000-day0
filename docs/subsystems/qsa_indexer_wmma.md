# WMMA dynamic QSA indexer — fast top-k kernels integrated into GPU-dynamic QSA indexer (MUSA S4000, GPU1)

All work is inside `/workspace/qwen4_moe_plugin/track_j3_indexer/`.
GPU1 only (`MUSA_VISIBLE_DEVICES=1`, `torch.musa.set_device(0)`), service stopped,
no `vllm serve`/port 8000 activity, 

## Files

| file | role |
|---|---|
| `qsa_dynamic_indexer_fast.py` | **drop-in** J1 replacement `QSAIndexer.forward` + install/warmup hooks; fast top-k score/select/expand on >2048 path; optional TP sharded mode |
| `qsa_score_wmma.py` | extended fast top-k WMMA score ctypes wrapper (QLEN 1..4, pages 136/288/544/576, optional GPU short-row skip) |
| `score_qsa_wmma_j3.mu` | extended MUSA source; built to `libqsa_score_wmma_j3.so` |
| `libqsa_score_wmma_j3.so` | prebuilt library in this dir |
| `qsa_topk_fast.py` | fast top-k select/expand Triton kernels + GPU short-row predicate and dynamic dense-fill expand |
| `integration_snippet.py` | one-call installer + env/integration notes |
| `test_qsa_fast.py` | adapted J1 correctness/graph validation vs original vLLM reference |
| `test_extra_fast.py` | page sizes 288/544/576, prefill fallback, M=256 budget, skip_topk |
| `test_graph_replay50.py` | captured graph + 50 replays diff=0 for M192/M64/M256/M192-p576 |
| `test_no_fallback.py` | asserts eligible + zero `_ORIG_FORWARD` calls on long/decode shapes |
| `test_env_gate.py` | env gate off/on, unsupported fallback, unwarmed-capture guard |
| `test_sharded_sim.py` | single-GPU simulated TP4 shard correctness + graph capture/replay |
| `bench_qsa_fast.py` | 10-layer captured-graph + per-phase benchmark matrix |
| `bench_sharded_local.py` | single-rank local shard phase savings estimate |
| `probe_mccl_graph.py` | 2-process MCCL graph probe (same GPU1 -> rejected by MCCL) |
| `log_*.txt` | captured logs |

Build command for the extended score library:
```
/usr/local/musa/bin/mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC \
  score_qsa_wmma_j3.mu -o libqsa_score_wmma_j3.so
```

## API / install

```python
import sys
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
import qsa_dynamic_indexer_fast as _j3
_j3.install()                      # requires QWEN4_QSA_DYNAMIC_INDEXER=1
# optional precompile/allocate before capture (device is logical musa:0):
_j3.warmup_common_shapes(device="musa:0", page_size=544, table_width=32, columns=17408)
```

Env vars:
```
export QWEN4_QSA_DYNAMIC_INDEXER=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
# unset QWEN4_QSA_IDX_SHORT_MIN (superseded)
# optional TP sharding (all ranks; see below):
# export QWEN4_QSA_FAST_TP_SHARD=1
```
`install()` snapshots the previous `QSAIndexer.forward`, replaces it, and applies the
same `_neutralize_eager_guards()` as J1. If the env gate is off, `install()` returns
False and leaves `QSAIndexer.forward` untouched. Eligibility is shape/layout-only
(no host `max_seq_len`/`.item()`/sync): uniform decode, unfused prepare, BF16 caches,
4 heads/1 kv/128 dim, topk 2048, ratio 4, neox rope dim 64, page in
{136,288,544,576}, q_len in {1,2,3,4}, any M multiple of q_len. Unsupported layout
(prefill, page 512, q_len 5, etc.) falls back cleanly to original vLLM forward.
Call `warmup_common_shapes` / `warmup_dynamic` (or the capture's eager warmup forward)
before graph capture; an unwarmed capture raises a clear RuntimeError instead of
capturing a wrong path.

Fast-path changes vs J1:
- Cache update + Q prepare remain J1 bit-exact kernels.
- >2048 score: `qsa_score_paged_decode_wmma` (fast top-k WMMA, extended QLEN/pages,
  short_pos GPU predicate). Cache updates bit-exact.
- >2048 select: `qsa_select_blocks_fast` (fast top-k sample/fallback/sort) with
  `kmax=columns` and GPU short-row skip; short rows (pos<2048) return in all three
  select kernels (block_indices internal stale, ignored by dynamic expand).
- Expand: `expand_qsa_block_indices_musa(..., short_seq=2048)` extended with J1
  dense causal fill for short rows and exact original long-row expand.
- No host syncs or GPU allocations in steady path; fast top-k workspace preallocated in
  `_get_workspace`/`_get_shard_workspace` during eager warmup.

## Correctness

Reference = original unpatched vLLM `QSAIndexer.forward` (same seed/caches/metadata).
Auxiliary reductions (score) differ ~1e-6 from reference `tl.dot`; selected sets and
counts match exactly, equal-score ties may permute like J1.

- `test_qsa_fast.py` (all ok):
  - seq 1500: raw/comp caches bit-exact (max 0), short dense fill short_bad=0.
  - seq 3072/32768/66560: caches bit-exact, long mismatch rows 0, tie_swap rows
    0/7/4, short_bad=0.
  - mixed 64 (1500/3072/32768/66560): caches bit-exact, long mismatch 0,
    tie swaps 4, short_bad 0.
  - graph capture M192 (q3,64 reqs) and M64 (q1,64 reqs) with all-short capture,
    replayed across 1500/2040/3072/mixed/66560/back-to-short: all ok True.
- `test_extra_fast.py`: page 288/544/576 exact (raw/comp bit-exact, mismatch 0);
  prefill 66560 fallback succeeded; M=256 68K workspace 20.71MB <= 128MB budget;
  skip_topk caches bit-exact and out untouched.
- `test_graph_replay50.py`: M192 q3 p544 mixed, M64 q1 p544 mixed, M256 q4 p544
  mixed, M192 q3 p576 64K: reference check OK; 50 replays each with out/raw/comp
  **diff=0** (bad=0, max diffs 0.0).
- `test_no_fallback.py`: M192 q3 p544 64K, M64 q1 p544 64K, M256 q4 p544 64K,
  M128 q2 p544 32K, M192 q3 p576 64K, M192 q3 p288 32K all eligible=True,
  fallback_calls=0.
- `test_env_gate.py`: env off install=False/forward untouched; env on True;
  page 512 eligible=None and bit-exact original fallback; unwarmed capture raises
  clear "not warmed before graph capture" RuntimeError.
- `test_standalone_default`: fast top-k default select/expand (no short_pos) set_bad=0.
- `test_warmup`: `warmup_common_shapes` precompiles/allocates keys for M64 q1,
  M128 q2, M192 q3, M256 q4 (workspaces 5.18/10.36/15.53/20.71 MB).
- `test_sharded_sim.py`: simulated TP4 shard ranks 0..3 (fake gather of local slice
  with verified non-sharded rows) for M192 q3 mixed and M256 q4 64K: out/raw/comp
  bit-exact and local block_indices exact for every rank; sharded graph capture+10
  replays bad=0; num_reqs=2/world=4 uses non-sharded exact path.

## Performance (GPU1, captured graphs)

Baseline J1 REPORT: M192 q3 64K 2.44 ms/layer / 24.18 ms 10L; short 1500
0.165 ms/layer / 1.45 ms 10L; M64 q1 64K 1.30 / 12.76 ms.
fast top-k final: select+score+expand 10L 12.18 ms.

`bench_qsa_fast.py` (page 544, table_width 32, 64 requests):

| case | per layer | 10L captured | cache | qprep | score | select | expand |
|---|---|---|---|---|---|---|---|
| M192 q3 1.5K | 0.1039 | 0.835 | .0411 | .0299 | .0317 | .0333 | .0381 |
| M192 q3 32K | 1.2353 | 12.200 | .0419 | .0315 | .9091 | .2390 | .0468 |
| M192 q3 64K | 1.2953 | 12.814 | .0420 | .0315 | .9188 | .2866 | .0471 |
| M64 q1 1.5K | 0.0957 | 0.745 | .0444 | .0301 | .0310 | .0326 | .0307 |
| M64 q1 32K | 1.1141 | 10.917 | .0446 | .0317 | .8286 | .1899 | .0334 |
| M64 q1 64K | 1.1455 | 11.235 | .0449 | .0310 | .8329 | .2146 | .0335 |
| M256 q4 1.5K | 0.1093 | 0.884 | .0404 | .0301 | .0317 | .0339 | .0428 |
| M256 q4 32K | 1.2697 | 12.491 | .0406 | .0313 | .8687 | .3002 | .0536 |
| M256 q4 64K | 1.3386 | 13.159 | .0406 | .0314 | .8898 | .3599 | .0535 |
| M192 q3 64K p576 | 1.3553 | 13.254 | .0417 | .0316 | .9496 | .2939 | .0470 |
| M192 q3 64K p288 | 1.3809 | 13.587 | .0418 | .0314 | .9846 | .2960 | .0468 |

(`components` are individually captured graphs; their sum includes per-graph launch
overhead, hence slightly above combined per_layer especially on short rows.)
Short 1.5K stayed fast (0.835 ms 10L vs J1 1.45 ms). 64K M192 is 12.81 ms 10L vs
J1 24.18 ms (1.89x; 32K 12.20 ms). Production page 544; 576/288 also supported.

## TP=4 replication sharding

Replication findings (dist-packages vLLM sources):
- `/usr/local/lib/python3.10/dist-packages/vllm/models/qwen4_exp/nvidia/indexer_qsa.py:145`
  `index_qk_proj = ReplicatedLinear(...)`; fused path in
  `.../nvidia/qsa.py:94` ("replicated indexer Q/K"), `:105` output width
  `index_size * qkv_proj.tp_size`, `:122` indexer `shard_rank = 0` -> each TP rank
  loads full indexer weights and computes full 640-wide projected_qk.
- `.../nvidia/qsa.py:421-422`: TP must divide replicated QSA KV heads; local
  `num_kv_heads=max(1,total_kv_heads//tp)`; config `text_config` has
  `num_attention_heads=16`, `num_key_value_heads=2`, indexer n4/kv1/head128,
  budget2048/ratio4.
- `.../common/qsa_cache.py:767` QSA state cache `supports_dcp=False`;
  `:865` raw key state `num_kv_heads=1` CircularBufferSpec;
  `:872-882` compressed cache returns `MLAAttentionSpec(block_size=cache_config.block_size,
  num_kv_heads=1, head_size=128, tokens_per_state=4)`. Each TP rank allocates its own
  full 1-head compressed cache; identical replicated indexer weights + identical
  replicated hidden states (after TP all-reduce) + identical block tables -> identical
  compressed_key_cache/raw cache bit-for-bit across TP=4 ranks (production log
  `vllm_final_prod.log` shows TP=4, block size forced to 544, lcm block sizes 544,
  `disable_custom_all_reduce=True`, MCCL backend, FULL_DECODE_ONLY capture sizes
  [3,64,192]). Page 544 is production; 288/576 other block configs.

Collective findings:
- `torch.distributed.all_gather_into_tensor` with MCCL backend successfully captured
  inside `torch.musa.MUSAGraph` and replayed x5 on GPU1 with world_size=1
  (`log_probe_mccl_ws1.txt`). `libmccl.so.2.11.4` exports MUSA graph symbols
  (`mcclGetMusaGraph`, `mcclParamGraphRegister`, `mcclMusaGraphHostSetup`), and
  production vLLM captures MCCL all_reduce in FULL_DECODE_ONLY graphs.
- 2-process MCCL probe on GPU1 only (both ranks mapped to musa:0) failed at the
  first collective with `invalid usage, MCCL version 2.11.4` (MCCL rejects duplicate
  physical device). True TP4 all_gather-in-graph must be validated on 4 GPUs /
  service; no >1 GPU was occupied.

Optional sharded mode (default non-sharded path untouched):
- Gate `QWEN4_QSA_FAST_TP_SHARD=1`; optional
  `configure_tp_sharding(group=get_tp_group().device_group)` (use TP group if DP>1),
  or default group if TP=world. Eligibility requires world>1 and
  `num_reqs % world == 0`; otherwise falls back to exact non-sharded path per batch
  (all ranks see same num_reqs -> consistent path).
- Cache update runs on all M rows on every rank (caches remain bit-exact); each rank
  q_prepares/scores/selects its contiguous 1/world request slice (M_local rows),
  `dist.all_gather_into_tensor` full `[M,512]` int32 block_indices, then expands all
  M rows locally. `tp_ctx["all_gather"]` hook allows a custom collective path.
- Simulated correctness: ranks 0..3 output/caches bit-exact vs non-sharded and local
  selected block_indices exact; sharded graph capture+10 replays diff=0; uneven batch
  falls back non-sharded exact.

Single-rank local shard measurements (`bench_sharded_local.py`, 64K page544):
| shape | localM | cache_full | qprep_local | score_local | select_local | expand_full | est +gather | est 10L | unsharded 10L |
|---|---|---|---|---|---|---|---|---|---|
| M64 q1 | 16 | .0450 | .0301 | .3522 | .2126 | .0330 | .7329 ms/layer | 7.33 ms | 11.24 ms |
| M192 q3 | 48 | .0424 | .0306 | .3778 | .2147 | .0467 | .7722 | 7.72 | 12.81 |
| M256 q4 | 64 | .0410 | .0307 | .3668 | .2147 | .0531 | .7662 | 7.66 | 13.16 |

Gather estimate 0.06 ms from task; D2D copy of local 48x512 int32 slice ~0.030 ms.
Score drops 2.4x (not 4x) at 1/4 requests due lower CTA parallelism/effective BW;
select is latency/row-sort bound so only ~1.3x; qprep launch-overhead bound. Overall
sharded ~0.77 ms/layer estimate (~1.7x, 10L ~7.7 ms) if all_gather is <=~0.1 ms.
Short batches would also pay the collective overhead when sharded, so enable this
option only for long-context deployments.

TP4 validation plan (on 4 GPUs / service):
1. All 4 ranks: init MCCL TP group, `configure_tp_sharding(group=...)`, call
   `warmup_sharded_dynamic` for M64/192/256 (or rely on capture eager warmup forward
   all ranks in lockstep), capture graph with sharded path.
2. Compare sharded vs non-sharded same inputs/caches: expect bit-exact output/caches
   and local block indices; cross-rank checksum compressed cache; verify block tables
   identical.
3. Verify all_gather `[M,512]` int32 (64-512KiB) latency inside graph; measure 10L
   indexer sharded vs non-sharded at 64K; if MCCL all_gather is not capture-safe or
   slow, plug a custom collective via `tp_ctx["all_gather"]` (Track H shared-memory
   UVA pattern would need an all_gather extension; Track H only implements allreduce).
4. Re-run 50x graph replay diff=0, mixed seq, page 288/544/576, skip_topk, prefill
   fallback, uneven batches, and no-fallback/alloc checks under TP=4.

## Issues / notes
- Score values can differ ~1e-6 from reference `tl.dot` (same as fast top-k); top-k
  sets/counts exact, equal-score tie order may permute. Caches are bit-exact.
- q_len=5 (outside stated 1..4 contract, NQ=16 WMMA limit) and pages outside
  136/288/544/576 fall back to original vLLM forward.
- Sharded mode not exercised on real multi-rank MCCL here (single-GPU constraint);
  single-process ws=1 MCCL graph capture passed and simulated rank slices passed.
- All test processes exited; no lingering workers.
