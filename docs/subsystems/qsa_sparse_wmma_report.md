# QSA WMMA Report — Native mcc/MUSA WMMA Sparse QSA

## Deliverables
`/workspace/qwen4_moe_plugin/track_aa_sparse_wmma/`
- `qsa_sparse_wmma.mu` (kernel source)
- `libqsa_sparse_wmma.so` (built with `mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC -ffast-math qsa_sparse_wmma.mu -o libqsa_sparse_wmma.so`)
- `qsa_sparse_wmma.py` (ctypes API; J2-compatible shapes)
- `validate_aa.py`, `bench_aa.py`, `logs_bench.txt`
- `README.md`, `REPORT.md`

## Implementation summary
1. **CTA mapping**: grid `(num_reqs, num_splits)`. Each CTA packs a request's `q_len*4 <= 16` local Q heads into one 16x16 WMMA M-tile; `q_len` in 1..4 from uniform `q_len` or `query_start_loc` (per-request mixed lengths supported). One KV read serves all packed rows.
2. **4 warp-groups / 512 threads**: each warp-group owns 16 dim tiles? No — each owns 4 of the 16 64-dim slices (4 WMMA dim tiles); QK partial dot products are reduced across warp-groups in shared; PV is split by dim slice. Per-lane accumulators drop from 16 to 4 accumulator fragments (avoids register spills). Lane-packed 16x16 BF16 shared layout + explicit uint4 fragment loads; no `store_matrix_sync` in the inner loop.
3. **Shared e4m3 LUT**: at CTA startup all threads fill `__shared__ uint16_t e4m3_lut[256]` (512B) with exact bitwise OCP e4m3fn->BF16 mapping matching FP8 QSA KV (`e4m3_to_bf16`) for finite bytes and 0x7FC0 for NaN. FP8 K/V decode uses shared LUT lookup per byte inside the load stage. BF16 and uint8 FP8 templates.
4. **GPU-dynamic dense/sparse branch**: kernel reads `seq_lens[req]` on GPU (no host reads/sync, no preprocessing kernels). `seq_len <= 2048` => dense contiguous logical token path with per-row causal mask (`logical_tok <= seq_len - q_len + s`), no topk read; `> 2048` => sparse path from `topk_indices_buffer`. Graphs captured on dense replay correctly on sparse long inputs (verified).
5. **Deterministic in-CTA sparse union**: for `q_len==1`, direct block list from indexer slots; for `q_len>1`, shared block-mask table (`uint16_t[max_blocks]` overlaid on sQ+sK+sV before Q load, atomicCAS 16-bit OR per block) + parallel block-range compaction with a 512-entry scan (ascending block order). Bitonic-sort fallback kept for max_blocks>20478. This replaced a single-thread hash loop that cost ~0.6ms/layer.
6. **Pipeline/overlap**: metadata for next tile is computed by non-WMMA threads (tid 32..63) concurrently with current PV; QK/PV/softmax stage syncs reduced to 5 per tile. Tried register prefetch piplelining (spilled, regressed) and 8-warpgroup variant (regressed); rejected.
7. **Softmax**: 256 threads (16 rows x 16 key pairs), scores kept across sync, float4 vectorized max/sum reductions, alpha exp2 only for pair 0; `-ffast-math` for fast exp2 (accuracy unchanged). Online max/normalizer/partial LSE merge match reference formula; BF16 rounding before FP32 sigmoid(output_gate) fusion.
8. **Split-K**: num_splits 1..16; splits=1 writes gated BF16 directly; splits>1 writes fp32 partial output + LSE to cached persistent workspace, then a native merge kernel combines with LSE weights and applies gate. All deterministic; no allocations/host reads once warmed.

## Validation (all PASS; `validate_aa.py`)
- BF16 vs vLLM `qsa_sparse_paged_attention` reference (`cos >= 0.999995`, `max_abs <= 9.77e-4`, no NaN):
  - q3 M192 p544 seq 1500/2048 (dense), 2049/3072/32768/66560 (sparse) — all PASS.
  - p288/p576: q3 M192 L1500 & L32768; q4 M256 L1500; q1 M64 L1500; q2 M32 L2049; q3 M3 L66560 — all PASS.
  - p544: q4 M256 L2049/L32768; q1 M64 L32768/L66560 — PASS.
  - split-K 2/4/8/16 on mixed seqs (M15) — PASS; mixed `query_start_loc` qlens [1,2] M3 — PASS.
- FP8 vs Track-K exact codec decoded BF16 (`max_abs == 0.0`, `cos == 1.0`):
  - pages 288/544/576 x seq 1500 (dense) / 3072 (sparse); p544 32768; p576 66560 — all PASS.
  - Exhaustive 254 finite e4m3 byte values in K/V — fp8-vs-decoded maxdiff 0.0 across 4 Q rows x 16 tokens x 256 dims.
- Graph capture/replay (50 mutated replays: random indices, valid-count truncation, block-table swaps):
  - q3 M192 p544 L32768 sparse: graph_vs_eager diff = 0.0; vs reference cos 0.999996.
  - q1 M64 p576 L32768 sparse: graph_vs_eager diff = 0.0; cos 0.999996.
  - Dense-captured q3 M48 (seq_lens=1500 at capture) replayed 50x with seq_lens=32768 + mutated sparse indices: graph_vs_eager diff = 0.0; cos 0.999996.
  - FP8 50 mutated replays: diff = 0.0.

## Final timings (GPU3, MUSA S4000, MUSA_VISIBLE_DEVICES=3; graph replay 40 iters)
| case | ms/layer | 10L |
|---|---|---|
| BF16 q3 M192 p544 L1500 dense | 0.4032 | 4.032 |
| BF16 q3 M192 p544 L32768 corr0.95 | 0.6354 | 6.354 |
| BF16 q3 M192 p544 L32768 corr0.8 | 0.8075 | 8.075 |
| BF16 q3 M192 p288 L32768 corr0.95 | 0.6352 | 6.352 |
| BF16 q3 M192 p576 L66560 corr0.95 | 0.6486 | 6.486 |
| BF16 q1 M64 p544 L1500 dense | 0.3962 | 3.962 |
| BF16 q1 M64 p544 L32768 corr0.95 | 0.5530 | 5.530 |
| BF16 q1 M64 p544 L66560 corr0.95 | 0.5545 | 5.545 |
| BF16 q4 M256 p544 L1500 dense | 0.4056 | 4.056 |
| BF16 q4 M256 p544 L32768 corr0.95 | 0.6485 | 6.485 |
| FP8 q3 M192 p544 L1500 (random finite) | 0.4812 | 4.812 |
| FP8 q3 M192 p544 L32768 (random finite) | 0.7428 | 7.428 |
| FP8 q3 M192 p576 L66560 (random finite) | 0.7554 | 7.554 |

Target comparison: BF16 short target <=0.35-0.5 (met 0.396-0.406), BF16 long target <=0.6-0.8 (met 0.635-0.649 corr0.95; corr0.8 union-heavy 0.808), FP8 long target <=0.8-1.0 (met 0.743-0.755), 10L <=8 (met 6.35-7.55 for standard corr0.95; corr0.8 8.08 borderline). Reference Triton sparse QSA was 0.875 ms/layer BF16 32K corr0.95 and 1.48-1.55 ms/layer FP8 32K; short Triton sparse QSA ~0.58 ms / QSA short-KV ~0.63 ms => 1.4-2.0x faster.

## Notes / limitations
- `-ffast-math` build required for stated timings; without it ~+20% time, same accuracy.
- Sparse index contract is compressed-block grouped 4 columns (QSA expand layout) with trailing partial group; arbitrary ungrouped token lists are not decoded per-token.
- `topk_indices_buffer` width fixed 2052; `page_size` specialized 288/544/576 (generic fallback slower due runtime div).
- Dense path requires device `seq_lens`; `seq_lens=None` uses sparse path.
- No vllm serve/port8000 touched; only GPU3 used; no processes left running.
