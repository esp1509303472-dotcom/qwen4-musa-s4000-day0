# QSA WMMA — Native MUSA WMMA Sparse+Dense QSA Attention

## Files
- `qsa_sparse_wmma.mu` — mcc C++/MUSA kernel source (native `mtmusa::wmma`, 4 warp-groups / 512 threads).
- `libqsa_sparse_wmma.so` — compiled library (`mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC -ffast-math qsa_sparse_wmma.mu -o libqsa_sparse_wmma.so`).
- `qsa_sparse_wmma.py` — ctypes launcher/API (`qsa_sparse_wmma_attention`, alias `qsa_sparse_attention`).
- `validate_aa.py` — correctness matrix + graph capture/replay tests (all PASS).
- `bench_aa.py`, `logs_bench.txt` — final graph-replay timing matrix.
- `REPORT.md` — exact validated results, timings, limitations.

Build command (from this directory):
```
mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC -ffast-math qsa_sparse_wmma.mu -o libqsa_sparse_wmma.so
```
(`-ffast-math` enables the fast hardware `exp2` path; accuracy is unchanged vs reference. Omitting it still compiles/runs correctly but is ~20% slower.)

## API
```python
from qsa_sparse_wmma import qsa_sparse_wmma_attention

out = qsa_sparse_wmma_attention(
    q,                  # BF16 [M, 4, 256], request-major rows (q_len rows/request)
    k_cache, v_cache,   # BF16 or uint8 (OCP e4m3fn) [blocks, page, 1, 256] views
    indices,            # int32 [M, 2052] packed topk buffer (2051 cols + trailing valid count)
    block_table,        # int32 [num_reqs, table_width]
    token_to_req,       # optional int32 [M]
    output_gate,        # BF16 contiguous same shape as q; sigmoid fused
    out=None,           # optional preallocated BF16 [M,4,256] output (recommended for graphs)
    *,
    seq_lens=None,      # optional int32 [num_reqs]; enables GPU dense path for seq_len<=2048
    query_start_loc=None, # optional int32 [num_reqs+1] (mixed q_len 1..4); else uniform q_len
    q_len=None,         # int 1..4 uniform decode length when query_start_loc is None
    num_splits=None,    # 1,2,4,8,16; auto (1 for >=48 reqs, up to 16 for small batches)
    k_scale=1.0, v_scale=1.0,  # fp8 dequant scales (folded like J2/qsa ref)
    softmax_scale=None,
    use_prefill_config=False,
)
```
J2-compatible call shape: `(q, k_cache, v_cache, indices, block_table, token_to_req, output_gate, out, ...)`.
For fp8 pass `kv_cache.transpose(1,2).split(256, dim=-1)` uint8 views (or `torch.float8_e4m3fn`; wrapper views as uint8).
`preallocate_partial(M, num_splits, device)` preallocates split-K workspace outside graph capture.

### Layouts / contract
- Query rows are request-major contiguous: one CTA per `(req_id, split_id)` packs the request's `q_len*4 <= 16` local Q heads into one 16x16 WMMA M-tile (`row = req*q_len + t`, head inside).
- `topk_indices_buffer` packed selection: groups of 4 columns are one compressed block (`block*4+offset`, trailing partial open-group supported), trailing column 2051 is the per-row valid count; invalid = -1. `query_start_loc` selects per-request row ranges (q_len 1..4).
- KV cache pages: `page_size` 288/544/576 (template-specialized; generic multiple supported), strides passed from tensors. `k_cache`/`v_cache` may be strided split views of interleaved K/V (`stride_token = 512` standard).
- GPU-dynamic branching: the kernel reads `seq_lens[req]` on device (no host sync, no preprocessing kernels). `seq_len <= 2048` (or `seq_lens is NULL` => sparse) takes the dense contiguous-token path with per-row causal mask; `> 2048` reads `topk_indices_buffer`, builds a deterministic union of selected 4-token blocks across the request's `q_len` rows (shared KV read, per-row nibble masks), and split-K over block tiles. Dense-captured graphs replay correctly when replayed with long sparse seq_lens.
- FP8: CTA fills `__shared__ uint16_t e4m3_lut[256]` once at startup from exact bitwise OCP e4m3fin->bf16 mapping matching FP8 QSA KV's codec for all finite bytes (exhaustively verified bit-exact vs decoded BF16); inner loop uses shared LUT lookups.
- Softmax math matches QSA reference: `scores = QK * (softmax_scale * log2e)`, `max/normalizer` online update in log2 units, `p = exp2(score-max)`, PV in BF16 with FP32 accumulation, split-K partial normalize + LSE merge, BF16 rounding before FP32 sigmoid(output_gate) fusion.

## Results (GPU3, S4000, graph replay 40 iters; full numbers in REPORT.md)
- BF16 short 1.5K: M192 0.403 ms/layer (10L 4.03 ms), M64 0.396 ms/layer.
- BF16 long: M192 q3 32K corr0.95 0.635 ms/layer (10L 6.35 ms), 64K p576 0.649 ms/layer; M64 q1 32K/64K 0.553/0.555 ms/layer; M256 q4 32K 0.649 ms/layer. (corr0.8 32K 0.808 ms/layer).
- FP8 long (random finite e4m3 cache): 32K 0.743 ms/layer (10L 7.43 ms), 64K p576 0.755 ms/layer; FP8 short 1.5K 0.481 ms/layer.
- Accuracy vs vLLM QSA reference: BF16 cos 0.999995–0.999997, max_abs <= 9.77e-4 across seq 1500/2048/2049/3072/32768/66560, q_len 1..4, M 3/15/24/32/64/192/256, pages 288/544/576, splits 1/2/4/8/16, mixed qsl. FP8 vs Track-K-decoded BF16: max_abs 0.0 (cos 1.0) across pages/seqs.
- Graph capture/replay: 50 mutated replays (indices/valid counts/block table swaps, including dense-capture→sparse-replay) graph_vs_eager diff = 0.0; FP8 50 replays diff = 0.0.

## Integration (drop-in instead of Triton sparse QSA)
In the env-gated QSA patch, replace the J2 dispatch for this shape with:
```python
import sys
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_aa_sparse_wmma")
from qsa_sparse_wmma import qsa_sparse_wmma_attention, preallocate_partial

# forward_qsa inputs (already validated by the patch):
key_cache, value_cache = kv_cache.transpose(1,2).split(self.head_size, dim=-1)
seq_lens = getattr(attn_metadata, "seq_lens", None)       # device int32 [num_reqs] (enables dense<=2048)
qsl = getattr(attn_metadata, "query_start_loc", None)     # or pass q_len=int(attn_metadata.decode_query_len)
splits = 1 if num_reqs >= 48 else None                   # auto if None; preallocate_partial(M, splits) before graph capture
qsa_sparse_wmma_attention(
    query[:num_tokens], key_cache, value_cache,
    layer.topk_indices_buffer[:num_tokens], attn_metadata.block_table,
    token_to_req[:num_tokens], output_gate[:num_tokens], output[:num_tokens],
    seq_lens=seq_lens, query_start_loc=qsl, q_len=decode_query_len,
    num_splits=splits,
    k_scale=getattr(layer, "_k_scale_float", 1.0),
    v_scale=getattr(layer, "_v_scale_float", 1.0),
)
```
Warm once eagerly (call with actual tensors/out) before MUSA graph capture; for `num_splits>1` call `preallocate_partial(M, splits)` or run the eager warmup call. No allocations/host reads occur once warmed.

## Known limitations
- Optimized for QSA production geometry: head_dim 256, 4 Q heads, 1 KV head, topk width 2052; other group sizes fall back outside this wrapper.
- Sparse union expects the packed QSA indexer contract (4-column compressed-block groups + optional trailing partial group; row blocks unique). Arbitrary ungrouped per-token lists are not decoded token-by-token; use J2 per-row fallback for that case.
- `topk_indices_buffer` width must be exactly 2052; `page_size` template specializations 288/544/576 (other pages use a runtime-division generic specialization, slower).
- `seq_lens=None` forces the sparse index path; dense path requires device `seq_lens` (as in production `attn_metadata.seq_lens`).
- FP8 scales are host floats folded as in J2/reference; unit-scale and codec exactness validated, non-unit scale path shares identical formula.
- `out=None` allocates an output tensor; pass preallocated `out` for graph capture/no-allocation calls. Partial split-K workspace is cached by `(device,M,splits)`.
- Compiled with `-ffast-math` for fast exp2; accuracy vs reference unchanged (cos 0.999996).
