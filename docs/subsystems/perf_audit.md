# Track P — CPU/static performance audit (Step14 @ 1023.76 tok/s)

Scope: static code/log analysis only (no GPU workloads, no shared edits). Target: save ~19 ms/step (132 ms -> <=110 ms) to reach 1200 tok/s at 64 conc, MTP k=2.

## Step14 budget model (M_target=192, 2 draft forwards M=192 prefill + M=64 decode)

| Component | Est. ms/step | Evidence |
|---|---:|---|
| MoE routed BM8 W4A16 (40L) | ~32.3-33.0 | FastMoE verify_and_bench: full=0.809-0.826 ms/layer @M192 |
| MoE shared+router shared-expert (40L) | ~9.2 (4.6 fused small + ~4.6 select_experts/overhead in eager; graph maybe less) | shared-expert bench_full_layer: 1057 us/layer vs routed 809 + small 116 |
| HC HC/QSA 81 sites | ~19.1 | HC/QSA bench_hc_final: 235.6 us/site @M192 (bottleneck: down 122.9 us/site, combine 25.5, up 38.3, gate 16.5) |
| GDN 30L fused recurrent | ~6-8 | fused GDN bf16_vec B32 q3 0.103 ms/L; B64 ~0.19-0.28 ms/L |
| GDN projections (30L, in_proj_qkvz/ba/out) | ~2-4 | 96 GFLOP total, MUDNN ~20-60 TF |
| QSA 10L attention shared-KV | ~4.5 | QSA short-KV q3 M192 realstride fast 0.454 ms/L (mix 0.325) |
| QSA 10L indexer (current full unfused short path) | ~1.9 | QSA short-KV bench: orig fast_fill 0.186 ms/ch; minimal 0.0235 ms/ch NOT active due MRoPE guard |
| QSA 10L main qkv prep (unfused) | ~1.2 | HC/QSA baseline_full_prepare 121 us/L; epilogue off in step14 |
| QSA 10L projections | ~2-3 | 36 GFLOP |
| Allreduce 85 ops/step (80 target + 4 draft + 1 PLE) | ~17.9 | Track H/MCCL burst 0.21 ms/op (LL Tree 512); custom AR slower 0.26 ms |
| Draft 2 forwards (M192 prefill + M64 decode: MoE~1.5, HC~0.8, QSA~1.5, lm_head~1.0, fc~0.15) | ~5-6 | MTP draft/D2 logs |
| Target lm_head + local argmax + greedy verify | ~2.0 | MTP draft: lm_head M192 0.78 ms, verify small ops 1.19 ms |
| Draft metadata eager rebuild (inplace disabled) | ~1.0-1.4 | MTP draft bench build 1.04-1.40 ms vs update 0.24-0.31 ms |
| PLE (1 layer) | ~1.5-2.3 | Step12 prof ple=2.31 ms @265; layer_idx=1 so prefetch could overlap layer0 |
| Misc (embed, norms, PLE shortconv, target sync/host gaps) | remainder | profile step12/step14 |

Key hardware calibration: target lm_head M=192 local GEMM (48.8 GFLOP) = 0.78 ms -> ~62 TFLOPS/card BF16; MUDNN up GEMM reaches ~21 TFLOPS. HC down WMMA achieves only ~7 TFLOPS -> largest kernel headroom.

## Ranked actionable proposals (beyond FastMoE/J/K)

### 1. Optimize HC down GEMM tiling/lane utilization (HC/QSA) — expected 4-7 ms/step, medium risk
- Touchpoint: `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/hc_wmma_split.mu` (`hc_wmma_down_kernel`, currently BM=32,BN=32,BK=32, splits=8 @M192; only lanes tid<32 issue mma_sync, 128-thread CTA; no double buffering) and `hc_fused.py::_select_splits`.
- Root cause: traffic model shows 55 MB/site (A 3.1MB reloaded 9x for N/BN=9; B 4.45MB reloaded 6x for M/BM=6) at ~440 GB/s -> memory-traffic bound, plus 3/4 warp idle during MMA. Up projection via MUDNN gets 21 TF while down gets 7 TF.
- Plan: retile to BM=64,BN=128 (or 64x64) so A reload drops 9x->3x, B 6x->3x (~23 MB/site), use 4 warp-groups/CTA each owning a 16x16/32x32 sub-tile (all 128 threads issuing mma), BK=64 double-buffered shared tiles, split-K 4-8, fuse partial-reduce+SiLU epilogue into last split to avoid fp32 partial write/read. Alternative quick A/B: pre-pad down weight N=272->512 in memory and call MUDNN (`torch.mm`) with normal layout to see if tile scheduler improves from 188us.
- Verify: compare current hc_fused_large output max_abs/cos at M=64/192/256 and graph capture; expected down 123us -> 50-65us/site (=3-6 ms), plus optional fuse gate_mix into up epilogue (+0.5-1 ms).

### 2. Activate QSA short-KV minimal short indexer for MRoPE text-only — expected 1.6-3 ms/step, low risk
- FINDING: it is currently DEAD CODE. `/workspace/qwen4_moe_plugin/track_b_fast_qsa/qsa_idx_short_min.py:279-285` rejects any rotary with `mrope_section`; Qwen4 config has `rope_parameters={'mrope_interleaved':True,'mrope_section':[11,11,10]}`, so `rotary_emb` is `MRotaryEmbedding` with `mrope_section` non-None -> `short_min_eligible()` returns None every decode layer. Server logs only say "installed", not active.
- With MRoPE text-only (`language_model_only=True`, `get_mrope_input_positions` returns 3 identical position rows) the 1D RoPE cos/sin lookup is bit-equivalent to mrope. Fix guard to accept `mrope_section` when `mrope_interleaved` and LM-only / positions rows equal (or pass `positions` and use canonical mrope positions), then use existing fused kernel (0.0235 ms/ch vs current 0.186 ms/ch => ~1.6 ms for 10 layers, plus draft).
- Simpler fallback patch if kernel mrope verification is deferred: in `qwen4_moe_plugin_impl/__init__.py::_patch_qsa_short_circuit` / `QSAIndexer.forward`, when `_QWEN4_QSA_FAST_ACTIVE` is True, skip projected_q `_gemma_rmsnorm` + `apply_qsa_rope` (q is unused by the patched qsa_select/expand) and skip `block_indices` allocation; still compute raw/compressed key cache. Saves q_norm+q_rope (~0.34 ms/L -> ~3.4 ms) with zero math change for attention.
- Verify: track_b log_idx_short_min_correct style cache/topk exact compare for M=192 q=3 with 2D mrope positions and block544; graph 50 replays.

### 3. Re-enable HC/QSA QSA epilogue — expected ~1.1 ms/step, low-medium risk
- Env `QWEN4_TRACKF_QSA_EPILOGUE=1` is off in step14. Step13 failure was Triton lazy-compile race (`FileNotFoundError: /workspace/tmp/mt_triton_kernel-...mubin`, workers sharing TMPDIR), not epilogue numerics; current `qwen4_moe_plugin_impl/__init__.py` now has `_install_per_pid_tmpdir()` (added 11:47, after step14 backup). With per-pid TMPDIR re-enable is safe.
- Saves 0.917 ms target (10 layers, M192: 121.0 -> 29.2 us/layer) + ~0.18 ms draft (2 layers) = ~1.1 ms/step. Verified bit-exact in HC/QSA test_hook/test_qsa_epilogue (q/gate/k/v/kv_cache max_abs=0; graph capture 50 replays).
- Touchpoint: step launch env + ensure current plugin tmpdir patch is in snapshot; validate smoke/32K TTFT.

### 4. Enable QSA draft metadata in-place update (harden capture) — expected 0.8-1.5 ms/step, medium risk
- Step14 sets `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`, log line: "cannot update draft decode metadata in place; falling back to rebuilding attention metadata eagerly." Every draft decode step spends full `QSAMetadataBuilder.build` (D2 bench: circular 1.04 ms / compressed 1.40 ms GPU) + slot mapping, vs captured `update_draft_decode_metadata` (0.24-0.31 ms) -> net ~0.8-1.1 ms + host enqueue.
- Patch exists `/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_qsa_draft_metadata.py` (fixes capture H2D issue; tests pass for R=1/3/64, padded, block 535..2048 and longseq 20 steps). Step10a with =1 crashed with `MUSA error: operation aborted` during 1-req long generation after ~200 tokens; D2 probes (longseq, block544, capture-allocation corruption) all passed afterwards, so root cause unconfirmed (suspect 1-req padded graph replay / interaction with shared-KV or capture temporaries).
- Plan: re-enable behind a guarded A/B; add explicit test: single request long-gen >2000 tokens crossing 544 block boundary, mixed 5/64 active padded graph, 64 conc; optionally disable only when active_reqs<max_reqs? Or preallocate all update temporaries during build to avoid capture-time allocator temporaries (see probe_capture_alloc_corruption_gpu2.py; harden by passing preallocated buffers instead of torch.arange/where allocations inside captured update).
- Expected 0.8-1.5 ms/step; keep fallback env=0.

### 5. Fuse router softmax + top-k into shared-expert post-GEMM kernel — expected 1-3 ms/step, low-medium risk
- shared-expert `fused_small_expert_patch.py::_fused_forward_impl` runs one fused `F.linear` for router+shared gate_up, then `_small.post_gemm`, then `runner.router.select_experts` (separate torch softmax/topk + casts), then routed kernel, then shared down F.linear + epilogue. shared-expert full-layer bench vs sum of parts shows ~100-130 us/layer outside routed/small path (eager), mostly `select_experts` + small kernels; at least ~20-50 us/layer remains in graph.
- Plan: extend `track_i_shared_expert_1d/fused_small_kernels.mu` (`qwen4_track_i_post_gemm_launch`) to also compute per-row fp32 softmax over E=256 router logits and top-8 ids/weights (bit-exact match vLLM select_experts: float32 softmax, topk tie order, optional weight normalization), writing topk_ids/topk_weights directly; bypass `runner.router.select_experts` for the eligible path (keep fallback). Or merge into FastMoE `align_kernel` to avoid extra round trip.
- Savings: 40 layers * ~30-70 us = 1.2-2.8 ms/step; zero accuracy loss if bit-exact (verify router_bit=True).

### 6. PLE prefetch/overlap and lookup path — expected 0.5-1.5 ms/step, medium risk
- PLE layer is layer index 1 (`ple_layer_ids=[2]`); plugin `_patch_ple_sync_lookup` replaces `start_prefetch` with no-op and uses `sync_lookup` synchronously inside layer 1, while model calls `_start_layer_ple_prefetch` from layer 0. Original pinned-host prefetch (`common/ngram_embedding.py:540+`) could hide lookup/allreduce behind layer 0 attn+MoE (~3 ms). Current code uses pageable host UVA (pin_memory disabled on MUSA) and one ETP allreduce of [M,16,128]=786KB.
- Plan: MUSA-safe prefetch: use `torch.musa.Stream`/Event (or current stream ordering) to launch lookup after layer-0 starts, wait before layer 1; verify graph-safe (eager_break decorator) or precompute ngram_ids at model forward start (input_ids/query_start_loc known) so lookup overlaps layer 0; optionally use Triton `ple_ngram_ids` already patched by `patch_ple_norm._install_triton_ple_ngram` (verify active in step14).
- Also check `Qwen4ExpPLELayer` kv_proj [M,2048]x[2048,10240] (~8 GFLOP/step) and `ple_gate`/`ple_conv` kernels; fuse/trim if profile confirms.

### 7. HC combine_norm / gate_mix fusion + traffic reduction — expected 1-2 ms/step, medium risk
- HC combine_norm 25.5us + gate_mix 16.5us per site = 3.4 ms/step across 81 sites. combine_norm reads residual 3.1MB + block 0.8MB, writes hidden+xn 6.2MB (~9.4MB/25us=376GB/s); gate_mix rereads gate 3.1MB+xn 3.1MB.
- If up projection kept MUDNN, can fuse gate_mix into a small epilogue kernel if MUDNN exposes output epilogue, else implement custom up+gate_mix WMMA with BN=128 reuse (already partly in `hc_wmma_split.mu::hc_wmma_up_gate_kernel` but only 32 threads; port tiling from #1). Could also skip writing `xn`/`hidden` for mix sites where aliasable, and fuse LayerNorm into down prologue. Target 1-2 ms.

### 8. Lower-priority / no-go notes
- Allreduce: 85 ops/step (80 target + 4 draft + 1 PLE) * ~0.21 ms = ~17.9 ms; no lossless reduction possible without math/topology change (Track G proved 1 AR/layer already; EP/DP worse; custom AR slower 0.26 ms; MCCL LL/Tree 512 already best; target graph sync required by MUSA hang, skip only draft graphs already saved ~8 ms via target_only).
- Capture sizes [3,64,192] after pruning are optimal; extra graph overhead negligible.
- Draft prefill M=192 is required because draft QSA layer KV cache must be populated for all target-verified positions; only last-token QSA query/MoE subset could save ~0.5-1 ms but high complexity/risk.
- FastMoE MoE progress (BM8 current 0.826ms/L, BM16 slower; new SIMD may cut 10-15ms) is complementary and outside this report.

## Suggested patch stubs

### A. qsa_idx_short_min MRoPE guard (file: track_b_fast_qsa/qsa_idx_short_min.py)
```python
# replace lines 279-285 guard:
rotary = getattr(indexer, "rotary_emb", None)
if rotary is None:
    return None
mrope_section = getattr(rotary, "mrope_section", None)
if mrope_section is not None:
    # Qwen4 language-only text uses identical 3-row mrope positions;
    # 1D RoPE cos/sin is equivalent. Require interleaved/known config.
    if not getattr(rotary, "mrope_interleaved", False):
        return None
    if tuple(mrope_section) != (11, 11, 10):
        return None
    # optionally check positions is [3,M] with rows equal once per batch
if int(getattr(rotary, "rotary_dim", 0)) != 64:
    return None
```

### B. Skip unused q-side work under short fast path (file: qwen4_moe_plugin_impl/__init__.py or indexer_qsa.py wrapper)
```python
# in QSAIndexer.forward wrapper before orig_forward, expose module flag
# _QWEN4_QSA_FAST_ACTIVE True; inside indexer_qsa.py:
if not _qsa_fast_active():
    q = _gemma_rmsnorm(q.reshape(-1, self.index_head_dim), self.q_layernorm).reshape_as(q)
    q = apply_qsa_rope(self.rotary_emb, positions, q)
    q = q.to(self.indexer_dtype)
else:
    q = projected_q  # unused: qsa_select_* patched to no-op & fill only
# also skip block_indices = torch.empty(...) when fast path active
```

### C. Re-enable env flags after tmpdir/QSA metadata hardening
```bash
# launch env additions
export QWEN4_TRACKF_QSA_EPILOGUE=1
export QWEN4_QSA_INPLACE_DRAFT_METADATA=1   # only after 1-req longgen + block544 A/B
```

### D. HC down retile skeleton (track_f_hc_qsa_epilogue/hc_wmma_split.mu)
```
BM=64, BN=128, BK=64, THREADS=512 (4 x 128-thread groups, each group owns 16x16 tiling)
  grid((M+63)/64, (N+127)/128, splits)
  double-buffer sA[2][64][64], sB[2][128][64] (bf16, ~32KB)
  load A/B with uint4 async-copy style loop; sync; each warp-group loads frag & mma
  accumulate 2x2 fragments per group; final store fp32 partial only for splits>1
  epilogue fused last split: sum splits, bf16 round, SiLU, write lora/inj
```
