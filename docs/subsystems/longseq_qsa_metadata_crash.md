# Long-sequence QSA in-place draft metadata crash (MTP draft)

## Observed failure
- Run: `/workspace/bench/run_phase2_w4a16_step10a.sh` (`QWEN4_QSA_INPLACE_DRAFT_METADATA=1`).
- Long generation single request (prompt ~62 tokens, max_tokens=2048) crashed after
  762 completion tokens / seq_len ~824 in **target** FULL graph replay:
  `cuda_graph_utils.py:565 current_stream().synchronize()` ->
  `RuntimeError: MUSA error: operation aborted`, preceded by
  `c10_retrieve_device_side_assertion_info` warning.
- Exact same stack with `QWEN4_QSA_INPLACE_DRAFT_METADATA=0` (`run_phase2_w4a16_step10b.sh`,
  identical otherwise) passes long generation (1837 tokens) and 64-concurrency throughput.

## What was verified (CPU/GPU2 static + offline analysis)
- Older GPU2 microtests already in this directory (`log_probe_qsa_longseq_block544_graph_gpu2.txt`,
  `log_test_qsa_metadata_gpu2.txt`) show the fixed in-place update matches a fresh
  `QSAMetadataBuilder.build` bit-for-bit for `token_to_req`, `logical_positions`,
  `visible_blocks`, `slot_mapping`, and `k_work_metadata` for:
  - circular `CircularBufferSpec(block_size=8)` and compressed
    `MLAAttentionSpec(block_size=544, tokens_per_state=4)` (136 states/page),
  - single-request padded M=3 and multi-request padded M=64 shapes,
  - seq_lens 535..2048, including long sequence values and padding.
- Service KV cache groups are `(544, 544, 544, 544, 8, 544)` (step10a log line 509),
  confirming block sizes 8 / 544 / 136 used in the probes.
- FlashAttention AOT scheduler metadata is `None` on MUSA
  (`flash_attn.vllm_interface.mate_get_scheduler_metadata is None`), so
  `FlashAttentionMetadataBuilder.update_draft_decode_metadata` is a no-op; the only
  active in-place metadata refresh in env=1 is QSA.
- Original failure of `k_start_loc[0]=0` under MUSA capture is fixed by device fill / no
  scalar host->device store (`log_capture_root_cause_probe.txt`).

## Suspected bug / best hypothesis (not reproduced in CPU-only static analysis)
No numeric metadata mismatch was found in isolated tests. The remaining env=1-only delta
versus the known-good env=0 path is that the QSA draft decode metadata refresh executes
**inside the captured MUSA graph** as ~30 separate ATen kernels that allocate temporary
tensors per capture, and the compressed-slot mask reads `_qsa_main_slot_mapping`, which is
written in the same graph by the captured Triton `_compute_slot_mappings_kernel`.
Best hypothesis for the delayed target-graph abort:
1. Captured ATen temporary allocations in the draft decode graph / shared graph-pool
   lifetimes can alias or corrupt persistent state over many replays (seq~824 late crash),
   and/or
2. cross-library in-graph dependency ordering (Triton `compute_slot_mappings` ->
   ATen `masked_fill_` / elementwise metadata update -> model kernels) is not reliable on
   MUSA.
The in-place torch update by itself was verified value-correct in an isolated captured
graph, so a simple formula bug is unlikely; the hardened patch removes the captured
temporary allocations and reduces the update to a single Triton launch.

## Hardened patch ready
Path: `/workspace/qwen4_moe_plugin/track_d2_mtp_debug/patch_qsa_draft_metadata.py`
(backup: `.bak_pre_triton`; shared plugin file remains untouched, md5
`ba452ed6f461f81a381da4b95d6a4bce`).

Changes:
- Adds `_qsa_update_uniform_q1_kernel`, a single static-buffer Triton kernel that computes
  `token_to_req`, `logical_positions`, `visible_blocks`, circular/compressed
  `slot_mapping` (incl. `_qsa_main_slot_mapping` mask), and `k_work_metadata` in one
  launch with **zero temporary tensor allocations** (one captured node).
- Keeps the previous capture-safe elementwise torch path as fallback (CPU tests, Triton
  unavailable, kernel not warmed before capture, or `QWEN4_QSA_UPDATE_TRITON=0`).
- Kernel is warmed during vLLM's pre-capture warmup; if not ready while capturing it
  falls back rather than JIT-compiling inside capture.
- Existing env `QWEN4_QSA_INPLACE_DRAFT_METADATA=0` remains the known-good disable path;
  `QWEN4_QSA_UPDATE_TRITON=0` A/Bs the old elementwise update.

## CPU-only test results (run; no GPU used)
- `test_patch_qsa_draft_metadata_cpu.py` -> `log_test_qsa_metadata_cpu.txt`: ALL PASS
  (circular + compressed, padded/unpadded in-place updates match fresh build).
- New `test_qsa_fused_kernel_formula_cpu.py` ->
  `log_test_qsa_fused_kernel_formula_cpu.txt`: ALL PASS; mirrors the Triton kernel
  arithmetic row-by-row and matches fresh builder across circular block8 + compressed
  block544/136 for R=3/64, active=1/3/5/64, seq 535..2048 (service-like padded shapes).
- New GPU2 script (syntax-checked only, NOT run because GPU jobs are frozen):
  `/workspace/qwen4_moe_plugin/track_d2_mtp_debug/test_qsa_fused_kernel_gpu2.py`.

## Exact GPU test plan (when GPU2 is released)
1. GPU2 microtest, binds only GPU2:
   `MUSA_VISIBLE_DEVICES=2 MTHREADS_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2 \
    python /workspace/qwen4_moe_plugin/track_d2_mtp_debug/test_qsa_fused_kernel_gpu2.py`
   Expect all PASS, `_TRITON_UPDATE_READY=True`, zero capture warnings, stream not
   capturing, bit-equal fields for circular/compressed R=3/64 padded and long seq.
2. Re-run existing long-seq capture probes (`probe_qsa_longseq_block544_graph_gpu2.py`,
   `test_patch_qsa_draft_metadata_gpu2.py`) to confirm no regression; run
   `test_qsa_fused_kernel_gpu2.py` once with `QWEN4_QSA_UPDATE_TRITON=0` to validate the
   fallback path equivalence.
3. Full TP4 service A/B (after integrating this track_d2 module in place of shared copy,
   when allowed): long_generation smoke with env=1; expected pass >1837 tokens. If it
   still aborts, rerun with `MUSA_LAUNCH_BLOCKING=1` and then with
   `QWEN4_QSA_UPDATE_TRITON=0` to isolate kernel vs capture-path ordering; keep env=0 as
   known-good fallback.
4. Optional diagnostic if crash persists: capture a graph containing
   `BlockTables.compute_slot_mappings` + the update and verify `_qsa_main_slot_mapping`
   mask ordering and persistent sentinel buffers allocated during the same capture over
   >=2000 replays.
