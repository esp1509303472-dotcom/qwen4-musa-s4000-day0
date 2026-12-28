# Track U — Robustness & lazy-JIT / startup race hardening report

Scope: CPU/static audit only; no live plugin/backups/models/bench/services modified.
Deliverables are all under `/workspace/qwen4_moe_plugin/track_u_robustness/`:

| File | Purpose |
| --- | --- |
| `startup_isolation.py` | env-gated per-PID TMPDIR + safe cleanup/ownership + fork re-arm + shared Triton cache policy + cross-process compile lock |
| `prewarm_hooks.py` | deterministic pre-graph-capture warmup hook registry (wraps vLLM Model/Speculator CUDA graph managers) |
| `prewarm_qwen4.py` | concrete warmup callbacks for GDN / QSA / PLE / plugin / QSA short-KV / ctypes preload |
| `qsa_topk_runtime_patch.py` | optional env-gated patch collapsing QSA long-context `NUM_COLUMNS` specializations to runtime scalars |
| `PLUGIN_INIT_PATCH.md` | exact proposed `__init__.py` integration snippets + env table |
| `test_startup_isolation.py` | CPU/multiprocess/fork tests for TMPDIR isolation, cleanup, symlink refusal, compile lock |
| `test_prewarm_hooks.py` | CPU/mocked tests for hook ordering, fingerprint idempotence, error handling |
| `test_qsa_topk_runtime_patch.py` | CPU/mocked tests for QSA runtime-scalar top-k patch install/uninstall |

## 1. Root cause of Step13 `FileNotFoundError: .../mt_triton_kernel-*.lld.o.mubin`

Evidence from `/workspace/bench/phase2_step13_server.log`:

1. `causal_conv1d_update` was first called at 11:31:57 in a mixed batch on all 4
   TP workers (Worker_TP0..3) and all 4 failed in
   `triton/compiler/compiler.py:323 with open(mubin_path, "rb")`.
2. Each failed temp path has a **different** random prefix (`8ff87f`, `15c1de`,
   `f15b6d`, `c86058`), yet all four `.ll` files are byte-identical
   (`md5 894fd171...`), and each `.ll`/`.o` remains in `/workspace/tmp` while the
   corresponding `.lld.o.mubin` was never produced.
3. Just before the traceback the log contains four concurrent
   `lld execute fail: Aborted (core dumped)` lines from native
   `libtriton.so::translateLLVMIRToMUBIN`.

So the failure is not simply a duplicate output filename: 4 TP workers
lazily compiled the same Triton kernel concurrently on a cold path, and MUSA's
native `llc`/`ld.lld` stage aborted under concurrency. The Python side then
tried to open the expected `.lld.o.mubin` and raised FileNotFoundError. The
native compiler creates `mt_triton_kernel-<rand>.{ll,o,lld.o.mubin}` in
`TMPDIR` (`libtriton.so` strings: `mt_triton_kernel`, `lld.o.mubin`, `TMPDIR`,
`temp_directory_path`); MUSA `ld.lld` also derives its temp files from `TMPDIR`
(strings: `TMPDIR`, `lld-`, `.tmp%%%%%%%`).

### Why the kernel was compiled during serving, not startup

* vLLM 0.32 worker startup runs `profile_run(max_num_tokens, skip_attn=True)`
  (attn metadata `None`) -> `determine_available_memory()` ->
  `profile_cudagraph_memory()` -> `capture_model(profile_only=True)` with a
  minimal `min(max_num_reqs, max_capture_size) = 64` block KV cache **before**
  `kernel_warmup()` and before the real KV cache allocation. Step13 log order:
  11:30:07 first “Graph capturing finished in 3 secs”; 11:30:08 “JIT kernel
  warmup starting”; 11:30:12 second “Graph capturing finished in 1 secs”.
* During the profile run `attn_metadata is None`, so GDN `_forward_core`
  returns early via `_warmup_prefill_kernels`; `causal_conv1d_update` is never
  executed.
* During the first (profile) graph capture `attn_metadata` is present and the
  fused GDN fast GDN ctypes path handles the pure spec-decode dummy batch
  (`FAST_GDN_DEBUG fast path EXECUTED` in the log), bypassing vLLM's Triton
  `causal_conv1d_update` / `fused_sigmoid_gating_delta_rule_update`.
* At 64-concurrency throughput, a mixed prefill+decode eager batch arrives
  (chunked prefill + existing spec decodes). fused GDN rejects it
  (`num_prefills != 0`), falling back to vLLM `_forward_core`, which calls
  `causal_conv1d_update` (spec branch) for the first time in all 4 workers.
* `qwen_triton_warmup` warms `causal_conv1d_fn` (prefill) but **not**
  `causal_conv1d_update`; and its `fused_sigmoid_gating_delta_rule_update`
  warmup omits `num_accepted_tokens`, so it only compiles the
  `IS_SPEC_DECODING=False` variant (the spec variant used by the same mixed
  batch is another cold compile).

## 2. Startup isolation design (`startup_isolation.py`)

### Per-PID TMPDIR

* Plugin entry point `qwen4_moe_plugin_impl:register` loads the module at
  `load_general_plugins()` time (called from model registry / worker base /
  engine core / arg_utils); module import runs the snippet before model load
  and before any Triton compile. It only uses stdlib.
* Creates `/workspace/tmp/pid_<pid>` (mode 0700) with marker
  `.qwen4_tmpdir_owner` containing pid/uid/time, sets `os.environ["TMPDIR"]`
  and also sets `tempfile.tempdir = d` directly (not just `None`) so Python's
  cached `tempfile.gettempdir()` is correct even if torch/vLLM called it before
  plugin import. Native `libtriton`/`ld.lld` read `TMPDIR` at compile time, so
  env update is sufficient for them.
* Ownership/cleanup safety: refuses symlinks or foreign-owned dirs/files and
  fails open (keeps previous `TMPDIR`, logs warning); clears only its own PID
  dir on same-PID reuse; removes only its own marked dir at clean exit; prunes
  only direct children named `pid_<digits>` that are real dirs, owned by euid,
  carry a valid marker matching the name, and whose PID is dead
  (`/proc/<pid>` absent). Unmarked/foreign/legacy dirs are never deleted.
* Fork safety: the existing live inline patch only runs at module import; a
  forked worker inheriting the module would keep the parent PID directory.
  Track U registers `os.register_at_fork(after_in_child=...)` (and the plugin
  snippet also calls `install_runtime_hooks()` in `register()`) to re-arm for
  the child PID. The atexit cleanup is dynamic (`state pid == os.getpid()`), so
  a child cannot delete the parent's directory.
* Note: the live `__init__.py` currently already contains a minimal inline
  per-PID TMPDIR patch (mtime 11:47, added after Step13). Track U replaces it
  with this hardened version (ownership, cleanup, prune, fork, cache/lock).

### `TRITON_CACHE_DIR`: shared vs per-process

* **Keep shared** (`/workspace/.cache/triton`, or existing `TRITON_CACHE_DIR`).
  Verified on-container:
  - `get_cache_invalidating_env_vars()` returns `{}` for TMPDIR /
    TRITON_CACHE_DIR changes; `MUSAOptions.hash()` does not include TMPDIR or
    TRITON_CACHE_DIR. So per-PID TMPDIR does **not** reduce shared cache hits.
  - Triton `FileCacheManager.put` writes to
    `<cache_dir>/<key>/tmp.pid_<pid>_<uuid>/<file>`, then atomic `os.replace`;
    metadata group is written last. Shared cache reads/writes are safe across
    processes.
* The race is in **native compiler temp files / lld**, not in Triton cache
  writes; per-PID TMPDIR isolates those files.
* Optional defense-in-depth `QWEN4_TRITON_COMPILE_LOCK=1` (default on):
  wraps `triton.compiler.compiler.compile` (and package/triton exports) and
  `MUSABackend.make_mubin` with a re-entrant thread lock + POSIX `flock` on a
  shared lock file (default `$TRITON_CACHE_DIR/.qwen4_triton_compile.lock`).
  Only cache-missing compiles do real work; second rank enters after first and
  hits the shared cache, deduplicating compilation and serializing llc/lld.
  Lock is fail-open with warning if lock file unusable; reentrant for
  autotune/nested calls.
* A/B warning: `MUSA_ENABLE_LLC_OPT` is read inside `make_mubin` but is **not**
  in `MUSAOptions.hash()` or Triton env-vars key; toggling it while sharing the
  same `TRITON_CACHE_DIR` can reuse binaries compiled with the other setting.
  Use `QWEN4_TRITON_CACHE_DIR` per A/B arm or clear cache; not a CUDA cache
  issue (no `CUDA_CACHE_*`/`MUSA_*CACHE*` env found in torch_musa/libs; MUSA
  binary cache is Triton cache + driver).

## 3. Lazy-JIT audit of inference paths

| Area | Kernels / specialization risks | When it compiles today | Track U mitigation |
| --- | --- | --- | --- |
| GDN `causal_conv1d_update` | spec path `IS_VARLEN=True`, `IS_SPEC_DECODING=True`, `NP2_STATELEN` from `max_query_len` (qmax=num_spec+1), batch classes 1/generic/div16, `conv_state_indices[:,0]` stride=qmax; non-spec `IS_VARLEN=False`, `IS_SPEC_DECODING=False`, seqlen=1 | **Never warmed**; first eager pure-decode/spec or mixed batch; Step13 crash | `prewarm_gdn` warms both variants with exact layouts/strides and scalar classes |
| GDN `causal_conv1d_fn` | prefill; warmup exists but first capture uses minimal KV cache and `kernel_warmup` runs later | `qwen_triton_warmup` after profile capture | `prewarm_gdn` warms exact production layout before every capture; `prewarm_qwen4` only once per cache geometry |
| GDN `fused_sigmoid_gating_delta_rule_update` | heuristic flags `IS_SPEC_DECODING` (num_accepted_tokens), 2D vs 1D `ssm_state_indices`, `IS_VARLEN`, `IS_CONTINUOUS_BATCHING` | upstream warmup omits `num_accepted_tokens` -> spec variant cold at runtime | `prewarm_gdn` warms spec + non-spec variants (zero state index early-returns, no state mutation) |
| GDN FLA prefill suite (`chunk_gated_delta_rule`, `fused_post_conv_prep`, norm) | `fused_post_conv_prep` L classes 1/generic/div16; FLA T/chunk configs | `_warmup_prefill_kernels` during profile_run; upstream qwen warmup lengths (1,2,16), T=64 | profile_run compiles before first capture (serialized by compile lock); prefill FLA covered by upstream warmup + `prewarm_qwen4` GDN |
| GDN packed non-spec decode (`fused_recurrent_gated_delta_rule_packed_decode`) | alternate decode path if spec masks absent | not warmed by upstream | audit note; covered by per-PID TMPDIR+lock; enable `QWEN4_PREWARM_EXTENDED_SCALARS` path if used |
| QSA indexer decode | `_qsa_mqa_paged_uniform_kernel` (dql 1..k+1, TILES_PER_PROG profiles, BF16 vs FP8 compressed cache `num_warps=1`) | `warmup_qsa_mqa_paged_decode` only inside `kernel_warmup` **after first capture** | `prewarm_qsa` calls it before first capture (minimal + final cache) |
| QSA indexer prefill | `_qsa_mqa_paged_prefill_kernel` (page_table_width scalar, BF16/FP8) | not warmed at all; first long-context/eager prefill | `prewarm_qsa` calls `qsa_select_paged_prefill` for buckets 1K/2K/32K/40K |
| QSA MUSA top-k | `_qsa_mask_logits_musa_kernel` **`NUM_COLUMNS` constexpr** = `logits_width` derived from `max_seq_len` rounded to 64 -> unbounded specializations; `_qsa_copy_topk_musa_kernel` `NUM_SELECTED` (<=8 values) / `NUM_BLOCKS` | first prefill of each context length; non-capture-prone, latency spike + 4-rank race | prewarm buckets + optional `qsa_topk_runtime_patch` makes dims runtime `do_not_specialize` scalars (one specialization); recommended for long-context/8-bit plan |
| QSA expand/store/compress | `_expand_qsa_indices_kernel`, `_store_qsa_rows_kernel` (raw BF16 w128, compressed BF16/FP8 w128, rope int64 w3), `_compress_qsa_groups_kernel` | first capture/prefill (metadata None skips indexer in profile_run) | `prewarm_qsa` warms with negative slots/no-write dummies; uses actual cache dtypes/strides |
| QSA sparse attention | `_qsa_sparse_paged_gqa_splitk_kernel` + `_qsa_merge_splitk_kernel`; `IS_FP8` from cache dtype, `num_cache_blocks` scalar divisible/generic classes, `use_prefill_config` both | `warmup_qsa_sparse_paged_attention` after first capture; misses minimal profile capture | `prewarm_qsa` warms before both captures with bound cache dtype; for 8-bit KV, `kv_cache.dtype == uint8` automatically selects `IS_FP8=True` / `float8_e4m3fn` |
| QSA `qsa_prepare` | fused prepare kernel (MUSA `use_fused_qsa_prepare` is False today because condition requires `current_platform.is_cuda()`) | not called today; future plan must warm | audit note; warm if plan enables; `prewarm_qsa` can be extended |
| QSA MRoPE / Gemma norms | `triton_mrope` indexer specialization (n_qh=index heads, hd=128, sections) and `_gemma_rms_norm_kernel` H=128/256; profile_run skips QSAIndexer (metadata None), first capture compiles inside capture | first capture | `prewarm_plugin_kernels` warms Gemma norm ops; `triton_mrope` should be warmed/covered by prefill; see note below |
| PLE `ple_ngram_ids` / `ple_gate` | ngram dtype pairs (int32/int64 input/context), gate H/HC | profile_run (all 4 ranks concurrently on cold cache) | prewarm + lock |
| PLE `ple_conv` / writeback | `MODE` spec/decode/prefill, `SPEC_QUERY_LEN`, `HAS_INIT`, `FUSE_RESIDUAL`; skipped in profile_run because `attn_metadata is None`, compiled **inside first capture** | first capture / first eager prefill | `prewarm_ple` warms all modes with dummy state (no real cache writes) |
| Plugin QSA short fast fill | `_qsa_short_visible_fill_kernel`; `_launch_short_fill` intentionally falls back to native QSA selection inside capture when not warmed | first capture if QSA short-KV short-min off | `prewarm_custom_tracks` warms kernel before capture |
| QSA short-KV QSA shared-KV / short-min | `_qsa_shared_kv_splitk_kernel`/merge, `_qsa_idx_short_min_kernel`; guards skip/raise inside capture if not warmed | existing hook warms before capture when `QWEN4_QSA_SHARED_KV=1` | Track U hook also warms; 8-bit/fallback paths must keep native QSA warm (see below) |
| fused GDN GDN | ctypes AOT `libfused_gdn_decode.so`; pure spec decode only | no Triton JIT inside lib; mixed batches fall back to GDN Triton rows above | prewarm fallback variants; preload .so |
| HC/QSA HC/QSA epilogue | ctypes AOT `libhc_fused*.so`, `libqsa_epilogue.so`; BF16-only guards; fp8 KV/dim mismatch falls back to vLLM Triton HC/QSA norm+rope | no JIT inside libs; fallback kernels compiled profile_run/first capture | preload libs; prewarm fallback QSA norm/rope; 8-bit plan will fall back to native QSA (warm native) |
| shared-expert / A / D2 | ctypes AOT libs (`libqwen4_track_i_small.so`, `libqwen4_fast_moe.so`); D2 prewarms MoE workspaces M=(3,64,192,256) in `load_model` before capture; M<=512 guard | no Triton JIT; D2 fallback to TritonExperts/WNA16 for M>512 or guard failure is not prewarmed | preload libs; keep draft M<=512; note fallback risk |
| MTP draft capture | draft model shares backbone modules (PLE/HC/MoE, attention layers); each speculator graph manager capture calls prewarm hook with its own decode_query_len/max_num_reqs | profile capture includes speculator graphs | per-manager hook covers draft shapes; D2 M prewarm already exists |
| Generic sparse indexer | Qwen4Exp uses `qwen4_exp/nvidia/ops/qsa_indexer.py`, not generic `layers/sparse_attn_indexer.py` | n/a | noted |

### QSA long-context / 8-bit checklist

1. **No new lazy JIT inside capture**: all QSA kernels must be warmed before
   `ModelCudaGraphManager.capture`/`SpeculatorCudaGraphManager.capture` for the
   **current** bound cache dtype/shape; Track U hook runs both before the early
   profile capture (minimal 64-block cache) and before the real capture (final
   cache). If a new plan adds kernels (e.g., FP8 cast/quantize or new sparse
   attention variants), register a callback in `prewarm_hooks.register()` that
   warms them with bound cache tensors and both minimal/final geometries.
2. **8-bit KV**: QSA already supports FP8-e4m3 main KV (`uint8` storage viewed
   as `float8_e4m3fn`) and FP8 indexer KV (`indexer_kv_dtype="fp8"`).
   - `warmup_qsa_sparse_paged_attention` detects `kv_cache.dtype == uint8` and
     warms `IS_FP8=True` with `cache_dtype=float8_e4m3fn`; make sure it is
     called with the FP8 cache **before first capture** (currently only
     after first capture in `kernel_warmup`).
   - `warmup_qsa_mqa_paged_decode` warmups with `k_cache.dtype` (FP8) and
     `num_warps=1` for FP8; call before first capture too.
   - QSA short-KV shared-KV rejects FP8 (`kv_cache_dtype in ("auto","bfloat16")`
     and cache dtype BF16), HC/QSA QSA epilogue rejects non-BF16 KV/QKV;
     both fall back to native QSA path -> native FP8 QSA indexer/attention/
     store kernels must be warmed, not just QSA short-KV/epilogue.
   - Our `prewarm_qsa` runs with actual bound dtypes; if enabling FP8 plan
     after a BF16 run, run with clean/separate `TRITON_CACHE_DIR` or ensure
     prewarm sees FP8 caches.
3. **Long context `NUM_COLUMNS`**: enable `QWEN4_QSA_TOPK_RUNTIME_SCALARS=1`
   (module `qsa_topk_runtime_patch.py`) to replace constexpr `NUM_COLUMNS`
   with do-not-specialize runtime scalar; otherwise only the configured
   `QWEN4_PREWARM_QSA_SEQ_BUCKETS` compile keys are warm and arbitrary request
   context lengths still trigger lazy JIT (protected from crash by per-PID
   TMPDIR + compile lock, but with latency spikes). Keep long-context decode
   eager via existing `patch_qsa_fast` guard (`_FAST_LIMIT=2051` and
   `patch_qsa_long_context_eager`/dispatch guard); never route long-context
   batches through short-context captured graphs.

## 4. Verification commands (run on GPU by main)

CPU tests (already run here, all pass):

```bash
cd /workspace/qwen4_moe_plugin/track_u_robustness
python3 -m unittest -v test_startup_isolation.py test_prewarm_hooks.py test_qsa_topk_runtime_patch.py
```

GPU validation commands (do not run from Track U agent):

```bash
# 0) Backup / clear Triton cache to force cold-cache compile stress (optional)
mv /workspace/.cache/triton /workspace/.cache/triton.bak_$(date +%s)

# 1) Start server with Track U integration + recommended env (existing launch script env plus)
export QWEN4_TMPDIR_PER_PID=1 QWEN4_TMPDIR_BASE=/workspace/tmp
export QWEN4_TRITON_COMPILE_LOCK=1 QWEN4_TRITON_CACHE_DIR=/workspace/.cache/triton
export QWEN4_QSA_TOPK_RUNTIME_SCALARS=1
export QWEN4_PREWARM_QSA_SEQ_BUCKETS=1024,2048,32768,40960
# run existing run_phase2_w4a16_step13_qsaepi.sh with TMPDIR unset (plugin sets per-pid)
unset TMPDIR
bash /workspace/bench/run_phase2_w4a16_step13_qsaepi.sh > /workspace/bench/phase2_step_u_server.log 2>&1 &

# 2) Startup log checks: distinct pid TMPDIR per process, warmup before first capture, no lld abort
grep -E "Track U:|JIT kernel warmup|Graph capturing finished|lld execute fail|FileNotFoundError" /workspace/bench/phase2_step_u_server.log | head -80
ls -ld /workspace/tmp/pid_*  # one dir per worker/process, 0700, marker present

# 3) 64-concurrency / mixed prefill+decode regression + TTFT/smoke
# (reuse eval_qwen4.py smoke/throughput/ttft commands from bench scripts)
# Expect: 64/64 zero failures, no lld abort/FileNotFound, no new
# "Triton kernel JIT compilation during inference" warnings after warmup.
grep -c "JIT compilation during inference" /workspace/bench/phase2_step_u_server.log   # expect 0

# 4) Verify QSA runtime-scalar patch owns the single mask/copy specialization
grep -R "qsa_mask_logits_runtime_kernel\|qsa_copy_topk_runtime_kernel" -n /workspace/.cache/triton | wc -l
# expect >=1 distinct kernel cache entry (one specialization across all context lengths),
# and no _qsa_mask_logits_musa_kernel new entries during long-context requests.

# 5) 8-bit KV plan smoke: launch with fp8 KV / indexer fp8 config, repeat steps 2-4.
# Check no runtime Triton JIT warnings and no FileNotFound/lld abort under 4x TP.
```

## 5. Notes / residual risks

* `prewarm_qwen4.prewarm_gdn`/`prewarm_ple` compile a bounded set of scalar
  classes; warmup cost is paid once per cache geometry and deduplicated across
  ranks by the compile lock + shared cache. Use `QWEN4_PREWARM_EXTENDED_SCALARS=1`
  to warm extra scalar classes for unusual batch sizes if needed.
* If a guard falls back to vLLM Triton FusedMoE/TritonWNA16Experts beyond the
  current FastMoE/S4000/D2 paths (e.g., draft M>512), those kernels are not in
  the deterministic catalog; per-PID TMPDIR + compile lock still prevent the
  concurrent-lld crash, but expect a one-time latency spike; extend
  `prewarm_hooks.register()` if that path becomes production.
* `prewarm_qsa` allocates temporary workspaces in the QSA prefill warmup calls;
  it runs before graph capture, so graph-pool memory is unaffected; if GPU
  memory is tight at that point it is best-effort (logs debug) and the lock/
  TMPDIR protective layer still applies.
* `prewarm_qsa` warms both QSA main-attention and indexer `triton_mrope`
  specializations using 2D positions; if a future plan adds a distinct RoPE
  layout (1D positions / different head count), extend that block or rely on
  the per-PID TMPDIR + compile lock protective layer.
