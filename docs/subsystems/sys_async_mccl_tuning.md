# Wave6 Module-Sys-Async — deterministic launch config, KV capacity, async scheduling & MCCL thread audit

Scope: CPU/static audit + one tiny standalone MCCL world1 allreduce on GPU0. No
`vllm serve` launched, no service touched, no edits outside
`/workspace/qwen4_moe_plugin/wave6_sys_async/`. GPU0 was 0 MiB before/after; GPU1
showed 233 MiB from an external process (outer guard will refuse until all 4 GPUs
are 0 MiB).

Deliverables in this directory:
- `wave6_sys_async_env.sh` — single-source env/variant config (k2/k3, async toggle, KV flag, phase5 new Track flags, optional MCCL caps off by default).
- `run_wave6_outer.sh` — port-8000 vllm listener stop/verify, reject other vllm, verify GPUs 0-3 at 0 MiB, launch via `track_e_system/numa_pin_vllm.py`.
- `run_wave6_inner.sh` — exact `vllm serve` command builder; supports `--kv-cache-memory`, `--gpu-memory-utilization`, `--async-scheduling` toggle, `DRY_RUN=1`.
- `run_k2.sh` / `run_k3.sh` — variant wrappers.
- `dryrun_k2.txt`, `dryrun_k3.txt`, `dryrun_k2_async_on.txt`, `dryrun_k2_async_off.txt` — verified dry-run snapshots.
- `mccl_thread_test.py`, `mccl_*.json`, `mccl_thread_results.json` — world1 allreduce thread probe.

## 1. Usage / command matrix

```bash
cd /workspace/qwen4_moe_plugin/wave6_sys_async
# CPU-only verification (no GPU, no vLLM):
DRY_RUN=1 ARM=k2 bash run_wave6_inner.sh
DRY_RUN=1 ARM=k3 bash run_wave6_inner.sh
DRY_RUN=1 ARM=k2 ASYNC_SCHEDULING=1 bash run_wave6_inner.sh   # explicit --async-scheduling
DRY_RUN=1 ARM=k2 ASYNC_SCHEDULING=0 bash run_wave6_inner.sh   # --no-async-scheduling
# Real launch (guarded; requires all 4 GPUs 0MiB and no other vllm serve):
./run_k2.sh
./run_k3.sh
```

| Item | k2 | k3 |
|---|---|---|
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":2}` | `{"method":"mtp","num_speculative_tokens":3}` |
| `cudagraph_capture_sizes` | `[3,64,192]` | `[4,64,256]` |
| `max_cudagraph_capture_size` | `192` | `256` |
| `QWEN4_MTP_DRAFT_W4A16_PREWARM_M` | `3,64,192` | `3,4,64,192,256` |
| `QWEN4_FAST_MOE_PREWARM_M` | `3,4,5,64,192,256,320` | same |
| `QWEN4_FAST_MOE_MAX_M` / draft MAX_M | 2048 | 2048 |

Exact common flags (both arms): `--tensor-parallel-size 4 --dtype bfloat16 --max-model-len 69632 --max-num-seqs 64 --max-num-batched-tokens 2048 --block-size 32 --gpu-memory-utilization 0.935 --attention-config.backend FLASH_ATTN --generation-config vllm --override-generation-config '{"temperature":0}' --default-chat-template-kwargs '{"reasoning_effort":"off"}' --disable-custom-all-reduce --stream-interval 8 --hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}} --compilation-config <above> --kernel-config '{"enable_jit_warmup": false}' --kv-cache-dtype fp8_e4m3 --kv-cache-memory 31250000000 --host 0.0.0.0 --port 8000`, plus `--language-model-only`, chat template, served name, trust-remote-code, and optional async flag.

Key env (exact file `wave6_sys_async_env.sh`; same base as phase5 cfg_env):
`MUSA/MTHREADS/CUDA_VISIBLE_DEVICES=0,1,2,3`; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false`; `QWEN4_PLE_PINNED=0`, `QWEN4_PLE_SYNC_LOOKUP=1`; `QWEN4_SHARE_QSA_TOPK_BUFFER=1`; new phase5 flags `QWEN4_QSA_INDEXER_J3=1 QWEN4_HC_LANE2=1 QWEN4_QSA_SPARSE_WMMA=1 QWEN4_MTP_DRAFT_FREE_BF16=0 QWEN4_QSA_DISABLE_ROPE_POS_CACHE=1 QWEN4_QSA_ALLOW_MROPE=1`; plus FastMoE/C/F/Y/I/W/D2/K/J1/J2 flags from cfg_env; obsolete/negative envs unset. `ASYNC_SCHEDULING` defaults to `auto`.

## 2. `--kv-cache-memory` + `--gpu-memory-utilization` audit (verified in this build)

- vLLM v0.32.1.dev77 defines canonical CLI `--kv-cache-memory-bytes` (`arg_utils.py:1363`); there is no separate `--kv-cache-memory` option. However `FlexibleArgumentParser` inherits argparse with abbreviation enabled, so `--kv-cache-memory 31250000000` is an unambiguous prefix and **parses to `kv_cache_memory_bytes=31250000000`** (parse-tested alongside `--gpu-memory-utilization 0.935`; dry-runs and EngineArgs parse PASS). Canonical flag can be substituted via `KV_CACHE_MEMORY_FLAG=--kv-cache-memory-bytes`.
- Both flags coexist: `CacheConfig` has no mutual-exclusion validator; `gpu_worker.determine_available_memory()` early-returns after `profile_run()` when `kv_cache_memory_bytes` is set, logging that profiling is skipped and `gpu_memory_utilization` is ignored for KV sizing. `profile_run` still compiles/runs as required (`--kernel-config {"enable_jit_warmup": false}` still respected; parsed `enable_jit_warmup=False`).
- IMPORTANT: `gpu_worker.init_device()` still calls `request_memory()`, which raises if `init_snapshot.free_memory < util * total_memory`. Phase5 logs show free 45.54-45.81 GiB / 47.9 GiB. At util 0.96 requested=45.98 GiB → **fails the free-memory check even though KV is explicit**; 0.935 requested=44.79 GiB → passes (0.95=45.50 passes marginally). Default is therefore **`GPU_MEM_UTIL=0.935`** (validated in phase5); do not set 0.96 with this deterministic-KV path.

### Capacity math (block model, block=576, fp8 main + BF16 side/Mamba, block-size 32, L=69632)
- `bytes_per_block = 11*(576*512 + 144*128*2) = 3,649,536 B`; `bpr(69632)=ceil(69632/576)+12+4+1=121+17=138`.
- `KV=31,250,000,000 B = 29.1038 GiB`; blocks = `floor(31,250,000,000/3,649,536) = 8,562` (leftover 2,672,768 B).
- `concurrency = floor(8562/138) = 62`; engine token metric = `62*69,632 = 4,317,184 tokens` (~4.31M, 62.00x). This matches the prompt's expected ~4.31M (phase5 at 28.07 GiB min-rank gave 59.85x / 4,167,323 tokens, same formula).

### Memory fit vs 47.9 GiB total
Phase5 k2 log measured per-rank non-KV (`consumed + peak_activation 0.19 + graph 0.07`), at max_num_batched_tokens=2048/new flags:
| rank | consumed | non-KV incl act+graph | +29.104 GiB KV | headroom vs 47.9 |
|---|---:|---:|---:|---:|
| TP0 | 15.69 | 15.95 | 45.05 | 2.85 GiB |
| TP1 | 16.52 | 16.78 | 45.88 | **2.02 GiB (worst)** |
| TP2 | 15.28 | 15.54 | 44.64 | 3.26 GiB |
| TP3 | 14.14 | 14.40 | 43.50 | 4.40 GiB |
With prompt assumption 15-16 GiB non-KV + 29.104 + 1 GiB runtime headroom = 45.10-46.10 GiB, slack 1.80-2.80 GiB. **Fits**, with ~2 GiB worst-rank physical headroom on current plugin stack.
Caveat: older PLE_PINNED=0 runs measured non-KV 17.78-19.19 GiB; at 17.78 + 29.104 + 1 GiB = 47.88 GiB (0.02 GiB slack), at 19.19 it does not fit (−1.39 GiB). This config depends on the phase5 reduced non-KV (14.4-16.8 GiB from 2048 batch/QSA sharing/new flags). Watch startup worker logs for actual consumed/available KV; fallback levers without plugin edits: `QWEN4_MTP_DRAFT_FREE_BF16=1` (~0.73 GiB/rank saving, needs validation), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` (~0.13 GiB transient, TTFT cost).

## 3. Async scheduling audit

- Flag exists in this build: `arg_utils.py:2640 async_scheduling`, `--async-scheduling` / `--no-async-scheduling` both parse-tested (True/False).
- Default is `None`; `config/vllm.py:1585-1644` auto-enables **True** when spec method is in `EagleModelTypes` (includes `mtp`), `disable_padded_drafter_batch=False` (default), executor supports async (multiproc executor returns True), PP=1, and not ROCm DeepEP DBO. Earlier DP runs already logged "Disabling NCCL for DP synchronization when using async scheduling", confirming auto-enable is active in this build; phase5 k2 ran with no explicit flag (thus auto-enabled unless a plugin changed config — plugin has no async_scheduling/scheduler hooks; MUSA `check_and_update_config` does not alter it).
- Compatibility: explicit `--async-scheduling` with MTP passes vLLM validation (rejects only unsupported spec methods, `disable_padded_drafter_batch=True`, unsupported executor/PP). Runner has async-aware paths for MTP/spec decode (separate output-copy streams/events, `use_async_spec_decode`, draft token copy events) and hybrid Mamba (skips CPU accepted-count sync when mamba_cache_mode != align; async handled). MUSA graph capture/replay in runner is async-aware; plugin's only graph hook (`QWEN4_MUSA_GRAPH_SYNC=1`, mode target_only) keeps default per-replay sync; test `--no-async-scheduling` via `ASYNC_SCHEDULING=0` as rollback if any longgen/metadata race appears. Note: `--max-num-batched-tokens 2048` with MTP triggers vLLM's informational warning that `max_num_scheduled_tokens` is clamped to 2048 (expected, not fatal).
- Toggle implementation: `ASYNC_SCHEDULING=auto` (default, omit flag), `1` → `--async-scheduling`, `0` → `--no-async-scheduling`; verified in dry-runs.

## 4. MCCL thread audit (tiny standalone world1 allreduce, GPU0 only)

Probe: `torch.distributed` backend `mccl`, world_size=1, GPU0, one 64x64 allreduce + 200-iter timing; `/proc/self/status Threads` measured before/after. Baseline matches reported issue: threads go 1 → 2 (torch import) → 6 (set_device) → 8 (`init_process_group`) → **202 after first allreduce (194 native threads created)**; only `pt_mccl_heartbt` and `pt_mccl_watchdg` are named, remaining 194 are anonymous pthreads (`comm=python3`), created on first collective kernel launch (not at PG init; `torch.set_num_threads(1)`/`set_num_interop_threads(1)` and `OMP_NUM_THREADS=1` do not prevent it). `ldd` shows libmccl.so 2.11.4 links `libmusart.so.5`; named MCCL env strings found: `MCCL_MAX/MIN_NCHANNELS`, `MCCL_MAX/MIN_P2P_NCHANNELS`, `MCCL_SOCKET_NTHREADS`, `MCCL_NSOCKS_PERTHREAD`, `MCCL_LAUNCH_MODE`, `MCCL_THREAD_THRESHOLDS`, `MCCL_LL128_NTHREADS`, `MCCL_NTHREADS`, `MCCL_GRAPH_REGISTER/HELPER_DISABLE`, `MCCL_GROUP_MUSA_STREAM`, `MCCL_MTB_DISABLE`, `MCCL_DMABUF_ENABLE`, `MCCL_P2P_DISABLE`, `MCCL_ALGO/PROTO`.

Measured matrix (all functional: `allreduce_ok=True`, small-tensor latency ~30-40 µs/op):
| env combo | after init | after first allreduce | after destroy |
|---|---:|---:|---:|
| baseline (+MCCL_GRAPH_REGISTER=1) | 8 | **202** | 199 |
| MIN/MAX_NCHANNELS=1 + MIN/MAX_P2P_NCHANNELS=1 | 8 | 202 | 202 |
| + SOCKET_NTHREADS=1 NSOCKS_PERTHREAD=1 | 8 | 202 | 202 |
| + LL128_NTHREADS=1 | 8 | 202 | 202 |
| MCCL_MAX_NCHANNELS=1 (only) | 8 | 202 | 202 |
| MCCL_MAX_NCHANNELS=2 | 8 | 202 | 202 |
| MCCL_NTHREADS=1 | 8 | 202 | 202 |
| MCCL_LAUNCH_MODE=Serial / Parallel | 8 | 202 | 202 |
| MCCL_THREAD_THRESHOLDS=0 / 1000000000 | 8 | 202 | 202 |
| MCCL_ALGO=Ring MCCL_PROTO=Simple | 8 | 202 | 202 |
| MCCL_GRAPH_REGISTER=0 / GRAPH_HELPER_DISABLE=1 / GROUP_MUSA_STREAM=1 / MTB_DISABLE=1 / DMABUF_ENABLE=0 / P2P_DISABLE=1 | 8 | 202 | 202 |
| `taskset -c 0` | 7 | 202 | 202 |
| `torch.set_num_threads(1)` + `set_num_interop_threads(1)` | 8 | 202 | 202 |

Result: **no tested MCCL env cap reduces the 194-thread pool**; channel count changed (`MCCL_DEBUG=INFO` showed 1 or 2 coll channels) without changing thread count, so these threads are not MCCL channel/proxy workers. Full per-run JSON is in `mccl_thread_results.json`.

Recommendation / tradeoffs: do **not** set `MCCL_*_NCHANNELS=1`/socket caps in production — no thread reduction was observed, and forcing 1 channel/socket can throttle TP4 collective channel parallelism. `MCCL_THREAD_CAPS` toggle in `wave6_sys_async_env.sh` defaults off for experiments only. The pids budget (~1933/2048) pressure therefore comes from ~194 native threads per process (libmusart/libmccl first-collective pool) and can only be mitigated operationally (raise container `pids.max` if allowed, avoid extra worker processes, keep OMP/PyTorch thread caps already in place); no safe MCCL env-only fix found. All test processes exited; GPU0 returned to 0 MiB; no service was started.

## 5. Launch checklist
- GPU guard requires all 4 GPUs 0 MiB; currently GPU1 had 233 MiB external at audit time — re-check `mthreads-gmi` before launching.
- Verify first startup log: `Initial free memory ... reserved 29.10 GiB ... skipped memory profiling`; `MUSA KV cache size: 4,317,184 tokens, Maximum concurrency ... 62.00x`; `kv cache group sizes (576, 576, 576, 576, 8, 576)`; no `Async scheduling ... disabled` warning; all phase5 track warnings installed; no "failed to install".
- Keep `GPU_MEM_UTIL<=0.95`; never 0.96 with explicit KV (request_memory free check fails). Rollback async: `ASYNC_SCHEDULING=0`. Rollback new flags individually via env (`QWEN4_QSA_INDEXER_J3=0`, `QWEN4_HC_LANE2=0`, `QWEN4_QSA_SPARSE_WMMA=0`, `QWEN4_SHARE_QSA_TOPK_BUFFER=0`, `QWEN4_QSA_ALLOW_MROPE=0`, `QWEN4_QSA_DISABLE_ROPE_POS_CACHE=0`).
