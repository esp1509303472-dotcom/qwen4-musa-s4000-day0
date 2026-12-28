# fused GDNFG — Final launch/acceptance configuration audit (k2 / k3)

Scope: CPU/static preparation only. No GPU was used, no `vllm serve` was
started/stopped, no shared plugin/bench/backups/models were edited. Work is
confined to `/workspace/qwen4_moe_plugin/track_cfg_k3/`.

Artifacts in this directory:
- `cfg_env.sh` — single-source env/variant config sourced by outer + inner.
- `run_cfg_outer.sh` — stop/wait old :8000 service (verified vllm listener only),
  reject other vllm processes, verify **all 4 GPUs 0MiB via mthreads-gmi**,
  launch through `track_e_system/numa_pin_vllm.py`.
- `run_cfg_inner.sh` — constructs quoted JSON config arrays and `exec`s
  `vllm serve`; supports `DRY_RUN=1` for CPU-only command/env verification.
- `run_cfg_k2.sh` / `run_cfg_k3.sh` — variant wrappers (`ARM=k2|k3`).
- `analyze_capacity.py` + `capacity_analysis.txt` — reproducible memory/capacity audit.
- `preflight_cfg.py` + `preflight_cfg.log` — CPU static/launcher/guard audit (`PASS`).
- `dryrun_k2.txt` / `dryrun_k3.txt` — dry-run output snapshots.

## 1. Exact launcher usage / recommended env

Run only when GPUs 0-3 are free (other agents currently use GPUs 1/3). Both
variants default `PORT=8000`, `GPU_MEM_UTIL=0.96`, `KV_DTYPE=fp8_e4m3`,
`MAX_MODEL_LEN=69632`, `MAX_NUM_SEQS=64`, `MAX_NUM_BATCHED_TOKENS=4096`,
`BLOCK_SIZE=32`, `STREAM_INTERVAL=8`.

```bash
cd /workspace/qwen4_moe_plugin/track_cfg_k3
# k2 (baseline/champion candidate)
./run_cfg_k2.sh
# k3 (MTP k=3 candidate)
./run_cfg_k3.sh
# CPU-only command/env check (no vLLM, no GPU):
DRY_RUN=1 ARM=k2 bash run_cfg_inner.sh
DRY_RUN=1 ARM=k3 bash run_cfg_inner.sh
```

`run_cfg_outer.sh` behavior:
1. resolves `ARM`, refuses unknown values; sources `cfg_env.sh`;
2. if target `$PORT` has a listener, verifies `/proc/<pid>/cmdline` contains
   `vllm` + `serve`, sends SIGTERM (never blind `pkill`), waits up to
   `STOP_TIMEOUT_S=180` for port closed **and** all 4 GPUs 0MiB. Optional
   `FORCE_KILL_OLD=1` only re-verified old port PIDs after timeout;
3. refuses if any other `vllm serve` process remains (does not kill it);
4. re-checks `mthreads-gmi --query-gpu=index,memory.used --format=csv,noheader,nounits`
   and requires exact indexes `{0,1,2,3}` all `0` MiB;
5. `exec python3 /workspace/qwen4_moe_plugin/track_e_system/numa_pin_vllm.py -- bash run_cfg_inner.sh`.
If GPUs are not all 0MiB (e.g. other agents on GPU1/3), launch aborts with rc=6.

### Variant matrix (verified via DRY_RUN JSON parse)

| Item | k2 (`run_cfg_k2.sh`) | k3 (`run_cfg_k3.sh`) |
|---|---|---|
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":2}` | `{"method":"mtp","num_speculative_tokens":3}` |
| `cudagraph_capture_sizes` | `[3,64,192]` | `[4,64,256]` |
| `max_cudagraph_capture_size` | `192` | `256` |
| `QWEN4_MTP_DRAFT_W4A16_PREWARM_M` | `3,64,192` | `3,4,64,192,256` (4 required for q=4 draft-prefill/decode capture shapes) |
| `QWEN4_FAST_MOE_PREWARM_M` | `3,4,5,64,192,256,320` | same |
| `QWEN4_MTP_DRAFT_W4A16_MAX_M` | `512` | `512` |
| `QWEN4_FAST_MOE_MAX_M` | `512` | `512` |

Core env (same both variants; exact file `cfg_env.sh`):
```
MUSA/MTHREADS/CUDA_VISIBLE_DEVICES=0,1,2,3
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
TOKENIZERS_PARALLELISM=false TMPDIR=/workspace/tmp/pid_$$ (plugin also per-PID)
MUSA_EXECUTION_TIMEOUT=3000000
TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor TRITON_CACHE_DIR=/workspace/.cache/triton
VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 VLLM_USE_DEEP_GEMM_E8M0=0
VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_USE_BREAKABLE_CUDAGRAPH=0
QWEN4_TMPDIR_PER_PID=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
QWEN4_PLE_SYNC_LOOKUP=1 QWEN4_PLE_PINNED=0
QWEN4_TRITON_PLE_NGRAM=1 QWEN4_FUSED_GEMMA_NORM=1 QWEN4_LOCAL_ARGMAX=1
QWEN4_DP_LOCAL_ARGMAX=1 QWEN4_LOCAL_ARGMAX_1D=1
QWEN4_S4000_W4A16=1 QWEN4_FAST_MOE=1 QWEN4_FAST_MOE_MAX_M=512
QWEN4_FAST_GDN=1 QWEN4_TRACKF_HC_FUSED=1 QWEN4_HC_LANE_PACKED=1
QWEN4_FAST_TOKENIZER=1 QWEN4_MUSA_GRAPH_SYNC=1
QWEN4_MUSA_GRAPH_SYNC_MODE=target_only MCCL_GRAPH_REGISTER=1 MUSA_ENABLE_LLC_OPT=1
QWEN4_MTP_DRAFT_W4A16=1 QWEN4_MTP_DRAFT_FC_LOCAL=1
QWEN4_TRACK_I_FUSED_SMALL=1 QWEN4_TRACK_W_ROUTER_FUSION=1
QWEN4_QSA_DYNAMIC_INDEXER=1 QWEN4_QSA_SPARSE_KV=1
QWEN4_QSA_KV8BIT=1 QWEN4_QSA_KV8BIT_STORE=native
QWEN4_TRACKF_QSA_EPILOGUE=1
QWEN4_QSA_INPLACE_DRAFT_METADATA=1   # optional toggle; set 0 to rollback
# unset: QWEN4_QSA_SHORT_FAST QWEN4_QSA_SHARED_KV QWEN4_QSA_IDX_SHORT_MIN
#        QWEN4_QSA_FAST_MAX_SEQ QWEN4_QSA_FUSED_QKNORM QWEN4_QSA_DENSE
#        QWEN4_S4000_W4A16_DEBUG QWEN4_MOE_FORCE_GEMV
#        QWEN4_DISABLE_MP22_FUSED_MOE VLLM_QWEN4_PROFILE_LAYERS QWEN4_PROFILE_LAYERS
#        QWEN4_LOCAL_ARGMAX_FUSED QWEN4_MTP_DRAFT_TOPK QWEN4_DRAFT_EOS_MASK
```
Fixes vs existing `/workspace/bench/run_phase3_*` scripts:
- `QWEN4_PLE_PINNED` changed 1 -> **0** (per instruction; pinned-host path
  measured slower and does not deliver the theoretical 9.54 GiB TP4 saving).
- `QWEN4_QSA_KV8BIT_STORE` default `triton` -> **`native`**.
- `QWEN4_TRACKF_QSA_EPILOGUE=1` enabled (was unset).
- `QWEN4_QSA_INPLACE_DRAFT_METADATA=1` enabled via optional env
  (`QWEN4_QSA_INPLACE_DRAFT_METADATA=0` disables) instead of always unset.
- Explicit `QWEN4_MTP_DRAFT_W4A16_PREWARM_M` and `QWEN4_FAST_MOE_PREWARM_M`.
- Exact variable names: `QWEN4_MUSA_GRAPH_SYNC=1` + `QWEN4_MUSA_GRAPH_SYNC_MODE=target_only`.
  A literal `QWEN4_MUSA_GRAPH_SYNC=target_only` is WRONG: plugin checks `!= "0"`
  (sync stays on) and MODE remains empty (selective patch not installed).
- JSON configs are built as shell arrays via `printf` and verified with
  `json.loads` in `preflight_cfg.py`; no whitespace/quoting drift.

### Exact generated vLLM command per variant (from `DRY_RUN=1`)

Common flags (both variants):
```bash
exec vllm serve /workspace/models/Qwen4-35B-A3B-W4A16 \
  --served-model-name Qwen4-35B-A3B --trust-remote-code \
  --chat-template /workspace/models/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --language-model-only --tensor-parallel-size 4 --dtype bfloat16 \
  --max-model-len 69632 --max-num-seqs 64 --max-num-batched-tokens 4096 \
  --block-size 32 --gpu-memory-utilization 0.96 \
  --attention-config.backend FLASH_ATTN --generation-config vllm \
  --override-generation-config '{"temperature":0}' \
  --default-chat-template-kwargs '{"reasoning_effort":"off"}' \
  --disable-custom-all-reduce --stream-interval 8 \
  --hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}' \
  --speculative-config '<VARIANT_SPEC_JSON>' \
  --compilation-config '<VARIANT_COMP_JSON>' \
  --kv-cache-dtype fp8_e4m3 --host 0.0.0.0 --port 8000
```
k2:
```
--speculative-config '{"method":"mtp","num_speculative_tokens":2}'
--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,64,192],"max_cudagraph_capture_size":192,"custom_ops":["all"]}'
```
k3:
```
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,64,256],"max_cudagraph_capture_size":256,"custom_ops":["all"]}'
```

### MTP k=3 expected acceptance / net throughput (Track R history)
- Historical paired k2 vs k3 (same plugin era):
  - BF16 nosync LLC: k2 687.89 tok/s, MAL 2.132, TPOT 93.3 ms vs k3 652.03
    tok/s, MAL 2.334 (p3 0.231), TPOT 99.2 ms -> step +16.4%, **-5.2% tok/s**.
  - cap64_qsafast: k2 626.45 vs k3 600.12 tok/s -> step +14.7%, **-4.2% tok/s**.
- Expected k3 acceptance: p1 ~0.67-0.69, p2 ~0.40-0.42, p3 ~0.22-0.26 ->
  MAL ~2.28-2.35 (vs k2 ~2.08-2.12, +9-11% tokens/step), but measured component
  deltas (BM8 MoE M256 +6.0-6.5ms, HC +3.6ms, GDN +1.5ms, extra draft/decode/
  metadata/M-scaling) total ~17-25ms (+13-19%) on a ~130ms step. Expected net
  ~-3..-9% steady throughput vs k2 (~930-1000 tok/s on current stack; k2 phase3
  measured 973-1016 tok/s). k2 remains default champion; k3 is A/B candidate.
- Long-context k3 third-position acceptance is unreliable (historical 0.15-0.38
  at 8-10K). 64K TTFT expected k3 ~neutral vs k2; `--max-model-len 69632`
  required for `ttft-long`/`throughput-long`.

## 2. Capacity analysis (full numbers in `capacity_analysis.txt`)

Model validated exactly against logs: fp8 main KV + BF16 Mamba/side caches,
`block=576`, `bytes/block=3,649,536`, `bpr=138` at L=69,632,
`TOTAL_GPU=47.900 GiB`; capacity reproduces `0.90 -> 3,899,896` tokens
(clean `phase3_memdbg`) and all other phase3 logs within a few blocks.

Required live token slots:
- `64*(65536+1024)` arithmetic = **4,259,840** (prompt notes 4,260,608; difference
  is 768 tokens = 12 tok/stream; use the prompt's 4,260,608 as conservative).
- `64*(65536+1536)` = **4,292,608** (matches prompt).
- Target with margin = **4,350,000**; 64 concurrent at full 69,632 = 4,456,448.
- Exact block need: `bpr(66560)=133 -> 8512 blocks (28.93 GiB)`; `bpr(67072)=134
  -> 8576 blocks (29.15 GiB)`.

Observed clean-start memory (@util 0.90):
- `phase3_memdbg` (PLE_PINNED=1, DEBUG): worst-rank consumed 16.45 + peak 0.39
  = non-KV **16.84 GiB**; available KV 26.04-27.04 GiB; tokens **3,899,896**.
  (Block model from 16.84 GiB -> 3,899,897, exact.)
- `phase3_ab_nopin` (PLE_PINNED=0): worst-rank consumed 18.80 +0.39 = **19.19 GiB**;
  tokens **3,551,232 (51.00x)**.
- `phase3_ab_bf16kv` (PLE_PINNED=0, fp8): worst-rank 17.39 +0.39 = **17.78 GiB**;
  tokens **3,759,623 (53.99x)**.
- `phase3_ab_bf16kv2` (PLE_PINNED=0, **bf16 KV**): worst-rank 17.93 GiB; tokens
  2,108,854 (30.29x) — bf16 KV cannot meet 64K concurrency despite best legacy
  throughput 1015.8 tok/s.
- `phase3_cand` (PLE_PINNED=1): worst-rank 18.27 GiB; 3,687,468 tokens.

Capacity vs util (block model; headroom = `(1-U)*47.9 - 0.79` GiB, calibrated
from long1k peak 44,957/49,152 MiB at U=0.90):

Clean memdbg non-KV 16.84 GiB (PLE_PINNED=1 reference):
| util | tokens | 4.2926M / 4.35M | headroom |
|---:|---:|:---:|---:|
| 0.900 | 3,899,897 | NO / NO | 4.00 GiB |
| 0.955 | 4,290,946 | NO (-1.7k) / NO | 1.37 GiB |
| 0.960 | 4,326,266 | YES / NO (-23.7k) | 1.13 GiB |
| 0.965 | 4,362,092 | YES / YES | 0.89 GiB |
| 0.970 | 4,397,412 | YES / YES | 0.65 GiB |
Required util (clean 16.84): 4.2606M @0.9507; 4.2926M @0.9553 (64×67072 blocks @0.9601);
4.35M @0.9634; 64×69632 @0.9783.

PLE_PINNED=0 measured worst-rank non-KV (final allowed config):
- Best observed 17.78 GiB: 0.955 -> 4.151M; 0.96 -> 4.187M; 0.97 -> 4.258M
  (still below 4.2926M/4.35M); required util 4.2926M=0.9749, 4.35M=0.9830,
  64×67072=0.9797. Headroom at 0.97 only 0.65 GiB.
- Typical 18.00 GiB: required util 4.2926M=0.9795, 4.35M=0.9876.
- Worst observed 19.19 GiB: 0.96 -> 3.978M; 0.97 -> 4.049M; 4.2926M requires
  1.0043 (>1.0), 64×67072 requires 1.0092 — impossible.
**Recommendation:** set `--gpu-memory-utilization 0.96` as the safe ceiling
(1.1-1.4 GiB total headroom incl. 64K prefill/activation and graph overhead).
With `QWEN4_PLE_PINNED=0`, 4.35M capacity is **not safely achievable**:
requires non-KV <=16.68 GiB @0.96 or <=17.16 GiB @0.97, while measured
PLE_PINNED=0 worst-rank is 17.78-19.19 GiB. Cutting non-KV by ~1.1-2.5 GiB is
needed for the 64×64K gate; do not raise util to 0.98+ (0.17 GiB headroom).
Do not use PLE_PINNED=1 as a capacity fix: in measured TP4 logs its worst-rank
gain is only ~0.5-2.4 GiB, not the theoretical 9.54 GiB, and it is disallowed.

### `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 128 -> 64/32
QSA prefill (68K: logits_width=17,408, block_topk=512) allocates transient
logits+masked+scores+indices per prefill call:
- 128 MB: chunk_rows=1927, total ~267 MiB, 3 subchunks per 4096-token chunk.
- 64 MB: rows=963, total ~134 MiB (-134 MiB / 0.131 GiB), 5 subchunks.
- 32 MB: rows=481, total ~67 MiB (-200 MiB / 0.196 GiB), 9 subchunks.
Savings in capacity at fixed util are tiny (~+19k tokens for 64, ~+29k for 32)
vs a ~0.5-1.0M token gap; TTFT cost grows: 64K prefill has ~17 chunks ->
subchunks 3→5→9 per layer. **Keep 128** for lead acceptance; 64 (not below 24)
may be used only if tuning prefill OOM. J1's workspace at M=256/68K is 20.71 MB;
if budget <~24 MB J1 `_get_workspace` returns None and silently falls back.

### Unexplained non-torch ~8.3 GiB audit
`phase3_memdbg` per-rank: non_kv 16.07/16.21/16.84/16.54 GiB, weights 7.37 GiB,
torch_peak_increase 0.73 GiB -> residual **avg 8.31 GiB/rank** (max 8.74).
Component accounting:
- 2.09-2.35 GiB: MUSA runtime/context/MCCL non-torch allocation before weights
  (`worker init memory snapshot` non_torch_memory).
- ~0.08 GiB CUDAGraph pool captured during profile (0.20 GiB temp).
- ~0.34 GiB QSA `topk_indices_buffer`: 11 QSA owners x 4096 x 2052 x int32.
- ~0.06 GiB FastMoE fast_moe workspace cache; ~0.25-0.35 GiB shared-expert/W fused
  weights + scratch (~226 MB fused small-expert weights across 41 layers + W scratch).
- ~0.73 GiB MTP draft BF16 originals retained beside W4A16 copies (536 MB w13 +
  134 MB w2 BF16 vs ~113 MB quantized).
- Remainder ~4-5 GiB not attributable to named plugin allocations (MUDNN/
  S4000_ops/runtime internal buffers + torch_musa allocator fragmentation/residual).
  Rank-to-rank consumed spread is 15.7-18.8 GiB across runs, so treat worst-rank
  measurement as authoritative rather than a deterministic buffer sum.

Safe plugin-level savings to consider later (report only; **no plugin edits made**):
1. Free MTP draft BF16 `w13_weight/w2_weight` after W4A16 quantization once the
   proxy path is guaranteed for all M<=512 (keep a cold fallback strategy):
   ~0.73 GiB/rank. Requires plugin patch edit.
2. Trim `QWEN4_FAST_MOE_PREWARM_M` to needed capture Ms and avoid caching two
   J1/J2 shapes: only ~0.02-0.05 GiB; low value.
3. `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` saves ~0.13 GiB transient peak (TTFT
   cost); 32 saves ~0.20 GiB but TTFT regression is material.
4. `--max-num-batched-tokens 2048` saves ~0.17 GiB QSA topk buffers + some peak
   activation, but doubles 64K prefill chunks (17->34) and hurts TTFT; not
   recommended for acceptance.
5. `--attention-config.indexer_kv_dtype fp8` would reduce compressed side page
   36,864 -> 18,432 B (bytes/block 3.649 -> 3.447 MB, ~5.9% capacity) but the
   MUSA indexer fp8 path is not supported (J1 assumes BF16 side caches); do not enable.
6. Reducing `max_model_len` to 67072 is not a capacity win in the block model
   (bpr 138->134 while L drops; token metric ratio slightly falls) and violates
   the agreed 69632 harness assumption; keep 69632.
7. `QWEN4_PLE_PINNED=1` is disallowed; measured gain is far below the 9.54 GiB
   theoretical value.

## 3. Guard / eager-cliff and compatibility audit

### J1 neutralizes old >2051 guard; QSA long-context eager is dead
- `patch_qsa_fast.py` is only installed when `QWEN4_QSA_SHORT_FAST` or
  `QWEN4_QSA_FUSED_QKNORM` is enabled; both are unset in `cfg_env.sh`.
- Even if inherited, J1 remove/neutralizes it: `qsa_dynamic_indexer.py` sets
  `_qf._guard_requires_eager = lambda: False`, and patch_qsa_fast's
  `_install_dispatch_guard` / `_install_runner_guards` / `_install_speculator_guard`
  call `_guard_requires_eager()` at runtime (verified in source).
- `_patch_qsa_short_circuit` in plugin `__init__.py` has no callers;
  `_patch_qsa_long_context_eager` is only called inside that dead function
  (line 564). J1 additionally unwraps a `_qwen4_long_guard` wrapper if present.
- J1 replaces `QSAIndexer.forward` with GPU-dynamic short/long row kernels
  (`_SHORT_SEQ=2048`, GPU predicates), no host max_seq branch. Evidence:
  `log_test_66560.txt` exact at 3072/32768/66560; `log_test_qsa_dynamic.txt`
  graph capture/replay short/long/mixed PASS; `log_test_extra.txt` page 288/544/576
  and M=256 68K workspace 20.71 MB. J1 eligibility rejects >5 q_len/prefill/mixed
  metadata and falls back to recorded original only outside uniform decode; for
  long-context decode up to 69632 it stays on the captured dynamic path.

### HC/QSA QSA epilogue + fp8 8-bit KV compatibility / ordering
- Register order verified in live `__init__.py`:
  FP8 QSA KV hook (855) -> HC/QSA HC/QSA epilogue (990) -> Triton sparse QSA (1001) ->
  dynamic QSA indexer (1026). FP8 QSA KV is installed **before** HC/QSA.
- With fp8 uint8 KV, `patch_hc_qsa_fused._qsa_read_meta` sees
  `kv_cache.dtype != torch.bfloat16` and returns None. `_fast_project_qkv_gate`
  then takes the `kv_cache is None` path: `qsa_supported` and
  `qsa_epilogue_into(..., kv_cache=None)` compute BF16 `q_out/gate_out/k_out/v_out`
  (fused qk-norm+MRoPE), leave `_trackf_kv_written=False`; `_qsa_do_kv_cache_update`
  then delegates to the saved `_ORIG_QSA_KV_UPDATE` = FP8 QSA KV hook, which stores
  uint8 e4m3 via native/triton. No host branch; no host sync; graph-safe
  (epilogue lib verified graph replay; `bench_qsa_epilogue_real` maxdiff=0).
- Because HC/QSA never writes fp8 KV itself, the old warning "HC/QSA QSA
  epilogue writes BF16 KV; incompatible with fp8" no longer applies to this
  fallback path, provided FP8 QSA KV stays installed before HC/QSA. Do not reorder.
- Caveat: TP4 service has **not yet** run HC/QSA QSA epilogue + fp8 together
  in a recorded log; validate smoke/longgen on first run. Rollback:
  `QWEN4_TRACKF_QSA_EPILOGUE=0` (HC fusion stays via `QWEN4_TRACKF_HC_FUSED=1`).

### J1/J2 long-context graph-safe up to 69632
- J2 `patch_qsa_sparse.py` fast-path/install code has no host `max_seq_len`
  branch (only docstrings mention it); guards are static shapes/dtypes. Packed
  splitD q_len 2/3/4 for uniform decode + per-row fallback; all loop bounds
  device-side; warmup supports resolved page 576 and fp8; `warmup_shapes` called
  by plugin hook for target/speculator managers. Evidence:
  `test_integration.log` (decode q3/q4/q1, prefill mixed 32768/3072, graph
  capture+replay diff 0), `validate_accuracy.log` L66560 PASS, J2 fp8 bitwise
  decode tests `test_fp8_page.log`/`test_fp8_page2.log` (0 mismatches) and
  bench_fp8_64k_p576_corr095 1.56 ms/layer.
- J2 install patches `warmup_qsa_sparse_paged_attention` to return `()`, which
  avoids the native fp8 Triton warmup `ld.lld` FileNotFoundError (seen in
  `phase3_diag` before plugin 13:28). `QWEN4_QSA_SPARSE_KV=1` is therefore
  required whenever `QWEN4_QSA_KV8BIT=1` on fp8 KV.
- J1/J2 dispatch is graph-safe for seq up to 69632; J1 workspace grows with
  columns (M=256 ~20.7MB, under 128MB budget; 32MB still fits but avoid <24MB).

### `QWEN4_QSA_KV8BIT_STORE` values in FP8 QSA KV
- `patch_qsa_kv8bit.py` reads env each store call, lowercases; recognizes
  **`triton`** (default: `qsa8_reshape_and_cache_unified` bitwise store) and
  **`native`** (delegates to vLLM `reshape_and_cache_flash` fp8 C++ path).
- Native evidence: `log_test_reshape_cache_native.txt` OK for bf16/fp8 contig
  and strided; `log_debug_strided_store.txt` real QSA stride (block stride 7777,
  token 512, head 512) native==ref and triton==ref at sampled slots. The older
  `log_test_kv8_store.txt` showed triton-vs-native mismatches for synthetic
  strided cases and a bigstride illegal memory access, while native matched.
- **Recommended value: `native`** (validated byte-exact and strided-safe;
  faster path through existing C++ op). Keep `triton` only as rollback.
  Both paths use `layer._k_scale_float/_v_scale_float` semantics (native uses
  `layer._k_scale/_v_scale` buffers; checkpoint scales are 1.0).

### Env/flag combinations that silently disable fast paths or hurt short throughput
- `QWEN4_QSA_KV8BIT=1` with `QWEN4_QSA_SPARSE_KV=0`: no J2 skip of native fp8
  warmup -> startup lld/FileNotFoundError (or slow/native fp8 path). Always pair.
- `QWEN4_QSA_SPARSE_KV=1` with `QWEN4_QSA_DYNAMIC_INDEXER=0`: J1 long/short
  GPU-dynamic indexer not installed; long decode can hit eager/native indexer
  cliffs and lose graph speed. Keep both =1.
- `QWEN4_QSA_SHORT_FAST=1` or `QWEN4_QSA_FUSED_QKNORM=1`: installs old
  patch_qsa_fast (dense short fill + host guards); J1 may wrap it, but fallback
  paths/warmup can still invoke stale short-only logic. Keep unset.
- `QWEN4_QSA_SHARED_KV=1` (or `QWEN4_QSA_IDX_SHORT_MIN=1`): QSA short-KV rejects fp8
  and wastes 544/288 warmup; IDX_SHORT_MIN is only installed inside shared-KV
  block. Keep off.
- `QWEN4_MUSA_GRAPH_SYNC=0`: disables MUSA per-replay sync globally (hang risk
  on W4A16 configs); `=target_only` literal is invalid. Use `=1` +
  `QWEN4_MUSA_GRAPH_SYNC_MODE=target_only`.
- `QWEN4_PLE_PINNED=1`: disallowed; phase3 A/B showed lower throughput
  (cand 936.6 vs nopin 952.7/yfixed 973.3 tok/s) and no real 9.54 GiB capacity
  gain. Keep 0.
- `QWEN4_FAST_MOE_MAX_M < 192` (k2) / `<256` (k3) or `QWEN4_MTP_DRAFT_W4A16_MAX_M
  < 192/256`: silently falls back from FastMoE BM8/MTP draft fast path to slower
  S4000 mutlass/BN16; keep 512. `QWEN4_FAST_MOE=0` with S4000_W4A16=1 disables
  BM8; `QWEN4_DISABLE_MP22_FUSED_MOE=1` disables the S4000 bridge; both unset/1.
- `QWEN4_FAST_GDN` k=3 guard: `state_len >= qmax+2` is exact (6==6) with zero
  margin; keep conv layout unchanged. Any change causing guard fail falls back
  to Triton GDN (slower) or kernel error.
- `QWEN4_TRACK_W_ROUTER_FUSION=1` requires `QWEN4_TRACK_I_FUSED_SMALL=1`;
  `QWEN4_LOCAL_ARGMAX_1D=1` relies on `QWEN4_LOCAL_ARGMAX=1`; all four set.
  Keep `QWEN4_LOCAL_ARGMAX_FUSED` off (separate untested overlay).
- `QWEN4_MTP_DRAFT_W4A16_PREWARM_M` omitting M=4 for k3 (plugin default is
  `3,64,192,256`) is a real mismatch for q=4 draft shapes; set
  `3,4,64,192,256`. k2 uses `3,64,192`.
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB < ~24`: J1 workspace returns None and
  silently disables the dynamic indexer (back to long-context cliff). 128
  recommended; 64 acceptable; 32 fits M=256 (20.71MB) but TTFT subchunks x3.
- `QWEN4_QSA_INPLACE_DRAFT_METADATA=1`: hardened Triton update kernel is in
  shared `patch_qsa_draft_metadata.py` and passes GPU1 unit tests
  (`log_test_qsa_fused_kernel_gpu1.log`), but old phase2_step10a crash used the
  pre-Triton path. Keep optional env (`=0` rollback) and verify long single-
  request generation + multi-request capture on first acceptance run.
- `KV_DTYPE=bfloat16`: cuts capacity to ~2.1M tokens (30.3x @69632) though legacy
  phase3 throughput measured 1015.8 tok/s vs 978 fp8; cannot run 64K
  concurrency. Keep fp8_e4m3.
- `--max-num-batched-tokens` >4096 grows QSA `topk_indices_buffer` by ~0.09 GiB
  per +1024 tokens (11 QSA owners) and lowers KV capacity; keep 4096.
- `--block-size 16` changes fp8 hybrid alignment 576 -> 560 and page math;
  keep 32. Keep `mamba_ssm_dtype=bfloat16` override or block size doubles
  (1088) and capacity collapses.
- `QWEN4_S4000_W4A16_DEBUG`, `QWEN4_QSA_DENSE`, `QWEN4_MOE_FORCE_GEMV`,
  profiling envs: unset; debug/dense/gemv add overhead or alter paths.

## 4. Risks / launch checklist
- Capacity gate is the primary risk: with PLE_PINNED=0 and safe util 0.96,
  max concurrency is ~57-60x (3.98-4.19M tokens), below the 64×64K requirement.
  Expect waiting requests / OOM-risk if forced to 0.97-0.98; do not use 0.98+.
- 64×64K throughput is dominated by prefill of 4.19M input tokens (64 serialized
  64K prefills); set `--timeout 7200` on `throughput-long --scenarios 64k` and
  treat it as a capacity/soak test.
- First TP4 run should confirm logs:
  - all plugin warnings expected: FP8 QSA KV, fused GDN, shared-expert, W, Y preload, F,
    J2, J1, D2 draft W4A16, fc-local, target_only graph sync; no "failed to install";
  - `kv cache group sizes (576, 576, 576, 576, 8, 576)`;
  - QSA indexer workspace line `columns=... bytes=...`; no fallback warnings;
  - target + draft-prefill prune lines (`pruned 1 ... num_reqs not in {1,64}`);
  - FastMoE tokens=3/64/192 (k2) or 4/64/256 (k3); draft MTP W4A16 active
    with prewarm list including 4 for k3;
  - `QWEN4_QSA_INPLACE_DRAFT_METADATA=1` should log enabled update and no
    "cannot update draft decode metadata in place"; if longgen abort occurs,
    restart with `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`;
  - if HC/QSA epilogue logs fallback or smoke mismatch, restart with
    `QWEN4_TRACKF_QSA_EPILOGUE=0`.
- `phase3_ab_bf16kv2` lingering line 764 traceback was at shutdown (reentrant
  logging after SIGTERM), not a serving error.
- `preflight_cfg.py` passes with 0 warnings on current scripts/plugin. Re-run
  `python3 preflight_cfg.py` and `python3 analyze_capacity.py` after any edit.
