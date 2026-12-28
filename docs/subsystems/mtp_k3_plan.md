# Track R — MTP k=3 (`[4,64,256]`) integration + A/B plan

Scope: static/CPU analysis and prepared scripts only. Nothing shared is modified.
Baseline audited: `/workspace/backups/step14_1024/` (k=2, capture `[3,64,192]`,
1023.76 tok/s steady pure-decode, MAL ~2.08-2.12).

Artifacts in this directory:

| File | Purpose |
|---|---|
| `PLAN.md` | This plan, guard/code audit, estimates, checklist |
| `run_k3_arm.sh` | Exact single-arm server launch (k=2 baseline or k=3 candidate) |
| `run_k3_ab.sh` | Sequential A/B orchestration + eval + acceptance summary |
| `acceptance_summary.py` | CPU-only parser for SpecDecoding/throughput/capture lines |
| `preflight_static.py` | CPU-only static guard/config/precondition verifier |
| `preflight_static.log` | Output of `preflight_static.py` at preparation time |

## 1. Exact integration delta for k=3

Keep every Step14 env/flag unchanged except:

| Item | Baseline k=2 | Candidate k=3 |
|---|---|---|
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":2}` | `{"method":"mtp","num_speculative_tokens":3}` |
| `cudagraph_capture_sizes` | `[3,64,192]` | `[4,64,256]` |
| `max_cudagraph_capture_size` | `192` | `256` |
| draft MoE prewarm env (both arms) | `QWEN4_MTP_DRAFT_W4A16_PREWARM_M=3,4,64,192,256` | same |

A/B hygiene changes applied identically to both arms for the phase-3/long-context harness:

- `--max-model-len 69632` (needed for eval `ttft-long`/`throughput-long` at 65536+16/1536;
  `PromptBuilder` max target 65536 and `--max-input-len 69632`).
- `--gpu-memory-utilization 0.90` (phase-3 template; gives ~27 GiB KV/rank instead of 20.7 GiB).
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (phase-3 template; Step14 used 64).
- `QWEN4_TMPDIR_PER_PID=1` (present in live plugin `__init__`; harmless when absent in snapshot).
- `QWEN4_QSA_INPLACE_DRAFT_METADATA=0` kept for the primary A/B (eager draft metadata rebuild).
- `QWEN4_MUSA_GRAPH_SYNC=1`, `QWEN4_MUSA_GRAPH_SYNC_MODE=target_only`, `MCCL_GRAPH_REGISTER=1`.
- Plugin source is NOT restored/rsynced by these scripts. Live plugin differs from the
  Step14 snapshot only by the `_install_per_pid_tmpdir()` block in `__init__.py`
  (audited with `diff -u`; all track_b/c/f/i/d2 files are byte-identical).

Launch on an isolated port (`PORT=8010` default) so a running `:8000` service is not touched;
run only when GPUs are free. Final accepted config is redeployed on `:8000` by the service owner.

### Why `[4,64,256]` maps cleanly to graphs

With k=3, `decode_query_len = k+1 = 4`.

| Manager | `decode_query_len` | Capture sizes after rounding | Pre-prune descs | Post-prune |
|---|---:|---|---|---|
| Target verify (`ModelCudaGraphManager`) | 4 | 4,64,256 | `(4t,1req)`, `(64t,16req)`, `(256t,64req)` | keep `(4,1)`, `(256,64)`; `_rebuild_candidates` maps tokens 5..256 to 64-req/256-token graph |
| Draft prefill (`SpeculatorCudaGraphManager`) | 4 | 4,64,256 | `(4t,1req)`, `(64t,16req)`, `(256t,64req)` | same prune; `_patch_speculator_prefill_capture` is already written for this exact k=3 case |
| Draft decode (`SpeculatorCudaGraphManager`) | 1 | 4,64 (256 > max_decode_tokens=64 skipped) | `(4t,4req)`, `(64t,64req)` | both kept, no prune |

- `max_cudagraph_capture_size` must be 256 so target `max_decode_tokens = 64*4 = 256` is not clamped.
- GDN/PLE decode graph buffers: `decode_cudagraph_max_bs = min(max_num_seqs*(num_spec+1), max_capture) = min(256,256) = 256`.
- QSAKeyStateCache circular span = `compress_ratio * cdiv(compress_ratio + num_spec, compress_ratio)`
  = `4*cdiv(7,4) = 8`, identical to k=2 (`4*cdiv(6,4)=8`); hybrid page/group layout stays
  `(288,288,288,288,8,288)` with attention block size 288 (confirmed in Step14 server log).
- PLE/GDN state shapes grow automatically with `num_spec` at model init; a fresh process per arm is mandatory.

## 2. Static guard / code audit at q=4 / M=256

| Subsystem | Finding | Status / action |
|---|---|---|
| QSA shared KV (`track_b_fast_qsa/patch_qsa_shared_kv.py`) | Guard accepts `q_len in (1,2,3,4,5)`, M arbitrary multiple of q; requires `max_seq_len <= 2048`; q=4 M=256 correctness tested on both page 544 (`max_abs=4.88e-4`, `rel_l2=1.73e-4`) and page 288 (`max_abs=9.77e-4`, `rel_l2=2.11e-4`), naN=False. | OK. Actual Step14 QSA page is 288 (server log), not 544. |
| QSA warmup hook (`__init__.py::_install_qsa_shared_warmup_hook`) | `q in (1..5)` already includes 4; warms `((q,q,1),(q,q*max_reqs,max_reqs))` = `(4,4,1),(4,256,64)`. Page size uses `get_active_page_size()` if set, else warms both `(544,288)`. Wrapped on both target and speculator managers. | OK. Minor gap: q=1 warms rows `(1,1)` and `(1,64)` but not `(1,4)` for the 4-req draft-decode graph. Not a blocker because `CudaGraphManager.capture()` runs one eager `NONE` warmup forward per desc before capture, which warms row=4 and its workspace outside capture. Optional cleanup: add `(1,4,4)` to hook shapes. Verify no capture fallback warning. |
| QSA indexer short-min (`qsa_idx_short_min.py`) | Explicitly supports q_len 1..5; M=256/q=4 eligible; comp/raw metadata both report `num_decodes=64, decode_query_len=4`; kernel `num_rows` is `do_not_specialize`, warmup M=1 compiles same specialization; q4/rows=256 handled (grid=M). | OK. |
| QSA metadata builder (`qsa_cache.py`) | `reorder_batch_threshold = max(1, max_decode_query_len(vllm_config)) = 4`; q=4 batch is uniformly all-decodes; `decode_query_len=4`. | OK. |
| GDN fast path (`track_c_fast_gdn/integration_patch.py`, `fused_gdn_decode.cu`) | `MAX_T=8`, guard `qmax <= 8`; for k=3 `spec_state_indices_tensor` width = `num_spec+1 = 4`; conv state len = `conv_kernel-1+num_spec = 3+3 = 6`; guard `state_len >= qmax+2 = 6` passes with **zero margin**; kernel returns -2/-3 if violated. q=4 verified at B=32/B=64 bench; q4 bench 0.3337 ms/layer x30. | OK; do not change conv_kernel/state layout. If guard ever reports fallback, it is a real failure mode, not a silent path. |
| HC fused (`track_f_hc_qsa_epilogue/hc_fused.py`) | `_MAX_M_LARGE=1024`; M=256 accepted; splits=16 at M=256; correctness and graph replay captured/50 replays exact (`test_hc_cached_f2.log`/`test_hc_large_graph.log`); cached internal/workspace buffers allocated during capture's eager warmup pass. | OK. |
| FastMoE BM8 MoE (`patch_s4000_w4a16.py`, `track_a_fast_moe`) | `QWEN4_FAST_MOE_MAX_M=512` covers M=256; target prewarm default `3,4,5,64,192,256,320` includes 4/64/256; BM8 workspace formula `(routes+7*min(routes,E))//8` covers M=256 (480 blocks); M=256 graph replay exact (`graph_test_epiF13.log`: 0.9719 ms/layer -> 38.88 ms/40L). A3 BM16 (`track_a3_wmma_simd`) is slower at both sizes and must not be enabled. | OK. |
| MTP draft W4A16 MoE (`track_d2_mtp_debug/patch_mtp_draft_w4a16_moe.py`) | Default `_PREWARM_MS=(3,64,192,256)` omits M=4 needed by k=3 capture graphs `(4,4,1)/(4t,4req)`. Capture warmup pass would lazily allocate M=4 safely outside capture, so it is benign, but the default is a real mismatch. `QWEN4_MTP_DRAFT_W4A16_MAX_M=512` covers 256. | Low-risk gap. Mitigated in both A/B arms via `QWEN4_MTP_DRAFT_W4A16_PREWARM_M=3,4,64,192,256`; no code edit required. Recommended code fix later: add 4 to default tuple/string. |
| Draft fc local (`patch_mtp_draft_fc_local.py`) | `fc_embedding`/`fc_hidden` weights all-gathered once at load; per-step forward is local `F.linear`, handles `[M,2048]` and 3-D `[M,4,2048]` for M=4/256; no M guard; no per-step collective shape dependence. | OK. |
| Local argmax 1D (`local_argmax_1d.py`, `patch_lmhead_greedy.py`) | Target verify rows N = 64*4 = 256 -> packed 1D int32 tensor length 512; draft sampling N=64; generic torch ops + one `group.all_gather(dim=0)`. `_greedy_verify`: `max_draft=3`, loop 3 positions, `width=max(3,3)+1=4`, column/row indexing matches q=4 row layout (`[last_sampled,d0,d1,d2]`). | Correct by inspection. Test-coverage gap: existing GPU/CPU tests use rows=192 and k=2; add CPU `_greedy_verify` k=3 test and rows=256 local-argmax test before relying on it (no code gap expected). |
| PLE buffers (`patch_ple_norm.py`, vLLM `ple_layer.py`/`ple_conv`) | Ngram-id output buffer preallocated `max_total_tokens = max_num_batched_tokens = 4096` rows >=256; `_prefetch_ids` unused under `QWEN4_PLE_SYNC_LOOKUP=1`. PLE short-conv state capacity = `conv_state_len + num_spec`; kernel `state_width = (K-1)*dilation + spec_query_len -1 = conv_state_len + num_spec`; exact match at k=3 (both +1). `spec_query_len = num_spec+1 = 4` is constexpr, no hardcoded max. | OK. |
| Draft metadata (`patch_qsa_draft_metadata.py`, speculator) | Step14 runs `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`; eager rebuild path loops `step=1..k-1` and builds QSA metadata with `seq_lens + step`; works for two draft decode steps (k=3). In-place patch's uniform-q1 fast path would also remain valid for k=3 draft decode (q=1 always) and saves ~0.7-1.0 ms rebuild/step, but keep it off for the clean k A/B; optional follow-up. | OK for primary A/B. |
| Graph prune (`_patch_mtp_target_graph_prune`, `_patch_speculator_prefill_capture`) | Both keep `num_reqs in {1,64}` and drop the 16-req graph; candidate remap sends 5..256 tokens to the 64-req/256-token graph. Draft decode manager keeps `4t/4req` and `64t/64req`. | OK, matches comment written for k=3. Verify server log shows exactly 1 pruned target + 1 pruned draft-prefill graph per worker, and `tokens=4/64/256` fast-MoE lines. |
| Long-context guards (`patch_qsa_fast.py`, `_patch_qsa_long_context_eager`) | Guard `guard > 2051` disables FULL graph dispatch (eager); QSA short-KV shared-KV falls back when `guard_len > 2048`; short-min indexer also falls back. Long prefill always uses original QSA. | Behavior expected; see §4 for throughput impact. |

### Code gaps requiring action before/while enabling k=3

1. **Must configure (no code edit):** `QWEN4_MTP_DRAFT_W4A16_PREWARM_M=3,4,64,192,256` (default omits 4); `max_cudagraph_capture_size=256`; `max-model-len >=69632` for 64K eval; fresh process per k.
2. **Test coverage gaps (recommended before GPU A/B):** add k=3 `_greedy_verify` unit test (3 draft positions, width 4) and rows=256 case for `local_argmax_ids_1d`; optionally add `(1,4,4)` to QSA shared-KV warmup shapes.
3. **Default prewarm mismatch (low):** draft W4A16 `_PREWARM_MS` default `(3,64,192,256)` -> `(3,4,64,192,256)`.
4. **Not a plugin bug but a hard long-context limit:** 64-concurrency x 64K throughput cannot fit KV; see §4.
5. No blocking q=4/M=256 guard failure found in QSA shared-KV, indexer short-min, GDN, HC, BM8 MoE, draft fc/all-gather, local argmax, PLE buffers, or eager draft metadata.

## 3. Acceptance and step-time estimates

### Measured k=2 baseline (Step14 snapshot)

- Client steady-window: **1023.76 tok/s**; TPOT p50 62.358 ms; 64/64 success; short prompts stay <=1024 tokens (<2048 fast-path limit).
- Server SpecDecoding steady intervals: `p1 ~0.68`, `p2 ~0.40-0.41`, **MAL ~2.08-2.12**; implied step ~130 ms.

### Historical paired k=2 vs k=3 (same plugin era, BF16)

| Pair | k=2 steady / TPOT / MAL / step | k=3 steady / TPOT / MAL / p3 / step | Net |
|---|---:|---:|---:|
| BF16 nosync LLC (`bf16_nosync_llc_throughput.log` vs `bf16_mtp3_k4sizes_throughput.log`) | 687.89 tok/s; 93.318 ms; MAL 2.132; 199.0 ms | 652.03 tok/s; 99.235 ms; MAL 2.334; p3 0.231; 231.6 ms | step +16.4%, MAL +9.5%, **-5.2% tok/s** |
| `cap64_qsafast` pair | 626.45 tok/s; 102.183 ms; MAL ~2.23; ~227.9 ms | 600.12 tok/s; 106.257 ms; MAL ~2.46; p3 ~0.30; ~261.4 ms | step +14.7%, MAL +10.3%, **-4.2% tok/s** |

Expected k=3 acceptance on current prompts: `p1 ~0.67-0.69`, `p2 ~0.40-0.42`,
`p3 ~0.22-0.26` -> **MAL ~2.28-2.35** (central ~2.31), i.e. +9-11% tokens/step.
Long-context historical k=3 (8K/10K old logs) showed p3 0.15-0.38 / MAL 2.04-2.63,
so the third-position gain is not reliable at long context.

### Step-time delta on current W4A16 + fused stack (M192 -> M256, q3 -> q4)

A2/A3 FastMoE measurements:

- BM8 (current): M192 0.8092 ms/layer -> 32.37 ms/40L (graph replay 31.82 ms); M256 0.9719 ms/layer -> 38.88 ms/40L (A3 bench BM8 0.9744 -> 38.98 ms). **Delta +5.9-6.5 ms/40L.**
- A3 BM16/WMMA-SIMD variant: M192 1.5354 ms (61.42 ms/40L), M256 1.5640 ms (62.56 ms/40L) -> 1.6-1.9x slower than BM8; rejected.

Measured component deltas on k=3 step (64 concurrent):

| Component | M192 -> M256 / q3 -> q4 delta | Source |
|---|---:|---|
| Target MoE 40L (BM8) | +6.0 to +6.5 ms | FastMoE logs/graph test |
| Target HC 80 sites | +3.6 ms (18.85 -> 22.44 ms) | HC/QSA `bench_hc_final.log` |
| GDN 30L | +1.5 ms (8.52 -> 10.01 ms) | fused GDN `bench_b64_q3/q4.log` |
| QSA shared-KV attn 10L | +0.0 to +0.7 ms (4.54 -> 4.62 ms; graph replay 4.80 -> 4.74) | QSA short-KV q3/q4 realstride logs |
| Draft prefill M192->M256 (1 layer) | +0.5 to +1.0 ms (MoE 0.880->1.021 + HC/QSA) | MTP draft draft MoE + HC/QSA/B |
| Extra draft decode step M=64 | +2.0 to +4.5 ms (incl. eager metadata rebuild ~1-1.4 ms) | QSA short-KV metadata bench + draft MoE 0.643 ms |
| QSA projections/indexer/norms/PLE/shared-router M scaling | +2 to +5 ms (estimate, proportional 192->256) | derived |
| Extra target sampling/verification rows (192->256, width 4) | +1 to +2.5 ms | derived |
| **Total expected delta** | **~17-25 ms (+13-19% over ~130 ms)** | |

Break-even condition: `step_k3/step_k2 < MAL_k3/MAL_k2` -> candidate needs
**< +12.5 to +17 ms** step overhead for MAL 2.28-2.35. The measured lower bound
(MoE+HC+GDN+QSA attn = ~12 ms) plus the extra draft/sampling/M-scaling overhead
puts k=3 above break-even.

Predicted k=3 on the Step14 stack: step ~147-158 ms, **steady ~930-1000 tok/s**
(central ~960-985), i.e. **~-3% to -9% vs 1024 tok/s**. Expect k=3 to lose / not
clear the 1200 gate; run A/B to confirm and harvest actual MAL/step data.
k=2 remains the champion; do not replace production on estimate alone.

## 4. Long-context (1K / 32K / 64K) behavior

- **Legacy 64-conc throughput (256-512 in / 512 out):** total seq <=1024 <2048, so QSA
  shared-KV + indexer short-min + FULL graphs stay active for the entire decode; clean k test.
- **TTFT-long 1-conc (1K/32K/64K):** requires `--max-model-len 69632` and live
  `/workspace/bench/eval_qwen4.py` (`ttft-long`); snapshot eval lacks 64K. Prefill is
  eager/chunked and always uses original QSA; k=3 should be ~neutral vs k=2. Expect 64K
  first-token latency roughly 2x the 32K measurement (~50-57 s given 32K p50 27.0 s) and
  no prompt-alignment error (tolerance <=1 token).
- **Long 64-conc throughput at input=1024, output=1536 (`throughput-long --scenarios 1k`):**
  total per-stream seq reaches ~2560 > 2048/2051. Around output token ~1010, the QSA
  guard flips the batch to eager and shared-KV/indexer-short-min fall back; the remaining
  ~500 tokens/stream run on the slow original QSA path. Both k=2/k=3 are affected; k=3's
  extra draft step also runs eager. Expect steady-window tok/s well below legacy and likely
  below 1200; capture separately, do not mix with legacy throughput.
- **Long 64-conc throughput at input=65536 (`throughput-long --scenarios 64k`):**
  **infeasible with current 4x48GB KV budget**, independent of k:
  Step14 log: 1,645,568 tokens @ 20.73 GiB/rank => ~13.2 KiB/token/rank. One 64K+1536
  request ~0.88 GiB; 64 concurrent requests need 4.29M tokens => ~54.1 GiB KV/rank,
  exceeding 48 GB GPU memory. Even at 0.90 util (~27 GiB KV) capacity is ~2.1-2.2M tokens
  => at most ~31-32 concurrent 64K requests (~24 at 0.78). Also prefill for 64x64K = 4.19M input tokens
  (~64 serialized 64K prefills; ~2x32K TTFT each) makes the test extremely slow/timeout-prone.
  Mitigation requires KV compression/offload (e.g. FP8 QSA KV 8-bit KV) or reduced concurrency
  (eval enforces concurrency=64, so an alternate diagnostic client is needed), not k=3.
  Script skips long-64k by default; set `RUN_LONG64K=1` to attempt and capture the expected
  failure/timeout.
- QSA warmup page size: Step14 actual attention page size is **288** (server log:
  `kv cache group sizes (288,288,288,288,8,288)`), and q=4 was verified on page 288;
  hook warms active 288 or both 544/288 when unknown. No k=3 page-size mismatch.

## 5. A/B checklist

### Preflight (CPU/static, safe)
- [ ] `python3 preflight_static.py` -> exit 0; snapshot/live file manifest recorded; live
      `__init__` diff is only per-pid TMPDIR; all guard checks OK; KV feasibility warning noted.
- [ ] Confirm GPUs/port free and no live `vllm serve` process (`run_k3_ab.sh` refuses if busy).
- [ ] Record `sha256sum /workspace/bench/eval_qwen4.py` and live plugin manifests in results.
- [ ] Confirm `eval_qwen4.py` supports `smoke`, `throughput`, `ttft-long`, `throughput-long`.

### Per arm (fresh process; order: baseline_k2 then candidate k3; repeat reverse order once if time)
- [ ] Launch with `run_k3_arm.sh` (`ARM=baseline_k2` / `ARM=k3`); wait `/v1/models` 200.
- [ ] Startup assertions from server log:
      - no `Traceback`/`ERROR`/capture failures;
      - `kv cache group sizes (288, 288, 288, 288, 8, 288)`, QSA ring capacity 8;
      - target: `pruned 1 intermediate MTP graph(s) (num_reqs not in {1,64})`;
      - draft prefill: `pruned 1 intermediate draft-prefill graph(s) (num_reqs not in {1,64})`;
      - k=3: FastMoE `tokens=4`, `tokens=64`, `tokens=256` lines; MTP draft fast_moe
        active (prewarm list includes `4`); no QSA shared-KV warmup failure/capture fallback.
- [ ] Smoke: `eval_qwen4.py smoke` PASS (determinism identical '4'/'4', long gen 2048 coherent).
- [ ] Legacy throughput (2 runs): `eval_qwen4.py throughput --concurrency 64 --max-tokens 512`
      -> 64/64 success, record steady-window tok/s, TPOT p50, wall time.
- [ ] Acceptance: parse server SpecDecoding metrics over steady intervals (`Drafted>=1000`):
      record p1,p2,(p3), MAL, accepted/drafted; check `MAL ≈ 1 + sum(p_i)`.
      Compare k3 vs k2: expected MAL ~2.28-2.35 vs ~2.08-2.12.
- [ ] Derive `step_ms = TPOT_p50 * MAL`; compute `delta_step_ms`, `MAL_ratio`, `throughput_ratio`.
      Decision: accept k3 only if throughput_ratio > 1 (or within repeat noise and long1k/TTFT
      not worse); reject if step_ms ratio >= MAL ratio (expected).
- [ ] TTFT-long 1-conc: `ttft-long --concurrency 1 --warmup 1 --rounds-1k 5 --rounds-32k 3 --rounds-64k 1 --max-input-len 69632`
      -> PASS 1K/32K/64K alignment (<=1 token), unique markers, record p50; k3 vs k2 ~neutral.
- [ ] Long throughput 1K: `throughput-long --concurrency 64 --scenarios 1k --max-tokens 1536 --min-decode-tps 1200 --max-input-len 69632`
      -> record PASS/FAIL and steady tok/s; expect post-2048 eager slowdown; compare k2 vs k3.
- [ ] Long 64K: default skipped; if KV solution exists, run `--scenarios 64k` (expect capacity/
      timeout failure on current memory) and document.
- [ ] Stop only own process group; run `acceptance_summary.py` per arm; capture GPU peak/KV usage.

### Final decision
- [ ] k=3 keeps smoke + TTFT PASS and legacy steady 64/64.
- [ ] Compare legacy steady-window and acceptance-normalized step time; expected outcome:
      k=3 loses ~4-9% despite MAL +9-11%. Keep k=2 production unless measured step delta
      is below break-even. If k=3 rejected, record numbers and leave Step14 config untouched.
