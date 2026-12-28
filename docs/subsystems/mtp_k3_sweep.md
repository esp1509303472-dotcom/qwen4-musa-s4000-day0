# Wave6 K3 Config — one-shot k3 launch audit (CPU/static only)

Scope: read-only audit of shared plugin/scripts; no service started/stopped;
no GPU work; all new files only in `/workspace/qwen4_moe_plugin/wave6_k3_config/`.

Artifacts:
- `run_k3_wave6.sh` — launcher overlay (sets k3 env, calls shared
  `track_cfg_k3/run_cfg_inner.sh` with `DRY_RUN=1`, else shared `run_cfg_outer.sh`).
- `preflight_k3_wave6.py` + `preflight_k3_wave6.log` — CPU static preflight (`PASS`, 1 warn).
- `dryrun_k3_wave6.txt` — CPU DRY_RUN command/env snapshot.
- `REPORT.md` — this file.

## Verdict

`arm=k3` (`num_speculative_tokens=3`, capture `[4,64,256]`, max capture 256,
TP4, max_num_seqs 64, max_num_batched_tokens 2048) is **one-shot launchable**
with the current Phase5 stack. **No blocking guard was found for q_len=4,
M=256, or PAGE=144.** Three non-blocking items are listed below (stale shared
preflight/docs, D2 default prewarm omits M=4, AA page144 uses an untested
generic kernel specialization).

## Recommended env (implemented in run_k3_wave6.sh)

| Var | Value | Why |
|---|---|---|
| `QWEN4_FAST_MOE_MAX_M` | `2048` | max prefill MoE M = `max_num_batched_tokens`; covers chunks 513..2048 |
| `QWEN4_FAST_MOE_PREWARM_M` | `3,4,5,64,192,256,320,2048` | must cover graph M `{4,64,256}`; 3/5/192/320 are legacy extras; 2048 optional for eager full-prefill chunk |
| `QWEN4_MTP_DRAFT_W4A16_MAX_M` | `2048` | actual supported D2 var (`ENV_MAX_M`); covers eager prefill M up to 2048 |
| `QWEN4_MTP_DRAFT_W4A16_PREWARM_M` | `3,4,64,192,256,320` | mandatory `{4,64,256}`; 3/192 k2 leftovers; 320 optional (not a k3 graph M) |

`QWEN4_MTP_DRAFT_MAX_M` is **not read anywhere** (plugin/vLLM grep = 0 hits);
setting it has no effect. Use `QWEN4_MTP_DRAFT_W4A16_MAX_M`.

### Graph capture / prewarm coverage (derived from vLLM manager + plugin prune)

| Manager | q_len | capture sizes | kept descriptors | captured MoE M |
|---|---|---|---|---|
| Target verify (`ModelCudaGraphManager`) | 4 | 4,64,256 | num_reqs in {1,64} (16-req pruned) | 4, 256 |
| Draft prefill (`SpeculatorCudaGraphManager`) | 4 | 4,64,256 | num_reqs in {1,64} (16-req pruned) | 4, 256 |
| Draft decode (`SpeculatorCudaGraphManager`) | 1 | 4,64 (256 > max_decode_tokens=64) | no prune | 4, 64 |

Union of captured target/draft MoE token counts = **{4, 64, 256}**. Both
prewarm lists cover this set. 3/192/320 are not graph Ms; 2048 is not a graph M
(eager prefill only). M=64 is still required because draft decode captures
M=64 even though target/draft-prefill 16-req (M=64) graphs are pruned.

### Draft prefill max M / workspace memory

- Captured draft prefill graphs max M = `64 reqs * 4 = 256`.
- Absolute eager upper bound = `MAX_NUM_BATCHED_TOKENS = 2048`; setting both
  `..._MAX_M=2048` avoids falling back from fast_moe for M 513..2048.
- Workspace formula (`track_a_fast_moe/qwen4_fast_moe_bm8.py`, same module/cache
  imported by both FastMoE and D2): `sorted_ids+expert_ids+act+y` ≈ 34.8 KB per M:
  M4 0.14 MB, M64 2.24 MB, M192 6.70 MB, M256 8.93 MB, M320 11.16 MB,
  **M2048 71.38 MB** (act 4.19 MB + y 67.11 MB). Union prewarm list target+draft
  = **100.84 MB** per rank (shared cache; target and draft import the same
  `qwen4_fast_moe` module). 2048 is optional in the prewarm list: it avoids a
  lazy 71 MB allocation during serving but is not needed for graph capture;
  other non-2048 prefill chunk sizes still allocate lazily up to ~71 MB each.
  If memory is tight: drop 320 (saves 11 MB) and/or 2048 from prewarm and accept
  lazy allocation; keep `{4,64,256}` always.

## Component audit

### WMMA dynamic QSA indexer PAGE=144 QLEN=4 — PASS

- `track_j3_indexer/qsa_score_wmma.py`: `SUPPORTED_PAGES = (136,144,288,544,576)`,
  `SUPPORTED_QLEN = (1,2,3,4)`; wrapper asserts pass for q_len=4/page=144.
- `score_qsa_wmma_j3.mu`: `LP(Q,144)` and `LQ(4)` present; compiled
  `libqsa_score_wmma_j3.so` contains both
  `qsa_score_wmma_j3_kernel<4, 144, 2, 1, 0>` and `<4, 144, 2, 1, 2048>`
  symbols (verified with `nm -DC`).
- `qsa_dynamic_indexer_fast.py` guard: accepts q_len in SUPPORTED_QLEN, comp_page
  in SUPPORTED_PAGES, uniform decode (no prefill), M%q_len==0, num_reqs==M/q_len,
  num_decodes match, page144 table32 workspace = 4.72 MB at M256 (<=128 MB).
- TP shard guard: `if num_reqs % world == 0:` shards only divisible batches,
  otherwise uses the exact non-sharded path. k3 rows=256 q=4 → num_reqs=64,
  passes `%4` (64/4); M=64 q=4 → num_reqs=16 passes; M=4 q=4 → num_reqs=1
  falls back non-sharded safely; draft decode M=4/64 q=1 → num_reqs=4/64 pass.
  `QWEN4_QSA_FAST_TP_SHARD` is unset in config (sharded MCCL graph path not
  validated on real TP4; keep off for one-shot launch).
- `QWEN4_QSA_DISABLE_ROPE_POS_CACHE=1` and `QWEN4_QSA_ALLOW_MROPE=1` set, so the
  J3 raw-cache rope-position guard passes.

### QSA WMMA sparse WMMA q_len=4 / page=144 — guard passes, generic path untested

- `main_phase5/patch_qsa_sparse_wmma.py` guard: q_len in (1,2,3,4), num_tokens
  % q_len, page_size >=16 and %16==0. q_len=4, M=256/4, page144 all pass.
- `qsa_sparse_wmma.mu` has compile-time specializations only for pages
  288/544/576; page 144 takes the generic `PAGE_T=0` runtime-division path
  (supported, slower). No page-144 specialization exists.
- `validate_aa.py` / logs validate 288/544/576 only; page 144 + q4 + M256 is a
  numeric validation gap. If a page144 mismatch appears, exact fix: add
  `else if(ps == 144) { LAUNCH_CASE(144) }` in `qsa_sparse_wmma.mu` and rebuild
  `libqsa_sparse_wmma.so`; no Python guard change needed.

### D2 draft W4A16 / FC / metadata — PASS with env override

- Proxy guard rejects `m > max_m`; `_fast_ok` returns False if key not prewarmed
  during capture (no allocation in graph). Default `_PREWARM_MS=(3,64,192,256)`
  omits M=4, so launch env override is required (done).
- Metadata: k3 draft decode graphs are uniform q=1 (M4/4req, M64/64req), so
  `_is_uniform_q1` and the hardened Triton update path apply; target verify
  q=4 only builds fresh metadata (no `update_draft_decode_metadata`). Generic
  q>1 path uses preallocated scratch and device ops. GPU2 capture tests PASS.
- FC-local weights are gathered once; local F.linear has no M guard; handles
  M=4/64/256 (and 3-D `[M,4,2048]`).
- `QWEN4_QSA_INPLACE_DRAFT_METADATA=1` enabled; rollback `=0` documented.

## Bugs / stale guards / exact fixes

1. **Stale shared preflight (hard failure if run):**
   `track_cfg_k3/preflight_cfg.py` still expects `QWEN4_FAST_MOE_MAX_M=512` while
   current `cfg_env.sh` defaults to 2048, and expects draft prewarm exactly
   `3,4,64,192,256` (no 320). Its `dryrun_k3.txt`/REPORT also still show old
   4096/512 values. Fix: update expected strings to current defaults/wrapper
   values, refresh dryrun; or use `wave6_k3_config/preflight_k3_wave6.py`.
2. **D2 draft default prewarm omits M=4:**
   `track_d2_mtp_debug/patch_mtp_draft_w4a16_moe.py:77-78` (`_PREWARM_MS=(3,64,192,256)`,
   doc default) and install fallback string `"3,64,192,256"`. Env override fixes
   launch; later code fix: add 4 to default tuple/string.
3. **J3 manual warmup default page 544 omits 144:**
   `warmup_common_shapes(..., page_size=544, ...)`/`integration_snippet.py` docs
   omit 144. Plugin does not call warmup (capture eager-warmup forward allocates
   actual columns/key); do not call manual warmup with defaults under page144,
   or pass `page_size=144, columns=table_width*144`. Update docs/docstring
   (J3 REPORT eligibility list + `qsa_score_wmma.py` header also omit 144).
4. **AA page144 generic path not numerically validated** (see above). Add
   specialization after validation if needed.
5. **Wrong alias warning:** do not use `QWEN4_MTP_DRAFT_MAX_M`; only
   `QWEN4_MTP_DRAFT_W4A16_MAX_M` is read.
6. **Track R PLAN is outdated** for current stack (it used
   `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`, MAX_M=512, page 288/544, and no J3/AA);
   use cfg_env/wrapper values, not PLAN's env block.

## Validation checklist

Pre-launch (CPU, done/available):
- [x] `DRY_RUN=1 bash wave6_k3_config/run_k3_wave6.sh` parses k3 spec/capture
      JSON `[4,64,256]`, max 256, batched tokens 2048, all MAX_M/prewarm values.
- [x] `python3 wave6_k3_config/preflight_k3_wave6.py` → PASS (1 AA page144 warn).
- [x] Graph MoE M coverage `{4,64,256}` verified against prune rules; J3
      page144/q4 symbols verified in `.so`; J3 shard parity math verified.
- [ ] Optional before GPU: add CPU `_greedy_verify` k=3 (rows=256) and
      `local_argmax_1d` rows=256 tests (Track R test gaps); optionally add
      page144 to AA/J3 GPU validation scripts.

Launch (once GPUs 0-3 are idle/0 MiB; service stop/launch only after approval):
- [ ] `SERVER_LOG=... bash wave6_k3_config/run_k3_wave6.sh` (outer checks all
      four GPUs 0MiB; no other vllm serve).
- [ ] Logs: no `failed to install`, no `Traceback`/capture error; markers for
      K, F, J2, J3 (`installed WMMA dynamic QSA indexer fast dynamic QSA indexer`), D2 draft
      W4A16/fc-local, target_only sync; `QSA WMMA guard probe:
      M=... q_len=4 num_reqs=... page=144` and `QSA WMMA QSA path ACTIVE (... page=144)`.
- [ ] Target + draft-prefill prune lines: exactly `pruned 1 intermediate MTP
      graph(s)` and `pruned 1 intermediate draft-prefill graph(s)` (num_reqs 1,64).
- [ ] FastMoE active lines for tokens=4,64,256; draft W4A16 active with prewarm
      including 4; J3 `ACTIVE: M=... reqs=... q_len=4 cols=...` (page144 cols
      = table_width*144) and no `shape was not warmed before graph capture`.
- [ ] Metadata: no `cannot update draft decode metadata in place`; if longgen
      abort occurs, restart with `QWEN4_QSA_INPLACE_DRAFT_METADATA=0`.
- [ ] Smoke: deterministic short outputs; long gen >=2048 coherent; then
      `eval_qwen4.py` smoke/acceptance. For page144, compare a short decode
      output against reference/expected baseline first; if AA mismatch, test
      with AA specialization/rebuild or disable AA and verify J2 fallback.
