# Wave6 Step Profiler — Current M=192 Decode-Step Module Budget

Date: 2026-12-28
Scope: static/log extraction only from existing benchmarks and logs. No service
launched, no GPU jobs run, no shared plugin/bench/backup/model files edited.
Workdir: `/workspace/qwen4_moe_plugin/wave6_step_profiler/`

## 1. Current measured baseline

- Legacy Phase5 (k2, 64 conc, 512 output tokens):
  - Pure-decode aggregate: **1080.07 tok/s**; TPOT p50 **59.108 ms** (p95 68.242)
  - Source: `/workspace/bench/phase5_k2/legacy_throughput.log`
- Long1k (64 conc, 1024-token prompts, 1536 output):
  - Pure-decode aggregate: **1061.43 tok/s**; TPOT p50 **60.456 ms**
  - Source: `/workspace/bench/phase5_k2/throughput_long_1k.log`
- MAL in Phase5 server log: ~2.04–2.37 (typical 2.1–2.24); e.g. MAL 2.04–2.37,
  per-position acceptance 0.66–0.76 / 0.38–0.58.
  Source: `/workspace/bench/phase5_k2_server.log`
- Derived speculative **step time** = TPOT_p50 x MAL ≈ **124–133 ms/step**
  (central ~128 ms at MAL 2.16; long1k ~131 ms).
- 1200 tok/s target from 1080.07 tok/s requires **1.111x** throughput, i.e.
  **~12–13 ms/step** saving (at constant MAL/acceptance).

Active Phase5 stack confirmed in `phase5_k2_server.log` + `run_phase5_k2.sh`:
FastMoE BM8 W4A16 MoE, shared-expert fused shared expert, router fusion router fusion,
retiled HC lane2 HC, fused GDN GDN, QSA WMMA native WMMA sparse QSA (FP8 uint8 KV,
page 576), WMMA dynamic QSA indexer dynamic indexer, QSA epilogue FP8 QSA epilogue, FP8 QSA KV 8-bit
QSA KV, MTP draft draft W4A16/fc-local/in-place metadata/target_only sync,
shared-expert 1D local-argmax, PLE sync lookup.

## 2. Ranked M=192 decode-step module budget

`M=192` = 64 requests x q=3 target tokens (1 verified + 2 MTP drafts). Budget is
per speculative step (one target M=192 forward + 2 draft forwards + verify +
all-reductions). Values are short-context (<2K sequence) unless noted.

| Rank | Module | ms/step | Basis | Measured / Inferred |
|---:|---|---:|---|---|
| 1 | **MoE block total (40L)** | **~40.7** (39.3–41.5) | routed 31.82 + shared/router/overhead ~8.9 | routed MEASURED; shared/router/overhead INFERRED |
| 1a | — Routed W4A16 FastMoE BM8 | 31.82 | 0.7956 ms/L graph replay x40 (align .0176, w13 .4577, w2 .3009, reduce .0139 x40) | MEASURED (`track_a_fast_moe/verify_and_bench.log`) |
| 1b | — Shared expert + router + gate/select overhead | ~8.9 (7.5–9.5) | shared-expert full layer 1057.3 us vs routed 809 us => ~248 us/L; shared-expert small fused 115.8 us/L (4.63 ms) + select/router/other; router fusion saves ~7.3 us/L (~0.30 ms) | MIXED: shared-expert/W isolated MEASURED; residual overhead INFERRED (`track_i_shared_expert_1d/logs/bench_full_layer.log`, `track_w_router_fusion/REPORT.md`) |
| 2 | **All-reduce, 85 ops/step** | **17.88** | 85 x 0.2103 ms/op (MCCL LL Tree 512 burst) | MEASURED microbench (`track_h_custom_ar/partA_current_ll_tree_512.log`); 85 op count INFERRED (80 target = 2/L + 4 draft + 1 PLE, Track P/G) |
| 3 | **GDN total (30L)** | **~12.0** (11.5–12.6) | fused recurrent 8.55 + projections ~2–4 | recurrent MEASURED; projections INFERRED |
| 3a | — Fused conv+delta+norm fused GDN B64 q3 | 8.55 | 0.2839–0.2854 ms/L x30 | MEASURED (`track_c_fast_gdn/REPORT.md`) |
| 3b | — GDN in_proj_qkvz/ba/out projections | ~3.0 (2–4) | ~96 GFLOP total, MUDNN est. | INFERRED (Track P) |
| 4 | **HC retiled HC lane2, 81 sites** | **10.81** | 0.13349 ms/site x81 (combine ~1.95, down gemm+epi ~4.50, up MUDNN ~3.00, gate ~1.26) | MEASURED per-site graph replay (`track_hh_hc_retile/REPORT.md`) |
| 5 | **QSA 10L, short/dense** | **~8.5** | attention FP8 4.81 + indexer 0.84 + epilogue 0.39 + projections ~2.5 | MIXED |
| 5a | — QSA attention QSA WMMA FP8 dense path | 4.81 | 0.4812 ms/L x10 (M192 q3 p544 L1500; production page576 fp8=uint8 confirmed) | MEASURED (`track_aa_sparse_wmma/REPORT.md`; server log ACTIVE) |
| 5b | — J3 dynamic indexer short | 0.84 | 0.1039 ms/L x10 (1.5K) | MEASURED (`track_j3_indexer/REPORT.md`) |
| 5c | — QSA epilogue FP8 epilogue | 0.39 | 38.48 us/L x10 (page576 M192) | MEASURED (`track_fe_qsa_epilogue_fp8/REPORT.md`) |
| 5d | — QSA qkv/output projections | ~2.5 (2–3) | ~36 GFLOP total | INFERRED (Track P) |
| 6 | **Draft + lm_head + verify + draft metadata** | **~8.0** (7.8–8.9) | draft 2 forwards ~5.3–6.3 + target lm_head/verify 1.97 + metadata 0.24–0.31 | MIXED |
| 6a | — Draft 2 forwards (M192 prefill + M64 decode) | ~5.8 (5.3–6.3) | MoE 1.52 (0.880+0.643), fc 0.30, QSA ~1.0–1.5, HC ~0.6–0.8, draft lm_head ~1.0–1.9 | components MIXED: MoE/fc/QSA MEASURED; HC/draft lm_head INFERRED |
| 6b | — Target lm_head M192 + greedy verify | 1.97 | lm_head 0.78 + verify small ops 1.189 | MEASURED (`track_d2_mtp_debug/log_bench_lmhead_verify_gpu2.txt`) |
| 6c | — In-place draft metadata update | 0.24–0.31 | graph replay 0.244 circular / 0.313 compressed | MEASURED (`log_bench_qsa_metadata_gpu2.txt`) |
| 7 | **PLE (1 layer)** | **~1.9** (1.5–2.3) | profile step12 decode ple=2.31 ms; ngram lookup ~0.10 ms; kv_proj/gate/conv | MEASURED 2.31; range/projections INFERRED |
| 8 | **Misc/norms/residual** (embed, layer RMSNorms, residual/gate outside HC sites, PLE shortconv, QSA/GDN metadata, host/graph sync) | **~28** (22–32) | residual to ~128 ms step after rows 1–7 | INFERRED / unmeasured (largest uncertainty) |

Sum of sized rows 1–7 ≈ **100 ms**; step ≈ **128 ms** short / **131 ms** long1k;
therefore misc/norms residual ≈ **22–32 ms/step**. Track P independently found a
similar remainder (~21–26 ms) in its step14 budget.

Long-context caveat (not in the 1k budget above): sequence >2048 switches QSA to
sparse path and J3 indexer to long path. At 64K, measured 10L costs are ~7.43 ms
FP8 sparse attention + 12.81 ms J3 indexer = **~20.2 ms** before epilogue/proj
vs ~5.65 ms short-context attention+indexer. Long1k TPOT p50 60.456 ms already
reflects a small tail crossing 2048.

## 3. Top-3 remaining hotspots (sized)

1. **MoE block, ~40.7 ms/step (~32% of step)** — routed W4A16 31.8 ms is measured
   and dominant (w13 18.3 ms + w2 12.0 ms + align/reduce 1.3 ms); shared expert
   + router/gate/overhead ~8.9 ms is partly inferred.
2. **All-reduce, ~17.9 ms/step (~14%)** — 85 small-packet ops x 0.2103 ms burst.
   Track H shows MCCL LL Tree 512 is already the fastest option; custom AR is
   slower (0.262 ms/op), so this is mostly a hard floor unless op count/overlap
   changes.
3. **GDN ~12.0 ms/step (~9%)** and **HC 10.8 ms/step (~8%)** are tied for #3;
   GDN edges out HC by ~1.2 ms. QSA short ~8.5 ms and draft/lmhead/verify ~8.0 ms
   follow.

**Major caveat:** the unmeasured misc/norms residual (~22–32 ms, ~20–25%) is
larger than every module except MoE. It is not yet safe to attribute or optimize;
row 8 should be decomposed by a graph-safe per-module profile before spending
the full 12 ms budget on smaller kernels.

## 4. Highest-ROI opportunities under a 12 ms/step budget

Need ~12–13 ms to reach 1200 tok/s (at constant MAL ~2.16). Suggested allocation:

| Priority | Opportunity | Est. saving | Effort/risk | Notes / evidence |
|---:|---|---:|---|---|
| P0 | **Measure residual + shared/router overhead** with graph-safe timer/profile (`QWEN4_PROFILE_LAYERS=1` needs graph-safe variant) | 0 (enables budget) | Low | Residual 22–32 ms and MoE shared/router ~8.9 ms are inferred; profile M=192 short + long1k before committing. |
| P1 | **MoE routed (w13/w2)**: block/expert sorting & scheduling (`wave6_moe_sort`), tile/prefetch tuning, fuse align+reduce | 2.0–4.0 | Medium–High | 30.3 ms is w13+w2; FastMoE BM8 already 2.54x baseline (BM16 was slower), so target ~10% via scheduling/packing + ~1.3 ms align/reduce. |
| P2 | **MoE shared+router overhead**: fuse SwiGLU/gate/router with helper warps / merge into align path, eliminate remaining select/router round-trips | 1.0–2.0 | Low–Medium | shared-expert 115.8 us/L fused small is measured; router fusion saved only ~0.30 ms measured despite 34.9 us/L isolated select cost; uses `track_w_router_fusion` proposed 256-thread helper-warp layout. |
| P3 | **HC combine+gate/up fusion** at M=192 | 1.5–2.5 | Medium | combine 1.95 + gate 1.26 + up 3.00 ms; fused up+gate for M>64 was rejected (69.8 vs 52.6 us/site), needs BN128 reuse/helper-warp retile; down 4.5 ms already retiled. |
| P4 | **GDN** B64 recurrent occupancy + projections | 1.5–3.0 | Medium | B64 q3 0.284 ms/L vs 2x B32 bf16_vec 0.103 ms/L (=0.206 equivalent), ~0.6–2.3 ms occupancy gap; projections 2–4 ms inferred can be fused/tuned. |
| P5 | **Draft/lm_head/verify** | 1.0–1.5 | Medium | Draft lm_head 1.0–1.9 ms + target verify 1.19 ms; fuse verify into lm_head/local-argmax, trim draft lm_head rows/tokens, overlap draft forwards. Acceptance risk changes MAL; verify p1/p2. |
| P6 | **QSA short-context** FP8 attention/projection fusion | 0.5–1.5 | Medium | FP8 dense attention 4.81 ms; projections ~2.5 ms inferred; indexer 0.84 ms and epilogue 0.39 ms already low. Long-context indexer (12.8 ms at 64K) is higher ROI only if long-context throughput is targeted. |
| P7 | **PLE prefetch/overlap** with layer 0 | 0.5–1.0 | Low–Medium | PLE ~1.9 ms/step; lookup 0.1 ms; overlap kv_proj/gate/allreduce with layer 0. |
| P8 | **All-reduce** | 0–1.5 (likely ~0) | High | 17.9 ms floor: 85 ops x 0.2103 ms already best MCCL config; custom AR slower (0.262 ms/op). Only pursue if op count/overlap can be reduced losslessly; do not replace MCCL. |

**Recommended 12 ms plan:** P0 (profile) + P1 MoE routed 2.5–3.5 + P2 shared/router 1–1.5 + P3 HC 1.5–2 + P4 GDN 1.5–2 + P5 draft/lmhead 1–1.5 + P6 QSA 0.5–1 = **~9.5–13 ms**, with largest uncertainty in row 8 residual. If residual profiling reveals 3–5 ms of fusable norms/residual/shortconv, it becomes a high-ROI P1 candidate and reduces how much riskier MoE/GDN work is needed.

## 5. Measured vs inferred summary

- **Measured (isolated kernel/benchmark or server throughput):** Phase5 legacy/long1k tok/s+TPOT+MAL; FastMoE routed 0.7956/0.809 ms/L; retiled HC 133.5 us/site; fused GDN 0.284 ms/L; QSA WMMA FP8 dense 0.4812 ms/L; WMMA dynamic QSA indexer short 0.1039 ms/L (64K long 1.295 ms/L); QSA epilogue 38.48 us/L; shared-expert small 115.8 us/L; router fusion +7.27 us/L; Track H MCCL 0.2103 ms/op burst; D2 draft MoE 0.880/0.643 ms, fc 0.30 ms, target lm_head 0.78 ms, verify 1.189 ms, metadata update 0.244/0.313 ms; step12 PLE 2.31 ms.
- **Inferred (extrapolated/estimated/remainder):** step time from TPOT x MAL; 85 all-reduce op count; GDN projections 2–4 ms; QSA projections 2–3 ms; MoE shared/router/graph overhead ~8.9 ms; draft HC/lm_head split; misc/norms residual 22–32 ms.
