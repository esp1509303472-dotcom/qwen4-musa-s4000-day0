# Subsystem Engineering Reports & Deep-Dive Audits

Detailed technical reports, kernel verification logs, and memory/communication audits gathered during the 4× MTT S4000 Day-0 bring-up.

| Report | Size | Scope |
| --- | ---: | --- |
| [`gdn_bf16_state_spec.md`](gdn_bf16_state_spec.md) | 6.8 KB | fused GDN `libqwen4_fast_gdn.so` BF16 recurrent-state adapter specification |
| [`gdn_fused_decode.md`](gdn_fused_decode.md) | 14.8 KB | fused GDN — MUSA fused GDN spec-decode kernel |
| [`hc_gemm_analysis.md`](hc_gemm_analysis.md) | 16.8 KB | Track X — HC down-projection MUDNN layout / split-K analysis (static only, no GPU run) |
| [`hc_retile_and_barrier_class.md`](hc_retile_and_barrier_class.md) | 9.1 KB | retiled HC — HC fused-site retile + barrier-class fix (drop-in `libhc_wmma_lane2`) |
| [`kv_memory_audit.md`](kv_memory_audit.md) | 18.8 KB | Track V — CPU/static audit: Qwen4-35B-A3B TP4 QSA KV sizing, 69632 context, and FP8 KV |
| [`longseq_qsa_metadata_crash.md`](longseq_qsa_metadata_crash.md) | 6.0 KB | Long-sequence QSA in-place draft metadata crash (MTP draft) |
| [`moe_allreduce_audit.md`](moe_allreduce_audit.md) | 6.9 KB | Shared + routed MoE all-reduce audit (Qwen4Exp, MUSA, TP4, `VLLM_DISABLE_SHARED_EXPERTS_ST |
| [`moe_gdn_tokenizer_report.md`](moe_gdn_tokenizer_report.md) | 29.8 KB | Track G final report — GDN BF16 state, MoE all-reduce, fast tokenizer, Triton MoE JSON |
| [`mtp_k3_config_capacity.md`](mtp_k3_config_capacity.md) | 23.7 KB | fused GDNFG — Final launch/acceptance configuration audit (k2 / k3) |
| [`mtp_k3_plan.md`](mtp_k3_plan.md) | 18.7 KB | Track R — MTP k=3 (`[4,64,256]`) integration + A/B plan |
| [`mtp_k3_sweep.md`](mtp_k3_sweep.md) | 9.7 KB | Wave6 K3 Config — one-shot k3 launch audit (CPU/static only) |
| [`perf_audit.md`](perf_audit.md) | 13.1 KB | Track P — CPU/static performance audit (Step14 @ 1023.76 tok/s) |
| [`qsa_epilogue_fp8.md`](qsa_epilogue_fp8.md) | 11.7 KB | QSA epilogue — Fused QSA Epilogue for uint8 FP8 (e4m3) KV Cache |
| [`qsa_indexer_v1.md`](qsa_indexer_v1.md) | 12.2 KB | dynamic QSA indexer — QSA Indexer GPU-dynamic short/long path (MUSA S4000, GPU0) |
| [`qsa_indexer_wmma.md`](qsa_indexer_wmma.md) | 13.0 KB | WMMA dynamic QSA indexer — fast top-k kernels integrated into GPU-dynamic QSA indexer (MUS |
| [`qsa_sparse_wmma_readme.md`](qsa_sparse_wmma_readme.md) | 7.5 KB | QSA WMMA — Native MUSA WMMA Sparse+Dense QSA Attention |
| [`qsa_sparse_wmma_report.md`](qsa_sparse_wmma_report.md) | 6.1 KB | QSA WMMA Report — Native mcc/MUSA WMMA Sparse QSA |
| [`robustness_audit.md`](robustness_audit.md) | 19.8 KB | Track U — Robustness & lazy-JIT / startup race hardening report |
| [`router_fusion.md`](router_fusion.md) | 6.3 KB | router fusion — Fuse router softmax + top-k into shared-expert post-GEMM (CPU-side work +  |
| [`security_and_code_audit.md`](security_and_code_audit.md) | 73.5 KB | Track L — Full Static Audit of Long-Context / >2048 / Eager-Fallback Cliffs |
| [`step_profiler_breakdown.md`](step_profiler_breakdown.md) | 10.5 KB | Wave6 Step Profiler — Current M=192 Decode-Step Module Budget |
| [`sys_async_mccl_tuning.md`](sys_async_mccl_tuning.md) | 12.0 KB | Wave6 Module-Sys-Async — deterministic launch config, KV capacity, async scheduling & MCCL |
