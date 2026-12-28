# Experiment Log Archive

Complete sanitized archive of **312** real container logs (`18.33 MB`).
Container IP (`<container-ip>`) and ephemeral container hostname (`<container-host>`) were scrubbed.
The single 49 MB allocator trace (`phase3_memdbg_server.log`) and `.pid`/`.bak` files were intentionally omitted.

## Baseline & Bring-Up (23 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/baseline_smoke_eager.attempt1_no_chat_template.log`](experiments/bench/baseline_smoke_eager.attempt1_no_chat_template.log) | 1.3 KB |
| [`experiments/bench/baseline_smoke_eager.attempt2_noexec_cache.log`](experiments/bench/baseline_smoke_eager.attempt2_noexec_cache.log) | 1.1 KB |
| [`experiments/bench/baseline_smoke_eager.log`](experiments/bench/baseline_smoke_eager.log) | 1.0 KB |
| [`experiments/bench/baseline_throughput_eager.log`](experiments/bench/baseline_throughput_eager.log) | 3.1 KB |
| [`experiments/bench/baseline_throughput_eager_gpu.log`](experiments/bench/baseline_throughput_eager_gpu.log) | 142.2 KB |
| [`experiments/bench/baseline_ttft_eager.log`](experiments/bench/baseline_ttft_eager.log) | 3.3 KB |
| [`experiments/bench/prof_eager_fine_throughput16.log`](experiments/bench/prof_eager_fine_throughput16.log) | 3.1 KB |
| [`experiments/bench/prof_eager_throughput16.log`](experiments/bench/prof_eager_throughput16.log) | 3.1 KB |
| [`experiments/server/vllm_debug_dump.log`](experiments/server/vllm_debug_dump.log) | 41.9 KB |
| [`experiments/server/vllm_debug_gate.log`](experiments/server/vllm_debug_gate.log) | 42.1 KB |
| [`experiments/server/vllm_debug_loadtrace.log`](experiments/server/vllm_debug_loadtrace.log) | 42.1 KB |
| [`experiments/server/vllm_debug_nomp22.log`](experiments/server/vllm_debug_nomp22.log) | 42.4 KB |
| [`experiments/server/vllm_eager_base.attempt1_no_chat_template.log`](experiments/server/vllm_eager_base.attempt1_no_chat_template.log) | 44.8 KB |
| [`experiments/server/vllm_eager_base.attempt2_chat_template_noexec.log`](experiments/server/vllm_eager_base.attempt2_chat_template_noexec.log) | 101.4 KB |
| [`experiments/server/vllm_eager_base.attempt3_mrope_bad_output.log`](experiments/server/vllm_eager_base.attempt3_mrope_bad_output.log) | 54.1 KB |
| [`experiments/server/vllm_eager_base.log`](experiments/server/vllm_eager_base.log) | 58.8 KB |
| [`experiments/server/vllm_eager_base_broken_expandable.log`](experiments/server/vllm_eager_base_broken_expandable.log) | 41.5 KB |
| [`experiments/server/vllm_prof_eager.log`](experiments/server/vllm_prof_eager.log) | 54.2 KB |
| [`experiments/server/vllm_prof_eager_fine.log`](experiments/server/vllm_prof_eager_fine.log) | 57.5 KB |
| [`experiments/server/vllm_prof_k2_eager.log`](experiments/server/vllm_prof_k2_eager.log) | 69.2 KB |
| [`experiments/server/vllm_validate_fixed.log`](experiments/server/vllm_validate_fixed.log) | 42.1 KB |
| [`experiments/server/vllm_validate_ple_fix.log`](experiments/server/vllm_validate_ple_fix.log) | 42.1 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_eager.log`](experiments/server/vllm_w4a16_tp1_pinned_eager.log) | 34.5 KB |

## Graph, MTP & Runtime (66 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/bf16_mtp3_k4sizes_smoke.log`](experiments/bench/bf16_mtp3_k4sizes_smoke.log) | 1.0 KB |
| [`experiments/bench/bf16_mtp3_k4sizes_throughput.log`](experiments/bench/bf16_mtp3_k4sizes_throughput.log) | 3.1 KB |
| [`experiments/bench/bf16_nosync_llc_smoke.log`](experiments/bench/bf16_nosync_llc_smoke.log) | 1.0 KB |
| [`experiments/bench/bf16_nosync_llc_throughput.log`](experiments/bench/bf16_nosync_llc_throughput.log) | 3.1 KB |
| [`experiments/bench/bf16_nosync_smoke.log`](experiments/bench/bf16_nosync_smoke.log) | 1.0 KB |
| [`experiments/bench/bf16_nosync_throughput.log`](experiments/bench/bf16_nosync_throughput.log) | 3.1 KB |
| [`experiments/bench/graph16k_nobreak_smoke.log`](experiments/bench/graph16k_nobreak_smoke.log) | 1.0 KB |
| [`experiments/bench/graph16k_nobreak_synclookup_throughput.log`](experiments/bench/graph16k_nobreak_synclookup_throughput.log) | 3.1 KB |
| [`experiments/bench/graph16k_nobreak_synclookup_throughput_gpu.log`](experiments/bench/graph16k_nobreak_synclookup_throughput_gpu.log) | 89.8 KB |
| [`experiments/bench/graph16k_nobreak_synclookup_ttft.log`](experiments/bench/graph16k_nobreak_synclookup_ttft.log) | 3.3 KB |
| [`experiments/bench/graph16k_s1_64_smoke.log`](experiments/bench/graph16k_s1_64_smoke.log) | 1.8 KB |
| [`experiments/bench/graph16k_synclookup_smoke.log`](experiments/bench/graph16k_synclookup_smoke.log) | 2.4 KB |
| [`experiments/bench/graph16k_u70_smoke.log`](experiments/bench/graph16k_u70_smoke.log) | 1.1 KB |
| [`experiments/bench/mtp3_cap64_qsafast_smoke.log`](experiments/bench/mtp3_cap64_qsafast_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp3_cap64_qsafast_throughput.log`](experiments/bench/mtp3_cap64_qsafast_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp3_cap64_smoke.log`](experiments/bench/mtp3_cap64_smoke.log) | 1.1 KB |
| [`experiments/bench/mtp3_u73_8k_sp64_smoke.log`](experiments/bench/mtp3_u73_8k_sp64_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp3_u73_8k_sp64_throughput.log`](experiments/bench/mtp3_u73_8k_sp64_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp3_u73_8k_sp64_throughput_gpu.log`](experiments/bench/mtp3_u73_8k_sp64_throughput_gpu.log) | 118.4 KB |
| [`experiments/bench/mtp3_u74_10k_smoke.log`](experiments/bench/mtp3_u74_10k_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp3_u74_10k_throughput.log`](experiments/bench/mtp3_u74_10k_throughput.log) | 4.3 KB |
| [`experiments/bench/mtp3_u74_10k_throughput_gpu.log`](experiments/bench/mtp3_u74_10k_throughput_gpu.log) | 15.3 KB |
| [`experiments/bench/mtp3_u74_8k_smoke.log`](experiments/bench/mtp3_u74_8k_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp3_u74_8k_sp64_smoke.log`](experiments/bench/mtp3_u74_8k_sp64_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp3_u74_8k_sp64_throughput.log`](experiments/bench/mtp3_u74_8k_sp64_throughput.log) | 3.6 KB |
| [`experiments/bench/mtp3_u74_8k_sp64_throughput_gpu.log`](experiments/bench/mtp3_u74_8k_sp64_throughput_gpu.log) | 17.2 KB |
| [`experiments/bench/mtp3_u74_8k_throughput.log`](experiments/bench/mtp3_u74_8k_throughput.log) | 3.6 KB |
| [`experiments/bench/mtp3_u74_8k_throughput_gpu.log`](experiments/bench/mtp3_u74_8k_throughput_gpu.log) | 298.0 KB |
| [`experiments/bench/mtp3_u76_10k_smoke.log`](experiments/bench/mtp3_u76_10k_smoke.log) | 1.1 KB |
| [`experiments/bench/mtp3_u76_4k_smoke.log`](experiments/bench/mtp3_u76_4k_smoke.log) | 1.1 KB |
| [`experiments/bench/omp1_smoke.log`](experiments/bench/omp1_smoke.log) | 1.0 KB |
| [`experiments/bench/omp1_taskprompt_throughput.log`](experiments/bench/omp1_taskprompt_throughput.log) | 3.1 KB |
| [`experiments/bench/omp1_throughput.log`](experiments/bench/omp1_throughput.log) | 3.1 KB |
| [`experiments/server/vllm_bf16_customar_k2.log`](experiments/server/vllm_bf16_customar_k2.log) | 59.9 KB |
| [`experiments/server/vllm_bf16_nosync_k2.log`](experiments/server/vllm_bf16_nosync_k2.log) | 70.2 KB |
| [`experiments/server/vllm_bf16_nosync_llc_k2.log`](experiments/server/vllm_bf16_nosync_llc_k2.log) | 70.5 KB |
| [`experiments/server/vllm_bf16_nosync_llc_mtp3_k4sizes.log`](experiments/server/vllm_bf16_nosync_llc_mtp3_k4sizes.log) | 70.3 KB |
| [`experiments/server/vllm_final_bf16_nosync_llc_k2.log`](experiments/server/vllm_final_bf16_nosync_llc_k2.log) | 87.4 KB |
| [`experiments/server/vllm_graph_step1.log`](experiments/server/vllm_graph_step1.log) | 41.8 KB |
| [`experiments/server/vllm_graph_step1_10k.log`](experiments/server/vllm_graph_step1_10k.log) | 41.8 KB |
| [`experiments/server/vllm_graph_step1_16k.log`](experiments/server/vllm_graph_step1_16k.log) | 41.8 KB |
| [`experiments/server/vllm_graph_step1_16k_estoff.log`](experiments/server/vllm_graph_step1_16k_estoff.log) | 81.0 KB |
| [`experiments/server/vllm_graph_step1_16k_u70_estoff.log`](experiments/server/vllm_graph_step1_16k_u70_estoff.log) | 83.0 KB |
| [`experiments/server/vllm_graph_step1_32k_estoff.log`](experiments/server/vllm_graph_step1_32k_estoff.log) | 65.5 KB |
| [`experiments/server/vllm_graph_step1_decodeonly.log`](experiments/server/vllm_graph_step1_decodeonly.log) | 40.7 KB |
| [`experiments/server/vllm_graph_step1_decodeonly_16k.log`](experiments/server/vllm_graph_step1_decodeonly_16k.log) | 71.5 KB |
| [`experiments/server/vllm_graph_step1_devple.log`](experiments/server/vllm_graph_step1_devple.log) | 41.3 KB |
| [`experiments/server/vllm_graph_step1_nobreak.log`](experiments/server/vllm_graph_step1_nobreak.log) | 63.3 KB |
| [`experiments/server/vllm_graph_step1_pinned_piecewise.log`](experiments/server/vllm_graph_step1_pinned_piecewise.log) | 42.1 KB |
| [`experiments/server/vllm_graph_step1_sizes1_64.log`](experiments/server/vllm_graph_step1_sizes1_64.log) | 53.4 KB |
| [`experiments/server/vllm_graph_step1_synclookup.log`](experiments/server/vllm_graph_step1_synclookup.log) | 52.2 KB |
| [`experiments/server/vllm_mtp3_cap64.log`](experiments/server/vllm_mtp3_cap64.log) | 91.6 KB |
| [`experiments/server/vllm_mtp3_cap64_prune.log`](experiments/server/vllm_mtp3_cap64_prune.log) | 93.6 KB |
| [`experiments/server/vllm_mtp3_cap64_prune2.log`](experiments/server/vllm_mtp3_cap64_prune2.log) | 90.7 KB |
| [`experiments/server/vllm_mtp3_cap64_qsafast.log`](experiments/server/vllm_mtp3_cap64_qsafast.log) | 120.4 KB |
| [`experiments/server/vllm_mtp3_cap64_qsafast2.log`](experiments/server/vllm_mtp3_cap64_qsafast2.log) | 71.1 KB |
| [`experiments/server/vllm_mtp3_cap64_u752.log`](experiments/server/vllm_mtp3_cap64_u752.log) | 82.1 KB |
| [`experiments/server/vllm_mtp3_u68.log`](experiments/server/vllm_mtp3_u68.log) | 55.9 KB |
| [`experiments/server/vllm_mtp3_u73_8k_sp64.log`](experiments/server/vllm_mtp3_u73_8k_sp64.log) | 70.6 KB |
| [`experiments/server/vllm_mtp3_u74_10k.log`](experiments/server/vllm_mtp3_u74_10k.log) | 280.8 KB |
| [`experiments/server/vllm_mtp3_u74_8k.log`](experiments/server/vllm_mtp3_u74_8k.log) | 1767.4 KB |
| [`experiments/server/vllm_mtp3_u74_8k_sp64.log`](experiments/server/vllm_mtp3_u74_8k_sp64.log) | 1793.1 KB |
| [`experiments/server/vllm_mtp3_u76_10k.log`](experiments/server/vllm_mtp3_u76_10k.log) | 73.7 KB |
| [`experiments/server/vllm_mtp3_u76_4k_sp64.log`](experiments/server/vllm_mtp3_u76_4k_sp64.log) | 74.4 KB |
| [`experiments/server/vllm_omp1_k2.log`](experiments/server/vllm_omp1_k2.log) | 78.6 KB |
| [`experiments/server/vllm_phase2_step8_nosync.log`](experiments/server/vllm_phase2_step8_nosync.log) | 80.9 KB |

## Quantization Backends (13 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/w4a16_s4000_fp32scale_smoke.log`](experiments/bench/w4a16_s4000_fp32scale_smoke.log) | 1.0 KB |
| [`experiments/bench/w4a16_s4000_fp32scale_throughput.log`](experiments/bench/w4a16_s4000_fp32scale_throughput.log) | 3.1 KB |
| [`experiments/bench/w4a16_s4000_smoke.log`](experiments/bench/w4a16_s4000_smoke.log) | 1.4 KB |
| [`experiments/bench/w4a16_triton_smoke.log`](experiments/bench/w4a16_triton_smoke.log) | 1.0 KB |
| [`experiments/bench/w4a16_triton_throughput.log`](experiments/bench/w4a16_triton_throughput.log) | 3.1 KB |
| [`experiments/bench/w8a8_int8_tilelang_smoke.log`](experiments/bench/w8a8_int8_tilelang_smoke.log) | 1.0 KB |
| [`experiments/bench/w8a8_int8_tilelang_throughput.log`](experiments/bench/w8a8_int8_tilelang_throughput.log) | 3.1 KB |
| [`experiments/server/convert_w4a16_g64.log`](experiments/server/convert_w4a16_g64.log) | 0.1 KB |
| [`experiments/server/convert_w8a8_int8.log`](experiments/server/convert_w8a8_int8.log) | 0.1 KB |
| [`experiments/server/vllm_w4a16_s4000_fp32scale_k2.log`](experiments/server/vllm_w4a16_s4000_fp32scale_k2.log) | 85.7 KB |
| [`experiments/server/vllm_w4a16_s4000_k2.log`](experiments/server/vllm_w4a16_s4000_k2.log) | 63.4 KB |
| [`experiments/server/vllm_w4a16_triton_k2.log`](experiments/server/vllm_w4a16_triton_k2.log) | 74.5 KB |
| [`experiments/server/vllm_w8a8_int8_k2.log`](experiments/server/vllm_w8a8_int8_k2.log) | 72.6 KB |

## Topology Sweeps (DP/EP/TP) (79 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/dp2tp2_decoupled_smoke.log`](experiments/bench/dp2tp2_decoupled_smoke.log) | 0.0 KB |
| [`experiments/bench/dp2tp2_decoupled_sync_smoke.log`](experiments/bench/dp2tp2_decoupled_sync_smoke.log) | 1.0 KB |
| [`experiments/bench/dp2tp2_decoupled_throughput.log`](experiments/bench/dp2tp2_decoupled_throughput.log) | 3.1 KB |
| [`experiments/bench/dp2tp2_decoupled_ttft.log`](experiments/bench/dp2tp2_decoupled_ttft.log) | 3.3 KB |
| [`experiments/bench/dp4tp1_kv58_smoke.log`](experiments/bench/dp4tp1_kv58_smoke.log) | 1.0 KB |
| [`experiments/bench/dp4tp1_kv58_throughput.log`](experiments/bench/dp4tp1_kv58_throughput.log) | 3.8 KB |
| [`experiments/bench/dp4tp1_pinned_1024_smoke.log`](experiments/bench/dp4tp1_pinned_1024_smoke.log) | 1.0 KB |
| [`experiments/bench/dp4tp1_pinned_1024_throughput.log`](experiments/bench/dp4tp1_pinned_1024_throughput.log) | 3.1 KB |
| [`experiments/bench/dp4tp1_pinned_smoke.log`](experiments/bench/dp4tp1_pinned_smoke.log) | 1.0 KB |
| [`experiments/bench/dp4tp1_pinned_throughput.log`](experiments/bench/dp4tp1_pinned_throughput.log) | 5.9 KB |
| [`experiments/bench/mtp1_smoke.log`](experiments/bench/mtp1_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp1_throughput.log`](experiments/bench/mtp1_throughput.log) | 3.6 KB |
| [`experiments/bench/mtp1_throughput_gpu.log`](experiments/bench/mtp1_throughput_gpu.log) | 298.0 KB |
| [`experiments/bench/mtp1_u68_smoke.log`](experiments/bench/mtp1_u68_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp1_u68_throughput.log`](experiments/bench/mtp1_u68_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp1_u68_throughput_gpu.log`](experiments/bench/mtp1_u68_throughput_gpu.log) | 162.4 KB |
| [`experiments/bench/mtp1_u76_10k_smoke.log`](experiments/bench/mtp1_u76_10k_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp1_u76_10k_throughput.log`](experiments/bench/mtp1_u76_10k_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp1_u76_10k_throughput_gpu.log`](experiments/bench/mtp1_u76_10k_throughput_gpu.log) | 80.2 KB |
| [`experiments/bench/mtp2_cap64_qsafast_smoke.log`](experiments/bench/mtp2_cap64_qsafast_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_cap64_qsafast_throughput.log`](experiments/bench/mtp2_cap64_qsafast_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp2_localargmax2_smoke.log`](experiments/bench/mtp2_localargmax2_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_localargmax2_throughput.log`](experiments/bench/mtp2_localargmax2_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp2_localargmax_smoke.log`](experiments/bench/mtp2_localargmax_smoke.log) | 0.7 KB |
| [`experiments/bench/mtp2_plenorm_ep4_smoke.log`](experiments/bench/mtp2_plenorm_ep4_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_plenorm_ep4_throughput.log`](experiments/bench/mtp2_plenorm_ep4_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp2_qsadense_lbnhc_localargmax_smoke.log`](experiments/bench/mtp2_qsadense_lbnhc_localargmax_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_qsadense_lbnhc_localargmax_throughput.log`](experiments/bench/mtp2_qsadense_lbnhc_localargmax_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp2_qsadense_localargmax_smoke.log`](experiments/bench/mtp2_qsadense_localargmax_smoke.log) | 1.6 KB |
| [`experiments/bench/mtp2_qsafast_moe_gemv_w13_smoke.log`](experiments/bench/mtp2_qsafast_moe_gemv_w13_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_qsafast_moe_gemv_w13_throughput.log`](experiments/bench/mtp2_qsafast_moe_gemv_w13_throughput.log) | 3.1 KB |
| [`experiments/bench/mtp2_qsafast_plenorm_smoke.log`](experiments/bench/mtp2_qsafast_plenorm_smoke.log) | 1.0 KB |
| [`experiments/bench/mtp2_qsafast_plenorm_throughput.log`](experiments/bench/mtp2_qsafast_plenorm_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step4_smoke.log`](experiments/bench/phase2_step4_smoke.log) | 3.4 KB |
| [`experiments/bench/phase2_step4a_smoke.log`](experiments/bench/phase2_step4a_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step4a_throughput.log`](experiments/bench/phase2_step4a_throughput.log) | 3.1 KB |
| [`experiments/bench/tp1_pinned_kv58_c16.log`](experiments/bench/tp1_pinned_kv58_c16.log) | 3.1 KB |
| [`experiments/bench/tp1_pinned_single_smoke.log`](experiments/bench/tp1_pinned_single_smoke.log) | 1.0 KB |
| [`experiments/server/dp_proxy_w4a16_tp1.log`](experiments/server/dp_proxy_w4a16_tp1.log) | 0.1 KB |
| [`experiments/server/dp_proxy_w4a16_tp1_kv58.log`](experiments/server/dp_proxy_w4a16_tp1_kv58.log) | 0.1 KB |
| [`experiments/server/dp_proxy_w4a16_tp2.log`](experiments/server/dp_proxy_w4a16_tp2.log) | 0.1 KB |
| [`experiments/server/dp_proxy_w4a16_tp2_sync.log`](experiments/server/dp_proxy_w4a16_tp2_sync.log) | 0.1 KB |
| [`experiments/server/dp_proxy_w4a16_tp2_ttft.log`](experiments/server/dp_proxy_w4a16_tp2_ttft.log) | 0.1 KB |
| [`experiments/server/vllm_bf16_dp4tp1_ep4.log`](experiments/server/vllm_bf16_dp4tp1_ep4.log) | 134.2 KB |
| [`experiments/server/vllm_mtp1_step2.log`](experiments/server/vllm_mtp1_step2.log) | 1812.7 KB |
| [`experiments/server/vllm_mtp1_u68.log`](experiments/server/vllm_mtp1_u68.log) | 74.0 KB |
| [`experiments/server/vllm_mtp1_u76_10k.log`](experiments/server/vllm_mtp1_u76_10k.log) | 68.8 KB |
| [`experiments/server/vllm_mtp2_cap64_qsafast.log`](experiments/server/vllm_mtp2_cap64_qsafast.log) | 71.2 KB |
| [`experiments/server/vllm_mtp2_localargmax.log`](experiments/server/vllm_mtp2_localargmax.log) | 62.8 KB |
| [`experiments/server/vllm_mtp2_localargmax_dbg.log`](experiments/server/vllm_mtp2_localargmax_dbg.log) | 60.5 KB |
| [`experiments/server/vllm_mtp2_localargmax_dbg2.log`](experiments/server/vllm_mtp2_localargmax_dbg2.log) | 65.2 KB |
| [`experiments/server/vllm_mtp2_localargmax_dbg3.log`](experiments/server/vllm_mtp2_localargmax_dbg3.log) | 72.8 KB |
| [`experiments/server/vllm_mtp2_plenorm_hcsp.log`](experiments/server/vllm_mtp2_plenorm_hcsp.log) | 8.6 KB |
| [`experiments/server/vllm_mtp2_qsa_dense.log`](experiments/server/vllm_mtp2_qsa_dense.log) | 76.9 KB |
| [`experiments/server/vllm_mtp2_qsa_dense_dbg.log`](experiments/server/vllm_mtp2_qsa_dense_dbg.log) | 58.9 KB |
| [`experiments/server/vllm_mtp2_qsa_dense_dbg2.log`](experiments/server/vllm_mtp2_qsa_dense_dbg2.log) | 90.2 KB |
| [`experiments/server/vllm_mtp2_qsa_dense_dbg3.log`](experiments/server/vllm_mtp2_qsa_dense_dbg3.log) | 64.1 KB |
| [`experiments/server/vllm_mtp2_qsa_dense_dbg4.log`](experiments/server/vllm_mtp2_qsa_dense_dbg4.log) | 61.2 KB |
| [`experiments/server/vllm_mtp2_qsa_dense_lbnhc.log`](experiments/server/vllm_mtp2_qsa_dense_lbnhc.log) | 78.0 KB |
| [`experiments/server/vllm_mtp2_qsafast_fusedqknorm_plenorm.log`](experiments/server/vllm_mtp2_qsafast_fusedqknorm_plenorm.log) | 82.8 KB |
| [`experiments/server/vllm_mtp2_qsafast_moe_gemv_w13.log`](experiments/server/vllm_mtp2_qsafast_moe_gemv_w13.log) | 72.4 KB |
| [`experiments/server/vllm_mtp2_qsafast_plenorm.log`](experiments/server/vllm_mtp2_qsafast_plenorm.log) | 69.8 KB |
| [`experiments/server/vllm_mtp2_qsafast_plenorm_ep4.log`](experiments/server/vllm_mtp2_qsafast_plenorm_ep4.log) | 71.0 KB |
| [`experiments/server/vllm_phase2_step4_hcqsa.log`](experiments/server/vllm_phase2_step4_hcqsa.log) | 63.1 KB |
| [`experiments/server/vllm_phase2_step4a_hc.log`](experiments/server/vllm_phase2_step4a_hc.log) | 87.8 KB |
| [`experiments/server/vllm_w4a16_dp2tp2_native.log`](experiments/server/vllm_w4a16_dp2tp2_native.log) | 112.3 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e0.log`](experiments/server/vllm_w4a16_tp1_pinned_e0.log) | 50.4 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e0_3graphs.log`](experiments/server/vllm_w4a16_tp1_pinned_e0_3graphs.log) | 49.8 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e0_kv58.log`](experiments/server/vllm_w4a16_tp1_pinned_e0_kv58.log) | 57.5 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e1.log`](experiments/server/vllm_w4a16_tp1_pinned_e1.log) | 46.5 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e1_kv58.log`](experiments/server/vllm_w4a16_tp1_pinned_e1_kv58.log) | 42.5 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e2.log`](experiments/server/vllm_w4a16_tp1_pinned_e2.log) | 47.2 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e2_kv58.log`](experiments/server/vllm_w4a16_tp1_pinned_e2_kv58.log) | 43.0 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e3.log`](experiments/server/vllm_w4a16_tp1_pinned_e3.log) | 47.6 KB |
| [`experiments/server/vllm_w4a16_tp1_pinned_e3_kv58.log`](experiments/server/vllm_w4a16_tp1_pinned_e3_kv58.log) | 42.7 KB |
| [`experiments/server/vllm_w4a16_tp2_e0.log`](experiments/server/vllm_w4a16_tp2_e0.log) | 55.9 KB |
| [`experiments/server/vllm_w4a16_tp2_e0_sync.log`](experiments/server/vllm_w4a16_tp2_e0_sync.log) | 53.3 KB |
| [`experiments/server/vllm_w4a16_tp2_e1.log`](experiments/server/vllm_w4a16_tp2_e1.log) | 54.2 KB |
| [`experiments/server/vllm_w4a16_tp2_e1_sync.log`](experiments/server/vllm_w4a16_tp2_e1_sync.log) | 53.2 KB |

## Phase-2 Kernel Progression (60 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/phase2_profile_step12_server.log`](experiments/bench/phase2_profile_step12_server.log) | 88.3 KB |
| [`experiments/bench/phase2_profile_step12_throughput.log`](experiments/bench/phase2_profile_step12_throughput.log) | 2.7 KB |
| [`experiments/bench/phase2_profile_throughput16.log`](experiments/bench/phase2_profile_throughput16.log) | 2.7 KB |
| [`experiments/bench/phase2_step10a_server.log`](experiments/bench/phase2_step10a_server.log) | 101.3 KB |
| [`experiments/bench/phase2_step10a_smoke.log`](experiments/bench/phase2_step10a_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step10b_server.log`](experiments/bench/phase2_step10b_server.log) | 96.1 KB |
| [`experiments/bench/phase2_step10b_smoke.log`](experiments/bench/phase2_step10b_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step10b_throughput.log`](experiments/bench/phase2_step10b_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step11_server.log`](experiments/bench/phase2_step11_server.log) | 97.7 KB |
| [`experiments/bench/phase2_step11_smoke.log`](experiments/bench/phase2_step11_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step11_throughput.log`](experiments/bench/phase2_step11_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step12_server.log`](experiments/bench/phase2_step12_server.log) | 99.0 KB |
| [`experiments/bench/phase2_step12_smoke.log`](experiments/bench/phase2_step12_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step12_throughput.log`](experiments/bench/phase2_step12_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step13_server.log`](experiments/bench/phase2_step13_server.log) | 1856.0 KB |
| [`experiments/bench/phase2_step13_smoke.log`](experiments/bench/phase2_step13_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step13_throughput.log`](experiments/bench/phase2_step13_throughput.log) | 3.6 KB |
| [`experiments/bench/phase2_step14_server.log`](experiments/bench/phase2_step14_server.log) | 108.4 KB |
| [`experiments/bench/phase2_step14_smoke.log`](experiments/bench/phase2_step14_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step14_throughput.log`](experiments/bench/phase2_step14_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step14_throughput_node1.log`](experiments/bench/phase2_step14_throughput_node1.log) | 3.1 KB |
| [`experiments/bench/phase2_step15_server.log`](experiments/bench/phase2_step15_server.log) | 90.9 KB |
| [`experiments/bench/phase2_step1_smoke.log`](experiments/bench/phase2_step1_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step1_throughput.log`](experiments/bench/phase2_step1_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step2_smoke.log`](experiments/bench/phase2_step2_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step2_throughput.log`](experiments/bench/phase2_step2_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step2b_smoke.log`](experiments/bench/phase2_step2b_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step2b_throughput.log`](experiments/bench/phase2_step2b_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step3_smoke.log`](experiments/bench/phase2_step3_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step3_throughput.log`](experiments/bench/phase2_step3_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step5_smoke.log`](experiments/bench/phase2_step5_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step5_throughput.log`](experiments/bench/phase2_step5_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step5b_smoke.log`](experiments/bench/phase2_step5b_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step5b_throughput.log`](experiments/bench/phase2_step5b_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step6a_smoke.log`](experiments/bench/phase2_step6a_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step6a_throughput.log`](experiments/bench/phase2_step6a_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step6b_eos_smoke.log`](experiments/bench/phase2_step6b_eos_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step6b_eos_throughput.log`](experiments/bench/phase2_step6b_eos_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step6b_smoke.log`](experiments/bench/phase2_step6b_smoke.log) | 3.4 KB |
| [`experiments/bench/phase2_step7_topk3_smoke.log`](experiments/bench/phase2_step7_topk3_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step7_topk3_throughput.log`](experiments/bench/phase2_step7_topk3_throughput.log) | 3.1 KB |
| [`experiments/bench/phase2_step8_smoke.log`](experiments/bench/phase2_step8_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step8_throughput.log`](experiments/bench/phase2_step8_throughput.log) | 0.2 KB |
| [`experiments/bench/phase2_step9_server.log`](experiments/bench/phase2_step9_server.log) | 88.5 KB |
| [`experiments/bench/phase2_step9_smoke.log`](experiments/bench/phase2_step9_smoke.log) | 1.0 KB |
| [`experiments/bench/phase2_step9_throughput.log`](experiments/bench/phase2_step9_throughput.log) | 3.1 KB |
| [`experiments/bench/pre_phase2_ref_output.json`](experiments/bench/pre_phase2_ref_output.json) | 1.0 KB |
| [`experiments/server/vllm_phase2_profile.log`](experiments/server/vllm_phase2_profile.log) | 90.9 KB |
| [`experiments/server/vllm_phase2_step1_fastmoe.log`](experiments/server/vllm_phase2_step1_fastmoe.log) | 87.4 KB |
| [`experiments/server/vllm_phase2_step2_dbg.log`](experiments/server/vllm_phase2_step2_dbg.log) | 77.2 KB |
| [`experiments/server/vllm_phase2_step2_dbg2.log`](experiments/server/vllm_phase2_step2_dbg2.log) | 91.6 KB |
| [`experiments/server/vllm_phase2_step2_fastmoe_qsakv.log`](experiments/server/vllm_phase2_step2_fastmoe_qsakv.log) | 87.6 KB |
| [`experiments/server/vllm_phase2_step3_gdn.log`](experiments/server/vllm_phase2_step3_gdn.log) | 87.6 KB |
| [`experiments/server/vllm_phase2_step5_gdnbf16.log`](experiments/server/vllm_phase2_step5_gdnbf16.log) | 89.4 KB |
| [`experiments/server/vllm_phase2_step5b_dbg.log`](experiments/server/vllm_phase2_step5b_dbg.log) | 79.7 KB |
| [`experiments/server/vllm_phase2_step5b_gdnbf16vec.log`](experiments/server/vllm_phase2_step5b_gdnbf16vec.log) | 90.2 KB |
| [`experiments/server/vllm_phase2_step6a_host.log`](experiments/server/vllm_phase2_step6a_host.log) | 88.5 KB |
| [`experiments/server/vllm_phase2_step6b_draft.log`](experiments/server/vllm_phase2_step6b_draft.log) | 98.7 KB |
| [`experiments/server/vllm_phase2_step6b_eos.log`](experiments/server/vllm_phase2_step6b_eos.log) | 89.6 KB |
| [`experiments/server/vllm_phase2_step7_topk3.log`](experiments/server/vllm_phase2_step7_topk3.log) | 90.1 KB |

## Long-Context, WMMA & Final Runs (46 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/final2_smoke.log`](experiments/bench/final2_smoke.log) | 1.0 KB |
| [`experiments/bench/final2_throughput.log`](experiments/bench/final2_throughput.log) | 3.1 KB |
| [`experiments/bench/final2_ttft.log`](experiments/bench/final2_ttft.log) | 3.3 KB |
| [`experiments/bench/final2_vllm_bench_serve.log`](experiments/bench/final2_vllm_bench_serve.log) | 7.7 KB |
| [`experiments/bench/final_champion_outer.log`](experiments/bench/final_champion_outer.log) | 0.0 KB |
| [`experiments/bench/final_champion_server.log`](experiments/bench/final_champion_server.log) | 97.9 KB |
| [`experiments/bench/final_clean_smoke.log`](experiments/bench/final_clean_smoke.log) | 1.0 KB |
| [`experiments/bench/final_clean_throughput.log`](experiments/bench/final_clean_throughput.log) | 3.1 KB |
| [`experiments/bench/final_clean_ttft.log`](experiments/bench/final_clean_ttft.log) | 3.3 KB |
| [`experiments/bench/final_scheme1_outer.log`](experiments/bench/final_scheme1_outer.log) | 0.0 KB |
| [`experiments/bench/final_scheme1_server.log`](experiments/bench/final_scheme1_server.log) | 111.8 KB |
| [`experiments/bench/final_scheme1b_outer.log`](experiments/bench/final_scheme1b_outer.log) | 0.0 KB |
| [`experiments/bench/final_scheme1b_server.log`](experiments/bench/final_scheme1b_server.log) | 164.3 KB |
| [`experiments/bench/final_smoke.log`](experiments/bench/final_smoke.log) | 1.0 KB |
| [`experiments/bench/final_throughput.log`](experiments/bench/final_throughput.log) | 3.1 KB |
| [`experiments/bench/final_ttft.log`](experiments/bench/final_ttft.log) | 3.3 KB |
| [`experiments/bench/phase3_ab_bf16kv2_server.log`](experiments/bench/phase3_ab_bf16kv2_server.log) | 104.6 KB |
| [`experiments/bench/phase3_ab_bf16kv2_throughput.log`](experiments/bench/phase3_ab_bf16kv2_throughput.log) | 3.1 KB |
| [`experiments/bench/phase3_ab_bf16kv_server.log`](experiments/bench/phase3_ab_bf16kv_server.log) | 101.7 KB |
| [`experiments/bench/phase3_ab_bf16kv_throughput.log`](experiments/bench/phase3_ab_bf16kv_throughput.log) | 3.1 KB |
| [`experiments/bench/phase3_ab_nopin_server.log`](experiments/bench/phase3_ab_nopin_server.log) | 101.6 KB |
| [`experiments/bench/phase3_ab_nopin_throughput.log`](experiments/bench/phase3_ab_nopin_throughput.log) | 3.1 KB |
| [`experiments/bench/phase3_ab_nopin_yfixed_throughput.log`](experiments/bench/phase3_ab_nopin_yfixed_throughput.log) | 3.1 KB |
| [`experiments/bench/phase3_cand_legacy_throughput.log`](experiments/bench/phase3_cand_legacy_throughput.log) | 3.1 KB |
| [`experiments/bench/phase3_cand_long1k.log`](experiments/bench/phase3_cand_long1k.log) | 4.5 KB |
| [`experiments/bench/phase3_cand_server.log`](experiments/bench/phase3_cand_server.log) | 119.1 KB |
| [`experiments/bench/phase3_cand_smoke.log`](experiments/bench/phase3_cand_smoke.log) | 1.0 KB |
| [`experiments/bench/phase3_diag_server.log`](experiments/bench/phase3_diag_server.log) | 129.4 KB |
| [`experiments/bench/phase5_k2_outer.log`](experiments/bench/phase5_k2_outer.log) | 0.0 KB |
| [`experiments/bench/phase5_k2_server.log`](experiments/bench/phase5_k2_server.log) | 123.9 KB |
| [`experiments/bench/phase6_k2_base_outer.log`](experiments/bench/phase6_k2_base_outer.log) | 0.0 KB |
| [`experiments/bench/phase6_k2_base_server.log`](experiments/bench/phase6_k2_base_server.log) | 126.8 KB |
| [`experiments/bench/phase6_k2_clean_outer.log`](experiments/bench/phase6_k2_clean_outer.log) | 0.0 KB |
| [`experiments/bench/phase6_k2_clean_server.log`](experiments/bench/phase6_k2_clean_server.log) | 81.3 KB |
| [`experiments/bench/phase6_k2_diag_outer.log`](experiments/bench/phase6_k2_diag_outer.log) | 0.0 KB |
| [`experiments/bench/phase6_k2_diag_server.log`](experiments/bench/phase6_k2_diag_server.log) | 110.0 KB |
| [`experiments/bench/phase6_k2_outer.log`](experiments/bench/phase6_k2_outer.log) | 0.0 KB |
| [`experiments/bench/phase6_k2_server.log`](experiments/bench/phase6_k2_server.log) | 97.1 KB |
| [`experiments/bench/final_champion/throughput_scheme1.json`](experiments/bench/final_champion/throughput_scheme1.json) | 34.4 KB |
| [`experiments/bench/final_champion/throughput_scheme1.log`](experiments/bench/final_champion/throughput_scheme1.log) | 3.6 KB |
| [`experiments/bench/final_champion/throughput_scheme1b.json`](experiments/bench/final_champion/throughput_scheme1b.json) | 34.4 KB |
| [`experiments/bench/final_champion/throughput_scheme1b.log`](experiments/bench/final_champion/throughput_scheme1b.log) | 3.6 KB |
| [`experiments/server/vllm_final_prod.log`](experiments/server/vllm_final_prod.log) | 75.2 KB |
| [`experiments/server/vllm_final_prod_localargmax.log`](experiments/server/vllm_final_prod_localargmax.log) | 58.9 KB |
| [`experiments/server/vllm_final_prod_localargmax_u78.log`](experiments/server/vllm_final_prod_localargmax_u78.log) | 76.0 KB |
| [`experiments/server/vllm_final_restored_champion.log`](experiments/server/vllm_final_restored_champion.log) | 71.7 KB |

## Other (25 files)

| File | Size |
| --- | ---: |
| [`experiments/bench/eval_selftest_after_long_patch.log`](experiments/bench/eval_selftest_after_long_patch.log) | 8.9 KB |
| [`experiments/bench/eval_selftest_staged.log`](experiments/bench/eval_selftest_staged.log) | 33.4 KB |
| [`experiments/bench/prof_llc_throughput16.log`](experiments/bench/prof_llc_throughput16.log) | 3.1 KB |
| [`experiments/bench/prof_nomp22_throughput16.log`](experiments/bench/prof_nomp22_throughput16.log) | 3.1 KB |
| [`experiments/bench/prof_shared0_throughput16.log`](experiments/bench/prof_shared0_throughput16.log) | 3.1 KB |
| [`experiments/bench/restored_champion_smoke.log`](experiments/bench/restored_champion_smoke.log) | 1.0 KB |
| [`experiments/bench/restored_champion_throughput.log`](experiments/bench/restored_champion_throughput.log) | 3.1 KB |
| [`experiments/bench/self_test.log`](experiments/bench/self_test.log) | 8.0 KB |
| [`experiments/bench/final_champion/smoke.log`](experiments/bench/final_champion/smoke.log) | 1.0 KB |
| [`experiments/bench/final_champion/throughput_1000in_1000out.json`](experiments/bench/final_champion/throughput_1000in_1000out.json) | 34.4 KB |
| [`experiments/bench/final_champion/throughput_1000in_1000out.log`](experiments/bench/final_champion/throughput_1000in_1000out.log) | 3.6 KB |
| [`experiments/bench/final_champion/ttft_1k_32k.json`](experiments/bench/final_champion/ttft_1k_32k.json) | 2.4 KB |
| [`experiments/bench/final_champion/ttft_1k_32k.log`](experiments/bench/final_champion/ttft_1k_32k.log) | 4.0 KB |
| [`experiments/bench/logs/self_test_summary.json`](experiments/bench/logs/self_test_summary.json) | 189.7 KB |
| [`experiments/bench/logs/throughput-long_summary.json`](experiments/bench/logs/throughput-long_summary.json) | 42.3 KB |
| [`experiments/bench/phase5_k2/legacy_throughput.log`](experiments/bench/phase5_k2/legacy_throughput.log) | 3.1 KB |
| [`experiments/bench/phase5_k2/smoke.log`](experiments/bench/phase5_k2/smoke.log) | 1.0 KB |
| [`experiments/bench/phase5_k2/throughput_long_1k.json`](experiments/bench/phase5_k2/throughput_long_1k.json) | 42.2 KB |
| [`experiments/bench/phase5_k2/throughput_long_1k.log`](experiments/bench/phase5_k2/throughput_long_1k.log) | 4.5 KB |
| [`experiments/server/test_pinned38.log`](experiments/server/test_pinned38.log) | 0.2 KB |
| [`experiments/server/test_pinned_gpu_account.log`](experiments/server/test_pinned_gpu_account.log) | 0.1 KB |
| [`experiments/server/vllm_bf16_nomp22_k2.log`](experiments/server/vllm_bf16_nomp22_k2.log) | 55.5 KB |
| [`experiments/server/vllm_prof_llc.log`](experiments/server/vllm_prof_llc.log) | 59.5 KB |
| [`experiments/server/vllm_prof_nomp22.log`](experiments/server/vllm_prof_nomp22.log) | 59.2 KB |
| [`experiments/server/vllm_prof_sharedstream0.log`](experiments/server/vllm_prof_sharedstream0.log) | 57.4 KB |
