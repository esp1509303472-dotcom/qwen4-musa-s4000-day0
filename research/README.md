# Kernel Evolution & Exploration Archive

This directory preserves the iterative `.mu`/`.cu` kernel variants, compiler probes, tuning sweeps, and rejected experiments from taking `Qwen4-35B-A3B` from **`381.14 tok/s`** to **`1,080.07 tok/s`** on 4× Moore Threads MTT S4000 (`mp_22`).

For the clean, active production runtime plugin and compiled kernels, use [`src/qwen4_musa/`](../src/qwen4_musa/) and [`build.sh`](../build.sh).

| Subdirectory | Contents |
| --- | --- |
| [`kernel_evolution/moe_wmma_simd/`](kernel_evolution/moe_wmma_simd/) | Early WMMA/SIMD MoE prototypes & clock/lane/pack probes |
| [`kernel_evolution/moe_probes/`](kernel_evolution/moe_probes/) | `BM=8` FP16-partial variant (`qwen4_fast_moe_bm8.mu`), `async_loop_test.mu`, `sweep_smem.mu`, `simdbench.mu` |
| [`kernel_evolution/moe_lanereg/`](kernel_evolution/moe_lanereg/) | Lane-register MoE layout experiments |
| [`kernel_evolution/moe_sort/`](kernel_evolution/moe_sort/) | Route sorting & small-M fusion variants |
| [`kernel_evolution/gdn_legacy/`](kernel_evolution/gdn_legacy/) | FP32-state (`pre_bf16`) and scalar BF16 GDN kernels before 128-bit `uint4` vectorization |
| [`kernel_evolution/hc_initial_tuning/`](kernel_evolution/hc_initial_tuning/) | Initial HyperConnection split-K, pipelining, bandwidth & compute probes |
| [`kernel_evolution/hc_lanepacked_v1/`](kernel_evolution/hc_lanepacked_v1/) | First lane-packed WMMA HC kernels + warp/subwarp/group probes |
| [`kernel_evolution/hc_retile_tuning/`](kernel_evolution/hc_retile_tuning/) | Retiled `32×32` / `48×48` / `64×96` sweeps, `up_gate_fused.mu`, `smem_test.mu` |
| [`kernel_evolution/qsa_short_kv/`](kernel_evolution/qsa_short_kv/) | Earlier short-context shared-KV QSA prototypes |
| [`kernel_evolution/qsa_indexer_v1/`](kernel_evolution/qsa_indexer_v1/) | First Triton GPU-dynamic QSA indexer (before WMMA scoring) |
| [`kernel_evolution/qsa_topk_dev/`](kernel_evolution/qsa_topk_dev/) | Fast Top-K block selection development kernels & benchmarks |
| [`kernel_evolution/qsa_fp8_kv_dev/`](kernel_evolution/qsa_fp8_kv_dev/) | OCP `e4m3fn` KV codec experiments, native FP8 checks & capacity calculator |
| [`kernel_evolution/qsa_tp_shard_dev/`](kernel_evolution/qsa_tp_shard_dev/) | TP-sharded indexer experiments (`page=144`) |
| [`kernel_evolution/custom_allreduce/`](kernel_evolution/custom_allreduce/) | Custom all-reduce prototypes (measured slower than MCCL LL Tree: `0.262` vs `0.210 ms/op`) |
| [`kernel_evolution/mtp_draft_v1/`](kernel_evolution/mtp_draft_v1/) | Early MTP draft acceleration & metadata scripts |
| [`kernel_evolution/sys_async_mccl/`](kernel_evolution/sys_async_mccl/) | MCCL channel/threshold/LL-tree/graph-register sweep JSONs (`mccl_*.json`) |
| [`kernel_evolution/gdn_conv_dev/`](kernel_evolution/gdn_conv_dev/) | GDN conv fusion variants |
| [`kernel_evolution/gdn_normfuse_dev/`](kernel_evolution/gdn_normfuse_dev/) | GDN norm fusion variants |
| [`kernel_evolution/draft_lmhead_dev/`](kernel_evolution/draft_lmhead_dev/) | Draft LM-head experiments |
| [`kernel_evolution/k3_config_dev/`](kernel_evolution/k3_config_dev/) | `MTP k=3` config sweep scripts |
| [`kernel_evolution/cpu_reference/`](kernel_evolution/cpu_reference/) | Standalone CPU reference checks for Qwen4 gate, MoE & PLE internals |
