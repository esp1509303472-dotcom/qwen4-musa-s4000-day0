# Benchmark Leaderboard & Ablation Timeline

Platform: **4× Moore Threads MTT S4000 (48 GiB GDDR6, `mp_22`, PCIe Gen5 x16, NUMA node0)** · MUSA 5.2.0 (`mcc 5.2.0`) · `vLLM 0.32.1.dev77+g56e3396cea`.

All throughput numbers use `eval/eval_qwen4.py` with `concurrency=64`, `temperature=0`, `ignore_eos=True`, and exact `usage.completion_tokens` (never SSE chunk counts).

| Step | Key Change | `smoke` | Steady Decode (`tok/s`) | E2E (`tok/s`) | `TPOT p50` (ms) | Workload | Reference Log |
| --- | --- | :---: | ---: | ---: | ---: | --- | --- |
| Stage 0 | `TP=4` BF16 Eager baseline (no plugin opts) | PASS | **381.14** | 345.23 | 168.06 | `256–512 in / 512 out` | [`logs/baseline_eager_throughput.log`](logs/baseline_eager_throughput.log) |
| Stage 1 | BF16 + `MTP k=2` FULL graph `[3,64,192]` + local argmax + `LLC_OPT=1` | PASS | **686.74** *(peak 692.86)* | 585.85 | 93.32 | `256–512 in / 512 out` | — |
| Step 2-1 | `W4A16` (group-64) + FP32 scale bridge + native `mcc` `BM=8` Fast MoE | PASS | **718.98** | 612.40 | 89.07 | `256–512 in / 512 out` | — |
| Step 2-2b | QSA Shared-KV short-context fused path | PASS | **827.19** | 688.15 | 76.90 | `256–512 in / 512 out` | — |
| Step 2-3 | AOT `mcc` fused GDN decode (FP32 state) | PASS | **870.50** | 715.02 | 74.23 | `256–512 in / 512 out` | — |
| Step 2-4a | First WMMA HyperConnection fusion kernel | PASS | **894.40** | 731.48 | 71.98 | `256–512 in / 512 out` | — |
| Step 2-6a | Rust fast tokenizer + `--stream-interval 8` + local draft `fc` | PASS | **896.32** | 738.90 | 71.44 | `256–512 in / 512 out` | — |
| Step 2-10b | Draft W4A16 MoE + merged `[528,2048]` gate/shared-expert + 1D local argmax | PASS | **936.77** | 764.12 | 68.65 | `256–512 in / 512 out` | — |
| Step 2-11 | `QWEN4_MUSA_GRAPH_SYNC_MODE=target_only` selective graph sync | PASS | **994.87** | 802.35 | 64.27 | `256–512 in / 512 out` | — |
| Step 2-12 | 128-bit `uint4` BF16-state GDN kernel + MoE epilogue tuning | PASS | **1,015.23** | 815.60 | 62.76 | `256–512 in / 512 out` | — |
| Step 2-14 | `NUMA node0` physical-core pinning + per-PID `TMPDIR` + `MCCL_GRAPH_REGISTER=1` | PASS | **1,023.76** | 821.94 | 62.36 | `256–512 in / 512 out` | — |
| Cross-2048 v1 | `69,632` ctx + FP8 KV + Triton dynamic indexer (removed `~350 tok/s` eager cliff) | PASS | **886.88** | 721.40 | 68.37 | `1024 in / 1536 out` | — |
| Cross-2048 KV A/B | Fixed HC preload path; FP8 KV vs BF16 KV (`PLE_PINNED=0`) | PASS | `978.46` / **1,015.78** | 811.20 | 63.15 | `256–512 in / 512 out` | — |
| WMMA Stack (FP8) | Native WMMA+LUT QSA + WMMA indexer + retiled HC + router fusion + FP8 epilogue | PASS | **1,080.07** | **846.64** | **59.11** | `257–507 in / 512 out` | [`logs/phase5_fp8_512out.log`](logs/phase5_fp8_512out.log) |
| WMMA Stack (FP8) | Same stack crossing 2048 boundary | PASS | **1,061.43** | **843.82** | **60.46** | `1024 in / 1536 out` | [`logs/phase5_fp8_1024in_1536out.log`](logs/phase5_fp8_1024in_1536out.log) |
| Scheme 1a (BF16) | `40K`, BF16 KV, batch `4096` (compressed `page=72` missed indexer guard) | — | **952.51** | — | 68.23 | `1000 in / 1000 out` | — |
| **Final Default (BF16)** | Same as Scheme 1a + `page=72` specialization + barrier-class alignment + fused draft prenorm | **PASS** | **1,067.38** | **826.44** | **59.93** | **`1000 in / 1000 out`** | [`logs/final_throughput_1000in_1000out.log`](logs/final_throughput_1000in_1000out.log) |

## TTFT Progression (Exact Token Alignment, `max_abs_diff = 0`)

| Configuration | `1K` (`1024` tokens) `p50` | `32K` (`32768` tokens) `p50` | Reference Log |
| --- | ---: | ---: | --- |
| Early BF16 `MTP k=2` graph (`util=0.78`) | `583.90 ms` | `27,037.46 ms` | — |
| **Final Default W4A16 BF16 KV (`batch=4096`)** | **`572.82 ms`** *(min 534.03 / max 574.31)* | **`18,940.71 ms`** *(1.43× faster)* | [`logs/final_ttft_1k_32k.log`](logs/final_ttft_1k_32k.log) |

## Hardware Telemetry During Final `1000 in / 1000 out` Run (`mthreads-gmi`, 78 samples)

| GPU | Peak Memory | Mean Util | Peak Util | Mean Power | Peak Power |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU 0 | `44,345 / 49,152 MiB` (`90.2%`) | `90.9%` | `99.0%` | `371.0 W` | `470.7 W` |
| GPU 1 | `44,333 / 49,152 MiB` (`90.2%`) | `91.0%` | `99.0%` | `367.4 W` | `461.9 W` |
| GPU 2 | `45,891 / 49,152 MiB` (`93.4%`) | `90.8%` | `99.0%` | `372.6 W` | `467.7 W` |
| GPU 3 | `45,953 / 49,152 MiB` (`93.5%`) | `90.9%` | `99.0%` | `367.4 W` | `458.7 W` |

## Single-Step Decode Estimate (`M=192`, `MTP k=2`, `MAL ≈ 2.1–2.2`, `~128 ms/step`)

- **40× W4A16 MoE**: `~40 ms` (routed experts `~32 ms`)
- **~85× MCCL PCIe AllReduce**: `~18 ms` (`~0.21 ms` each, `MCCL_GRAPH_REGISTER=1`)
- **30× GDN**: `~12 ms`
- **81× HyperConnection**: `~11 ms`
- **10× QSA (short ctx)**: `~8.5 ms`
- **MTP Draft / verify / metadata**: `~8 ms`
- **Norms / residual / runtime overhead**: `~22–30 ms`
