# Qwen4-35B-A3B（4× MTT S4000）最终实测评测报告

所有正式数据均来自真实 4× MTT S4000 线上容器运行日志，原始日志已完整归档于 [`benchmarks/logs/`](../benchmarks/logs/)，JSON 汇总位于 [`benchmarks/results/`](../benchmarks/results/)。

## 1. 定版配置元数据

- **硬件**：`4 × Moore Threads MTT S4000`（`49,152 MiB`/卡，`mp_22`，PCIe Gen5 x16，`NUMA node0`），双路 `Intel Xeon Gold 6430`（物理核 `0–29` 隔离绑核，排除超线程 `64–95`）。
- **软件栈**：MUSA Toolkit / Driver `5.2.0`、`mcc 5.2.0`、`vLLM 0.32.1.dev77+g56e3396cea`、`torch_musa`。
- **模型与核心参数**：`Qwen4-35B-A3B-W4A16`（group-64），`--tensor-parallel-size 4 --dtype bfloat16 --max-model-len 40960 --max-num-seqs 64 --max-num-batched-tokens 4096 --block-size 32 --gpu-memory-utilization 0.88 --kv-cache-dtype auto`（BF16 KV 容量约 `1,911,296–1,969,664` tokens，混合块 `288`，压缩页 `72`）。
- **投机与图捕获**：`MTP k=2`，`FULL_DECODE_ONLY`，捕获尺寸 `[3, 64, 192]`，`QWEN4_MUSA_GRAPH_SYNC_MODE=target_only`，`MCCL_GRAPH_REGISTER=1`，`MUSA_ENABLE_LLC_OPT=1`。

## 2. 功能与确定性门禁（`smoke`）

日志文件：[`benchmarks/logs/final_smoke.log`](../benchmarks/logs/final_smoke.log)

| 检查项 | 实测结果 | 结论 |
| --- | --- | :---: |
| `/v1/models` 模型暴露 | HTTP 200，`models=['Qwen4-35B-A3B']` | **PASS** |
| `temperature=0` 双次确定性 | `run1='4'`, `run2='4'`（`completion_tokens=2`, `finish_reason=stop`） | **PASS** |
| 长文本连贯性 | `2048` completion tokens / `9,610` 字符，官方校验 `ok`（触达默认上限 `finish_reason=length`） | **PASS** |
| **综合门禁** | **`SMOKE RESULT: PASS`** | **PASS** |

## 3. 首字延迟（`TTFT`：严格 `1K` 与 `32K` 对齐）

日志文件：[`benchmarks/logs/final_ttft_1k_32k.log`](../benchmarks/logs/final_ttft_1k_32k.log)

| 输入长度 | 预热 / 正式轮数 | 逐轮实测（ms） | `min` | `mean` | **`p50`** | `p95` | `max` | 误差 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1K` (`1024`) | 1 / 5 | `572.82, 569.27, 534.03, 574.31, 574.00` | `534.03` | `564.89` | **`572.82`** | `574.25` | `574.31` | `0` |
| `32K` (`32768`) | 1 / 3 | `18957.09, 18939.35, 18940.71` | `18939.35` | `18945.72` | **`18,940.71`** | `18955.46` | `18957.09` | `0` |

## 4. 64 并发吞吐（严格 `1000 in / 1000 out`）

日志文件：[`benchmarks/logs/final_throughput_1000in_1000out.log`](../benchmarks/logs/final_throughput_1000in_1000out.log)

- 成功 / 失败：**`64 / 0`**（总计 `64,000` completion tokens，`token counting source: {'usage': 64}`；未将 `7,540` 个 SSE chunks 冒充 token 数）
- 输入对齐：`min=999, max=1000`，`64/64` 唯一随机前缀
- 端到端总吞吐：**`826.44 tok/s`**（总耗时 `77.4409 s`）
- 纯解码 / 稳态窗口聚合解码吞吐：**`1,067.38 tok/s`**（64 流同时在线窗口 `42.5321 s`，约 `45,397.8` tokens；距原内部 1,200 目标差 `132.62 tok/s` / `11.1%`）
- 单流 `TPOT`：**`p50 = 59.933 ms`**，`mean = 60.545 ms`，`p95 = 70.745 ms`，`min = 48.269 ms`，`max = 72.947 ms`
- 并发发车单流 `TTFT`：`p50 = 12,843.95 ms`，`mean = 13,195.67 ms`，`p95 = 22,504.46 ms`

## 5. `mthreads-gmi` 四卡监控（78 次采样）

| GPU | 峰值显存 | 平均利用率 | 峰值利用率 | 平均功耗 | 峰值功耗 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU 0 | `44,345 / 49,152 MiB` (`90.2%`) | `90.9%` | `99.0%` | `371.0 W` | `470.7 W` |
| GPU 1 | `44,333 / 49,152 MiB` (`90.2%`) | `91.0%` | `99.0%` | `367.4 W` | `461.9 W` |
| GPU 2 | `45,891 / 49,152 MiB` (`93.4%`) | `90.8%` | `99.0%` | `372.6 W` | `467.7 W` |
| GPU 3 | `45,953 / 49,152 MiB` (`93.5%`) | `90.9%` | `99.0%` | `367.4 W` | `458.7 W` |

## 6. 已知边界与生产建议

- 在连续执行 `smoke` + `32K TTFT` 后立即重跑 `64 并发 1K/1K` 时，曾于 GPU3 的 PLE gate 处触发一次 `62 MiB` OOM（重启同配置后 64/64 通过）；长期线上部署建议将 `GPU_MEM_UTIL` 调整为 `0.86`。
- 若需要更长池容量或短上下文峰值（`1,080.07 tok/s`），可切换至文档所述的 FP8 KV 模式（`KV_DTYPE=fp8 MAX_MODEL_LEN=69632 GPU_MEM_UTIL=0.935 QWEN4_QSA_KV8BIT=1`）。
