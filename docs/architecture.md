# Qwen4-35B-A3B 在 4× 摩尔线程 MTT S4000 上的推理部署与深度性能优化技术报告

## 1. 执行摘要

- **部署目标**：在受限容器环境（`PID 1 = sleep infinity`，`/sys/fs/cgroup/pids.max = 2048`）下，基于 **4 张摩尔线程 MTT S4000（48 GiB GDDR6，`mp_22` / 曲院 2 架构）** 部署 `Qwen4-35B-A3B` 混合架构大模型，通过 `0.0.0.0:8000` 提供标准 OpenAI 兼容流式推理 API。
- **核心性能口径**：
  1. **功能与确定性校验（`smoke`）**：`/v1/models` 暴露 `Qwen4-35B-A3B`；`temperature=0` 两次输出完全一致（`'4' == '4'`）；长文本生成（`2048` completion tokens / `9,610` 字符）语义连贯、无乱码复读。
  2. **首字生成延迟（`TTFT`）**：在精确对齐的 `1K`（`1024`）与 `32K`（`32768`）输入长度下测量分位数，`max_abs_diff = 0`。
  3. **64 并发聚合解码吞吐（`throughput`）**：64 路并发（`temperature=0`、`ignore_eos=True`、以 `usage.completion_tokens` 精确计词）。在严格 **`1000 in / 1000 out`** 定版口径下稳态窗口聚合纯解码吞吐达 **`1,067.38 tok/s`**（`E2E = 826.44 tok/s`，`TPOT p50 = 59.933 ms`，`64/64` 零失败）；FP8 KV 短序列口径（`512 out`）达 **`1,080.07 tok/s`**。
- **整体提速**：相较初始 `TP=4` BF16 Eager 基线 **`381.14 tok/s`**，稳态解码提速 **`2.80× – 2.83×`**，同时 `32K` 首字延迟从 **`27,037.46 ms`** 压降至 **`18,940.71 ms`**（提速 **`1.43×`**），`1K TTFT p50` 为 **`572.82 ms`**。

---

## 2. 硬件拓扑与 `mp_22` 编译器底层规律

| 维度 | 实测规格与约束 | 架构决策 |
| --- | --- | --- |
| GPU 型号与数量 | `4 × MTT S4000`（单卡 `49,152 MiB`，可用 `~47.90 GiB`） | 单机 `~191.6 GiB`；采用 `W4A16 (group-64)` 量化释放算力与 KV 空间 |
| 微架构与 Warp | `mp_22`（`__MUSA_ARCH__ == 220`），**`128 threads / warp`**，`num_warps <= 8`，SMEM `73,728 B` | 所有原生 `mcc` 核均按 128 线程 Warp 与 `72 KiB` SMEM 重新分块 |
| 算力结构 | BF16 WMMA `16×16×16` `~100 TFLOPS/卡`；FP32 SIMT `~25 TFLOPS/卡`；无原生 `__hfma2` | 将 MoE、QSA、Indexer 打分与 HC 投影全部推入 WMMA 管线 |
| 互联与 NUMA | 纯 **PCIe Gen5 x16**（无 MTLink），4 卡同在 **`NUMA node0`（物理核 `0–31`，超线程 `64–95`）** | `scripts/numa_pin.py` 锁定独立物理核 `0–29`；MCCL 启用 `MCCL_GRAPH_REGISTER=1` |
| 容器线程配额 | `pids.max = 2048`（只读） | MCCL 每 Worker 常驻 `203–261` 线程；锁死 `OMP/MKL/OPENBLAS/RAYON_NUM_THREADS=1` |

### 三个关键底层发现

1. **`store_matrix_sync` 通用地址空间分支**：`mcc 5.2.0` 生成的 LLVM IR 含 `@llvm.musa.is.global.addrspace` 动态判断，单次约 `~1,350` 周期（占窄矩阵 HC 核耗时的 `56%`）。改用 Lane-Packed SMEM + `uint4` 128-bit 载入 + 寄存器直写，保持 `max_abs = 0.0` 逐比特一致。
2. **MUSA Graph 屏障类别切换停顿（`~19 µs/次`）**：含 `__syncthreads()`（`.has_barrier = true`）与不含屏障的相邻核切换会付出固定 `+18.8 ~ +19.5 µs` 停顿。通过 `-DMUSA_BARRIER_ALIGN=1` 注入极小静态共享变量与 `__syncthreads()` 统一调度类（详见 `build.sh` 与 `probes/barrier_class_probe.mu`），结合 retile 与小 `M` `up+gate` 融合，81 个 HC 站点在 `M=192` 下从 `193.01 µs` 压至 `133.49 µs`（`1.45×`）。
3. **Triton 原生 FP8 链接错误与 256 项 SMEM LUT**：`tl.float8e4nv` 触发 `ld.lld` 的 `R_MTGPU_REL32_DWORD` 非 PIC 符号报错。在原生 `mcc` 核 `qsa_sparse_wmma.mu` 中初始化 512 字节 `__shared__ uint16_t e4m3_lut[256]` 实现 1 周期查表解码（`max_abs = 0.0`），`1.5K` 下 FP8 KV 仅 **`0.481 ms/层`**（BF16 KV **`0.403 ms/层`**）。

---

## 3. 插件模块化架构（`src/qwen4_musa/`）

零侵入封装在 `vllm.general_plugins` 入口下，核心子系统包括：

- **MoE 与路由融合**：`moe_w4a16_bm8.mu`（`BM=8` 打破闭源 `S4000_ops` `BM=32` 填充浪费，FP32 scale，`MAX_M=4096`）、`router_fusion.mu`（合并 `[528, 2048]` 门控 + 共享专家 GEMM，单核融合 Top-8 Softmax + SwiGLU）、`local_argmax_1d.py`（`TP=4` 分片内求局部 `(max_val, max_idx)`，通信量缩减 `>99.9%`）。
- **QSA 混合稀疏注意力**：`qsa_sparse_wmma.mu`（4 Warp-Group 设备侧动态 `<=2048` 稠密 / `>2048` 稀疏分支，消除 `~350 tok/s` Eager 断崖）、`qsa_score_wmma.mu`（覆盖全部混合压缩页 `72/136/144/288/544/576` 与 MRoPE 文本模式）、`qsa_epilogue_fp8.mu`（RoPE + 门控归一化 + 分页 BF16/FP8 KV 散列写融合）。
- **GDN 与 HyperConnection**：`gdn_decode_bf16.cu`（`mamba_ssm_dtype=bfloat16` + 128-bit `uint4` 融合卷积、状态递推与 `RMSNormGated`，`M=192` 仅 `208.9 µs/层`）、`hc_wmma_lane.mu` / `hc_fused_large.mu`（`48×48 BK=64` 3-Warp 分块，单站点 `M=64` `77.89 µs`、`M=192` `133.49 µs`、`M=256` `177.20 µs`）。
- **MTP `k=2` 与运行时工程**：`draft_prenorm.mu`（双 `GemmaRMSNorm` 融合）、`graph_sync.py`（`target_only` 选择性同步，`+58.1 tok/s`）、每进程独立 `TMPDIR` 与 `NUMA node0` 物理核绑核（`scripts/numa_pin.py`）。

完整消融实验与硬件遥测表见 [`benchmarks/leaderboard.md`](../benchmarks/leaderboard.md)；已证伪的负向方案见 [`docs/negative_results.md`](negative_results.md)。
