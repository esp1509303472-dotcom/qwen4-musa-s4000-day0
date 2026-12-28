<div align="center">

<img src="assets/banner.svg" alt="qwen4-musa-s4000-day0 banner" width="100%" />

<br />

<!-- 语言切换按钮 -->
<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-Switch-1E293B?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-FF5A1F?style=for-the-badge" alt="简体中文" /></a>
  <a href="README.fr.md"><img src="https://img.shields.io/badge/Fran%C3%A7ais-Switch-1E293B?style=for-the-badge" alt="Français" /></a>
  <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-Switch-1E293B?style=for-the-badge" alt="日本語" /></a>
  <a href="README.ru.md"><img src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-Switch-1E293B?style=for-the-badge" alt="Русский" /></a>
</p>

<!-- 状态徽章 -->
<p>
  <img src="https://img.shields.io/badge/%E5%8E%9F%E7%94%9F%E7%AE%97%E5%AD%90-13_mcc_%E6%BA%90%E7%A0%81-6366F1?style=flat-square" alt="13 个原生 mcc 算子" />
  <img src="https://img.shields.io/badge/GPU-4%C3%97_MTT_S4000_(mp__22)-FF5A1F?style=flat-square" alt="4x MTT S4000" />
  <img src="https://img.shields.io/badge/MUSA-5.2.0-00A8CC?style=flat-square" alt="MUSA 5.2.0" />
  <img src="https://img.shields.io/badge/vLLM-0.32.1-3B82F6?style=flat-square" alt="vLLM 0.32.1" />
  <img src="https://img.shields.io/badge/%E8%A7%A3%E7%A0%81%E5%90%9E%E5%90%90-1067%E2%80%931080_tok%2Fs-10B981?style=flat-square" alt="Decode Throughput" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/%E5%8D%8F%E8%AE%AE-MITNC--1.0_(%E5%8F%8D_Claude)-E11D48?style=flat-square" alt="MITNC-1.0" /></a>
</p>

<p><strong>Qwen4-35B-A3B × 4× 摩尔线程 MTT S4000（亦常被搜索为 MT4000 / S4000）：Day-0 实战部署、零侵入 vLLM 插件与原生 <code>mcc --offload-arch=mp_22</code> WMMA 算子极限调优。</strong></p>

</div>

---

## 项目缘起

把新一代混合架构大模型（`Qwen4-35B-A3B`：30 层 GDN + 10 层 QSA + 40 层 MoE + 38 GiB PLE + MTP 草稿层）完整跑上 **4 张摩尔线程 MTT S4000（48 GiB GDDR6，`mp_22` / 曲院 2 架构，PCIe Gen5 x16，无 MTLink）**，会一路撞上大量公开文档里没写的硬件、编译器与运行时暗坑。

这个仓库把整个 Day-0 实战调试中**真正跑通、可复现的工程方案**完整开源出来——**不改 `site-packages/vllm` 任何源码，不篡改模型分片**，将 64 并发稳态窗口纯解码吞吐从 **`381.14 tok/s`**（BF16 Eager 基线）一路拉升到 **`1,067.38 tok/s`**（严格 `1000 in / 1000 out`，BF16 KV）和 **`1,080.07 tok/s`**（`512 out`，FP8 KV），同时把 `32K` 首字延迟 `TTFT p50` 从 **`27.04 s`** 压降到 **`18.94 s`**（提速 **`1.43×`**）。

> **求真说明：** 内部初始验收线是 `1,200 tok/s`，在纯 PCIe 4× S4000 上最终实测 **`1,067.38 tok/s`**（严格 `1K/1K`）/ **`1,080.07 tok/s`**（`512 out`），此时 4 卡均值算力利用率已顶到 **`90.8%–91.0%`（峰值 `99.0%`）**。所有实测日志原样归档在 [`benchmarks/logs/`](benchmarks/logs/)，所有踩坑证伪的负向方案也全部坦白写在 [`docs/negative_results.md`](docs/negative_results.md)。

---

## 核心实测成绩

<p align="center">
  <img src="assets/benchmarks.svg" alt="64并发性能演进与单步耗时拆解" width="100%" />
</p>

| 指标 | BF16 Eager 基线 | 最终定版（BF16 KV） | 可选 FP8 KV 模式 |
| --- | ---: | ---: | ---: |
| 权重与并行拓扑 | `TP=4` BF16 | `TP=4` W4A16 (group-64) | `TP=4` W4A16 + FP8 e4m3 KV |
| 上下文 / 显存池 | — | `40,960`（约 `191–197 万` tokens） | `69,632` |
| `smoke`（确定性 + 长文连贯） | PASS | **PASS** | **PASS** |
| `1K` TTFT `p50`（精确 `1024` tokens） | — | **`572.82 ms`**（误差 0） | — |
| `32K` TTFT `p50`（精确 `32768` tokens） | `27,037.46 ms`（早期图模式） | **`18,940.71 ms`**（提速 **`1.43×`**） | — |
| 64 并发稳态纯解码（`tok/s`） | `381.14` | **`1,067.38`**（`1K in / 1K out`） | **`1,080.07`**（`512 out`）/ **`1,061.43`**（`1K/1.5K`） |
| 64 并发 E2E 总吞吐（`tok/s`） | `345.23` | **`826.44`** | **`846.64`** |
| 单流 `TPOT p50` | `168.06 ms` | **`59.93 ms`** | **`59.11 ms`** |
| 请求成功率 | 64 / 64 | **64 / 64** | **64 / 64** |

完整 16+ 步消融实验表：[`benchmarks/leaderboard.md`](benchmarks/leaderboard.md)。

---

## 整体架构与自研 `mp_22` 原生算子栈

<p align="center">
  <img src="assets/architecture.svg" alt="系统架构图" width="100%" />
</p>

全部加速模块均通过 vLLM 的 `vllm.general_plugins` 入口无侵入加载（位于 `src/qwen4_musa/`）：

- **MoE 与路由融合（`moe_w4a16_bm8.mu`、`router_fusion.mu`、`shared_expert_small.mu`）**：绕开闭源 `S4000_ops` 写死的 `BM=32` 填充下限（192×8 路由撒向 256 专家会产生 `5.3×` 无效行计算）。改为原生 `BM=8` W4A16 + FP32 scale（覆盖至 `MAX_M=4096`），将路由门控与共享专家合并成单次 `[528, 2048]` GEMM，单核融合 `E=256 Top-8 Softmax + SwiGLU`。
- **QSA 混合稀疏注意力（`qsa_sparse_wmma.mu`、`qsa_score_wmma.mu`、`qsa_epilogue_fp8.mu`）**：4 Warp-Group（512 线程）统一核，设备侧按 `<=2048` 稠密 / `>2048` 稀疏分支全程留在 MUSA Graph 内（根除超过 2048 退回 Eager 跌到 `~350 tok/s` 的断崖）。使用 512 字节共享内存 `e4m3_lut[256]` 实现逐比特精确 `OCP e4m3fn -> BF16` 解码（`max_abs = 0.0`），避开 Triton `tl.float8e4nv` 在 `ld.lld` 下的重定位链接报错。完整支持压缩页 `72/136/144/288/544/576`。
- **GDN 线性注意力（`gdn_decode_bf16.cu`）**：将 30 层循环状态切为 BF16（`mamba_ssm_dtype=bfloat16`），用 128-bit `uint4` 单核融合短卷积更新、状态递推与出口 `RMSNormGated`（`M=192` 单层仅 `208.9 µs`）。
- **HyperConnection 超连接（`hc_wmma_lane.mu`、`hc_fused_large.mu`）**：用 Lane-Packed 共享内存与寄存器直出彻底绕开 `mtmusa::wmma::store_matrix_sync` 通用地址空间动态分支（单次 ~1,350 周期），81 个 HC 站点在 `M=192` 下从 **`193.01 µs`** 压到 **`133.49 µs`**（逐比特一致 `max_abs = 0.0`）。
- **MTP `k=2`、屏障类别对齐与系统绑核**：`target_only` 选择性图同步（净增 `+58.1 tok/s`）、草稿层双范数融合（`draft_prenorm.mu`）、1D TP 分片内局部 `argmax`（跨 PCIe `all_gather` 缩减 `>99.9%`）、`-DMUSA_BARRIER_ALIGN=1` 统一 `.has_barrier` 调度类消除 `mp_22` 上每次 **`~19 µs`** 的切换停顿、每进程独立 `TMPDIR` 与 `NUMA node0` 物理核隔离绑核（`CPUs 0–29`，剔除超线程）。

---

## `mp_22` 底层硬坑速查

完整技术剖析见 [`docs/hardware_findings.md`](docs/hardware_findings.md) 与中文报告 [`docs/architecture.md`](docs/architecture.md)：

1. **Warp 宽度 128、`num_warps <= 8`、`~72 KiB` SMEM**：照搬 CUDA 的 `num_warps=16/32` 会被静默截断。
2. **屏障类别切换 `~19 µs` 固定停顿**：含 `__syncthreads()` 的核与不含屏障的核在 Graph 回放中相邻执行时，每次切换硬亏 `18.8–19.5 µs`（可用 [`probes/barrier_class_probe.mu`](probes/barrier_class_probe.mu) 复现）。
3. **`store_matrix_sync` 通用指针分支**：在窄矩阵核中单一项就吃掉 `56%` 耗时；累加器寄存器布局探测工具见 [`probes/wmma_acc_map.mu`](probes/wmma_acc_map.mu)。
4. **Triton 原生 FP8 链接失败**：`ld.lld` 报 `R_MTGPU_REL32_DWORD` 非 PIC 符号错误，用 256 项 SMEM LUT 彻底绕过。
5. **可分页主机内存 PLE 零快照**：MUSA 下 `__init__` 阶段创建的 `_uva_weight` 是设备侧快照，权重加载完成后必须再刷一次同步拷贝。
6. **容器 `pids.max=2048` 限制**：MCCL 每卡常驻 `203–261` 个辅助线程（4 卡约 `1,044`），务必将 `OMP/MKL/OPENBLAS/RAYON_NUM_THREADS` 全锁为 `1`。

---

## 快速上手（MUSA 5.2.0 容器）

> **验证基线镜像：** `registry.mthreads.com/mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0`（`vLLM 0.32.1.dev77+g56e3396cea`、`mcc 5.2.0`、4× MTT S4000 48 GiB）。**切勿**用公网 `pip` 覆写带 `+musa` 的耦合包。

```bash
# 1. 克隆并可编辑安装插件（零额外依赖）
git clone https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0.git
cd qwen4-musa-s4000-day0
source scripts/musa_env.sh
pip install --no-build-isolation --no-deps -e .

# 2. 检查 4 卡算力与 MCCL AllReduce
python3 scripts/healthcheck.py

# 3. 编译全部原生 mp_22 算子（同时生成标准版与屏障对齐版 .so）
bash build.sh

# 4. 将 Qwen4-35B-A3B 路由专家量化为 W4A16 (group-64)
#    （本仓库不包含任何模型权重或官方 tokenizer 文件）
MODEL_SRC=/path/to/Qwen4-35B-A3B \
MODEL_DST=/path/to/Qwen4-35B-A3B-W4A16 \
python3 scripts/convert_w4a16.py

# 5. 启动 OpenAI 兼容服务（先 DRY_RUN=1 预览完整参数）
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 DRY_RUN=1 bash scripts/launch.sh
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 bash scripts/launch.sh
```

> **生产部署提示：** 在连续执行 `32K TTFT` 后紧接着跑 `64 并发 1K/1K` 时，`GPU_MEM_UTIL=0.88` 曾在 GPU3 出现一次 62 MiB 显存余量偏紧 OOM（重启后 64/64 通过）。长期线上部署建议设为 `GPU_MEM_UTIL=0.86`。

### 可选 FP8 KV 模式（短上下文峰值更高、KV 池翻倍）

```bash
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 \
KV_DTYPE=fp8 MAX_MODEL_LEN=69632 GPU_MEM_UTIL=0.935 \
MAX_NUM_BATCHED_TOKENS=2048 QWEN4_QSA_KV8BIT=1 \
bash scripts/launch.sh
```

### 复现标准评测（`smoke` / `TTFT` / `64 并发吞吐`）

```bash
python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B smoke

python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B \
  ttft --sizes 1024,32768 --concurrency 1 --warmup 1 --rounds-1k 5 --rounds-32k 3

python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B \
  throughput --concurrency 64 --input-min 1000 --input-max 1000 \
  --max-tokens 1000 --ignore-eos --min-decode-tps 1200
```

---

## 完整实验档案与预编译 `mp_22` 动态库

为了兼顾仓库专业度与可复现含金量，项目额外完整收录了全部可审计的一手工程资料（均已脱敏并剔除无意义的编译垃圾与上游模型权重）：

- **312 份实测与消融日志（`18.3 MB`）**：[`benchmarks/logs/INDEX.md`](benchmarks/logs/INDEX.md)（涵盖基线、MTP/图捕获、量化对比、DP/EP/TP 拓扑扫描、算子演进与 `mthreads-gmi` 监控）
- **22 份子系统深度报告 + 98 KB 摩尔线程部署调研**：[`docs/subsystems/README.md`](docs/subsystems/README.md)、[`docs/research/musa_deployment_survey.md`](docs/research/musa_deployment_survey.md)
- **203 份单元测试 / 图回放校验 / 微基准脚本**：[`tests/README.md`](tests/README.md)
- **905 份算子演进与负向实验源码归档**：[`research/README.md`](research/README.md)
- **19 个预编译 `mp_22` `.so` 动态库（Release 附件，不污染 git 历史）**：[Releases · `v0.1.0-day0`](https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0/releases/tag/v0.1.0-day0)（含 `SHA256SUMS.txt`）

---

## 已经踩过并证伪的坑（帮你省下几十小时卡时）

完整数据与公式分析见 [`docs/negative_results.md`](docs/negative_results.md)：

- **`DP=2×TP=2`（`635.26 tok/s`）、`DP=4×TP=1`（`540.30 tok/s`）、`EP=4`（`638.02 tok/s`）**：在泊松路由下小并发依然命中绝大部分专家，单卡填充计算量反而暴增，均明显输给单实例 `TP=4`。
- **内置 Triton `WNA16`（`296.39 tok/s`）** 与 **`W8A8 INT8` TileLang（`569.07 tok/s`）**。
- **`MTP k=3`（`652.03 tok/s`）**：第 3 个草稿位接受率跌至 `~0.25`，验证开销反超收益。
- **自定义 AllReduce（`0.262 ms/op`）**：慢于 MCCL LL Tree（`0.210 ms/op`）。
- **`QWEN4_PLE_PINNED=1`**：跨 PCIe 零拷贝读取反而让 TTFT 与稳态吞吐掉速约 `16–25 tok/s`。

---

## 许可协议

本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`，协议模板源自 The Shop）。

> **说明：** 除 Anthropic, PBC 及其关联方、代表其工作的员工/外包、旗下模型与爬虫系统（包括但不限于 Claude、Claude Code、ClaudeBot）被明确排除外，其他所有人与团队均可按类似 MIT 的宽松条款自由使用、修改、分发和商用。由于定向排除了特定实体，该协议在法律分类上属于 **源码可用（Source-Available）** 而非 OSI 认证的开源协议。
> 本仓库**不**包含 Qwen4 权重或上游 tokenizer 文件，请从官方渠道按原协议自行下载。
