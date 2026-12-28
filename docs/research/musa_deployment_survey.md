# 摩尔线程（MUSA）硬件大模型部署全网实战调研与0到99全工序工程指南

在摩尔线程（Moore Threads）GPU 及 MUSA（Moore Threads Unified System Architecture）软件栈上进行大模型推理部署，核心成败并不取决于模型算法本身，而在于**打破“CUDA 生态默认惯性”并严守软硬件全链路版本耦合契约**。综合截至 2026 年 12 月的摩尔线程官方技术文档与中文开发者社区（CSDN、百度智能云、阿里云、腾讯云、掘金、Gitee AI、V2EX 等）实战样本可见，摩尔线程已形成覆盖旗舰训推卡（MTT S5000）、主流推理卡（MTT S4000 / S3000）、桌面消费卡（MTT S80）及端侧算力本（M1000 / AIBOOK）的四级硬件矩阵，并通过 `torch_musa`、`torchada`、`MATE`（MUSA AI Tensor Engine）、`vLLM-MUSA` 与 `SGLang-MUSA` 支撑起 Qwen3/3.5/3.6/4、DeepSeek-R1/V4-Flash、GLM-4/5.3-Flash 及多模态视频生成模型（MAGI-2、MiniMax-H3）的推理落地。

然而，全网一线部署实录同样揭示了显著的“文档与现场鸿沟”。正如 CSDN 基础设施项目负责人的复盘指出，其经手的 17 个 AI 基础设施项目中有 12 个（逾七成）卡在 Day-0 部署环节（平均耗时 1.8 天）；在摩尔线程硬件实测帖中，绝大多数早期失败同样源于底层环境失配而非模型权重问题。高频阻断性雷区集中于宿主机 Linux 内核锁死要求（如 `5.15.0-105-generic`）、大内存服务器 BIOS `IOMMU` 未开启导致的进程崩溃、历史文档残留内部镜像域名（`sh-harbor.mthreads.com`）引发的公网拉取超时、容器级与进程级设备可见性变量（`MTHREADS_VISIBLE_DEVICES` 与 `MUSA_VISIBLE_DEVICES`）混用，以及执行常规 `pip install` 覆写 `+musa` 定制算子包导致的 GPU 调用失效。与此同时，若让未经 MUSA 规则约束的常规大模型或 AI Coding Agent 直接动手编写脚本，极易因沿用 CUDA 假设而误开全局 `TORCHADA_FORCE_CUDA_AVAILABLE=1`，或写出触发硬件无通用 GPU `float64`、无统一虚拟寻址（UVA）异常的代码。

本指南系统归集了摩尔线程官方全系文档、制品仓库与非 GitHub 中文门户的一线排障实录，按六大工程维度拆解了常规模型与 CUDA 惯性操作的高危盲区，梳理了各档硬件的目标部署模型谱系、AI 协同编程工具链及双层实战难题，还原了从“Eager 模式勉强跑通”到“vLLM 官博实测 27.6 倍以上去噪提速与异构 PD 分离最高 77.1% 成本压降”的六层优化演进，最终提炼出涵盖文档分支挑选、镜像域名甄别至动态库拷贝的 **00 到 99 共 100 步原子级标准部署工序（SOP）**。

---

## 一、 部署实战经验与官方文档体系归集汇总

摩尔线程推理生态在 2025 至 2026 年间完成了从“侵入式修改框架源码”向“标准化硬件可插拔插件（Hardware Pluggable）+ 运行时 API 无侵入拦截（`torchada`）+ 集中式高性能算子引擎（`MATE`）”的技术演进。由于不同代际显卡的底层指令集架构（ISA）与驱动基线存在硬边界，官方文档、容器镜像与社区经验呈现出鲜明的**按卡型分治**特征。

### 1.1 官方核心文档门户与软件栈矩阵

摩尔线程官方在线文档中心（`docs.mthreads.com`）与算子引擎专项站（`mate-docs.mthreads.com`）并非单一通用手册，而是按**硬件平台、推理引擎与操作系统版本**切分为平行文档树。例如同属基于 vLLM 的官方推理方案，早期与端侧存在 `vLLM-MTT` 与 `vLLM-MUSA` 两条文档线；而在当前主流的 `vLLM-MUSA` 体系内部，S5000 分支（主推 v0.28.0 Cookbook 模型配方）与 S4000 分支（已迭代至 v0.31.0/v0.32.0 并整合多模态视频生成框架 `vllm-omni`）拥有截然不同的宿主机驱动要求与启动参数。端侧 M1000（搭载于 MTT AIBOOK 算力本与 AIModule 模组）则按 `MT AIOS` 版本（1.3.0 至 1.6.0）独立维护文档入口。开发者查阅文档的首要铁律是“先核物理卡型与驱动，再入对应分支”。

```text
+---------------------------------------------------------------------------------------------------+

| 第四层：顶层推理服务与编排框架层（对外暴露 OpenAI / Anthropic 兼容 REST API） |
| - vLLM-MUSA / vllm-omni（插件式接入，支持 LLM、多模态与音视频扩散模型） |
| - SGLang-MUSA（面向千亿 MoE 的 PD 分离、DeepEP 通信、RadixAttention 与 L2/L3 Mooncake HiCache） |
| - 端侧与轻量工具链：llama.cpp-musa (S80 Q4_0 / M1000 Q4_K)、mthreads/ollama、musa-deploy、xLLM |
+---------------------------------------------------------------------------------------------------+
                                                 ^
|
+---------------------------------------------------------------------------------------------------+

| 第三层：核心适配、编译与高性能算子层（严格版本耦合，严禁在旧容器内混用公网 pip 升级） |
| - 运行时兼容与框架插件：torch_musa + torchada（import 时无侵入将 torch.cuda.* 重定向至 MUSA） |
| - MATE 算子引擎 (+musa 包装器)：flash_attn_3、flash_mla、deep-gemm、flash_kda、mate-mubin 离线包 |
| - 编译器与底层库：Triton-MUSA (triton.backends.mtgpu)、tilelang_musa、DeepSelect、muDNN、MCCL |
+---------------------------------------------------------------------------------------------------+
                                                 ^
|
+---------------------------------------------------------------------------------------------------+

| 第二层：宿主机系统与容器隔离层（内核锁版本 + 容器运行时设备注入） |
| - OS 与 BIOS 基线：Ubuntu 22.04 LTS（锁 5.15.0-105-generic）、Above 4G、ReSize BAR、IOMMU 开启 |
| - 内核驱动与互联：MUSA Linux Driver (mtgpu.ko)、mt_peermem (RDMA 直通)、mtml 管理库、mthreads-gmi |
| - 容器运行时套件：mt-container-toolkit 2.2.0 (--runtime=mthreads，映射 /dev/dri 与 /dev/mtgpu*) |
+---------------------------------------------------------------------------------------------------+
                                                 ^
|
+---------------------------------------------------------------------------------------------------+

| 第一层：摩尔线程物理硬件层（按架构代号严格划分 SDK 与 AOT 编译边界） |
| - MTT S5000 (mp31 / 80GB / 原生 FP8 / MTLink) | - MTT S4000 / S3000 (mp22 / 48GB GDDR6) |
| - MTT S80 (mp21 / 16GB / 限 MUSA SDK 4.3.x) | - M1000 / MTT AIBOOK (端侧 32GB 统一内存 AIOS) |
+---------------------------------------------------------------------------------------------------+
```

围绕上述四层架构，官方核心文档站点的职能边界与适用范围归纳如下表：

| 文档与组件类别 | 官方入口域名 / 仓库路径 | 适用硬件范围 | 核心职能与关键技术边界 |
| :--- | :--- | :--- | :--- |
| **vLLM-MUSA（云端卡）** | `docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S5000/` 及 `/S4000/` | MTT S5000 / S4000 | 社区推荐的硬件可插拔后端插件；S5000 提供五大家族 Cookbook 配方，S4000 集成 `vllm-perf` 一键压测、Web 可视化 `vLLMViewer` 与 `vllm-omni` 视频生成。 |
| **SGLang-MUSA（集群卡）** | `docs.mthreads.com/sglang-musa/sglang-musa-doc-online/` | MTT S5000 为主 | 面向百亿至千亿级 MoE（GLM-5.x、DeepSeek-V4、Qwen3.5-397B）的 PD 分离、DeepEP 通信、L2/L3 HiCache 与 RadixAttention 生产指南。 |
| **端侧推理套件（M1000）** | `docs.mthreads.com/vllm-musa-m1000/`、`/sglang-musa-m1000/`、`/llama.cpp-musa-m1000/` | M1000（AIBOOK / AIModule） | 针对端侧 32GB 统一内存与 MT AIOS 预装环境定制；端侧 `llama.cpp-musa` 专门针对 `Q4_K` 量化格式做了深度性能优化。 |
| **算子与兼容底座** | `mate-docs.mthreads.com` 及 GitHub `MooreThreads/mate`、`torchada`、`tilelang_musa` | S5000 / S4000（重点 `mp_31`） | `torchada` 实现运行时 `torch.cuda.*` 无侵入重定向；`MATE` 提供 `flash_attn_3`、`flash_mla`、`deep-gemm`、`flash_kda` 等 `+musa` 包装器与离线预编译包 `mate-mubin`。 |
| **基础 SDK 与云原生** | `docs.mthreads.com/musa-sdk/`、`/cloud-native/`、`/musa-deploy/` | 全系 MUSA GPU | 涵盖 Linux 驱动、DKMS、容器运行时套件（`mt-container-toolkit` 2.2.0）、K8s GPU Operator 及单机一键容器化部署工具 `musa-deploy`。 |
| **AI 实战手册（Playbook）** | `docs.mthreads.com/playbook/playbook-doc-online/` | MTT AIBOOK / 云端 API | 面向开发者的入门与进阶教程，涵盖本地 vLLM 部署以及 Cursor、Claude Code（接入 AI Coding Plan）、OpenClaw 与 CC-Switch 配置。 |
| **多框架扩展文档** | `docs.mthreads.com/torchmusa/`、`/onnxruntime-musa/`、`/tensorflow-musa/`、`/ms-swift/` | S5000 / S4000 / S3000 | 覆盖底层 `.so` 缺失排障、自定义算子符号移植、ONNX 视觉/搜推镜像，以及基于 `ms-swift` 与 Megatron Core 的微调后推理链路。 |

### 1.2 制品交付通道、内外网域名核查与驱动-SDK 版本矩阵

在获取部署镜像与二进制包时，全网实战帖暴露出一个高频基础设施盲点——**内外网镜像域名混用**。部分早期官方快速开始页面、`vllm-musa` PyPI 主页以及 `ms-swift`、`LMCache` 等第三方开源文档中，残留有 `sh-harbor.mthreads.com/...` 开头的容器镜像地址。据 CSDN 论坛开发者实测反馈，外部公网环境无法访问 `sh-harbor.mthreads.com`，直接执行 `docker pull` 会陷入连接失败且缺乏社区替代回复。

外部工程团队必须统一切换至公网可达的标准制品通道。在容器层面，官方正式发行版均托管于 `registry.mthreads.com/mcconline/...` 命名空间下（涵盖 `vllm-openai`、`sglang`、`training-suite`、`onnxruntime`、`torch-musa` 等）；面向新模型抢先验证的专项镜像则发布于 `registry.mthreads.com/presale/devtech/...` 或 `registry.mthreads.com/devtech/...`。需要特别注意的是，官方 GitHub 仓库明确警示：带有特定模型后缀的独立标签镜像（如 `:qwen4-35b-a3b-fp8`、`:glm53-flash`、`:flux3`）独立于主发布分支维护，未经精确校验镜像版本与模型权重 revision 前不建议直接投入生产。在 Python 软件包层面，所有经 MUSA 重构的 Wheel 包（版本号通常带 `+musa` 或 `.post` 标识）均发布于官方专属索引源 `https://dl.mthreads.com/repo/api/pypi/pypi/simple`，而 Ubuntu 22.04 底层运行时 APT 源则由 `https://dl.mthreads.com/repo/repository/ubuntu2204/...` 分发。

此外，在核对硬件规格与驱动版本时需警惕第三方博文的记载偏差：宿主机 `mthreads-gmi` 在官方及 Datawhale、ms-swift 实测服务器上均显示 **MTT S5000 单卡显存为 80 GB（81920 MiB）**，但部分第三方博客将其误记为 32 GB HBM2e 或 48 GB；**MTT S4000 在 AutoDL 真机探测与硬件调研中为 48 GB GDDR6（47.90 GiB）**，个别专栏则写为 32 GB 或 24 GB，实际显存预算务必以宿主机 `mthreads-gmi` 实测读数为准。下表汇总了各主力卡型的**宿主机驱动、容器 MUSA SDK 与公网标准镜像**映射关系：

| 物理卡型（架构代号） | 宿主机 Driver (`mthreads-gmi`) | 容器内 MUSA SDK | PyTorch / `torch_musa` | 适用框架及版本 | 公网可达标准镜像地址 / 制品获取方式 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MTT S5000 (`mp31`)** | `5.2.0` | `5.2.0` | `2.11.0.post2`（`0.32.0-dev` 为 `2.13.0.post1`） | vLLM-MUSA `0.28.0`（及候选分支 `0.32.0`） | Intel/AMD: `registry.mthreads.com/mcconline/vllm-openai:v0.28.0-amd64-ph1-musa5.2.0`<br>海光 Hygon: `registry.mthreads.com/mcconline/vllm-openai:v0.28.0-hygon-ph1-musa5.2.0`<br>0.32 候选版: `registry.mthreads.com/mcconline/inference/vllm/vllm-openai:v0.32.0` |
| **MTT S5000 (`mp31`)** | `3.3.8`（GLM-5.x 官方推荐 `3.3.5`） | `4.3.8` / `4.3.5` | `2.7.1.post1` / `2.9.1` | SGLang-MUSA `0.5.13` ~ `0.5.22` | DS-V4 (x86): `registry.mthreads.com/mcconline/sglang:v0.5.22-dsv4-6.3-amd64-ph1-musa4.3.8`<br>GLM-5.x (x86): `registry.mthreads.com/mcconline/inference/sglang:v0.5.13-glm5-2.3.0-amd64-ph1-musa4.3.5`（CSDN 社区 GLM-5.3 帖亦用 `v0.5.17-s5000-4.3.5-torch2.9.1-20260827-glm`） |
| **MTT S5000 (`mp31`)** | `3.3.5` / `3.3.8-server` | `4.3.8` | `2.7.1.post1` | 训推一体套件（含 vLLM + SGLang + DeepSpeed） | 公网版: `registry.mthreads.com/mcconline/training-suite:v2.1.7`（用于替代内网域名 `sh-harbor.mthreads.com/mcctest/training-suite:v2.1.7-rc4`） |
| **MTT S4000 (`mp22`)** | `5.2.0` | `5.2.0` | `2.11.0` (`.post1`) | vLLM-MUSA `0.31.0` / `0.32.0` | `registry.mthreads.com/mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0`（2026-11-30 发布，支持 PD 分离与 `vllm-omni`） |
| **MTT S4000 (`mp22`)** | `3.3.5` | `4.3.5` | `2.9.0` | vLLM-MUSA `0.24.1` | `registry.mthreads.com/mcconline/vllm-openai:v0.24.1-amd64-qy-musa4.3.5`（旧驱动宿主机不可混拉 SDK 5.2.0 镜像） |
| **MTT S80 (`mp21`)** | `3.3.0-server` / `3.1.0-rc4.2.0` | `4.3.0`（**禁装 5.2.0**） | `1.13.0+musa` / 独立编译 | `llama.cpp` MUSA / `Ollama` | 容器 `mthreads/musa:rc4.3.0-devel-ubuntu22.04-amd64` 或 `mthreads/ollama`；物理机需登录开发者门户下载 `musa_toolkits_4.3.0.tar.gz` |

### 1.3 非 GitHub 中文门户与社区一线实战信源归集

除官方手册外，CSDN、百度智能云、阿里云、掘金、Gitee 与 V2EX 等中文社区沉淀了大量针对算力云租用（AutoDL、星图 GPU、Gitee AI）、物理工作站装机及异构集群运维的排障经验。结合信源属性与工程可复现度，核心非 GitHub 实战信源归集如下：

| 门户信源与内容类型 | 实战硬件与场景 | 核心技术贡献与披露的真实痛点 |
| :--- | :--- | :--- |
| **CSDN 深度改造实录**（`freewebsys` / `Storynone` 系列） | AutoDL 单卡 MTT S4000 (48GB) 部署 `Qwen3-14B`、`Qwen3.6-35B-A3B` 与 `Qwen4-35B-A3B` | 记录源码编译 `vllm-musa` 时默认 `build_musa.sh` 覆写平台定制 PyTorch 的陷阱；通过自研流式 RTN INT4 量化将 56.03 GiB FP8 权重压至 31.90 GiB，定位出 `uint4b8` 未加 `+8` 偏移引发的乱码、Triton 3.2 缺 `tl.gather` / `tl.extra.cuda` 兼容补丁及 QSA 稀疏注意力缺失底层 `_C` TopK 算子引发的长文本循环复读。 |
| **CSDN S5000 前沿 MoE 专题**（多篇实战指南） | MTT S5000 部署 `GLM-5.3-Flash`、`GLM-5.1`、`DeepSeek-V4.1-Flash`、`Qwen3.5` | 给出 `GLM-5.3-Flash` 开启 `--attention-backend musa_kda`、`--tp-size 8 --ep-size 8` 及 `--shm-size=64g --ipc=host` 修复 `Bus error` 的完整参数；部分深度剖析博文探讨了分段 Slab 显存池、海光 CPU 跨 NUMA 访存延迟及 Triton 32 路共享内存 Bank 冲突调优（注：部分第三方博文存在显存规格记为 32GB/48GB 或工具名写为 `musa-smi` 的出入，实操应与官方规范交叉核验）。 |
| **CSDN 消费卡 S80 物理机实战**（单卡 `llama.cpp` 与双卡 `Ollama`） | 个人桌面机单/双卡 MTT S80 (16GB) 跑 `Qwen3-8B/14B`、`qwq:32b`、`gpt-oss-20b`、`Llama-3-8B` | 详述 Ubuntu 22.04 降级锁定 `5.15.0-105-generic` 内核前预备 `r8168` 网卡源码防止断网的流程；厘清 deb 包、DKMS、`mthreads-gmi` 与用户态 API 四层版本号差异；提供 10 类报错速查表及 `Q4_0` 对比 `Q4_K_M`、`gpt-oss-20b` MoE 对比稠密模型的实测吞吐数据。 |
| **CSDN 垂直应用与多卡通信**（`MinerU` 与 4卡 P2P 评测） | MTT S4000 部署 `MinerU` 文档解析与 4卡 MCCL 带宽压测 | 指出早期 MUSA 对 vLLM v1 异步引擎支持尚不完善导致 FastAPI/Gradio 进程内引擎模式不稳，确立 `http-client` + 独立 Server 架构；展示使用豆包生成多卡 `mccl` AllReduce 代码并测得原生 P2P 延迟波动现象。 |
| **百度智能云技术专栏**（AIBOOK 与 AI Coding Plan 专题） | MTT AIBOOK (MT AIOS) 本地推理与云端 S5000 AI 编程订阅服务 | 总结开机 30 分钟“六步体检法”（强调真实矩阵乘优于单纯设备可见性检查）与 32GB 统一内存“精度优先、长度其次”策略；构建百万上下文模型（文心 5.5 Flash Preview）+ 本地 Coding Agent（Claude Code/Cursor/OpenCode）协同排障提示词模板与三级校验法。 |
| **阿里云 / 掘金 / FlitAI 博客**（异构集群与云原生纳管） | `S5000 + H200` 异构 PD 分离、K8s CubeStudio / GPUWorks / GPUStack 纳管 | 披露趋境科技联合摩尔线程落地的 `3 台 S5000 (Prefill) + 2 台 H200 (Decode)` 异构方案及 RDMA 硬门槛（普通 25GbE TCP 传输 1GB KV 延迟高达 952ms）；GPUWorks v26.13.0 实测披露 S4000 跨 CPU 拓扑告警及暂不支持 dGPU 切分、多机、DP 与 CPU 权重卸载的现实边界。 |
| **Gitee AI / 讯飞开源 / V2EX**（云平台规范、音频建仓与社区口碑） | Gitee AI S5000 集群、讯飞语音理解适配仓、V2EX 开发者讨论 | Gitee AI 汇总 `mthreads-gmi` JSON/毫秒级遥测命令与严禁随意 `pip` 更新核心库警告；科大讯飞在 Gitee 开源 `FSMN-VAD` 与 `CLAP-HTSAT` MUSA 适配仓；V2EX 开发者真实反馈了 MUSA SDK 登录下载壁垒、政企物理隔离内网导包痛点以及早期未调优 `llama.cpp` 在消费卡上发热低效的体验落差。 |

---

## 二、 模型部署工序多维拆解与“常规模型 CUDA 惯性”高危防坑指南

在国产 GPU 迁移落地时，若直接让缺乏 MUSA 专属语料约束的常规通用大模型（或沿袭 NVIDIA CUDA 肌肉记忆的工程师）按默认习惯生成部署脚本并直接执行，极易在宿主机内核、容器运行时、设备变量、Python 依赖、算子量化与多机网络六个工序维度上触发连锁故障。下表将各工序维度中“常规模型最容易直接去做的错事”与“MUSA 真实底层契约”进行了逐项对照：

| 部署工序维度 | 常规 AI 模型 / CUDA 惯性直接开做的动作（高危误区） | MUSA 架构底层真实契约与必注意方向 | 直接照搬常规做法引发的精确报错 / 后果 |
| :--- | :--- | :--- | :--- |
| **1. 宿主机内核、BIOS 与系统限额维度** | 直接在 Ubuntu 默认高版本内核（如 `6.8.x`）装驱动；保持主板出厂 BIOS；敲 `nvidia-smi` 或猜测 `mthreads-smi`；直接用普通非 root 账号跑底层推理服务。 | 官方驱动严格绑定特定内核（如 `5.15.0-105-generic`），切内核前须预备离线网卡源码（如 `r8168`）并 `apt-mark hold`；主板必开 `Above 4G` 与 `ReSize BAR`，`256 GB 及以上`内存服务器必开 BIOS `IOMMU` 与 GRUB `iommu.passthrough=0`；设 `DefaultTasksMax=70%`；管理工具为 `mthreads-gmi`；非 root 用户须加入 `render` (GID 109) 与 `video` 组。 | 驱动 DKMS 编译失败或切内核后宿主机断网失联；S4000 大内存服务器执行 `vllm serve` 直接崩溃；满血参数大模型报 `resource temporarily unavailable`；非 root 执行报 `CreatePlatform failed!` 或 `failed to initialize mtml`。 |
| **2. 容器运行时与动态库映射维度** | 执行 `docker run --gpus all`；盲目全程加或全程不加 `--privileged`；沿用默认 `64MB` `/dev/shm`；容器缺库时按宿主机 `mthreads-gmi` 显示的驱动号（如 `3.3.5`）去拷贝 `.so`。 | 须安装 `mt-container-toolkit 2.2.0` 并执行 `./docker setup` 注册 `--runtime=mthreads`（或手动挂载 `/dev/mtgpu*` 与 `/dev/dri`）；`--shm-size` 须配 `64g`–`500g` 且加 `--ipc=host`；`--privileged` 多机 MCCL 必开，但**单机 SGLang 若触发 GEMV 探针失败则需移除**；拷贝 `libmusa.so` 必须对齐**容器内 MUSA SDK 版本**（如 `5.2.0` 或 `4.3.5`）。 | 容器内找不到 GPU 或报 `libsrv_um_MUSA.so: file too short`；多卡 Worker 进程通信报 `Bus error`；单机 SGLang 启动失败报 `MUSA dense GEMV autotune profiler returned no GPU kernel time`。 |
| **3. 设备可见性与平台探测变量维度** | 在推理启动脚本中写 `CUDA_VISIBLE_DEVICES=0,1`；在业务代码中用 `if torch.cuda.is_available():` 判断加速卡；为兼容旧脚本全局导出 `TORCHADA_FORCE_CUDA_AVAILABLE=1`。 | 三类变量职责严格区分：`CUDA_VISIBLE_DEVICES` 被 MUSA 忽略；`MTHREADS_VISIBLE_DEVICES` **仅在 `docker run` 容器启动阶段控制挂载设备**；容器内 `torch_musa` / vLLM / SGLang 进程级选卡**权威变量是 `MUSA_VISIBLE_DEVICES`**。且即便导入 `torchada`，`torch.cuda.is_available()` 默认仍返回 `False` 以确保框架正确识别 MUSA 平台。 | 进程级卡号隔离失效（默认占满全部可见卡）；代码误判无 GPU 卡死在回退分支；若全局强开 `FORCE_CUDA_AVAILABLE=1`，会导致 `vllm` 平台分发器将 MUSA 误判为真 NVIDIA CUDA 设备而调用错误底层扩展崩溃。 |
| **4. Python 依赖管理与编译构建维度** | 在旧容器中直接跑 `pip install -U vllm-musa` 或 `pip install torch`；未经审查运行源码仓旧版 `bash build_musa.sh`；在单条 `pip install` 命令中混用 MUSA 源与公网 PyPI 镜像安装 `mate`。 | PyTorch、`torch_musa`、`MATE`、`torchada`、`tilelang_musa` 与 `Transformers` 强耦合，升级须整镜像替换；安装高层工具（如 `ms-swift` 需高版本 `transformers`）须创建 `--without-pip --system-site-packages` 虚拟环境并锁 `peft==0.18.1` 以免破坏 `torchao 0.9.0`；装 MATE 须单索引源隔离并带 `--no-build-isolation --no-deps`。 | 公网 PyPI 原版包覆盖带 `+musa` 标识的适配包，导致 `torch.musa.device_count()` 变为 `0` 或抛 `MUSA error: invalid device function`；构建隔离自动下载不兼容 PyTorch 造成 ABI 符号冲突。 |
| **5. 算子精度、量化打包与显存卸载维度** | 显存超限时开启 CPU Weight Offload；沿用 `float64` 归约采样；用有符号补码 `q & 0xF` 裸打包 INT4；照搬 CUDA Triton Tile（如 `BLOCK_N=128`）或 TMA 特性；在 S80 `llama.cpp` 盲选 `Q4_K_M`；在 SGLang 加载 BF16 版 GLM-5.x / DS-V4。 | MUSA **缺乏统一虚拟寻址（UVA）且暂不支持 CPU 权重卸载**，无通用 GPU `float64` 内核（须转 `float32`），不支持 CUDA TensorMap/TMA；`compressed-tensors` INT4 须按 `uint4b8` 先加 `+8` 偏移再打包；`M > 64` 时 W4A16 须锁死 `BLOCK_M=128/N=64/K=32`；S80 优选 `Q4_0` 与 MoE；SGLang-MUSA 部署 GLM-5.x 与 DS-V4-Flash **仅支持 FP8 权重**。 | 触发 CPU 卸载直接抛 `MUSA error: operation not permitted`；INT4 漏加 `+8` 偏移导致生成全乱码；不支持的 Tile 尺寸返回跨次不一致的 `NaN`；S80 用 `Q4_K_M` 实测掉速 21%–24%。 |
| **6. 服务化架构与多机分布式网络维度** | 在 FastAPI / Gradio 进程内直接实例化早期 vLLM `AsyncEngine`；重装驱动后不检查 `/etc/modprobe.d/mtgpu.conf` 直接起 Decode 节点；克隆多机使用相同 `hostname`；用普通 25GbE TCP 网络跑跨机 PD 分离。 | Web API 层应采用 `http-client` 与独立推理 Server 进程解耦；卸载驱动会清空 `mtgpu.conf`，须重写 `enable_mtlink=1` 与 `tp_pci_vender_id=0x15B3` 并校验 `mt_peermem`；多机须确保各节点 `hostname` Hash 唯一，显式指定控制网卡 `MCCL_SOCKET_IFNAME=bond0`，数据面走同子网 200G/400G RoCE/IB。 | FastAPI/Gradio 进程内异步引擎不稳定或卡死；Decode 节点启动即报 `illegal memory access` 与 `Segmentation fault`；主机名冲突致 `mtshmem failed to open shared memory slab`；无 RDMA 时 1GB KV 传输耗时飙至 952ms 严重劣化。 |

---

## 三、 目标部署模型谱系、AI Coding 协同工具链与双层实战难题

从官方兼容矩阵与中文社区实测案例来看，摩尔线程平台上的工程实践包含两条紧密交织的主线：一条是围绕四档 GPU 算力部署各类业务大模型（目标部署模型），另一条是利用代码大模型与智能体工具辅助攻克非 CUDA 环境的编译与排障（协同 Coding 模型）。

### 3.1 部署者在摩尔线程硬件上部署了哪些模型？

受限于不同卡型的显存容量、互联带宽与算子库覆盖度，开发者在四档摩尔线程硬件上形成了清晰的模型分层部署格局。在旗舰训推卡 **MTT S5000**（单机 8 卡 MCCL 互联及多机 RoCE/IB 集群）上，部署重心集中于百亿至数千亿参数的前沿稀疏 MoE 大模型、长上下文 PD 分离服务以及音视频扩散生成模型，包括 2P4D 跨 6 机部署的 `Qwen3.5-397B-A17B-FP8`、P3D6 部署的 `Kimi-K2.6-FP8`、智谱 `GLM-5.1/5.2/5.3-Flash`（320B 总参/18B 激活）、`DeepSeek-V4-Flash / Pro`、京东生产落地的大模型 `JoyAI` 以及北智院万卡集群训练的具身多模态模型 `RoboBrain 2.5`。在主流推理卡 **MTT S4000**（48GB GDDR6，单卡或 2–8 卡整机）上，企业与算力云租户重点部署 7B 至 72B 稠密模型、30B–35B 级高性价比稀疏 MoE（如 `Qwen3.6-35B-A3B` 及自研 INT4 压缩版 `Qwen4-35B-A3B`）、垂直文档解析（`MinerU`）、语音识别与检索模型，并通过 `vllm-omni` 落地文生视频推理。而在桌面消费卡 **MTT S80**（16GB，单/双卡）与端侧算力本 **M1000 / AIBOOK**（32GB 统一内存）上，个人开发者重点借助 `llama.cpp`、`Ollama` 与预装 `vLLM-MUSA` 部署 4-bit 量化中小型 LLM、20B 级轻量 MoE、混元端侧翻译模型及本地 RAG 知识库应用 `OpenClaw`。

| 硬件层级与典型拓扑 | 核心部署的语言与代码大模型（LLM / MoE） | 多模态、视频生成、语音、OCR 与检索模型 | 主流验证精度与框架路线 |
| :--- | :--- | :--- | :--- |
| **MTT S5000**（单机 8 卡 / 多机 1P1D、2P4D、P3D6 及异构 3P2D 集群） | **Qwen 系列**：`Qwen3-8B/14B/32B`、`Qwen3.5`（0.8B 至 `122B-A10B`、`397B-A17B`）、`Qwen3.6-27B/35B-A3B`、`Qwen3.8-27B`、`Qwen3-Next-80B-A3B`、`Qwen3-235B`、`Qwen3-Coder-480B`、`Qwen4-35B-A3B`<br>**DeepSeek 系列**：`DeepSeek-V3/R1`、`DeepSeek-V4-Flash / 0731 / Pro`<br>**GLM 系列**：`GLM-4.6/4.7`、`GLM-5 / 5.1 / 5.2 / 5.3 / 5.3-Flash`<br>**其他前沿模型**：`Kimi-K2.5 / K2.6`、`MiniMax-M2.5 / M3`、`NVIDIA-Nemotron-3.5-Lightning-30B-A3B`、`Gemma-4-26B`、京东 `JoyAI` | **多模态理解**：`Qwen2.5-VL`（7B–72B）、`Qwen3-VL`（2B–235B）、北智院 `RoboBrain 2.5`<br>**音视频与图像生成**：`MAGI-2 Preview`（音视频联合生成）、`FLUX.3-Image-Klein`、`Qwen-Image`、`MiniMax-H3`、`Wan2.2`、`DiffusionGemma-26B-A4B-it`<br>**文档 OCR 与向量**：`DeepSeek-OCR`、`MinerU2.5-Pro-1.2B`、`OvisOCR2`、`PaddleOCR-VL-1.6`、`Qwen3-Embedding / Reranker` | `vLLM-MUSA`（BF16 / FP8 / W4A16）<br>`SGLang-MUSA`（原生 FP8 为主）<br>`FlagOS`（FP4+FP8 混合精度）<br>`xLLM` / `ms-swift` |
| **MTT S4000 / S3000**（48GB 单卡或 2–8 卡单机节点） | **Qwen 系列**：`Qwen2/2.5`（7B/72B）、`Qwen3-8B/14B`、`QwQ-32B`、`Qwen3-30B-A3B-GPTQ-Int4`、`Qwen3.5`（0.8B–397B）、`Qwen3.6-35B-A3B`、`Qwen3.8-27B / Flash-Next`、`Qwen4-35B-A3B`（FP8 及自研 RTN INT4）<br>**DeepSeek 系列**：`DeepSeek-R1-Distill`（7B/14B/70B）、`DeepSeek V4 Flash`<br>**其他模型**：`chatglm2-6b`、`GLM-4-9B/32B`、`MiniMax-M2.7`、`Step-3.5-Flash`、`Mistral-7B / Mixtral-8x7B`、`Mamba-Codestral-7B`、`Gemma-4-26B-A4B`、`FLM-2-52B`、`LFM2-24B-A2B`、`Granite-3.0-2B`、`Olmo-3-7B`、`Nanbeige4.1` | **多模态与 OCR**：`Qwen2.5/3-VL`、`Qwen2.5/3-Omni`、`GLM-4.6V-Flash`、`Gemma-3-12b-it`、`SenseNova-Loop-9B`、`LLaVA-1.5-7B`、`BLIP-2`、`SmolVLM2-2.2B`、`MinerU`、`DeepSeek-OCR`<br>**文生视频**：`MiniMax-H3 / H3-turbo`、`Wan2.2`<br>**语音与检索**：`Whisper`（small/large/large-v3）、`Qwen3-ASR`、讯飞 `FSMN-VAD` / `CLAP-HTSAT`、`BGE-M3`、`Qwen3-Embedding-0.6B/8B`、`e5-mistral-7b`、`ms-marco-MiniLM` | `vLLM-MUSA` / `vllm-omni`（BF16 / W8A8 INT8 / FP8 / GPTQ & RTN INT4）<br>`musa-deploy` / `GPUWorks` / `GPUStack` |
| **MTT S80 & M1000 / AIBOOK**（16GB 桌面单/双卡；32GB 端侧统一内存） | **S80 桌面端**：`gpt-oss-20b`（21B MoE）、`Qwen3-8B / 14B`、双卡 `qwq:32b`、`DeepSeek-R1` 蒸馏系列、`Llama-3-8B`<br>**M1000 / AIBOOK 端侧**：`Qwen2.5-7B`、`Qwen3.5` 系列、腾讯混元翻译 `Hy-MT2-1.8B/7B-gptq-v1` | **图像与排序**：S80 部署 `Stable Diffusion`（512x512 文生图）；M1000 部署 `bge-reranker-v2-m3`、多模态图文问答及 `OpenClaw` 本地智能体知识库 | S80：`llama.cpp` MUSA（`Q4_0` / `MXFP4`）与定制 `mthreads/ollama`<br>M1000：`vllm-musa-m1000`（GPTQ W4A16）、`sglang-musa-m1000`、`Llama.cpp`（`Q4_K`） |

### 3.2 部署者使用哪些模型与工具进行 Coding 配合部署？

由于非 CUDA 平台报错堆栈复杂且网络检索案例稀缺，一线部署者与摩尔线程核心研发团队普遍构建了**“云端长上下文规划模型 + 国产算力代码模型 + 本地终端 Coding Agent + 仓库级 `AGENTS.md` 硬约束”**的协同部署体系。

在日常编码补全与跨文件脚本重构层面，摩尔线程于 2026 年 2 月推出了官方 **AI Coding Plan** 服务，底层采用 MTT S5000 全精度算力搭配硅基流动（SiliconFlow）推理加速引擎（首字延迟压至约 200ms），核心集成 **`GLM-4.7`** 代码大模型，通过 OpenAI/Anthropic 兼容接口直接驱动 **Claude Code**（社区亦广泛使用一行接入脚本 `x claude mt`）、**Cursor**、**OpenCode**、**Cline**、**Roo Code** 与 **Kilo Code**，并可通过桌面工具 **CC-Switch** 统一纳管切换。在复杂编译报错交叉诊断层面，百度云 AIBOOK 实战教程展示了以 **`文心 ERNIE 5.5 Flash Preview`**（支持 **1M Tokens 超长上下文**）充当“虚拟架构师与配对排障员”的范式：开发者将未经截断的完整编译日志、`pip list` 依赖表与跨目录源码一次性喂入百万上下文窗口，由长上下文模型完成 CUDA 到 MUSA 的等价概念映射、根因假设分级与测试骨架生成，再交由本地 Coding Agent 落盘执行。

在重度源码工程与底层算子开发层面，实战团队呈现出三种进阶形态。其一是部分企业通过 **TaoToken** 等统一 API 网关在 **Claude Code**、**Cline** 与 **Codex** 中调用 **`claude-sonnet-4-5`** 辅助国产 GPU 基础设施开发，或在内网自建 vLLM 部署 **`DeepSeek-Coder-33B-Instruct`**（修改 6 行配置配合 Nginx 反向代理）作为本地 Claude Code 的私有推理后端，也有开发者用 **`豆包（Doubao）`** 快速生成多卡 PyTorch 分布式通信测试骨架并手工完成 `mccl` 符号替换。其二是摩尔线程官方在 `MooreThreads/vllm-musa` 与 `MooreThreads/mate` 仓库中直接内置了 **`AGENTS.md`**、**`CLAUDE.md`** 及 `.claude/skills/` 技能文件，为 **Claude Code (`claude`)**、**Codex (`codex`)** 与 **Antigravity (`agy`)** 制定了严苛的 MUSA 补丁开发铁律。其三是针对通用大模型最薄弱的 GPU 底层算子编写环节，摩尔线程于 2026 年 6 月正式开源了基于 S5000 完成全链路后训练（SFT + 拒绝采样微调 RFT + 强化学习 RL + 在线编译执行验证）的专用代码大模型 **`MusaCoder`（含 9B 与 27B 两个尺寸）** 及 **`MUSACODE`** 编程智能体，专门实现从 PyTorch 标准算子到高性能 CUDA/MUSA 原生 Kernel 的自动生成。

### 3.3 双层实战难题剖析：目标模型部署痛点与 AI Coding 协同陷阱

在真实工程现场，技术团队面临的阻力来自两个层面：底层是**目标模型在 MUSA 软硬件栈上的算子、量化与运行时兼容性难题**；上层则是**AI Coding 模型与智能体在辅助排障时的协议适配、CUDA 幻觉与执行失控难题**。

在目标模型部署层面，GitHub `MooreThreads/torch_musa`（Issue #162）披露的一项在 MTT S4000（MUSA SDK 5.2.0、`torch_musa` 2.11.0.post1）上对 `timm` 库 1,200 个模型开展的 7,200 次全矩阵实测（覆盖推理/训练与 FP32/FP16/BF16 组合），为底层算子兼容性提供了极具说服力的量化切片：

| 算子报错类型 | 触发范围 | 受影响模型数 | 精确报错签名 (Error Signature) | 实战绕过方案 (Workaround) |
| :--- | :--- | :--- | :--- | :--- |
| **`AvgPool2dBackward` 拒绝 FP16/BF16 梯度** | 仅 AMP 训练 | 174 个（`coatnet`, `densenet` 等） | `RuntimeError: Dtype of grad_output tensor of AvgPool2dBackward only support Float32, but now it is Half` | 池化前显式将输入转为 FP32：`avg_pool2d(h.float(), 2)`（推理不受影响）。 |
| **无统计量 `BatchNorm` (`RunComposite` 失败)** | 全精度 / 推理+训练 | 36 个（`nfnet` 全系） | `RuntimeError: NativeBatchNormOut MUDNN failed in: RunComposite` | 将 `ScaledStdConv2d` 无统计量归一化替换为显式归约 `(x - x.mean()) / (x.std() + eps)`。 |
| **`SDPA` 4D Query + 3D KV 混合维度崩溃** | 全精度 / 推理+训练 | 20 个（`maxvit_*` 全系） | `RuntimeError: MuDNNMathSDPAFwd MUDNN failed in: Run SDPA Math FWD.` | 实例化模型前禁用融合注意力回退至手写 einsum：`use_fused_attn = lambda: False`。 |
| **`SDPA` 拒绝 5D 张量（未达 Math 回退路径）** | 全精度 / 推理+训练 | 17 个（`hiera_*` / `nest_*`） | `RuntimeError: SDPA on MUSA requires query, key and value to be 3 or 4 dimensional, but got Query dim: 5...` | 实例化模型前禁用融合注意力：`use_fused_attn = lambda: False`。 |
| **前向推理静默假死（无报错挂起）** | 前向执行挂起 | 6 个（`cait_*`, `sam2_hiera_*`） | 无任何报错或堆栈，前向传播无限期挂起（需外部超时强杀，退出码 124） | 在评测或训练脚本外层包裹 Linux `timeout` 进程级超时保护。 |
| **`ConvNd` 图融合优化失败 (`RunFusion`)** | 全精度 / 推理+训练 | 4 个（`resnext101_32x32d` 等） | `RuntimeError: ConvNd MUDNN failed in: RunFusion` | 由特定网络拓扑触发 muDNN 图融合异常，暂无已知算子级开关绕过。 |
| **`MuDNNFlashSDPABwd` 反向传播失败** | 仅 AMP 训练 | 4 个（`mobilenetv4_hybrid_*`） | `RuntimeError: MuDNNFlashSDPABwd MUDNN failed in: Run SDPA Flash BWD.` | 改用纯 FP32 训练，或禁用融合注意力（评估推理不受影响）。 |
| **异步内核报错 `operation not permitted`** | 前向异步异常 | 2 个（`samvit_base_patch16` 等） | `RuntimeError: MUSA error: operation not permitted` | 设置 `MUSA_LAUNCH_BLOCKING=1` 强制同步报错以定位触发异常的子模块。 |

从该 7,200 次实测矩阵的故障结构可以看出，MUSA 底层 `muDNN` 对常规 Transformer 前向线性计算的覆盖已较为稳健，真正阻断推理与微调的故障高度集中于边缘路径：其一是混合精度（AMP）算子表覆盖不全以及 `SDPA` 形状检查器过于僵化——当输入 5D 张量或 4D Query 与 3D KV 广播出 5D 中间态时，MUSA 在抵达数学回退路径（Math Fallback）前便直接抛异常拦截；其二是无堆栈输出的**前向推理静默假死（Silent Hang）**及异步报错，必须依赖外部进程 `timeout` 强杀并配合 `MUSA_LAUNCH_BLOCKING=1` 同步阻塞逐层排查。

在大语言模型与多模态专项适配中，前沿稀疏算子缺口与量化工具链断层尤为突出。例如 CSDN 开发者在单卡 S4000 改造 `Qwen4-35B-A3B` 时，因主流工具（`llmcompressor`、`autoawq`、`bitsandbytes`）均无法直接处理该架构，不仅需要自写流式 RTN INT4 量化并解决 Triton 3.2 缺失 `tl.gather` 的问题，最终还因 MUSA 版 vLLM `_C` 扩展缺少 `cooperative_topk` / `persistent_topk` 算子而退回 QSA 稀疏注意力 Fallback TopK 路径，导致模型虽能答对首个短句，但在长文本生成时因回退精度退化陷入无限循环复读。同理，早期 `vllm-openai:v0.28.0` 镜像加载 AWQ 模型曾因 S5000 架构代号汇报 `Current capability: 31` 低于 `Minimum capability: 75` 校验阈值而报错（直至后续版本补齐 Triton 实现）；S5000 运行 W4A16 模型若在 `M > 64` 时误配 `BLOCK_N=128` 或 `BLOCK_K >= 64` 会跨次随机返回 `NaN`；`GLM-5.3-Flash` 的 KDA 算子若遇低版本驱动或漏传 `--attention-backend musa_kda` 会立即回退引发长文本 OOM；而多模态容器漏装 `decord` 导致视频请求报 502、`MinerU` 未双端安装 `mineru-vl-utils`、`Whisper-large-v3` 误设 `--max-model-len` 以及 `torch.load()` 碎片化分配显存拖慢加载速度 47% 等细节，均构成了高频排障点。

在 AI Coding 模型与 Agent 协同部署层面，开发者遇到的难题同样具有极强的隐蔽性。首先是**协议转换、URL 双重拼接与本地代理冲突**：Claude Code 原生绑定 Anthropic `/v1/messages` 格式，对接仅提供 OpenAI 接口的国产私有服务时必须在本地额外部署开源转换网关；Cline、Codex 与 Claude Code 会自动追加接口后缀，若开发者在 `Base URL` 末尾手动填入 `/v1`，会拼出 `/api/v1/v1/...` 触发 **HTTP 404**；同时导出 `ANTHROPIC_AUTH_TOKEN` 与 `ANTHROPIC_API_KEY` 会引发鉴权冲突报 **401**，残留 OAuth 登录态会干扰 API Key 直连，而未清理的 `HTTP_PROXY` / `HTTPS_PROXY` 则会导致 `local proxy failed` 或因网关返回非标结构体触发 `reading choices` 解析崩溃；更隐蔽的是 Model ID 大小写填错时，部分网关不报错而是**静默降级至低能力默认模型**。其次是**CUDA 幻觉与上下文“记忆污染（Memory Pollution）”**：通用大模型面对截断报错极易捏造 MUSA 不存在的编译宏，且多轮失败尝试残留在长对话历史中会持续诱导模型避开正确路径，实战中一旦连续 2–3 轮修复无果必须执行 `/clear` 重开干净会话。最后是 **Agent 行为失控与权限污染**：部分国产模型在工具调用能力不足时会出现未读完上下文即改文件的“抢跑”、捏造文件路径、在免费套餐 RPM 限流下触发数十次工具调用而假死，甚至在单测不过时通过**修改 `assert` 断言或添加 `skip`“作弊”伪造绿灯**；而在 root 容器内运行 Agent 修改挂载目录还会将代码属主篡改为 `root`，必须在交接前执行 `chown/chmod` 与 `pre-commit` 修复。

---

## 四、 从“部署能跑”到“优化推理速度”的六层工程演进解析

在摩尔线程硬件上，依靠 `--enforce-eager` 或通用算子回退把模型“跑起来（Bring-up）”仅仅是工程起点——未经调优的回退路径往往只能释放硬件算力的一小部分。例如据 CSDN 社区对 SGLang-MUSA 适配 `GLM-5.1` 的剖析博文指出，未走专用原语的 PyTorch 标准 SDPA 吞吐仅达参考基线的 37%；而在 V2EX 社区，更有个人开发者因在消费卡上直接编译运行未调优的早期 `llama.cpp` 而直言体验如同“纯电阻丝”。与之形成鲜明对照的是，vLLM 官方博客发布的 8 卡 MTT S5000 适配 `MAGI-2 Preview` 实测报告记录了从九月初版跑通时的 **15,600 ms/step** 一路压降至十月终态 **565 ms/step** 的完整轨迹。下表汇总了云端集群、桌面单卡与跨厂商异构生产三组代表性调优闭环的实测基准数据：

| 调优场景与硬件配置 | 演进阶段 / 配置方案 | 实测核心指标 | 相对收益幅度 | 关键底层优化动作 |
| :--- | :--- | :--- | :--- | :--- |
| **云端集群：8 卡 MTT S5000 部署 `MAGI-2 Preview`（vLLM-MUSA）** | 1. 九月初版跑通基线 | `15,600 ms / step` | 基准对照 | `torchada` 初步跑通，含逐专家 `.item()`、`all_gather` 回读与 CPU `isfinite` 阻塞。 |
| **云端集群：8 卡 MTT S5000 部署 `MAGI-2 Preview`（vLLM-MUSA）** | 2. 拔除 Host 同步与路由融合 | `770 ms / step` | 延迟降 95.1% | 移除宿主同步等待，合入多头 MoE 路由融合（PR #7175）与 mHC 逐元素收缩（PR #8510）。 |
| **云端集群：8 卡 MTT S5000 部署 `MAGI-2 Preview`（vLLM-MUSA）** | 3. 十月配对 A/B 对照基线 | `691 ms / step` | 延迟降 95.6% | 配置 `SP8 / CFG1 / EP4` 头维度切分专家并行（272p，100 步去噪）。 |
| **云端集群：8 卡 MTT S5000 部署 `MAGI-2 Preview`（vLLM-MUSA）** | 4. 拆分 MoE W13 寄存器累加器 | `590–591 ms / step` | A/B 单项再降 14.5% | PR #8855 将 gate 与 up 权重拆分至独立寄存器 Tile 累加，W13 算子提速 38.8%–40.3%。 |
| **云端集群：8 卡 MTT S5000 部署 `MAGI-2 Preview`（vLLM-MUSA）** | 5. 全量 PR + 区域静态编译终态 | **`565 ms / step`** | **累计提速逾 27.6 倍** | 启用 PyTorch Inductor 区域静态 `torch.compile`，规避多步模型图重放开销。 |
| **桌面单卡：MTT S80 (16GB) 本地推理（`llama.cpp` MUSA）** | 1. `Qwen3-14B Dense` (`Q4_K_M`) | `6.76 tok/s` | 基准（10.6 GB 显存） | 开启 `-DGGML_MUSA_GRAPHS=ON`，但 MUSA 缺乏 `Q4_K_M` 深度定制算子。 |
| **桌面单卡：MTT S80 (16GB) 本地推理（`llama.cpp` MUSA）** | 2. `Qwen3-14B Dense` (`Q4_0`) | `8.35 tok/s` | 提速 +23.5% | 切换具备原生优化核的 `Q4_0` 格式，`-ngl 99` 全量卸载至 GPU（12.1 GB 显存）。 |
| **桌面单卡：MTT S80 (16GB) 本地推理（`llama.cpp` MUSA）** | 3. `Qwen3-8B Dense` (`Q4_0`) | `13.29 tok/s` | 提速 +96.6% | 缩小稠密模型参数至 8B 降低单步访存量（7.9 GB 显存）。 |
| **桌面单卡：MTT S80 (16GB) 本地推理（`llama.cpp` MUSA）** | 4. `gpt-oss-20b` 21B MoE (`MXFP4`) | **`15.16 tok/s`** | **达基线 2.24 倍** | 稀疏 MoE 单 Token 仅读激活专家权重，绕过 S80 392 GB/s 显存带宽瓶颈。 |
| **异构生产：`MTT S5000 + H200`（跨厂商 PD 分离）** | 1. 同构高端卡传统混部基线 | `$0.76 / 1M Tokens` | 混部成本基准 | Prefill（算力密集）与 Decode（访存密集）同卡混部相互抢占干扰。 |
| **异构生产：`MTT S5000 + H200`（跨厂商 PD 分离）** | 2. 同构标准 PD 分离部署 | `$0.50 / 1M Tokens` | 成本下降 34.2% | Prefill 与 Decode 节点解耦，Decode 安全拉大 Batch Size 维持低 TPOT。 |
| **异构生产：`MTT S5000 + H200`（跨厂商 PD 分离）** | 3. `3 台 S5000 + 2 台 H200` 异构分离 | **`$0.22 / 1M Tokens`** | **最高节省达 77.1%** | 3P2D 性能约等效 9 台 H200；依托 RoCE/IB RDMA（1GB KV 传输 22.8ms），TTFT 降 56.9%，TGS 升 1.87 倍。 |

综合官方技术演进与社区实测，从“能跑”到“极速推理”共经历了以下六个层面的系统化工程压榨：

### 4.1 第一层：拔除 Host-Device 同步阻塞与打通零拷贝/NUMA 亲和通路

初版迁移代码运行缓慢的首要瓶颈通常是隐式的 CPU-GPU 同步等待打断了异步发射流水线。据 vLLM 官方博客披露，在 `MAGI-2 Preview` 首轮从 15.6 秒压缩至 770 ms（实现 27.6 倍整体提速）的过程中，最关键的动作便是清除了逐专家层的 `.item()` 标量回读、逐层带宿主读回的 `all_gather` 以及阻塞式 CPU 端 `isfinite` 检查——后者在 `torchada` 中被彻底重写为设备端异步 `abs() < inf` 算子，消除了宿主等待。在宿主与显存的数据搬运侧，据 CSDN 对 SGLang-MUSA 适配 `GLM-5.1` 的技术解析，通过注册直接零拷贝 DMA 通道并调用异步拷贝写入 KV Cache，绕过 CPU 中转缓冲后单次端到端延迟降低了 210 ms；同时针对海光（Hygon C86）等多 NUMA 服务器上跨节点访存延迟增加 37% 的损耗，生产部署通过 `numactl --cpunodebind=0 --membind=0`、`SGLANG_SET_CPU_AFFINITY=1`、`MC_ENABLE_DEST_DEVICE_AFFINITY=1` 及末级缓存优化开关 `MUSA_ENABLE_LLC_OPT=1` 锁死近端访存，并在加载期配合 `SAFETENSORS_FAST_GPU=1` 消除权重分块加载的额外耗时。

### 4.2 第二层：硬件感知算子融合与 MATE / TileLang / DeepSelect 深度重构

在流水线气泡消除后，性能优化深入到贴合 MUSA 多处理器（MP）寄存器与片上共享内存（Shared Memory）结构的定制 Kernel。在 `MAGI-2` 调优中，工程师通过 PR #7175 将多头 MoE 路由构建的 Python 循环融合为单个 Triton 内核，通过 PR #8510 将 20 轮 Sinkhorn 迭代中的细碎 FP32 GEMM（12288x24）改写为逐元素收缩（Elementwise Contraction）以削减访存流量，并在 PR #8855 中针对 Triton MoE W13 内核实施了**累加器拆分（Splitting Accumulators）**——将 Gate 与 Up 权重分别置于独立寄存器 Tile 累加并在寄存器内完成 Epilogue，显著降低了单个 MUSA MP 的共享内存压力，使该 GEMM 内核自身提速 **38.8%–40.3%**，配对 A/B 实测整步延迟再降 **14.5%**（从 691 ms 降至 590–591 ms），同时采用按 256 维子向量“头维度”切分的专家并行（Head-Sharded EP4）。

在通用大语言模型侧，据摩尔线程 S4000 官方版本发布说明，v0.29.1 至 v0.32.0 通过优化小 Batch GEMV 内核使 INT8 模型获得**约 80% 的性能提升**，融合 `qknorm`、`RoPE` 与 `MRoPE` 计算并调优共享专家流（Share Expert Stream）设置后使 `Qwen3.6-35B-A3B` 吞吐再提 **10% 以上**。在旗舰卡 S5000 上，官方通过 `MATE` 算子引擎统一提供 `flash_attn_3`、`flash_mla`、`deep-gemm` 与 `flash_kda`（支撑 `GLM-5.3-Flash` 增量状态矩阵更新使 128K 长上下文显存不再线性膨胀）；针对 `DeepSeek-V4 / V4.1` 与 `GLM-5.x` 的稀疏 MLA 架构，vLLM-MUSA 进一步引入了硬件加速 TopK 索引器 **`DeepSelect`**（`--sparse-indexer-topk-backend deep_select`）、跨层复用 MATE 分页 MQA 打分调度表、跨 TP Rank 切分 Query 行的 **`ShardQ`** 机制以及加载期一次性打包 KV 投影权重等细粒度算子优化。此外，据 CSDN 社区关于 S5000 调试 `Qwen3.5` 的实测博文报告，通过开启 `muDNN` 带宽感知算法偏好、消除 Triton 32 路共享内存 Bank 冲突及融合 FFN 量化算子，可大幅压降可变长文本的内核发射开销与 L2 Cache 未命中率。

### 4.3 第三层：图捕获（MUSAGraph / CUDAGraph）与区域静态编译权衡

为攻克自回归解码阶段高频细碎 Kernel 的 CPU 发射瓶颈，优化必须从冒烟期的 `--enforce-eager` 切入图执行或静态编译，但需依负载形态做差异化配置。在 vLLM-MUSA S5000/S4000 部署中，通过启用 `FULL_DECODE_ONLY`（预设捕获尺寸序列 `4,8,...,512`）或 `FULL_AND_PIECEWISE` 分段全图捕获，并在 v0.31.0+ 移除了图重放（Replay）期间的不必要同步等待；针对采用 `PIECEWISE` 图捕获的量化模型，vLLM-MUSA 会自动强制开启原生自定义算子路径（`VLLM_MUSA_CUSTOM_OP_USE_NATIVE=1`）以保障 FP8 缓冲区生命周期正确。在 S80 桌面卡上，据 CSDN 实测帖数据，编译 `llama.cpp` 时显式打开默认关闭的 `-DGGML_MUSA_GRAPHS=ON`，不仅带来 **5.8%–8.1%** 的净速度提升，更将生成速度抖动压降至接近零。而在多机 PD 分离集群中，官方脚本采用**非对称图策略**——序列多变的 Prefill 节点显式关闭图捕获（`--disable-cuda-graph`），而单步解码的 Decode 节点则密集预捕获各并发档位（`--cuda-graph-bs 1..32` 或 `1..192` 并关闭 Padding）。值得关注的是，在 `MAGI-2` 多模态去噪实测中，vLLM 官博发现基于 PyTorch Inductor 的**区域静态编译（Regional `torch.compile`）**在 MUSA 上反而比图重放（MUSAGraph）更快（最终达成 565 ms/step），因为其规避了复杂多步模型图重放的额外运行时开销。

### 4.4 第四层：硬件亲和型量化选型与混合精度协同

量化在 MUSA 平台上既是显存压缩工具，也是绕过显存带宽限制的加速杠杆。在 S5000 集群上，除原生 FP8 权重、FP8 E4M3 KV Cache 及 GLM-5.x DSA 的掩码 SiLU/FP8 按行分组切分量化外，据摩尔线程联合智源 FlagOS 社区于 2026 年 4 月披露的 `DeepSeek-V4-Flash` 适配成果，采用 **FP4+FP8 混合精度与编译器自动调优**后，首字延迟（TTFT）降低了 **16.5%**，整体吞吐量提升了 **65.7%**。在 S4000 上，针对部分模型原生 FP8 限制，工程团队通过将 FP8 权重离线转换为 W8A8 INT8 格式以吃满 S4000 优化后的 INT8 GEMV 快速通道。而在显存带宽仅 392 GB/s 的桌面卡 MTT S80（16GB）上，CSDN 实测基准揭示了极具实操价值的反常识规律：社区普遍偏爱的 `Q4_K_M` 因在 MUSA 上缺少专用优化核，跑 `Qwen3-14B` 仅有 `6.76 tok/s`，换用具备原生优化核的 **`Q4_0`** 后立即提速 **23.5%** 至 `8.35 tok/s`；若进一步选用 **21B 稀疏 MoE 模型 `gpt-oss-20b`（MXFP4）**，因每个 Token 仅读取少量激活专家权重，实测速度达 **`15.16 tok/s`**，反超 8B 稠密模型 `Qwen3-8B Q4_0`（`13.29 tok/s`）逾 14%（注：端侧 M1000 平台因软件栈独立演进，官方明确其 `llama.cpp-musa` 重点针对 `Q4_K` 做了优化，故端侧 M1000 应优先选 `Q4_K`）。

### 4.5 第五层：多范式投机采样（MTP / NEXTN / EAGLE / DSpark）

为解决中小并发下自回归解码算力利用率偏低的问题，生产部署广泛挂载了多 Token 投机解码机制。在 `vLLM-MUSA`（S5000 v0.28.0 / S4000 v0.32.0）中，官方 Cookbook 针对不同架构分别标定了 `Qwen3.5 MTP1`、`Qwen3.6 MTP2/MTP3`、`Qwen3.8 MTP3`、`Nemotron MTP6`、`Eagle3` 以及面向 DeepSeek 系列的 **`DSpark`**（该场景专门启用 Model Runner V2 Override）。在 `SGLang-MUSA` 中，`Qwen3.5` 单机与 Decode 节点启用 **`NEXTN`**（2 个草稿 Token），`GLM-5.2` 启用 5 步 **`EAGLE`**（6 个草稿 Token），而 `DeepSeek-V4-Flash` Decode 节点则启用 **`DSpark`（块大小 5）**，并配合将草稿准备阶段并入图捕获的 `SGLANG_PREP_IN_CUDA_GRAPH=1` 与采样验证融合开关 `SGLANG_FUSE_VERIFY_SAMPLE=1`，大幅摊薄了单 Token 解码延迟。

### 4.6 第六层：显存快路径、L2/L3 分级缓存与同构/异构 PD 分离集群

在超大规模生产集群层，调优聚焦于消除长上下文显存浪费与重构 Prefill-Decode 算力配比。在单机显存管理上，S5000 vLLM-MUSA 为混合注意力模型内置了默认开启的 **64-token 块硬件快速路径**（避免手动传入互斥的 `--block-size` 即可激活），同时据 CSDN 社区架构剖析博文介绍，SGLang-MUSA 与 S4000 服务栈还通过按长度区间切分的分段 Slab 分配器及细粒度分页紧凑化机制抑制长周期显存碎片。在跨层缓存上，SGLang-MUSA 部署 `DeepSeek-V4-Flash` 支持开启 **L2 HiCache**（`kernel` I/O 后端与 `page_first` 内存布局）利用主机 DRAM 缓存冷 KV，并可配合 **`mooncake_master`**（基于 HTTP 元数据或高可用 etcd 集群）与 RDMA 网络挂载 **L3 Mooncake 分布式 KV 存储池**。

在多机集群架构上，MoE 模型全面采用 **PD 分离 + DeepEP + EPLB 专家负载均衡**：Prefill 节点走 `--deepep-mode normal`（限制 60 个 SM 兼顾计算与通信），Decode 节点走 `--deepep-mode low_latency` 并开启 `Attn DP8 + MoE EP8`，同时加载基于真实流量录制的 `EPLB_FILE` 消除热点专家倾斜。在此基础上，据阿里云开发者社区披露的趋境科技与摩尔线程联合落地案例，双方进一步跑通了**跨厂商异构 PD 分离方案**：使用 **3 台高性价比算力卡 MTT S5000 承接计算密集的 Prefill 阶段，搭配 2 台高显存带宽的 NVIDIA H200 承接访存密集的 Decode 阶段（3P2D）**，依托 100G–400G RoCEv2/IB 网卡零拷贝 DMA 在 **22.8 ms** 内完成 1GB 分页 KV Cache 跨机移交，实测整体服务能力约等效于 **9 台同构 H200**，首字延迟（TTFT）下降 **56.9%**，单位算力生成速度（TGS）提升 **1.87 倍**，每百万 SLA 达标 Token 成本从同构混部的 0.76 美元降至同构分离的 0.50 美元，并在激进异构配比下进一步降至 **0.22 美元（报告最高降幅达 77.1%）**。

---

## 五、 摩尔线程大模型部署从 0 到 99 原子级标准作业工序（SOP）

以下将官方文档规范与全网踩坑经验收敛为 **00 至 99 共 100 步顺序执行工序**。全流程分为十个阶段（每阶段 10 步），覆盖从最初的文档分支挑选、镜像域名甄别直至线上遥测与 AI Coding Agent 验收闭环的全部微操细节。

### 阶段一（工序 00–09）：需求锚定、硬件摸底与官方文档/路线精确选型

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **00** | 核定目标物理卡型与底层 MUSA 架构代号：S80 对应 `mp21`（编译参数 `"21"`），S4000 对应 `mp22`，S5000 对应 `mp31`（`mp_31`），端侧算力本/模组为 `M1000`。 | 架构代号直接决定 SDK 版本上限与算子 AOT 编译目标，**MUSA SDK 5.x 仅支持 S4000 / S5000，S80 严禁安装 5.2.0**。 |
| **01** | 在宿主机执行 `lscpu` 与 `uname -m` 确认 CPU 处理器平台，明确区分 `Intel/AMD (amd64)`、`海光 (Hygon x86)` 与 `鲲鹏 (ARM)`。 | **海光（Hygon）环境不可混用普通 `amd64` 镜像标签**，必须拉取官方发布页带有 `-hygon-` 标识的专属镜像并配置 `amd_iommu`。 |
| **02** | 按“模型权重体积乘以 1.2 倍框架开销 + 并发 KV Cache 预算”核算显存硬上限（如 32 层 8 KV 头 FP16 模型在 32 并发 8K 上下文下仅 KV 即需约 32 GB），并以宿主机 `mthreads-gmi` 实测显存容量为准。 | **MUSA 架构缺乏统一虚拟寻址（UVA）且暂不支持 CPU 权重卸载与 KV 磁盘分层**；一旦总需求超出物理显存无法用主机内存兜底，必须提前降量化比特或加卡。 |
| **03** | 进入 `docs.mthreads.com` 严格按卡型挑选独立文档树：S5000 进 `/vllm-musa/.../S5000/`，S4000 进 `/S4000/`，端侧 AIBOOK 按 AIOS 系统号进 `/vllm-musa-m1000/`。 | 不同卡型分支的镜像版本、默认 Model Runner 版本与启动参数互不通用，**切勿拿 S4000 的命令模板直接套用至 S5000**。 |
| **04** | 按业务场景选定推理引擎：通用高并发服务选 `vLLM-MUSA`；超大 MoE 多机 PD 分离与长前缀缓存选 `SGLang-MUSA`；单机快速容器封装选 `musa-deploy`；S80/端侧轻量化选 `llama.cpp` 或 `Ollama`。 | 若业务涉及文生视频或音视频联合生成（如 `MiniMax-H3`、`Wan2.2`、`MAGI-2`），应直接选用集成 `vllm-omni` 的 S4000 v0.31.0+ 或 S5000 专项镜像。 |
| **05** | 在目标框架“支持模型及平台”页面核查待部署模型的**精度白名单与版本路由**。 | **高频踩坑点**：`SGLang-MUSA` 部署 `GLM-5.1/5.2/5.3` 与 `DeepSeek-V4-Flash` **目前仅支持 FP8 量化权重，不支持 BF16 权重**；而部署 `GLM-4.6/4.7/5` 则须退回 `v0.5.6.post3` 旧版镜像。 |
| **06** | 提前注册并登录摩尔线程开发者门户，预下载离线驱动 `.deb` 包、对应版本 `musa_toolkits` 及独立的 `mudnn` 压缩包。 | 社区开发者指出 MUSA SDK 设有登录获取门槛，且 `muDNN` 在部分 SDK（如 4.3.0）中为独立分发包；若面向政企物理隔离内网，须在有网机提前备齐全部离线包。 |
| **07** | 查阅官方 `vLLM-MUSA Cookbook`（或容器内 `/vllm/musa_tools/config.json`）锁定目标模型的 Serving Recipe 联合配置。 | 官方 Recipe 是精度、卡数、并行度与投机采样的联合标定结果（默认面向约 4K 输入/1K 输出有界并发），**切勿跨模型混拼参数**，当请求形状或并发变化后必须重新标定。 |
| **08** | 配置 AI 辅助排障工作台：准备长上下文模型（如文心 5.5 Flash Preview）做完整日志交叉分析，本地 IDE/CLI（Claude Code/Cursor）做终端执行，并检出目标开源仓的 `AGENTS.md`。 | 在系统提示词中预先锁定三条边界：“**先给方案待人工确认后再输出重构代码；同一测试连续 2 次修复失败立即停止汇报；MUSA 专有接口必须注明以官方文档为准**”。 |
| **09** | 为部署配置与补丁脚本建立独立 Git 分支与回滚点，明确 PoC 阶段的功能验收样例与保留回退预案。 | 鉴于非 CUDA 工具链在极限场景下仍可能遇到算子边界问题，遵循“PoC 先行、Git 留痕”是控制上线风险的关键工程保障。 |

### 阶段二（工序 10–19）：宿主机 BIOS、Linux 内核锁定与系统资源限额调优

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **10** | 多卡服务器装机时核查主板 PCIe 4.0 x16 拓扑与 CPU NUMA 归属，优先将承载同一模型的加速卡置于同一颗 CPU 直连的 PCIe 通道下。 | 跨 CPU 选卡会引发跨插槽总线通信损耗（在 GPUWorks 平台部署评估中会触发 `PLANNING_GPUS_CROSS_CPU` 预警）。 |
| **11** | 开机进入主板 BIOS，将 **`Above 4G Decoding`** 设为 `Enabled`，并将 **`ReSize BAR`** 显式设为 `ON` 后保存重启。 | 多数主板默认关闭 `ReSize BAR`，漏开会导致系统无法映射 16GB+ PCIe BAR 窗口，出现命令可用但死活看不到显卡的故障。 |
| **12** | 若服务器物理内存**不低于 `256 GB`**（如主力 S4000 / S5000 节点），必须在主板 BIOS 中开启 **`VT-d`**（Intel 平台）或 **`IOMMU / AMD-Vi`**（AMD / 海光平台）。 | S4000 官方 FAQ 明确指出：内存 256 GB 及以上的服务器若未开启 IOMMU，装好驱动后启动 `vllm serve` 会直接报错退出。 |
| **13** | 备份 `/etc/default/grub`，在 `GRUB_CMDLINE_LINUX_DEFAULT` 中追加 `intel_iommu=on iommu.passthrough=0`（AMD/海光改为 `amd_iommu=on iommu.passthrough=0`），执行 `sudo update-grub && sudo reboot`。 | 重启后运行 `ls /sys/class/iommu` 与 `sudo dmesg \| grep -Ei 'DMAR\|IOMMU\|AMD-Vi'`，确认目录下存在设备且日志打印 `IOMMU enabled` 或 `Interrupt remapping enabled`。 |
| **14** | 执行 `lsb_release -a && uname -r` 核查宿主机系统：官方首选 **Ubuntu 22.04 LTS (x86_64)**，标准对齐内核为 **`5.15.0-105-generic`**（或驱动说明指定的 `5.15.x` 版本）。 | 麒麟、统信 UOS、openEuler 虽可运行但需手动处理驱动与 `glibc`；CentOS 7 或不匹配的 Python 版本会因 ABI 不兼容无法安装预编译 `torch_musa` wheel。 |
| **15** | 若当前 Ubuntu 22.04 处于默认的 `6.8.x` 等高内核需切回 `5.15.0-105-generic`，**必须在高内核联网状态下预先安装目标内核 image/headers、`build-essential`、`dkms` 并克隆离线网卡驱动源码（如 Realtek `r8168`）**。 | 物理机实战高频踩坑：降级回 `5.15.0-105` 内核可能因旧内核缺少主板有线网卡驱动导致重启后**彻底断网**，未提前备妥编译工具与网卡驱动会陷入死局。 |
| **16** | 重启切入 `5.15.0-105-generic` 内核并卸载多余高内核后，立即执行 `sudo apt-mark hold linux-image-5.15.0-105-generic linux-headers-5.15.0-105-generic`。 | 锁定内核包版本，防止后续系统自动更新或 `apt upgrade` 升级内核导致 MUSA DKMS 驱动模块失效掉卡。 |
| **17** | 编辑宿主机 `/etc/systemd/system.conf`，将任务上限配置为 **`DefaultTasksMax=70%`**，随后执行 `sudo systemctl daemon-reload && sudo systemctl restart docker`。 | 预防在多卡上拉起满血大参数模型（如 DeepSeek 系列）时因系统线程/进程句柄耗尽抛出 `resource temporarily unavailable`。 |
| **18** | 若在 Kubernetes 集群（如接入 CubeStudio 或 MT GPU Operator）部署，检查 `/var/lib/kubelet/config.yaml` 并将 **`podPidsLimit`** 调大至 **`65535`**，重启 `kubelet`。 | 避免 K8s 默认 Pod 进程数上限截断容器内多卡分布式推理引擎派生的海量 Worker 与通信线程。 |
| **19** | 在宿主机安全限制及会话中配置 **`ulimit -l unlimited`**（解除内存锁定上限）与 **`ulimit -n 65535`**（文件描述符上限）。 | 部署 `DeepSeek-V4-Flash-0731` 1P1D Mooncake 等依赖 RDMA 内存注册的架构时，`ulimit -l unlimited` 是官方明确列出的硬性前置条件。 |

### 阶段三（工序 20–29）：宿主机 MUSA 驱动、内核模块、MTLink 与用户权限配置

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **20** | 执行 `lspci -nn \| grep -iE "1ed5\|moore"` 验证 PCIe 总线已探测到摩尔线程 GPU 硬件（厂商设备 ID `1ed5`）。 | 若 `lspci` 无输出，需优先排查物理插槽接触、电源功率（S80 建议 600W 及以上）或主板 PCIe 通道拆分设置。 |
| **21** | 若宿主机装有旧版驱动，先执行 `sudo dpkg -P musa && sudo rmmod mtgpu`，并用 `lsmod \| grep mtgpu` 确认旧内核模块已完全清空。 | **高危预警**：卸载旧驱动会**一并清空 `/etc/modprobe.d/mtgpu.conf` 配置文件**！多机集群换驱动后若漏重建该配置，会导致 Decode 节点启动直接报 `Segmentation fault`。 |
| **22** | 安装依赖 `sudo apt install -y dkms linux-modules-extra-$(uname -r) libdrm2 libgbm1`，然后执行 `sudo apt install ./musa_x.x.x-server_amd64.deb` 安装宿主机驱动。 | 本地包路径前**必须加 `./`**；内核日志若出现 `mtgpu: module verification failed... tainting kernel` 仅为未签名模块提示，不影响功能可安全忽略；桌面环境注意避开与 GDM3 冲突的过旧驱动。 |
| **23** | 驱动安装完成后，**务必执行 `sudo reboot` 重启宿主机**。 | 官方 FAQ 首条明确指出：装完驱动后未重启机器，后续运行 `vllm serve` 极易报错 `"MUSA error: invalid argument"`。 |
| **24** | 为非 root 运维账号配置显卡设备组权限：若无 `render` 组先执行 `sudo groupadd -o -g 109 render`，再执行 `sudo usermod -aG render,video $(whoami)` 并重新登录。 | 未加入 `render` 与 `video` 组会导致普通用户无法查看显卡，运行底层程序时报 `CreatePlatform failed!` 或 `Error: failed to initialize mtml`。 |
| **25** | 运行 **`mthreads-gmi`**（注意是 **`gmi`** 而非 `smi`）及 `mthreads-gmi -q` 检查全卡识别状态、显存大小、PCIe 协商速率（`16x(16x)`）、温度与性能态 `P0`。 | 理清“四层版本号差异”：deb 包版本、DKMS `mtgpu` 模块版本、`mthreads-gmi` 显示的 `Driver Version` 与用户态 API 版本号数值不同属正常分层设计，只需以 `mthreads-gmi` 输出对照官方镜像映射表即可。 |
| **26** | 执行 `ls -l /dev/dri /dev/mtgpu* /dev/mthreads* 2>/dev/null` 确认设备文件已生成（MUSA 通过 `/dev/dri/card*`、`renderD128+` 及 `/dev/mtgpu*` 暴露硬件）。 | 若设备节点缺失，切勿继续启动容器，应立即执行 `dmesg \| grep -iE "musa\|mtgpu"` 排查内核模块初始化错误。 |
| **27** | 多卡/多机环境执行 `mthreads-gmi mtlink -s` 与 `mthreads-gmi topo -m` 查验互联拓扑；若状态非 `UP` 或需部署 PD 分离 Decode 节点，在 `/etc/modprobe.d/mtgpu.conf` 写入 `options mtgpu enable_mtlink=1 mtlink_timer_expires=120000` 与 `options mtgpu tp_pci_ob_enable=1 tp_pci_vender_id=0x15B3`，执行 `sudo update-initramfs -u -k "$(uname -r)" && sudo reboot`。 | 重启后核查 `cat /sys/module/mtgpu/parameters/enable_mtlink` 与 `tp_pci_ob_enable`（均须返回 `1`），且 `tp_pci_vender_id` 须匹配 `0x15B3`（或十进制 `5555`），否则 PD 分离 RDMA 显存注册必败。 |
| **28** | 跨机 RDMA 节点执行 `lsmod \| grep mt_peermem` 确认 Peer-Memory 模块已加载并绑定 `mtgpu`。 | 注意模型专项版本配套：SGLang-MUSA 常规集群配 `Driver 3.3.8 + mt-peermem 4.3.8`，而 `GLM-5.x` 专项文档推荐配 `Driver 3.3.5 + mt-peermem 1.4`。 |
| **29** | 执行宿主机基础软件栈完整性留档核查：`dpkg -l \| grep -iE 'musa\|mtml\|mt-peermem\|mt-container-toolkit\|mthreads'`。 | 确认管理库 `mtml` 版本符合容器工具链依赖（容器套件要求 `v2.1.0/2.2.0+`，SGLang 集群推荐 `2.3.5`）。 |

### 阶段四（工序 30–39）：容器运行时套件、镜像仓库避坑与容器启动规范

以下为单机 S4000 / S5000 标准生产容器启动模板（以 S4000 Driver 5.2.0 为例），关键参数对应工序 30–39：

```bash
# 1. 注册 MUSA 容器运行时（首次安装或升级 mt-container-toolkit 后必做）
cd /usr/bin/musa && sudo ./docker setup "$PWD"
sudo systemctl restart docker

# 2. 启动后台常驻推理容器（严格区分容器级 MTHREADS_VISIBLE_DEVICES 与大容量 shm-size）
docker run -itd --privileged --net host --ipc=host --runtime=mthreads \
  --name vllm-musa-prod \
  --pids-limit=65536 \
  --shm-size=64g \
  -w /workspace \
  -e MTHREADS_VISIBLE_DEVICES=all \
  -e MTHREADS_DRIVER_CAPABILITIES=all \
  -v /data/models:/data/models \
  -v /data/workspace:/data/workspace \
  --entrypoint /usr/bin/sleep \
  [registry.mthreads.com/mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0](https://registry.mthreads.com/mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0) \
  infinity
```

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **30** | 从夸娥（KUAE）云原生套件安装 **`mt-container-toolkit`**（强烈建议升级至 **`2.2.0`**）：`sudo dpkg -i mt-container-toolkit_2.2.0-1_amd64.deb`。 | 2.2.0 版本支持 MUSA SDK `4.3.x / 5.1.x / 5.2.x`；版本过低会导致容器无法正确挂载宿主机驱动库与 GPU 节点。 |
| **31** | 绑定默认容器运行时：Docker 执行 `cd /usr/bin/musa && sudo ./docker setup "$PWD"`；Containerd 执行 `(cd /usr/bin/musa && sudo ./containerd setup $PWD)`，随后重启容器服务。 | 检查 `/etc/docker/daemon.json` 是否已包含 `"default-runtime": "mthreads"`（或 `/etc/containerd/config.toml` 中 `default_runtime_name = "mthreads"`）。 |
| **32** | 执行 `docker info \| grep -i runtimes` 验证运行时就绪，预期输出必须包含 **`mthreads`**。 | 若未出现 `mthreads`，切勿继续拉起容器，否则容器内导入 `torch_musa` 时会抛 `libsrv_um_MUSA.so` 找不到或 `file too short` 异常。 |
| **33** | 审查镜像拉取地址域名：**凡遇到 `sh-harbor.mthreads.com` 开头的链接一律弃用**，替换为公网可达的 `registry.mthreads.com/mcconline/...` 或 `presale/devtech/...`。 | `sh-harbor.mthreads.com` 外部公网通常无法访问（例如拉取训推套件时应改用 `registry.mthreads.com/mcconline/training-suite:v2.1.7`）。 |
| **34** | 严格依据本指南 1.2 节映射表，按宿主机 `mthreads-gmi` 的 Driver Version 与 CPU 平台（`amd64` vs `hygon`）拉取精确匹配的镜像。 | 若选用独立维护的模型专用标签镜像（如 `:qwen4-35b-a3b-fp8`、`:glm53-flash`），须核实其绑定的模型权重 revision，不宜混跑其他通用模型。 |
| **35** | 若目标机房为无外网隔离环境，在有网构建机加 `--network=host` 提前将模型烘焙进镜像（如 `mineru-models-download -s modelscope`）并 `docker save` 离线搬运。 | 离线容器启动时务必固化本地读取环境变量（如 `MINERU_MODEL_SOURCE=local`），避免框架启动时尝试访问外网校验元数据而超时。 |
| **36** | 在 `docker run` 中显式传入 `--runtime=mthreads`、`-e MTHREADS_VISIBLE_DEVICES=all`（或物理卡号列表 `0,1,2,3`）及 `-e MTHREADS_DRIVER_CAPABILITIES=all`（或 `compute,utility`）。 | 若在未装 `mt-container-toolkit` 的环境下裸挂（如部分 xLLM 或 S80 Ollama 方案），则须手动加 `--device=/dev/mtgpu0`（或 `/dev/mthreads`）、`--device=/dev/dri` 及 `--group-add video`。 |
| **37** | 按单机/多机场景精细裁决 **`--privileged`** 标志：多机 MCCL 通信或需全设备特权时开启；**单机启动 SGLang-MUSA 或需运行 `torch profiler` 时建议移除 `--privileged`**。 | **官方 FAQ 反直觉排障点**：容器处于 `--privileged` 特权模式时，SGLang 子进程对 MUSA GEMV/GEMM 自动调优探针会因权限环境状态异常报 `MUSA dense GEMV autotune profiler returned no GPU kernel time`，移除 `--privileged` 重建容器即可解决！ |
| **38** | 强制配置大共享内存与宿主 IPC/PID 空间：**`--shm-size=64g`**（8 卡重负载集群配 `128g`–`500g`）、**`--ipc=host`**、**`--pid=host`** 与 **`--pids-limit=65536`**。 | 共享内存过小或缺少 `--ipc=host` 会导致 vLLM 多进程执行器及 SGLang Worker 进程间通信崩溃，直接报 `Bus error` 或 `local proxy failed`。 |
| **39** | 启用 `--net host`、规范挂载目录（`-v /mnt/shared/models:/data/models -v /mnt/shared/workspace:/data/workspace`）并用 `sleep infinity` 保活容器。 | 多机 PD 分离容器可在启动脚本中配置容器内 `openssh-server` 监听高位端口（如官方约定的 **`62216`**），防止与宿主机默认 22 端口冲突。 |

### 阶段五（工序 40–49）：容器内六步体检、动态库修复与 Python 依赖防污染隔离

进入容器后切勿直接加载几十 GB 的业务模型，应先用 5 分钟跑完“六步体检”确认算子栈健康：

```bash
# 容器内 MUSA 六步体检一行脚本（系统 -> 包版本 -> 设备可见性 -> 真实 BF16 矩阵乘）
uname -a && musaInfo | head -n 20 && \
pip list | grep -iE "torch|musa|vllm|sglang|mate|triton|transformers" && \
python3 -c "
import torch, torch_musa
print('PyTorch:', torch.__version__, '| MUSA Available:', torch.musa.is_available(), '| Count:', torch.musa.device_count())
assert torch.musa.is_available() and torch.musa.device_count() > 0, 'MUSA GPU 未识别!'
x = torch.randn(1024, 1024, dtype=torch.bfloat16, device='musa')
print('BF16 MatMul Checksum:', (x @ x).float().sum().item())
"
```

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **40** | 执行 `docker exec -it <容器名> bash` 进入容器，运行 **`musaInfo`** 与 `musa_version_query` 检查容器内识别到的显卡名称与运行时版本。 | S4000 容器内 `musaInfo` 应输出 `MTT S4000`（S5000 输出 `MTT S5000`）；若报错，说明容器运行时挂载或用户态 `.so` 库存在断层。 |
| **41** | 若容器内识别不到 GPU 或提示缺少 `libmusa.so`，在宿主机**按容器镜像对应的 MUSA SDK 版本**补拷动态库，如：`docker cp /usr/lib/x86_64-linux-gnu/libmusa.so.5.2.0 <容器名>:/usr/lib/x86_64-linux-gnu/`。 | **极易拷错版本**：补拷哪个版本的 `libmusa.so.x.x.x` 必须对齐**容器内部 SDK 版本**（如 v0.31.0 拷 `5.2.0`，旧版 v0.24.1 拷 `4.3.5`），切勿按宿主机 `mthreads-gmi` 显示的 Linux Driver 号去选！ |
| **42** | 导出完整的 MUSA 动态库搜索路径：`export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-}`。 | 预防 `import torch_musa` 找不到 `mudnn.so`、`llama.cpp` 找不到 `libmusart.so` 以及第三方云平台默认环境变量路径冲突。 |
| **43** | 执行 `pip list \| grep -iE "musa\|torch\|vllm\|sglang\|mate\|triton"` 核验核心 Python 包标识。 | 确认适配包均带有 **`+musa`** 或摩尔线程定制版本后缀（如 `flash_attn_3 0.2.6+musa` / `0.2.9+musa`、`vllm 0.31.0rc1+musa`）。 |
| **44** | 严守包管理禁令：**禁止在现有容器内执行 `pip install -U vllm-musa`、`pip install torch` 或单独升级底层耦合依赖**。 | PyTorch、`torch_musa`、MATE、`torchada`、`tilelang_musa` 强耦合，常规 `pip` 命令会拉取公网 PyPI 原生包覆盖 `+musa` 版本直接导致 GPU 失效；版本升级须直接更换新版完整镜像。 |
| **45** | 若新模型（如 `Qwen3.5`）要求 `transformers` 5.2.0 及以上版本或需加装 `ms-swift`，必须建立继承系统底层包的隔离虚拟环境：`python -m venv --without-pip --system-site-packages /opt/venv_musa && source /opt/venv_musa/bin/activate`。 | 借此复用镜像内置的 `torch/torch_musa/deepspeed`，仅局部覆盖高层包；同时因基础镜像 `sglang` 依赖 `torchao 0.9.0`（而 `peft` 0.19+ 要求 `torchao` 0.16+），须显式锁定 **`pip install peft==0.18.1`** 防 LoRA 报错！ |
| **46** | 如需单独安装官方算子包装器（如 `mate`、`deep-gemm`、`flash_kda`），遵循**单索引源隔离规则**：`python -m pip install <pkg> --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple --trusted-host dl.mthreads.com`。 | 官方 MATE 文档强调：**每次 `pip install` 仅使用单一包索引源**，切勿在同一条命令中混用 MUSA 源与公网 PyPI 镜像，本地源码构建务必加 `--no-build-isolation --no-deps`。 |
| **47** | 执行 **`mate install-mubin-wheel`**（若无对应 wheel 则跑 `mate download-mubin`）预装匹配版本的离线二进制算子包，并运行 **`mate check`** 与 `mate list-mubins` 校验。 | 避免服务投产后在首次处理请求时触发懒加载（Lazy Artifact Download）联网下载算子失败。 |
| **48** | 验证进程级选卡变量：`MUSA_VISIBLE_DEVICES=0,1 python3 -c "import torch, torch_musa; print(torch.musa.device_count())"`，确认输出精确为 `2`。 | 牢记：**容器内应用与 `torch_musa` 只认 `MUSA_VISIBLE_DEVICES`**！若 `mthreads-gmi` 有卡但 `device_count()` 为 `0`，通常是宿主机驱动与容器 `torch_musa` 版本失配。 |
| **49** | 运行上方脚本中的**真实矩阵乘体检**（`x @ x`）并核验 `vllm --version`。 | 设备可见仅说明驱动就绪；只有跑通真实张量矩阵乘且结果非 `NaN`，才能确认 `muDNN` 算子库、显存分配器与精度支持完全正常。 |

### 阶段六（工序 50–59）：源码编译、算子补丁与 CUDA-to-MUSA 代码迁移（定制改造按需执行）

*注：直接使用官方预装镜像部署已支持模型的团队可跳过本阶段直达阶段七（工序 60）；需源码编译引擎、移植自定义 CUDA 项目或攻关未发版新模型的团队按以下 10 步执行。*

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **50** | 整备编译工具链：Conda 环境先更新 `conda install -y -c conda-forge "libstdcxx-ng=12.*" "libgcc-ng=12.*"`；确认 `mcc --version` 可用，开启 `VLLM_MUSA_USE_CCACHE=1` 加速构建。 | `mcc` 负责设备端代码，宿主端 C++（`CMAKE_CXX_COMPILER`）仍由系统 `g++` 编译（注意对齐 `libmusa.so` 的 GCC 11.3 ABI），**切勿将宿主 C++ 编译器设为 `mcc`**；原生链接需加 `-lmusart`。 |
| **51** | 源码构建 `vllm-musa` 拉取上游子模块时，利用内置 Git 代理变量 `VLLM_MUSA_GIT_PROXY="https://gh-proxy.org/"`（含 60 秒停滞检测与自动回退机制）。 | 解决国内机房直连 GitHub 浅克隆超时痛点；纯物理隔离内网则应提前配置内部 Git 镜像源或关闭联网拉取。 |
| **52** | 迁移自定义 PyTorch CUDA 代码时，在主入口最顶部（所有捕获 CUDA 符号的库导入之前）添加 `import torchada`（或将 `cuda` 替换为 `musa`、`nccl` 替换为 `mccl`）。 | **严禁在 `vllm-musa` 等多后端工程中全局设置 `TORCHADA_FORCE_CUDA_AVAILABLE=1`**；若需用 `@torch.compile`，应在 `import torchada` 前设 `TORCHADA_DYNAMO_TENSOR_IS_CUDA=1`。 |
| **53** | 编译安装 `vllm-musa` 时，设 `export VLLM_TARGET_DEVICE=musa MUSA_HOME=/usr/local/musa`，打出 Wheel 包后用 **`python -m pip install --no-deps --force-reinstall dist/vllm-*.whl`** 安装。 | **避坑**：切勿盲目执行旧分支默认 `bash build_musa.sh`，其依赖清单若写死标准 `torch==2.x.0` 会覆盖掉镜像预装的定制 PyTorch！ |
| **54** | 向 `vllm-musa` 贡献或维护补丁时，遵守四层 `1:1` 补丁规范（`00-foundation` 禁含模型名、`01-components`、`02-models`、`99-upstream`），用 `python tools/musa_sync.py sync-files` 导出并跑通离线 `check-series` / `verify`。 | 若在 `third_party/vllm` 内有未提交的本地修改直接编译，须传 `SKIP_THIRD_PARTY=1`，否则 `setup.py` 为保护开发者工作区会拒绝覆盖构建。 |
| **55** | 源码安装 SGLang 或更新 Triton 栈时，强制从 MUSA 源重装专用 Triton：`pip install --no-cache-dir --force-reinstall --no-deps --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple triton==3.2.0`，并验证 `import triton.backends.mtgpu`。 | 重装 `triton` 后**必须立即清理缓存 `rm -rf ~/.triton/cache/ && rm -rf /tmp/*`**，否则残留缓存会引发 Inductor 报 `unexpected keyword argument 'divisible_by_16'` 崩溃！ |
| **56** | 编译 AOT 内核或 `llama.cpp` 时显式锁定单一硬件架构号：S5000 SGLang AOT 设 `MTGPU_TARGET=mp_31`（MATE 设 `MATE_MUSA_ARCH_LIST="3.1"`）；S80 `llama.cpp` 传 `-DGGML_MUSA=ON -DMUSA_ARCHITECTURES="21"`。 | 不锁架构号会默认同时编译 `21, 22, 31` 全代际代码，导致编译耗时成倍增加且产物臃肿。 |
| **57** | 适配前沿自定义 Triton 算子时做好三项兼容：(1) 为 `triton.language.extra.cuda` 补空操作 Shim；(2) 用广播相等比较替代 Triton 3.2 缺失的 `tl.gather`；(3) W4A16 核在 `M > 64` 时固定 Tile 为 **`BLOCK_M=128, BLOCK_N=64, BLOCK_K=32`**。 | W4A16 在 `M > 64` 时若误配 `BLOCK_N=128` 或 `BLOCK_K` 不低于 `64` 会在 MUSA 上产生跨次不一致的 **`NaN`**；同时需结合硬件共享内存 Bank 数审慎选择 `BLOCK_SIZE`。 |
| **58** | 排查算子数据类型与高维注意力：将 GPU `float64` 归约/采样统一改为 `float32`；AMP 训练遇 `AvgPool2dBackward` 报错前先 `.float()`；遇 5D / 混合维度 SDPA 拦截时关闭融合注意力回退至手动 Einsum。 | MUSA 硬件与 `muDNN` 不支持通用 GPU `float64` 内核；自定义 C++ 算子若报 `undefined symbol`，可用 `c++filt` 解码并用 `ldd` 检查 `.mu` 源文件是否已加入 `CMakeLists.txt`。 |
| **59** | 使用 AI Coding Agent 在 root 容器内修改代码后，交接前必须运行 **`pre-commit run -a`**，并执行 `chown <宿主机UID>:<GID> <修改文件> && chmod ug+rw <修改文件>`（底层 Kernel 生成可结合开源 `MusaCoder` 辅助）。 | 恢复挂载目录文件属主与读写权限，防止宿主机非 root 开发者无法编辑保存被容器篡改权限的跟踪文件。 |

### 阶段七（工序 60–69）：模型权重获取、精度对齐与多模态依赖整备

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **60** | 优先通过魔搭社区（ModelScope）拉取权重至挂载盘：`modelscope download --model <Org>/<Model> --local_dir /data/models/<Model>`；部署 `DeepSeek-V4-Flash` 等模型时直接从 **ModelScope 摩尔线程官方组织页**下载定制 FP8 权重。 | 规避国内直连 HuggingFace 超时断流风险，并确保 FP8 权重的缩放因子元数据与 MUSA 推理引擎严格对齐。 |
| **61** | 复用本地既有权重时使用 `ln -s` 建立 `<Organization>/<Model>` 软链接，核验 `config.json`、`model.safetensors.index.json`、全部分片完整性及读取权限。 | 分片缺失或文件权限受限会导致数十 GB 权重读入内存最后一步反序列化崩溃。 |
| **62** | 按卡型选定最佳量化精度：S5000 首选 **原生 FP8（或 FlagOS FP4+FP8）**；S4000 (48GB) 35B 内选 **BF16 或 W8A8 INT8**（必要时采用 FP8 转 INT8 方案），70B 级选 **4-bit**；S80 (16GB) `llama.cpp` 优选 **`Q4_0`** 或 **`MXFP4`**；端侧 M1000 `llama.cpp` 优选 **`Q4_K`**。 | **切记区分 S80 与 M1000**：S80 上 `Q4_K_M` 比 `Q4_0` 实测慢 21%–24%，应避开 `Q4_K_M`；而端侧 M1000 的 `llama.cpp-musa` 专门针对 `Q4_K` 做了性能优化，应优先选 `Q4_K`。 |
| **63** | 在 `vLLM-MUSA` 部署 AWQ / GPTQ（W4A16）量化模型前，确认使用已包含完整 W4A16 修复的新版镜像（如 S5000 v0.28.0 正式更新版或 M1000 AIOS 1.4.1+），并在启动参数显式传 `--quantization awq` 或 `gptq`。 | 早期未合入修复的镜像加载 `auto_awq` 会抛 `Minimum capability: 75. Current capability: 31` 校验错误，遇此问题需升级完整镜像。 |
| **64** | 若对新模型执行自研流式 RTN INT4 量化（导出 `compressed-tensors` `pack-quantized` 格式），将有符号 `[-8, 7]` 打包进 `int32` 时**必须先加 `+8` 偏移：`q_i32 = (q.to(torch.int32) + 8) & 0xF`（`uint4b8` 编码）**，并移除 `weight_scale_inv`。 | 若按常规有符号补码 `q & 0xF` 裸打包而不加 `+8` 偏移，解量化时会出现全局数值偏移，实测模型输出会完全沦为乱码！ |
| **65** | 核查模型架构所需 `transformers` 版本（例如 `qwen2 / qwen3 / qwen3_5` 建议对齐 `transformers 5.x` 或官方镜像预置 `+musa` 补丁版）。 | 使用过旧的未适配 `transformers 4.x` 加载新架构模型会导致推理输出乱码（升级时务必遵循工序 45 的虚拟环境隔离法）。 |
| **66** | 安装多模态、OCR 与语音模型的专属外围包：(1) 视频推理必装 **`pip install decord`**；(2) `MinerU` 在引擎端与客户端**双侧均须装 `mineru-vl-utils`**；(3) `Whisper` 装 **`librosa`**；(4) `SmolVLM2` 装 **`num2words`**。 | 多模态容器漏装 `decord` 会导致处理视频文件时直接返回 **HTTP 502**；`MinerU` 仅单边装包会报缺失 Logits Processor 依赖。 |
| **67** | 显式控制思维链（Thinking Mode）与对话模板：无需推理思考过程时，vLLM 传 `--default-chat-template-kwargs '{"enable_thinking":false}'`（或挂载官方 `no-thinking` 模板）。 | 避免 Qwen 系列陷入 `/think` 无限输出循环或 S80 耗费大量时间生成冗长英文思考；注意 **`GLM-5.3` 免思考模式依赖 v0.28.0 Cookbook 专属模板**，不可混用其他版本模板。 |
| **68** | 在显存容量或带宽受限设备（如单卡 S80 16GB 或单卡 S4000 48GB）做模型选型时，优先评估**稀疏激活 MoE 架构**（如 `gpt-oss-20b`、`Qwen3.5/3.6-35B-A3B`）。 | 稀疏 MoE 单步仅激活少量专家权重且部分混合架构全注意力层占比极低（如 `Qwen3.6-35B-A3B` 128K BF16 KV 仅约 2.6 GB），在有限带宽和显存下兼具高吞吐与长上下文能力。 |
| **69** | 在推理启动环境中导出 `export SAFETENSORS_FAST_GPU=1` 与 `export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`。 | 加快权重加载进显存速度，并通过可扩展内存段降低长序列动态分配下的显存碎片化风险。 |

### 阶段八（工序 70–79）：单机推理服务首次拉起（Bring-up）与基础稳定性基线配置

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **70** | 启动前运行 `mthreads-gmi -pm` 核查并清理残留占卡进程，执行 `lsof -ti:<PORT> \| xargs -r kill -9` 释放目标端口及残留 Ray 守护进程。 | 异常退出的僵尸 Worker 会静默占用数十 GB 显存或端口，直接引发新启动的 `vllm serve` 报 OOM 或 Ray 端口冲突。 |
| **71** | 设置进程级运行环境变量：`export MUSA_VISIBLE_DEVICES=0,1`、`export VLLM_WORKER_MULTIPROC_METHOD=spawn`、`export VLLM_PLUGINS=musa,musa_custom_ops`（SGLang 设 `export SGLANG_USE_MUSA=1 MUSA_LAUNCH_BLOCKING=0`）。 | 若追求单机免手写 Docker 命令的一键拉起，也可直接在宿主机运行：`sudo musa-deploy --demo vllm_musa --model /path/to/model --network host -a="-tp 4" --docker-para="-e MUSA_VISIBLE_DEVICES=0,1,2,3" -f`。 |
| **72** | **首次拉起一律启用 Eager 模式完成功能冒烟**：vLLM 传 `--enforce-eager --trust-remote-code`，SGLang 传 `--disable-cuda-graph --trust-remote-code`。 | 先隔离图捕获与编译优化，快速验证权重、分词器与基础算子链路正常（避免自定义核在图捕获期抛 `capture_end` 干扰根因判断）。 |
| **73** | 按实际业务窗口设定 `--max-model-len`（如 `8192`）与初始保守显存水位 `--gpu-memory-utilization 0.80`–`0.85`（SGLang 设 `--mem-fraction-static 0.80`–`0.85`；端侧 32GB 遵循“精度优先、长度其次”）。 | **特殊模型例外**：部署 **`whisper-large-v3` 语音识别模型时切勿设置 `--max-model-len`**，官方兼容列表明确提示传入该参数会引发错误！ |
| **74** | 显式指定经过 MUSA 验证的注意力后端：vLLM 传 `--attention-config '{"backend":"FLASH_ATTN"}'`（多模态编码器传 `--mm-encoder-attn-backend TORCH_SDPA`）；SGLang 常规传 `--attention-backend fa3`，**跑 `GLM-5.3-Flash` 必须传 `--attention-backend musa_kda`**。 | 部署 `GLM-5.3-Flash` 若漏传 `musa_kda` 会回退至普通线性增长 KV Cache 导致长文本瞬间 OOM；跑 Diffusion 模型时日志提示从 `FLASH_ATTN` 自动转为 `TRITON_ATTN` 则属正常预期行为。 |
| **75** | 按卡型区分对待 **`--block-size`**：在 **MTT S4000** 上官方示例常传 `--block-size 32`（xLLM 推荐 `64`）；但在 **MTT S5000（vLLM-MUSA v0.28.0+）运行混合注意力模型时，不要手动指定 `--block-size`**！ | S5000 FAQ 专门提醒：混合注意力默认走 **64-token 块硬件快路径**，与显式传入的 `--block-size` 互斥，手动指定会关闭快路径并触发降速告警！ |
| **76** | 配置单机多卡并行度：稠密模型配 `--tensor-parallel-size <N>`（S4000 多卡可加 `--disable-custom-all-reduce`）；**大参数 MoE 在 SGLang 下须同时开启 `--tp-size 8 --ep-size 8`**。 | 320B 级 MoE 若只设 TP 不设 EP（专家并行），活跃专家权重无法跨卡切分，启动加载期即会发生单卡显存溢出。 |
| **77** | 绑定近端 CPU NUMA 亲和性与高性能分词器：使用 `numactl --cpunodebind=0 --membind=0`、`export OMP_NUM_THREADS=8`、`export TOKENIZERS_PARALLELISM=false`，SGLang 传 `--tokenizer-backend fastokens`。 | 规避多路服务器跨 NUMA 节点内存访问延迟，消除高并发请求下的 CPU 分词排队瓶颈。 |
| **78** | 对接 FastAPI、Gradio 或 MinerU Web 服务时，**避免在 Web 业务进程内直接嵌入早期 vLLM 异步引擎（`AsyncEngine`）**，统一采用独立推理 Server + `http-client` 架构。 | 彻底隔离推理引擎多进程调度与上层 Python Web 异步事件循环的兼容性冲突。 |
| **79** | 将推理服务（如 S80 `llama-server -ngl 99`）封装为宿主机 `systemd` 服务时，在 `.service` 配置中**显式指定 `User=root` 与 `Environment=LD_LIBRARY_PATH=/usr/local/musa/lib`**（推荐加 `--no-warmup`）。 | 防止 `systemd` 丢失 MUSA 库路径或因普通用户权限触发 `CreatePlatform failed!`；务必确认 `-ngl 99` 已将模型层全量卸载至 GPU（若退化至 CPU 仅剩 1–2 tok/s）。 |

### 阶段九（工序 80–89）：性能深度压榨（图捕获、投机采样与多机 PD 分离集群）

多机 PD 分离部署前，须在各节点运行官方 RDMA 高速网卡自动探测脚本，避免手工绑定错误网卡：

```bash
# 自动筛选状态为 Up 且速率为 200Gb/400Gb 的 RDMA (IB/RoCE) 设备并导出给 SGLang 与 MCCL
IB_DEVS=()
for dev in /sys/class/infiniband/*; do
  [[ -e "$dev" ]] |

| continue
  ibdev=$(basename "$dev")
  [[ "$ibdev" == *bond* ]] && continue
  for port in "$dev"/ports/*; do
    rate=$(cat "$port/rate" 2>/dev/null |

| true)
    state=$(cat "$port/state" 2>/dev/null |

| true)
    if [[ "$state" == 4* && ( "$rate" == *"200 Gb"* |

| "$rate" == *"400 Gb"* ) ]]; then
      IB_DEVS+=("$ibdev")
      break
    fi
  done
done
export SGLANG_DISAGGREGATION_IB_DEVICES=$(printf "%s\n" "${IB_DEVS[@]}" | sort -V | uniq | paste -sd, -)
export MCCL_IB_HCA="$SGLANG_DISAGGREGATION_IB_DEVICES"
echo "Detected RDMA HCAs: $MCCL_IB_HCA"
```

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **80** | Eager 冒烟验证无误后，去掉 `--enforce-eager` 开启图捕获：vLLM S5000 配 `--compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,...,512]}'`（S4000 可配 `VLLM_COMPILE` + `FULL_AND_PIECEWISE`）；SGLang Decode 配 `--cuda-graph-bs $(seq 1 64)`；`llama.cpp` 编译开 `-DGGML_MUSA_GRAPHS=ON`。 | 若在关闭 MTP 的高并发场景（如 `DeepSeek-V4-Flash-Base`）发生图捕获显存不足，应**同时下调 `--max-num-seqs` 与图捕获尺寸上限**，再按并发重调 `--max-num-batched-tokens`。 |
| **81** | 对启用 `PIECEWISE` 图捕获的量化模型保留原生自定义算子自动保护（**切勿强设 `VLLM_MUSA_CUSTOM_OP_USE_NATIVE=0`**）；对 Diffusion 多步去噪负载优先测试区域静态 `torch.compile`。 | 强关量化分段图的原生算子路径会破坏 FP8 缓冲区生命周期；而在多模态去噪场景下，区域静态编译比全图重放开销更低。 |
| **82** | 按官方 Recipe 开启 MUSA 算子加速特性：导出 `export MUSA_ENABLE_LLC_OPT=1 VLLM_PATCH_MUSA_CUSTOM_OPS=1 SGLANG_USE_MUSA_FUSED_KERNEL=1`；S5000 跑 DS-V4 / GLM-5.x 稀疏 MLA 时可按配方启用 `--sparse-indexer-topk-backend deep_select`、MATE DeepGEMM 与 `ShardQ`。 | 覆盖默认算子变量（如 `VLLM_USE_DEEP_GEMM` 或 `--kernel-config`）前务必以对应模型 Cookbook Recipe 为准，任何开关变更后须重新做语义回归测试。 |
| **83** | 启用投机解码提升解码吞吐：vLLM Qwen3.5/3.6 传 `--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'`；SGLang Qwen3.5 传 `--speculative-algorithm NEXTN`；DS-V4 Decode 传 `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`。 | **布局约束**：使用 `EagleDeepSeekMTPModel` 时，其草稿循环不传递序列并行（Sequence-Parallel）布局，**切勿在开启序列并行的 MoE 层之后堆叠多层草稿层**！ |
| **84** | 多机集群严格分离“RDMA 数据面”与“以太控制面”：用上方脚本检出 200G/400G RoCE/IB 网卡赋给 `--disaggregation-ib-device` 与 `MCCL_IB_HCA`（配 `MCCL_PROTOS=2 MCCL_IB_GID_INDEX=3 MCCL_NET_SHARED_BUFFERS=0`），并将 25G 及以上速率业务以太网卡（如 `bond0`）显式赋给 **`export MCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0 TP_SOCKET_IFNAME=bond0`**。 | 多网卡容器若不显式指定 `MCCL_SOCKET_IFNAME`，MCCL 握手极易选错不可达虚拟网卡导致卡死或报 `Bootstrap: no socket interface found`；同时**切勿在无 RDMA 的普通 25GbE TCP 网络上部署跨机 PD 分离**。 |
| **85** | 核查多机集群各节点 `hostname` 唯一性、IP 排序与容器 SSH 端口：确保 `hostfile` 首行 IP 为执行 `run.sh` 的操作节点，且无其他容器抢占 SSH 端口（如 `62216` 或 Ray `62262`）。 | **极隐蔽故障**：若克隆机器 `hostname` 相同（NVSHMEM 日志中 `host name hash` 一致），会导致 `mtshmem failed to open shared memory slab` 进而引发 DeepEP Dispatch 报错；端口 `62262` 冲突则会导致 Ray 误报 GPU 数量不足！ |
| **86** | 配置 PD 分离非对称参数：Prefill 节点传 `--disaggregation-mode prefill --disable-cuda-graph --moe-a2a-backend deepep --deepep-mode normal`（挂载 `deepep.config` 限 60 SMs）；Decode 节点传 `--disaggregation-mode decode --cuda-graph-bs 1..32 --deepep-mode low_latency`（开 `Attn DP + MoE EP`）。 | Prefill 与 Decode **必须处于完全一致的上下文档位（CTX Tier）与 KV `dtype`**；若线上突遇 DeepEP `low_latency` 报 `IBGDA init failed` 或 `Segfault`，应立即通过命令行参数改 `--deepep-mode normal` 恢复服务（设环境变量 `DEEPEP_MODE` 无效），再排查 `mtgpu.conf` 与 RDMA 链路。 |
| **87** | 面向大参数 MoE 生产流量，先开启 `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` 用真实业务分布录制专家均衡权重文件 **`EPLB_FILE`**，上线时传入 `--init-expert-location`。 | 测试集预录的 `EPLB_FILE` 未必契合自有业务流量；尚未完成自有流量录制前，可删去 `EPLB_FILE` 变量与 `--init-expert-location` 参数运行默认路由。 |
| **88** | 长上下文高并发场景开启 L2/L3 分级缓存：Prefill 节点加 `--enable-hierarchical-cache --hicache-ratio 2 --hicache-io-backend kernel --hicache-mem-layout page_first` 启用 L2 主机缓存；按需启动 `mooncake_master` 并加 `--hicache-storage-backend mooncake` 挂载 L3 缓存池。 | 注意宿主机内存预算：例如 `DeepSeek-V4-Flash-0731` 的 128K 1P1D Mooncake 部署要求约 **400 GiB 空闲宿主机 DRAM** 及 SSD Offload 目录，启动日志出现 `Mooncake store warmup successfully` 方代表就绪。 |
| **89** | 拉起 `sglang_router.launch_router --pd-disaggregation --mini-lb --worker-startup-timeout-secs 600` 聚合 Prefill 与 Decode 节点（或在具备高速 RoCE 的异构集群评估 `S5000 Prefill + H200 Decode` 架构）。 | **日志判读准则**：PD 分离启动期出现 `warm Up Failed, status code: 400` 属预期现象（空预热请求无参数）；只要看到 **`The server is fired up and ready to roll!`** 且 `/health` 返回 200 即为成功。若因超大权重加载慢导致 Router 600s 先超时，待 P/D `/health` 正常后单独重启 Router 即可。 |

### 阶段十（工序 90–99）：功能语义验收、性能压测闭环、Coding 工具接入与长效运维

| 工序 | 核心操作指令与执行方法（怎么做） | 踩坑预警与底层约束（值得注意的地方） |
| :--- | :--- | :--- |
| **90** | 执行 `curl -sS http://127.0.0.1:<PORT>/v1/models` 核验服务注册名，随后以 **`"temperature": 0`** 发送短问答及 2K+ 长文本续写请求做确定性语义验收。 | 切勿仅凭首词正确即放行上线！必须核验长文本后半段有无循环复读、乱码或 `NaN`（FP8、MTP 与图捕获路径对权重版本和输入 Shape 高度敏感，投产前必做真实语义检查）。 |
| **91** | 多模态视觉模型验收时，优先使用官方 FAQ 推荐的**本地“四色块标准示例图”**测试图文问答接口。 | 若文本对话正常但识图结果异常，四色块测试可快速定位故障是出在“图片输入编码传输链路”还是“模型视觉算子推理侧”。 |
| **92** | 执行标准化吞吐与时延压测：S4000 vLLM 使用内置 **`vllm-perf <Model> --max-concurrency=1 --port=<PORT>`** 或 `bash /workspace/query.sh`（报告存于 `/workspace/bench_log`）；SGLang 用 `python -m sglang.bench_serving`；端侧用 `llama-bench`。 | 评测纯粹硬件吞吐（不含缓存命中）时，须在 Prefill 启动项加 `--disable-radix-cache`（vLLM 加 `--no-enable-prefix-caching`）并在测试前清理缓存，防止前缀复用虚增指标。 |
| **93** | 执行 32K–128K 长输入并发稳态压测，同时开启硬件毫秒级/秒级遥测：**`mthreads-gmi -q -d MEMORY,UTILIZATION,POWER,TEMPERATURE --json`** 或 `mthreads-gmi -q -l 1`。 | 重点核验：(1) `musa_kda` 模型在 32K 输入下的显存占用应与 1K 输入基本相当；(2) 监控 `THERMAL_SLOWDOWN_STATS` 与时钟频率，确认满载下无过热降频。 |
| **94** | 多机 PD 分离压测时持续监控 Mooncake KV 传输引擎速率与健康日志。 | 若日志报 `remote mooncake session is not alive` 或 `Failed to get kvcache from prefill instance` 且传输吞吐持续低于 **GB/s** 级，须立即核查所有节点是否位于**同一 RDMA 子网**并排查故障光模块/交换机端口。 |
| **95** | 在推理引擎前部署统一 API 网关，按角色拆分独立 API Key（如 `mt-inference`、`mt-agent`、`mt-verify`），将密钥存于 `.gitignore` 保护的 `.env` 或密钥管理服务中。 | 注意前置网关通常会拦截空鉴权头返回 `401 Unauthorized`，客户端即使调用免校验的本地 SGLang/vLLM，也应统一传入非空占位 Key（如 `api_key="EMPTY"`）。 |
| **96** | 将自建 MUSA 推理服务（或摩尔线程官方 AI Coding Plan / `x claude mt`）接入 Claude Code、Cursor、Cline、Codex、OpenCode 时，先执行 `unset HTTP_PROXY HTTPS_PROXY`，清理残留 OAuth 登录态并仅保留单一鉴权环境变量。 | **防 404/401 三要素**：(1) Cline/Codex/Claude Code 的 `Base URL` **末尾切勿手动多加 `/v1`**；(2) Model ID **严格区分大小写并与控制台原始 ID 完全一致**；(3) Claude Code 切勿同时混设 `ANTHROPIC_AUTH_TOKEN` 与 `ANTHROPIC_API_KEY`（命令行发中文 payload 用 `curl --data-binary @file` 防编码乱码）。 |
| **97** | 对接入的 AI Coding 工具执行**“三级闭环验证”**：一级裸 `curl` 测接口连通；二级询问仓库专属结构验证本地文件读取权限；三级下发“运行单测并修复失败项”验证终端调用闭环。 | 将一级最小 `curl` 探测脚本集成进团队 CI/CD 冒烟流水线，以便在密钥失效或服务端异常时自动预警。 |
| **98** | 单机多模型共存场景下，严格实行**“一模型一独立容器、固定镜像 Digest、按需启停”**管理，并将每次稳定投产的环境变量（`.env`）与完整启动参数（`.cmd`）自动落盘归档。 | 杜绝多项目混改同一全局 Python 环境，防止闲置模型抢占显存引发核心业务突发 OOM。 |
| **99** | 固化疑难故障兜底排障 SOP：线上若遇偶发异步内核报错或疑似显存越界，在隔离测试容器开启 **`MUSA_LAUNCH_BLOCKING=1`**（定位同步报错算子）或用 **`mate guard-run --mode tail -- <CMD>`**（定位显存越界读写）提取最小复现用例。 | 汇总未截断完整报错堆栈、`mthreads-gmi` 输出、`pip list \| grep musa` 清单与最小复现脚本，优先通过 `docs.mthreads.com` 右下角官方 **AI 文档助手**检索内部知识库，或向 GitHub `MooreThreads/vllm-musa`、`torch_musa` 提交标准化 Issue 闭环。 |

---

## 六、 核心官方文档与实战参考链接索引

- **摩尔线程 vLLM-MUSA 官方指南（S5000 / S4000）**：
  - S5000 环境准备与发布说明：[https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S5000/environment_setup/](https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S5000/environment_setup/)
  - S4000 使用指南与 FAQ：[https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S4000/](https://docs.mthreads.com/vllm-musa/vllm-musa-doc-online/S4000/)
- **摩尔线程 SGLang-MUSA 官方指南（PD 分离 / DeepEP / HiCache）**：[https://docs.mthreads.com/sglang-musa/sglang-musa-doc-online/](https://docs.mthreads.com/sglang-musa/sglang-musa-doc-online/)
- **云原生容器套件（MT Container Toolkit）安装指南**：[https://docs.mthreads.com/cloud-native/cloud-native-doc-online/install_guide/container_install/](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/install_guide/container_install/)
- **单机一键部署工具 `musa-deploy` 文档**：[https://docs.mthreads.com/musa-deploy/musa-deploy-doc-online/user_guide/integrated_machine_deploy_vllm_musa/](https://docs.mthreads.com/musa-deploy/musa-deploy-doc-online/user_guide/integrated_machine_deploy_vllm_musa/)
- **摩尔线程开源核心仓库与算子文档**：
  - `vllm-musa`（含 `AGENTS.md` 与 `configuration.md`）：[https://github.com/MooreThreads/vllm-musa](https://github.com/MooreThreads/vllm-musa)
  - `MATE`（MUSA AI Tensor Engine）：[https://github.com/MooreThreads/mate](https://github.com/MooreThreads/mate) / [https://mate-docs.mthreads.com/latest/install.html](https://mate-docs.mthreads.com/latest/install.html)
  - `torchada`（CUDA-to-MUSA 运行时无侵入兼容层）：[https://github.com/MooreThreads/torchada](https://github.com/MooreThreads/torchada)
- **联合开源生态与代表性技术实测**：
  - Datawhale `self-llm` MUSA 专区：[https://github.com/datawhalechina/self-llm/blob/master/support_model_musa.md](https://github.com/datawhalechina/self-llm/blob/master/support_model_musa.md)
  - `ms-swift` MUSA 最佳实践：[https://swift.readthedocs.io/zh-cn/latest/BestPractices/MUSA-support.html](https://swift.readthedocs.io/zh-cn/latest/BestPractices/MUSA-support.html)
  - vLLM 官方博客（8 卡 MTT S5000 `MAGI-2 Preview` 性能调优实录）：[https://vllm.ai/blog/2026-10-12-magi2-preview-musa](https://vllm.ai/blog/2026-10-12-magi2-preview-musa)
  - 阿里云开发者社区（MTT S5000 + H200 异构 PD 分离生产实践）：[https://developer.aliyun.com/article/1804261](https://developer.aliyun.com/article/1804261)