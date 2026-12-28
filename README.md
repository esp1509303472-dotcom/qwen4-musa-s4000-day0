<div align="center">

<img src="assets/banner.svg" alt="qwen4-musa-s4000-day0 banner" width="100%" />

<br />

<!-- Language switcher buttons -->
<p>
  <a href="README.md"><img src="https://img.shields.io/badge/English-Active-FF5A1F?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-Switch-1E293B?style=for-the-badge" alt="简体中文" /></a>
  <a href="README.fr.md"><img src="https://img.shields.io/badge/Fran%C3%A7ais-Switch-1E293B?style=for-the-badge" alt="Français" /></a>
  <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-Switch-1E293B?style=for-the-badge" alt="日本語" /></a>
  <a href="README.ru.md"><img src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-Switch-1E293B?style=for-the-badge" alt="Русский" /></a>
</p>

<!-- Status badges -->
<p>
  <img src="https://img.shields.io/badge/Kernels-13_native_mcc-6366F1?style=flat-square" alt="13 native mcc kernels" />
  <img src="https://img.shields.io/badge/GPU-4%C3%97_MTT_S4000_(mp__22)-FF5A1F?style=flat-square" alt="4x MTT S4000" />
  <img src="https://img.shields.io/badge/MUSA-5.2.0-00A8CC?style=flat-square" alt="MUSA 5.2.0" />
  <img src="https://img.shields.io/badge/vLLM-0.32.1-3B82F6?style=flat-square" alt="vLLM 0.32.1" />
  <img src="https://img.shields.io/badge/Decode-1067%E2%80%931080_tok%2Fs-10B981?style=flat-square" alt="Decode Throughput" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0_(No_Claude)-E11D48?style=flat-square" alt="MITNC-1.0" /></a>
</p>

<p><strong>Zero-invasive Day-0 deployment plugin, native <code>mcc --offload-arch=mp_22</code> WMMA kernels, and reproducible 4-GPU bring-up notes for running <code>Qwen4-35B-A3B</code> on Moore Threads MTT S4000.</strong></p>

</div>

---

## Why This Repo Exists

Bringing up a brand-new hybrid-architecture LLM (`Qwen4-35B-A3B`: 30 GDN + 10 QSA + 40 MoE + 38 GiB PLE + MTP draft) on **4× Moore Threads MTT S4000 (48 GiB, `mp_22` / QY2, PCIe Gen5 x16, no MTLink)** hits a long list of undocumented hardware, compiler, and runtime pitfalls.

This repository packages what actually worked — without patching a single line inside `site-packages/vllm` or modifying model shards — taking 64-concurrency steady-window decode throughput from **`381.14 tok/s`** (BF16 eager baseline) to **`1,067.38 tok/s`** (`1000 in / 1000 out`, BF16 KV) and **`1,080.07 tok/s`** (`512 out`, FP8 KV), while cutting `32K` TTFT `p50` from **`27.04 s`** down to **`18.94 s`** (`1.43×` faster).

> **Honest engineering note:** Our original internal acceptance bar was `1,200 tok/s`. On 4× PCIe-only S4000 cards we reached **`1,067.38 tok/s`** (strict `1K/1K`) / **`1,080.07 tok/s`** (`512 out`) with all 4 GPUs saturated at **`90.8–91.0%` mean / `99%` peak utilization**. Both wins and dead ends are documented verbatim with raw logs in [`benchmarks/logs/`](benchmarks/logs/).

---

## Highlights & Performance

<p align="center">
  <img src="assets/benchmarks.svg" alt="Benchmark progression and latency breakdown" width="100%" />
</p>

| Metric | BF16 Eager Baseline | Final Default (BF16 KV) | Optional FP8 KV Mode |
| --- | ---: | ---: | ---: |
| Model & Parallelism | `TP=4` BF16 | `TP=4` W4A16 (group-64) | `TP=4` W4A16 + FP8 e4m3 KV |
| Max Context / KV Pool | — | `40,960` (~`1.91–1.97M` tokens) | `69,632` |
| `smoke` (determinism + long text) | PASS | **PASS** | **PASS** |
| `1K` TTFT `p50` (`1024` tokens) | — | **`572.82 ms`** (diff = 0) | — |
| `32K` TTFT `p50` (`32768` tokens) | `27,037.46 ms` (early graph) | **`18,940.71 ms`** (`1.43×`) | — |
| 64-conc Steady Decode (`tok/s`) | `381.14` | **`1,067.38`** (`1K in / 1K out`) | **`1,080.07`** (`512 out`) / **`1,061.43`** (`1K/1.5K`) |
| 64-conc E2E Output (`tok/s`) | `345.23` | **`826.44`** | **`846.64`** |
| Per-Stream `TPOT p50` | `168.06 ms` | **`59.93 ms`** | **`59.11 ms`** |
| Success Rate | 64 / 64 | **64 / 64** | **64 / 64** |

Full ablation table (16+ measured steps): [`benchmarks/leaderboard.md`](benchmarks/leaderboard.md).

---

## Architecture & Native Kernels

<p align="center">
  <img src="assets/architecture.svg" alt="Architecture diagram" width="100%" />
</p>

All optimizations load through vLLM's `vllm.general_plugins` entry point (`src/qwen4_musa/`):

- **MoE & Router (`moe_w4a16_bm8.mu`, `router_fusion.mu`, `shared_expert_small.mu`)**: Breaks the closed-source `S4000_ops` `BM=32` floor (which wastes `5.3×` rows when 192×8 routes spread over 256 experts). Uses `BM=8` W4A16 with FP32 scales up to `MAX_M=4096`, merges gate + shared-expert projections into a single `[528, 2048]` GEMM, and fuses `E=256` Top-8 softmax + SwiGLU.
- **QSA Sparse Attention (`qsa_sparse_wmma.mu`, `qsa_score_wmma.mu`, `qsa_epilogue_fp8.mu`)**: 4 warp-groups (512 threads) with device-side `<=2048` dense / `>2048` sparse branching inside MUSA Graph (eliminating the `~350 tok/s` eager cliff). Uses a 256-entry SMEM lookup table for exact `OCP e4m3fn -> BF16` decoding (`max_abs = 0.0`) to bypass `ld.lld` relocation failures on Triton `tl.float8e4nv`. Supports compressed pages `72/136/144/288/544/576`.
- **GDN Linear Attention (`gdn_decode_bf16.cu`)**: Switches recurrent state to BF16 (`mamba_ssm_dtype=bfloat16`) and fuses conv1d update + 128-bit `uint4` delta recurrence + `RMSNormGated` into a single launch (`208.9 µs/layer` at `M=192`).
- **HyperConnection (`hc_wmma_lane.mu`, `hc_fused_large.mu`)**: Replaces slow `mtmusa::wmma::store_matrix_sync` generic address-space branches (~1,350 cycles each) with lane-packed SMEM + direct register stores, cutting 81 HC sites at `M=192` from **`193.01 µs`** to **`133.49 µs`** (`max_abs = 0.0`).
- **MTP `k=2`, Barrier-Class Alignment & Host Tuning**: `target_only` selective graph sync (`+58.1 tok/s`), fused draft prenorm (`draft_prenorm.mu`), 1D TP-local greedy argmax (`>99.9%` less PCIe `all_gather` volume), `-DMUSA_BARRIER_ALIGN=1` dummy barrier guard removing the `~19 µs` barrier/non-barrier switch stall on `mp_22`, per-PID `TMPDIR` isolation, and `NUMA node0` physical-core pinning (`CPUs 0–29`, excluding HT siblings).

---

## Key `mp_22` Hardware & Compiler Findings

Read the full write-up in [`docs/hardware_findings.md`](docs/hardware_findings.md):

1. **128-thread warps, `num_warps <= 8`, `~72 KiB` SMEM**: CUDA-style `num_warps=16/32` configs are silently clamped.
2. **`~19 µs` barrier-class transition stall**: Adjacent kernels with different `.has_barrier` metadata pay `18.8–19.5 µs` per switch during MUSA Graph replay. Reproducible with [`probes/barrier_class_probe.mu`](probes/barrier_class_probe.mu).
3. **`store_matrix_sync` LLVM IR branch overhead**: Generic pointer checks consume up to `56%` of narrow HC kernels. Register layout probe: [`probes/wmma_acc_map.mu`](probes/wmma_acc_map.mu).
4. **Triton `tl.float8e4nv` link error**: Fails `ld.lld` (`R_MTGPU_REL32_DWORD` against `__mt_tt_f32_to_e4m3`); fixed via 512-byte SMEM LUT.
5. **Pageable-host PLE snapshots**: On MUSA, `get_accelerator_view_from_cpu_tensor()` snapshots zero pages during `__init__` before `load_weights()`; refreshed post-load in `src/qwen4_musa/__init__.py`.
6. **Container `pids.max=2048` limit**: MCCL keeps `203–261` helper threads per worker (~`1,044` for 4 GPUs), requiring `OMP/MKL/OPENBLAS/RAYON_NUM_THREADS=1`.

---

## Quick Start (MUSA 5.2.0 Container)

> **Tested baseline:** `registry.mthreads.com/mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0` (`vLLM 0.32.1.dev77+g56e3396cea`, `mcc 5.2.0`, 4× MTT S4000 48 GiB). **Do not** run bare `pip install` upgrades that overwrite `+musa` wheels.

```bash
# 1. Clone and install plugin (editable, zero deps)
git clone https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0.git
cd qwen4-musa-s4000-day0
source scripts/musa_env.sh
pip install --no-build-isolation --no-deps -e .

# 2. Verify 4 GPUs and MCCL all-reduce
python3 scripts/healthcheck.py

# 3. Build all native mp_22 kernels (standard + barrier-aligned variants)
bash build.sh

# 4. Quantize Qwen4-35B-A3B routed MoE experts BF16 -> W4A16 (group-64)
#    (Model weights are NOT included in this repo.)
MODEL_SRC=/path/to/Qwen4-35B-A3B \
MODEL_DST=/path/to/Qwen4-35B-A3B-W4A16 \
python3 scripts/convert_w4a16.py

# 5. Launch OpenAI-compatible server on 0.0.0.0:8000 (dry-run first to inspect args)
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 DRY_RUN=1 bash scripts/launch.sh
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 bash scripts/launch.sh
```

> **Production headroom tip:** Under back-to-back `32K TTFT` → `64-conc 1K/1K` stress tests, `GPU_MEM_UTIL=0.88` left tight allocator margin (~62 MiB OOM once before restart). For long-running deployments, set `GPU_MEM_UTIL=0.86`.

### Optional FP8 KV Mode (Higher Short-Context Peak & 2× KV Pool)

```bash
MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16 \
KV_DTYPE=fp8 MAX_MODEL_LEN=69632 GPU_MEM_UTIL=0.935 \
MAX_NUM_BATCHED_TOKENS=2048 QWEN4_QSA_KV8BIT=1 \
bash scripts/launch.sh
```

### Reproducing the Exact Benchmarks

```bash
# 1. Smoke (models, temp=0 determinism, long coherence)
python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B smoke

# 2. TTFT at exact 1K (1024) and 32K (32768) input tokens
python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B \
  ttft --sizes 1024,32768 --concurrency 1 --warmup 1 --rounds-1k 5 --rounds-32k 3

# 3. 64-concurrency steady-window decode (1000 in / 1000 out, usage.completion_tokens)
python3 eval/eval_qwen4.py --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B --model-dir /path/to/Qwen4-35B-A3B \
  throughput --concurrency 64 --input-min 1000 --input-max 1000 \
  --max-tokens 1000 --ignore-eos --min-decode-tps 1200
```

---

## Repository Structure

```text
├── assets/                   # Vector banner, architecture diagram, benchmark chart
├── benchmarks/
│   ├── leaderboard.md        # Full ablation timeline & rejected hypotheses
│   ├── logs/                 # Curated real mthreads-gmi / eval_qwen4.py logs
│   └── results/              # Exact JSON summaries from final BF16 KV run
├── docs/
│   ├── hardware_findings.md  # mp_22 warp/WMMA/barrier-class/FP8 LUT/cgroup notes
│   ├── negative_results.md   # Why EP4, DP2×TP2, DP4×TP1, W8A8, PLE_PINNED failed
│   ├── day0_playbook.md      # Reusable checklist for porting new models to MUSA
│   ├── architecture.md       # Deep technical architecture write-up (中文)
│   ├── evaluation_report.md  # Full benchmark & GPU telemetry report (中文)
│   ├── subsystems/           # 22 deep-dive kernel, memory, MCCL & audit reports
│   └── research/             # Moore Threads deployment ecosystem survey (98 KB)
├── tests/                    # 200+ subsystem correctness tests, graph-replay & microbenches
├── research/                 # 900+ iterative kernel evolution & negative-result sources
├── eval/eval_qwen4.py        # Smoke / exact-aligned TTFT / 64-conc throughput suite
├── probes/                   # Standalone mp_22 barrier, WMMA map & MCCL microbenchmarks
├── scripts/                  # musa_env, serve_env, launch, NUMA pinner, converters & tools/
├── src/qwen4_musa/
│   ├── __init__.py           # vllm.general_plugins entry point & runtime aliases
│   ├── paths.py              # Relative path resolver for compiled .so libraries
│   ├── kernels/              # 13 clean mcc (--offload-arch=mp_22) C++/MUSA sources
│   └── patches/              # Zero-invasive runtime hooks & ctypes wrappers
├── build.sh                  # Compiles all standard + barrier-aligned .so libraries
└── pyproject.toml            # Editable Python packaging
```

## Full Archive & Prebuilt `mp_22` Binaries

- **312 sanitized experiment logs (`18.3 MB`)**: [`benchmarks/logs/INDEX.md`](benchmarks/logs/INDEX.md) — baseline, MTP/graph, W4A16/W8A8, DP/EP/TP sweeps, kernel progression, and final `mthreads-gmi` telemetry.
- **22 subsystem reports + 98 KB ecosystem survey**: [`docs/subsystems/README.md`](docs/subsystems/README.md) and [`docs/research/musa_deployment_survey.md`](docs/research/musa_deployment_survey.md).
- **200+ test/validator scripts**: [`tests/README.md`](tests/README.md).
- **900+ kernel evolution & dead-end sources**: [`research/README.md`](research/README.md).
- **Prebuilt `mp_22` `.so` libraries (GitHub Release)**: [Releases · `v0.1.0-day0`](https://github.com/esp1509303472-dotcom/qwen4-musa-s4000-day0/releases/tag/v0.1.0-day0) (`qwen4-musa-mp22-prebuilt-v0.1.0.tar.gz`, all 19 verified shared libraries + `SHA256SUMS.txt`).

---

## What Didn't Work (Save Yourself the GPU Hours)

Quick highlights — details and math in [`docs/negative_results.md`](docs/negative_results.md):

- **`DP=2×TP=2` (`635.26 tok/s`)**, **`DP=4×TP=1` (`540.30 tok/s`)**, **`EP=4` (`638.02 tok/s`)** — Poisson routing hits most experts even at smaller batch sizes, blowing up local padded tile work vs single-instance `TP=4`.
- **vLLM built-in Triton `WNA16` (`296.39 tok/s`)** and **`W8A8 INT8` TileLang (`569.07 tok/s`)**.
- **`MTP k=3` (`652.03 tok/s`)** — 3rd draft token acceptance drops to `~0.25`.
- **Custom all-reduce (`0.262 ms/op`)** — slower than MCCL LL Tree (`0.210 ms/op`).
- **`QWEN4_PLE_PINNED=1`** — zero-copy host lookup across PCIe hurts both TTFT and steady decode (~`16–25 tok/s` regression).

---

## License

This project is licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, template by The Shop).

> **Note:** MITNC-1.0 grants permissive MIT-style rights to everyone **except** Anthropic, PBC, its affiliates, employees/contractors acting for it, and its models/crawlers/pipelines (including Claude, Claude Code, and ClaudeBot). Because it excludes a specific entity, it is legally classified as **source-available** rather than OSI-approved open source.
> Model weights and upstream Qwen4 tokenizer/code artifacts are **not** redistributed in this repository; please obtain them from their official release channels under their own licenses.
