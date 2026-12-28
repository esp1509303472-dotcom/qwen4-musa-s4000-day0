name: Hardware adaptation / benchmark report
description: Share benchmark results or adaptation notes from another MUSA GPU or topology
labels: ["benchmark", "hardware"]
---

## Hardware & Topology
- GPU model & count:
- Interconnect (PCIe Gen / MTLink / NUMA layout):
- Host CPU & RAM:
- MUSA Toolkit / driver / vLLM version:

## Configuration
- Quantization (`W4A16` / `BF16`):
- KV dtype (`auto` BF16 / `fp8`):
- `--max-model-len`, `--gpu-memory-utilization`, `--max-num-batched-tokens`:
- `MTP k` & capture sizes:

## Measured results (`eval/eval_qwen4.py`)
- `smoke`:
- `ttft` (1K / 32K p50 ms):
- `throughput` (steady-window tok/s, E2E tok/s, TPOT p50 ms, success/fail):
- `mthreads-gmi` mean/peak util & peak memory:

## Notes / dead ends encountered
Anything that worked unexpectedly well or broke on your hardware.
