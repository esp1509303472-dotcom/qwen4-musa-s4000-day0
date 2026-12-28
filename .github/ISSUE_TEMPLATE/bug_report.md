name: Bug report
description: Report a crash, wrong output, or regression in the plugin or kernels
labels: ["bug"]
---

## Environment
- GPU model & count (e.g. `4x MTT S4000`):
- MUSA Toolkit / driver version (`mthreads-gmi` / `mcc --version`):
- vLLM / `torch_musa` version:
- Model & quantization (`BF16` / `W4A16`):
- Launch command / overridden `QWEN4_*` env vars:

## What happened
Describe the issue (startup failure, OOM, graph capture crash, numerical mismatch, wrong output).

## Logs / minimal repro
Paste the relevant traceback or output from `scripts/healthcheck.py` / `eval/eval_qwen4.py`. Please strip host IPs and credentials first.
