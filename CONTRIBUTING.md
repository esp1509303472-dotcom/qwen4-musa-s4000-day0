# Contributing

Thanks for helping expand Moore Threads MUSA (`mp_22`) inference tooling.

## What is most useful right now

- **Closing the remaining ~11% gap to 1,200 tok/s** on 4x MTT S4000 (see [docs/hardware_findings.md](docs/hardware_findings.md) and [docs/negative_results.md](docs/negative_results.md) before re-testing rejected topologies or backends).
- **Testing FP8 KV (`QWEN4_QSA_KV8BIT=1`) at long decode contexts** (`1000 in / 1000 out` and `32K+`) and reporting accuracy deltas.
- **Porting to newer MUSA toolkits / architectures** (e.g., `mp_31` with native `__hfma2` / FP8 hardware paths).
- **Hardware adaptation reports** from other MTT S4000 cluster topologies (2-GPU, 8-GPU, MTLink-enabled hosts).

## Guidelines

1. Keep the plugin **zero-invasive** — do not ask users to edit files inside `site-packages/vllm` or overwrite checkpoint shards.
2. Back performance claims with **real logs** produced by `eval/eval_qwen4.py` using `usage.completion_tokens` (never SSE chunk counts). Include `smoke`, `ttft`, `throughput`, and `mthreads-gmi` output.
3. Never commit model weights, precompiled `.so`/`.mubin`/`.llir` binaries, credentials, host IPs, or personal paths.
4. Keep code comments concise and focused on *why* (register layouts, alignment constraints, compiler quirks), not restating what the next line does.
5. Make sure `bash -n build.sh scripts/*.sh` and `python3 -m compileall -q src scripts eval probes` pass before opening a PR.

## License

Contributions are submitted under this repository's `MITNC-1.0` (`LicenseRef-MITNC-1.0`) source-available license in [LICENSE](LICENSE).
