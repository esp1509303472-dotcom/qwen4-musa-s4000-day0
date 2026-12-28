# Verification Tests & Microbenchmarks

Subsystem-level correctness validators, 50× MUSA Graph capture/replay tests, and single-layer microbenchmarks collected on 4× MTT S4000 (`mp_22`, MUSA 5.2.0).

| Directory | Files | Coverage |
| --- | --- | --- |
| [`moe/`](moe/) | `fast_moe`, `shared_expert`, `router_fusion`, `epilogue` | W4A16 packing checks, `BM=8` throughput, router softmax + SwiGLU bitwise tests, epilogue benchmarks |
| [`qsa/`](qsa/) | `sparse_wmma`, `sparse_triton`, `indexer_wmma`, `epilogue_fp8`, `cache_update` | Dense/sparse `<=2048` / `>2048` parity, FP8 e4m3 LUT exactness (`max_abs=0.0`), pages `72/136/144/288/544/576`, 50× graph replay |
| [`gdn/`](gdn/) | `verify_bench.py`, `bench_state_dtype.py`, logs | Conv1d + delta recurrence + `RMSNormGated` parity (`B=32/64`, `q=3/4`, ragged `T`, DS layout), graph replay |
| [`hc/`](hc/) | `test_final.py`, `bench_final.py`, `profile_hc_parts.py` | HyperConnection bitwise checks (`M=3/4/64/192/256`), per-site graph latency |
| [`mtp_draft/`](mtp_draft/) | draft W4A16 MoE, local `fc`, metadata, `prenorm` | MTP draft correctness, long-seq metadata probes, dual-norm fusion microbench |
| [`system/`](system/) | `capacity/`, `eval_long/`, `barrier_align/`, `mccl_*` | KV capacity analysis, barrier-class transition verification, MCCL small-packet sweeps, 1D local-argmax tests |

> These scripts assume an MTT S4000 MUSA 5.2.0 runtime and may reference the original flat module paths; adjust `PYTHONPATH` or run from the corresponding subsystem directory inside your container.
