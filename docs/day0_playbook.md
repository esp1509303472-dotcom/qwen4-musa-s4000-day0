# Day-0 Bring-Up Playbook for Moore Threads MTT S4000 (MUSA 5.2.0)

A reusable checklist for bringing up any newly released LLM on MTT S4000 without wasting days on undocumented quirks.

## Phase 1: Container & Baseline Sanity
1. **Use the official MUSA vLLM image** (e.g. `mcconline/vllm-openai:v0.32.0-amd64-qy-musa5.2.0`). Never run bare `pip install -U torch vllm` from PyPI — it overwrites `+musa` wheels.
2. **Lock host thread counts immediately** if `/sys/fs/cgroup/pids.max <= 2048`:
   `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`.
3. **Isolate `$TMPDIR` per PID** before any Triton import to stop multi-worker `.mubin` link races.
4. **Run `scripts/healthcheck.py` first** to confirm BF16 matmul and MCCL `all_reduce` across all 4 GPUs.
5. **Confirm NUMA layout** (`nvidia-smi`-equivalent / `lscpu` / `/sys/bus/pci/devices/*/numa_node`). Pin every process to the physical cores attached to the GPUs — skip hyperthread siblings.

## Phase 2: Getting Correctness First (`eager` Baseline)
1. **Avoid modifying `site-packages/vllm`.** Ship model-name / config aliases via a `vllm.general_plugins` entry point (`pyproject.toml`).
2. **Check `tokenizer_config.json` & chat template.** Newly released checkpoints often need a compatibility `chat_template.jinja` passed via `--chat-template`.
3. **Watch host-offloaded tables (PLE / Engram).** Verify they are not reading zero-initialized device snapshots created before `load_weights()`.
4. **Never trust `expandable_segments` on MUSA 5.2.0.** If you see garbled outputs in eager mode, check allocator flags and BF16 scale formats (`S4000_ops` W4A16 requires signed int4 + **`float32` scales**).
5. **Validate with exact `usage.completion_tokens`** — never count SSE chunks as tokens. Test `temperature=0` determinism and a `1500–2048` token coherent generation before touching performance.

## Phase 3: Unlocking Graph Replay & Speculative Decoding
1. Disable breakable CUDA graphs (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`) and use `FULL_DECODE_ONLY` with minimal capture sizes (e.g., `[3, 64, 192]` for `MTP k=2`).
2. Prune unused intermediate draft-prefill capture sizes to protect MUSA graph-pool VRAM.
3. Make sure every sequence-length branch (`<=2048` vs `>2048`) lives **on-device** inside the graph; any host `max_seq_len` guard triggers a silent eager cliff (`~3×` slowdown).
4. Replace full-vocab `all_gather` in greedy sampling with TP-local 1D argmax.
5. Skip `profile_run`'s dummy full-vocab sampler only if you strictly serve greedy requests and test OOM headroom thoroughly.

## Phase 4: Native `mcc --offload-arch=mp_22` Kernel Tuning
1. Respect **`128 threads/warp`**, `num_warps <= 8`, and `72 KiB` SMEM.
2. Benchmark **single-site Graph replay**, not just eager timing. Watch for **`~19 µs` barrier-class transition stalls** between adjacent kernels (`probes/barrier_class_probe.mu`).
3. Keep matrix multiply hotspots inside `mtmusa::wmma` `16×16×16`, and eliminate `store_matrix_sync` generic-address-space branches with direct register writes.
4. For FP8 KV caches, bypass Triton `tl.float8e4nv` (`ld.lld` failure) with a 256-entry SMEM LUT in native `mcc`.
5. Measure **all** active hybrid block sizes (`72, 136, 144, 288, 544, 576`) — a single missing page-size guard can silently cost `100+ tok/s`.
