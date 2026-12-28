# Moore Threads MTT S4000 (`mp_22`) Hardware & Compiler Findings

Practical, verified low-level notes gathered while optimizing `Qwen4-35B-A3B` on **MUSA 5.2.0 / `mcc 5.2.0` / `mp_22` (QY2)**. Every item below was confirmed by microbenchmark or disassembly.

---

## 1. Execution Model & Resource Limits

| Property | Measured Value | Impact |
| --- | --- | --- |
| VRAM | `49,152 MiB` reported (`~47.90 GiB` usable) | `4 × S4000 ≈ 191.6 GiB`; BF16 weights + 38 GiB PLE leave tight KV room without W4A16 |
| Warp width | **`128 threads / warp`** | CUDA 32-lane assumptions break; `num_warps > 8` is clamped to `8` (`1024` threads/CTA) |
| Shared memory | **`73,728 Bytes` (`72 KiB`) / CTA** | Size WMMA tiles & LUTs around `72 KiB` |
| Tensor Core vs SIMT | BF16 WMMA `16×16×16` `~100 TFLOPS/GPU` vs FP32 SIMT `~25 TFLOPS/GPU` | Falling off WMMA costs `4×+`; no hardware `__hfma2` on `mp_22` (`>= mp_31` only) |
| Interconnect | **PCIe Gen5 x16**, no MTLink, all 4 GPUs on **`NUMA node0`** | Cross-NUMA scheduling loses ~`20 tok/s`; pin API/Engine/TP workers strictly to physical cores `0–29` (skip HT siblings `64–95`) |
| Container `pids.max` | `2048` (read-only) | MCCL spawns `203–261` threads/worker (`~1,044` total); cap `OMP/MKL/OPENBLAS/RAYON_NUM_THREADS=1` |

---

## 2. `~19 µs` Barrier-Class Transition Stall in MUSA Graph Replay

**Symptom:** Lightweight epilogue kernels placed between two heavy WMMA/SMEM kernels ran far slower than their standalone duration.

**Root cause (verified with [`probes/barrier_class_probe.mu`](../probes/barrier_class_probe.mu)):** On `mp_22`, adjacent kernel launches with different `.has_barrier` compiler metadata incur a fixed **`18.8–19.5 µs` transition penalty** per switch — independent of shared-memory size and transition direction:

| Adjacent Kernel Pair | Measured Penalty |
| --- | ---: |
| `no-barrier → no-barrier` | `-2.4 µs` (overlapped) |
| `barrier → barrier` | `-2.4 µs` (overlapped) |
| `no-barrier → barrier` | **`+18.8 .. +19.5 µs`** |
| `barrier → no-barrier` | **`+18.7 .. +19.2 µs`** |

Note: Even MUDNN `torch.mm(M=64, K=256, N=8192)` chooses a `no-barrier` kernel (+`20.9 µs` penalty next to a barrier-class kernel), whereas `M=192/256` chooses barrier-class kernels.

**Fix:** Compile sandwiched epilogue kernels with `-DMUSA_BARRIER_ALIGN=1`:
```cpp
#ifdef MUSA_BARRIER_ALIGN
    __shared__ volatile unsigned int _musa_bar_cls;
    if (threadIdx.x == 0) { _musa_bar_cls = 0u; }
    __syncthreads();
#endif
```
Combined with retiled down GEMM and fused `up+gate` for `M <= 64`, this cut HyperConnection per-site Graph latency at `M=192` from **`193.01 µs`** to **`133.49 µs`** (`1.45×`, `~4.8 ms/step` across 81 sites).

---

## 3. `mtmusa::wmma::store_matrix_sync` Address-Space Branch Overhead

Inspecting LLVM IR emitted by `mcc 5.2.0` revealed that standard `load_matrix_sync` / `store_matrix_sync` emit `@llvm.musa.is.global.addrspace` dynamic pointer checks. A single `store_matrix_sync` costs `~1,350` cycles (`56%` of total runtime in narrow HyperConnection kernels).

**Fix:** Map the exact `16×16×16` WMMA accumulator lane-to-row/col layout using [`probes/wmma_acc_map.mu`](../probes/wmma_acc_map.mu), pack operands into lane-aligned shared memory (`uint4` 128-bit loads), and write accumulators directly from registers to global memory (`max_abs = 0.0` bitwise match).

---

## 4. Triton `tl.float8e4nv` Link Failure (`ld.lld`) & SMEM LUT Fix

In MUSA 5.2.0, compiling Triton kernels with native `tl.float8e4nv` triggers:
```text
ld.lld: error: relocation R_MTGPU_REL32_DWORD cannot be used against symbol '__mt_tt_f32_to_e4m3'
```
Software bit-manipulation decoding in Triton cost `1.38 ms/layer`.

**Fix:** Initialize a 512-byte `__shared__ uint16_t e4m3_lut[256]` once per CTA at startup in native `mcc` C++ (`src/qwen4_musa/kernels/qsa_sparse_wmma.mu`). Each `OCP e4m3fn → BF16` conversion becomes a 1-cycle shared-memory lookup (`max_abs = 0.0` across all 254 finite byte values), delivering **`0.481 ms/layer`** at `1.5K` (`0.403 ms/layer` BF16 KV).

---

## 5. Mixed KV / Mamba Block Sizes & Compressed Page Guards

Setting `--hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'` shrinks GDN state traffic by 2× and changes the hybrid KV attention block size:
- FP32 GDN state → `block_size = 544` (compressed QSA page `136`)
- BF16 GDN state + **FP8 KV** → `block_size = 576` (compressed QSA page `144`)
- BF16 GDN state + **BF16 KV** → `block_size = 288` (compressed QSA page `72`)

Always specialize indexer guards dynamically over all active compressed page sizes (`72, 136, 144, 288, 544, 576`). Missing `page=72` silently fell back out of the WMMA indexer and dropped throughput from **`1,067.38`** to **`952.51 tok/s`**.

---

## 6. MUSA Pageable-Host UVA Zero-Page Snapshot

During `Qwen4ExpPLEPinnedHostEmbedding.__init__`, calling `get_accelerator_view_from_cpu_tensor()` on pageable CPU memory creates a device-side snapshot (`~9.54 GiB/rank` at `TP=4`) **before** checkpoint weights are loaded. Without copying again after `load_weights()`, GPU lookups read all zeros and produce garbage outputs. See `_sync_ple_host_uva_views()` in [`src/qwen4_musa/__init__.py`](../src/qwen4_musa/__init__.py).

---

## 7. Multi-Worker Triton `.mubin` Link Races

When 4 TP workers lazily compile Triton kernels simultaneously against a shared `$TMPDIR`, temporary `.lld.o.mubin` paths collide. Assigning `$TMPDIR=<base>/pid_<pid>` inside `src/qwen4_musa/__init__.py` before any Triton import eliminates the race.
