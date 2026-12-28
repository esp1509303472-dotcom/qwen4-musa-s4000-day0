# Negative Results & Rejected Hypotheses

Sharing dead ends saves GPU hours. Every item below was actually tested on **4× MTT S4000 (MUSA 5.2.0)** and rejected with measured data.

## 1. Non-`TP=4` Parallel Topologies (Poisson Routing × `BM=32` Law)

With `E = 256` routed experts and `top_k = 8`, Poisson hit probability across `R` total token-expert routes per step is:

$$P(\text{expert hit}) = 1 - e^{-R / 256}$$

When the closed-source `S4000_ops` kernel pads every active expert to `BM = 32`, total padded matrix work per GPU per layer is `hits × 32 × N_local`:

| Topology | Req/Replica | Routes `R` | Expected Active Experts | Local `N` | Padded Work / GPU | Measured Decode (`tok/s`) | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`TP=4` (1 instance)** | 64 | 1,536 | `~255` | 256 | **`2.09M`** *(min)* | **686.74** *(BF16)* / **634.92** *(S4000_ops W4A16)* | **Best topology** |
| `TP=4, EP=4` | 64 | 1,536 | `~255` | 256 | `2.09M` | `638.02` | Tie / worse overhead |
| `2 × TP=2` decoupled | 32 | 768 | `~243` (`95%`) | 512 | `3.98M` (`1.9×`) | `635.26` *(1K/32K TTFT `1.36s / 54.5s`)* | Rejected |
| `4 × TP=1` decoupled + pinned PLE | 16 | 384 | `~199` (`78%`) | 1,024 | `6.52M` (`3.1×`) | `540.30` | Rejected |
| Native `DP=2×TP=2` / `DP=4×TP=1` | — | — | — | — | — | Startup crash | `assert pynccl_comm is not None` (`NaiveDPEP` fallback; PyNccl unavailable on MUSA) |

## 2. Quantization Backends

- **vLLM built-in Triton `WNA16` (W4A16 group-64)**: **`296.39 tok/s`** — upstream GPTQ/AWQ Triton kernels perform poorly on `mp_22`.
- **`W8A8 INT8` (Compressed-Tensors + TileLang INT8 MoE)**: **`569.07 tok/s`** — GPU util stuck around `~66%` (`scripts/convert_w8a8_int8.py` is kept only to reproduce this negative result).
- **`S4000_ops.fused_moe_gemv` forced on `w13`**: **`511.29 tok/s`** — re-reads weights 6× at batch `M=192`.
- **Disabling `S4000_ops` entirely**: `3.7×` slower and OOM (`9.2 GiB` peak workspace).

## 3. Speculative Decoding Lengths

- **`MTP k=1`**: `566.56 tok/s` (`MAL ≈ 1.74`) — leaves throughput on the table.
- **`MTP k=2`**: **Optimal** (`MAL ≈ 2.14–2.16` on long realistic prompts, `2.74` on synthetic benchmark).
- **`MTP k=3` (`[4,64,256]`)**: `652.03 tok/s` (early BF16 stack) — 3rd draft position acceptance drops to `~0.25`, so the extra draft + verify pass costs more than it saves.

## 4. Communication & Memory Tricks

- **Custom AllReduce**: `0.262 ms/op` vs MCCL LL Tree `0.210 ms/op` on 4× S4000 — keep `--disable-custom-all-reduce`.
- **`QWEN4_PLE_PINNED=1`**: Verified zero-copy UVA view (`ptr_eq=True`) on a standalone tensor, but cross-PCIe random table gathers during `TP=4` serving regressed both TTFT and decode by **`~16–25 tok/s`**, and clean-start logs did not realize the theoretical `9.54 GiB` saving. Keep `QWEN4_PLE_PINNED=0`.
- **`--kv-cache-memory 31250000000` (forced 64K pool)**: OOM during normal `profile_run` due to external non-KV memory headroom; skipping `profile_run` caused first-request Triton GDN autotune OOM.
- **`expandable_segments:True` (MUSA allocator)**: Caused silent weight corruption in early Day-0 bring-up — do not enable on MUSA 5.2.0.
- **Native QSA dense FlashAttention (`mp22_flash_attn_varlen_func`)**: `607.74 tok/s` — slower than sparse Triton/WMMA kernels on fragmented `1292`-wide page tables.
