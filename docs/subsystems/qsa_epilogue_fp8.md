# QSA epilogue — Fused QSA Epilogue for uint8 FP8 (e4m3) KV Cache

Date: 2026-12-28
GPU: MUSA S4000 GPU 2 only (`MUSA_VISIBLE_DEVICES=2`, `device_count=1`, service untouched/stopped)
Work dir: `/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8/`

## Problem

`track_f_hc_qsa_epilogue/patch_hc_qsa_fused.py::_qsa_read_meta` rejected any
main KV cache whose dtype was not `torch.bfloat16`. Under `--kv-cache-dtype
fp8_e4m3` (vLLM stores e4m3 bytes in a `torch.uint8` cache), the fused QSA
epilogue silently fell back to the original prepare + KV store on every call.

## Solution / deliverables

All work is isolated in `/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8/`;
no shared plugin/bench/backup/model files were modified.

| File | Purpose |
|---|---|
| `qsa_epilogue_fp8.mu` / `libqsa_epilogue_fp8.so` | Extended MUSA kernel: original BF16 path + uint8 e4m3 quantizing K/V store. Built with `/usr/local/musa/bin/mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC`. |
| `qsa_epilogue_fp8.py` | ctypes wrapper. Accepts `kv_cache.dtype` in `{bfloat16, uint8}` and `k_scale`/`v_scale`; BF16 calls the original `qsa_epilogue_launch` symbol unchanged, uint8 calls `qsa_epilogue_launch_fp8`. |
| `patch_hc_qsa_fused_fp8.py` | Drop-in replacement for HC/QSA patch: allows uint8 KV in `_qsa_read_meta`, reads `layer._k_scale_float` / `_v_scale_float`, passes them to the fused kernel, skips FP8 QSA KV's `do_kv_cache_update` via `_trackf_kv_written`, and caches per-layer/per-shape output buffers. HC hooks are identical to HC/QSA. |
| `hc_fused.py`, `lib/libhc_fused*.so` | Local copy of HC references so the drop-in patch needs no dependency on the original HC/QSA directory. |
| `test_epilogue_fp8.py` | Correctness, edge/scale, OOB guard, direct graph and integration-hook graph tests. |
| `test_hook_interplay.py` | Install-order / FP8 QSA KV hook interoperability test. |
| `bench_epilogue_fp8.py` | Per-layer GPU timing BF16/FP8 vs unfused original prepare + K native/Triton store. |
| `logs/` | `test_epilogue_fp8.log`, `test_hook_interplay.log`, `bench_epilogue_fp8.log`, `build.log`. |
| `ref_test_qsa_epilogue.py` | Copied HC/QSA reference test (read-only reference). |

### Kernel semantics

* `norm_rope_head` is unchanged for BF16; it also exposes the exact post-norm/RoPE
  BF16 K values and raw V BF16 values to the FP8 quantizer.
* `fp32_to_e4m3_byte(x, scale)` in the `.mu` kernel replicates
  `qsa_kv8bit.fp32_to_e4m3` / vLLM native `reshape_and_cache_flash('fp8_e4m3')`:
  `y = bf16_to_fp32(x) / scale`, OCP e4m3fn RNE, finite saturation to ±448
  (`0x7e`/`0xfe`), subnormal RNE at 2^-9, NaN -> `0x7f`/`0xff`, ±inf -> ±448.
  K uses `k_scale`; V uses `v_scale`.
* Writes scatter via `slot_mapping` into the same `[B, HK, N, 2*D]` view with
  arbitrary runtime block/token/head strides (K bytes at offset 0..255, V bytes
  at 256..511). Page size is runtime (`288/544/576` all tested), negative and
  out-of-range slots are skipped (same guard as original HC/QSA).
* BF16 cache path uses the original `qsa_epilogue_launch` entry point and was
  verified bit-identical to the original HC/QSA wrapper on all test cases.
* The fused FP8 store is byte-identical to **both** FP8 QSA KV stores
  (`QWEN4_QSA_KV8BIT_STORE=triton` and `=native`) for valid slots; the env value
  does not need to differ, and FP8 QSA KV's `_qsa_do_kv_cache_update` is skipped on
  the fast path by the existing `layer._trackf_kv_written` flag.

### Steady-state / graph properties

* No device allocations and no host reads in the steady call: the patch caches
  `q_out`/`gate_out` per layer/shape in `layer._trackfe_qsa_bufs` (verified
  `torch.empty`/`empty_like` call count == 0 on steady hook call), scales are
  Python floats from `_k_scale_float`/`_v_scale_float` (no `.item()` / `.cpu()`),
  and the kernel launches on the current stream with no synchronization.
  `QWEN4_TRACKF_QSA_BUF_CACHE=0` disables buffer reuse.
* MUSA graph capture uses the same ctypes/stream launch path as HC/QSA. Both
  direct `qsa_epilogue_into` and the integration hook were captured and
  replayed 50 times with mutated qkv values, positions and slot mappings;
  all replays matched fresh eager reference with `maxdiff=0.0` and
  `kv_diff=0.0` (BF16 and uint8 pages 288/576, M=3/4/64/192/256 and scaled).

## Validation results (GPU2)

Run: `MUSA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TORCHINDUCTOR_COMPILE_THREADS=1 python3 test_epilogue_fp8.py`
Log: `logs/test_epilogue_fp8.log` — **ALL_OK** (RC=0).

* Reference: original prepare = torch GemmaRMSNorm + vLLM `apply_qsa_rope`;
  KV reference = FP8 QSA KV `qsa8_reshape_and_cache_unified` (Triton) and vLLM
  native `reshape_and_cache_flash('fp8_e4m3')`.
* Realistic unified multi-layer strides: FP8 `11*page*576` bytes/block
  (page576 = 3,649,536 B; page288 = 1,824,768 B); BF16 `11*page*544` bf16
  elements/block (matching FP8 QSA KV's exact block strides).
* Matrix passed:
  * uint8 and BF16, pages **288 and 576**, unified layout, **M=3,4,64,192,256**.
  * contiguous page 288/576 M=3,64,192; BLNHC-strided layout; strided qkv
    (fuse_indexer_projection row stride); int32 and int64 slot_mapping; 1D and
    2D MRoPE positions (uniform + distinct T/H/W); kv-less BF16 path.
  * q_len/seq cases: q_len=1/3/4, seq_lens from 128..1024, M=4/12/192/256.
  * FP8 scales 0.5, 0.7, 2.0 (plus smoke-tested 0.1, 0.3, 1.3, 3.14159):
    uint8 KV cache bytes **exact (0 mismatches)** vs Triton and native stores.
  * V edge-value case (0/-0, subnormals, 2^-6, 448/449/450/480/500/511/512,
    ±inf, NaN, random lognormal): uint8 KV bytes **exact 0 mismatches** vs both
    Triton and native; BF16 raw V NaN-aware exact; `v_out` bit-exact.
  * Outputs: q/gate/K/V exact in nearly all cases; rare single-bf16-ULP diffs
    vs the torch-fp32 reference (`max_abs <= 1.6e-2`, cos≈1.0) are the same as
    original HC/QSA; **original HC/QSA bitwise regression = True** for every
    BF16 case (and `orig_kv=True`).
  * OOB slot guard: no crash, valid slots written, q/gate exact.
  * Guards: float32/unsupported cache rejected, scale 0/NaN rejected.
* Integration hook `HOOK ...`: q/gate exact, `_trackf_kv_written=True`, steady
  call allocations=0, FP8 QSA KV hook skipped, fallback on invalid scale and
  unsupported cache dtype works.
* Graph tests: `GRAPH_DIRECT` for BF16/FP8 M=3/4/64/192/256 page576, M=192
  page288/576, scaled; `HOOK_GRAPH` FP8 page576/288 and BF16 page576. All
  50-mutation replays: `maxdiff=0.000e+00 kv_diff=0.000e+00`.
* Interplay `test_hook_interplay.py` — **INTERPLAY_OK**: FP8 QSA KV installed
  first -> `PF._ORIG_QSA_KV_UPDATE is P8._do_kv_cache_update_8bit`; fast-path
  flag skips FP8 QSA KV hook (KV untouched); fallback flag=False delegates to
  FP8 QSA KV Triton store byte-exact; real class patches installed (`qsa=True,
  hc=True`).

## Benchmark (GPU2)

Run: `python3 bench_epilogue_fp8.py --m 3 4 64 192 256 --pages 576 288`
Log: `logs/bench_epilogue_fp8.log`. Repeated-inside-graph GPU us/layer on
realistic unified stride caches (same methodology as HC/QSA).

| M (page 576) | baseline BF16 | baseline FP8 native | baseline FP8 triton | fused BF16 | fused FP8 | saving BF16 x10 | saving FP8-native x10 | saving FP8-triton x10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 101.00 us | 131.06 us | 100.05 us | 21.76 us | 32.49 us | 0.792 ms | 0.986 ms | 0.676 ms |
| 4 | 100.75 us | 131.20 us | 100.00 us | 21.96 us | 33.02 us | 0.788 ms | 0.982 ms | 0.670 ms |
| 64 | 110.44 us | 140.39 us | 109.87 us | 25.16 us | 36.12 us | 0.853 ms | 1.043 ms | 0.738 ms |
| 192 | 119.23 us | 148.87 us | 119.19 us | 32.69 us | 38.48 us | 0.865 ms | **1.104 ms** | 0.807 ms |
| 256 | 122.82 us | 152.34 us | 123.17 us | 36.47 us | 48.11 us | 0.864 ms | 1.042 ms | 0.751 ms |

Page 288 (M=64/192) is essentially identical: FP8-triton saving 0.732/0.807 ms,
FP8-native saving 1.041/1.111 ms at 10 layers.

Component split at M=192 page576:
`split+gate 14.15us`, `qk_norm x2 15.81us`, `rope x2 54.15us`,
`kv_write BF16 12.52us`, `kv_write FP8 native 41.97us`,
`kv_write FP8 triton 13.94us`.

**Expected ms/step saving at 10 QSA layers**:
* Final stack with FP8 QSA KV **triton** store (FP8 QSA KV default): **~0.67–0.81
  ms/step** (~0.74–0.89 ms at 11 layers), i.e. 0.738/0.807/0.751 ms at
  M=64/192/256.
* If FP8 QSA KV **native** store mode is used: **~0.98–1.10 ms/step** (1.104 ms
  at M=192), hitting the ~1.1 ms target; this works because the fused kernel
  removes both the slow native fp8 store (~42 us/layer) and the original
  prepare kernels.
Note: fused FP8 adds ~5–12 us/layer over fused BF16 due to the exact bitwise
e4m3 quantization ALU path, still greatly below unfused prepare+store.

## Exact integration instructions (no shared-file edits)

Load this module **after** FP8 QSA KV's `patch_qsa_kv8bit.install()` (as the main
plugin already orders it: FP8 QSA KV around `__init__.py:855`, HC/QSA around
`:982`). Keep `QWEN4_QSA_KV8BIT=1` and `QWEN4_QSA_KV8BIT_STORE=triton` (or
`native`); **do not unset `QWEN4_TRACKF_QSA_EPILOGUE`** in the FP8 launcher
anymore — it is now compatible.

```python
import importlib.util as _ilu
import sys as _sys

_fdir = "/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8"
if _fdir not in _sys.path:
    _sys.path.insert(0, _fdir)
import patch_hc_qsa_fused_fp8 as _trackfe_patch
_trackfe_patch.install()          # env QWEN4_TRACKF_HC_FUSED / QWEN4_TRACKF_QSA_EPILOGUE
```

Or explicit-path load if you want to avoid any module-name interaction:

```python
import importlib.util as _ilu
_fdir = "/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8"
_spec = _ilu.spec_from_file_location("patch_hc_qsa_fused_fp8", _fdir + "/patch_hc_qsa_fused_fp8.py")
_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
_mod.install(enable_hc=True, enable_qsa=True)
```

Env flags:
* `QWEN4_TRACKF_QSA_EPILOGUE=1` — enable QSA epilogue hook (BF16 or uint8 FP8).
* `QWEN4_TRACKF_HC_FUSED=1` — unchanged HC fusion.
* `QWEN4_TRACKF_QSA_BUF_CACHE=0` — optional disable output buffer reuse.
* `QWEN4_QSA_KV8BIT=1`, `QWEN4_QSA_KV8BIT_STORE=triton|native` — unchanged.

Install order matters if our patch is installed before FP8 QSA KV: FP8 QSA KV's
triton hook would wrap `do_kv_cache_update` after ours and run its own store
even though `_trackf_kv_written` is set (same bytes, duplicate store work).
Installing FP8 QSA KV first (current main order) makes our wrapper capture FP8 QSA KV
as `_ORIG_QSA_KV_UPDATE` and cleanly skip it on the fast path and delegate on
fallback. In native store mode either order works (FP8 QSA KV delegates to our
wrapper and the flag skips), but FP8 QSA KV-first is recommended uniformly.

## Limitations / guards

* Only `torch.uint8` e4m3 KV storage and `torch.bfloat16` caches are supported;
  `torch.float8_e4m3fn` tensors / float16 / float32 caches are rejected and
  fall back to the original path.
* Fixed Qwen4 layout guards remain: `head_dim=256`, `rotary_dim=64`,
  `is_neox_style`, `attn_output_gate`, `use_fused_qsa_prepare=False`, matching
  q/k norm eps; 2D MRoPE requires `mrope_interleaved=True` and 3-section sum 32.
* FP8 scales come from `layer._k_scale_float` / `_v_scale_float`; must be
  positive, finite, and Python floats (device-tensor scales cause fallback so
  no host sync is introduced). Scales are kernel arguments baked at graph
  capture; changing scales requires re-capture (model weights are static).
* Slots `< 0` or beyond `num_blocks*block_size` are skipped, matching FP8 QSA KV
  Triton safety; malformed slots never write out of bounds.
* Output buffer cache is per-layer and reused on the same stream; it assumes the
  standard single-stream model execution (same as graph capture/replay).
* BF16 path is bitwise identical to original HC/QSA; occasional 1-ULP
  differences vs a torch-fp32 reference on random seeds are inherited from
  original HC/QSA, while FP8 KV cache bytes are bit-exact vs both FP8 QSA KV
  references.
