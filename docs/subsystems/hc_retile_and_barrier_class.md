# retiled HC — HC fused-site retile + barrier-class fix (drop-in `libhc_wmma_lane2`)

Scope: scope: `/workspace/qwen4_moe_plugin/track_hh_hc_retile/`
(GPU0 only, `MUSA_VISIBLE_DEVICES=0`, service stopped, no shared edits).
Pipeline: `mcc -x musa -O3 --offload-arch=mp_22 -shared -fPIC`.

## 1. Headline result

All outputs are **bitwise identical** to HC/QSA / lane-packed HC at M=3,4,64,192,256
(both `mode_combine`/`use_combine` combos, strided injection, N=272/256,
graph capture + 50 replays exact diff=0). No regression on small-batch M3/M4.

Per-site isolated real-shape benchmark (GPU0, graph 50x, warm):
| M | TrackY graph50 us/site | TrackHH graph50 us/site | Saved us/site | ms/80 sites | Speedup |
|---:|---:|---:|---:|---:|---:|
| 3 | 49.80 | 49.77 | ~0 (small path) | 3.98 | 1.00x |
| 4 | 54.49 | 54.29 | ~0 (small path) | 4.34 | 1.00x |
| 64 | 122.26 | **77.89** | **44.37** | 6.23 vs 9.78 | **1.57x** |
| 192 | 193.01 | **133.49** | **59.52** | 10.68 vs 15.44 | **1.45x** |
| 256 | 245.56 | **177.20** | **68.36** | 14.18 vs 19.64 | **1.39x** |

Eager-100 site times (`bench_final2.log`): M64 `80.22` vs `122.35`; M192 `135.58`
vs `179.94`; M256 `179.10` vs `237.16` us/site.
Expected step saving: Track P uses 81 HC sites/step; at M192
`59.52us * 81 = 4.82 ms/step` (M64 draft-decode sites: `44.37us/site`), meeting the
3-6 ms/step goal. (M3/M4 untouched.)

## 2. Key hardware finding: MUSA barrier-class kernel transition penalty

On MUSA mp_22 there is a **~19 us fixed transition penalty** whenever a kernel
using `__syncthreads()` (compiler metadata `.has_barrier`) is adjacent to a kernel
that does not use a barrier. It is independent of shared-memory size and direction.
Microbench `bar_test.mu` (same 64-block/256-thread kernel, 20k iters):
| pair | penalty |
|---|---:|
| no-barrier -> no-barrier | -2.4 us |
| barrier -> barrier | -2.4 us |
| no-barrier -> barrier | +18.8..19.5 us |
| barrier -> no-barrier | +18.7..19.2 us |

(HC `combine_norm`, down GEMM have barriers; epilogue and gate_mix did not.
Every HC site paid ~2-3 class transitions. The prior "dummy shared" experiment
matches this: a barrier, not shared memory itself, is what puts a kernel in the
barrier class; `bar_test` MODE2 (`__syncthreads()` only, shared=0) is in the same
class as MODE3 (shared+barrier).)

Also: MUDNN BF16 `torch.mm(M=64, K=256, N=8192)` selects a **no-barrier** kernel
(+20.9 us measured penalty when paired with shared/barrier gate_mix), while
M=192/256 MUDNN kernels are barrier-class (no penalty). Our fused up+gate replaces
it for M<=64 and is barrier-class.

## 3. Drop-in files (all under `/workspace/qwen4_moe_plugin/track_hh_hc_retile/`)

| file | role |
|---|---|
| `hc_fused.py` | Drop-in wrapper (same API as HC `hc_fused.py`). Uses `libhc_wmma_lane2.so`, `libhc_fused_large2.so`, `libhc_fused.so` (small-M copy). |
| `patch_hc_lane2_dropin.py` | Env-gated installer (`QWEN4_HC_LANE2=1`), no-op when unset. |
| `hc_wmma_lane2.mu` -> `libhc_wmma_lane2.so` | Retiled down GEMM + fast epilogue (`hc_wmma_down_launch` ABI identical). |
| `hc_fused_large2.mu` -> `libhc_fused_large2.so` | Original combine_norm; barrier-class gate_mix; fused up+gate (`hh_up_gate_launch`) for M<=64; original down/up symbols retained for ABI. |
| `test_final.py`, `test_arbm.py` | Bitwise + graph 50x correctness (pass). |
| `bench_final.py`, `bench_final2.log`, `bench_components_baseline.log` | Final benchmark tables. |
| `bar_test.mu`, `smem_test.mu` | Hardware transition-penalty probes. |
| `hc_wmma_lane2_tune.mu`, `tune_lane2_v3/v4.log`, `up_gate_fused.mu`, etc. | Tuning artifacts/rejected variants. |

### Env switches
* `QWEN4_HC_LANE2=1` — master enable (default off; unset = original HC path).
* `QWEN4_HC_LANE2_UPGATE=1` — fused up+gate for M<=64 (default **on**; set 0 to A/B fallback to MUDNN up + gate_mix). Outputs remain bitwise identical in either mode.

### Integration into main (exact)
In `qwen4_moe_plugin_impl/__init__.py` startup, add **after** the existing
`QWEN4_HC_LANE_PACKED` (lane-packed HC) preload block (or replace that block), before
HC/QSA `patch_hc_qsa_fused.install()`:
```python
if os.environ.get("QWEN4_HC_LANE2", "0").strip().lower() in ("1", "true", "yes", "on"):
    try:
        import sys as _sys, importlib.util as _ilu
        _hdir = "/workspace/qwen4_moe_plugin/track_hh_hc_retile"
        if _hdir not in _sys.path:
            _sys.path.insert(0, _hdir)
        _spec = _ilu.spec_from_file_location("hc_fused", _hdir + "/hc_fused.py")
        _hc_mod = _ilu.module_from_spec(_spec)
        _sys.modules["hc_fused"] = _hc_mod
        _spec.loader.exec_module(_hc_mod)
        logger.warning("qwen4_moe_plugin: preloaded retiled HC lane2 HC wrapper from %s",
                       getattr(_hc_mod, "__file__", "?"))
    except Exception:
        logger.exception("qwen4_moe_plugin: failed to preload retiled HC HC wrapper")
```
Launch env: add `export QWEN4_HC_LANE2=1` (optionally `QWEN4_HC_LANE2_UPGATE=1`).
`QWEN4_HC_LANE_PACKED=1` may stay set if our block runs after lane-packed HC's block;
otherwise unset it. Alternatively, at startup run
`sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_hh_hc_retile"); import patch_hc_lane2_dropin; patch_hc_lane2_dropin.install()`.
No shared files, weights, or workspace layouts changed; down workspace size/splits
are unchanged (`splits=16/8/16` for M<=64/<=192/<=256, partial layout identical).

## 4. Kernel changes and measurements

### 4.1 Down GEMM retile (bitwise same split-K order)
Same split-K boundaries and ascending 16-K mma accumulation order, so fp32
partials are bitwise equal. Dispatched by M:
* M<=64 or M>192: **32x32, BK=64, 2 warps (NW2, 2x1 warp tiles), 256 threads**, PAD4,
  temp regs 70, 7 blocks/SM, padded N=288 (vs baseline 64x64 Npad=320).
* 65<=M<=192: **48x48, BK=64, 3 warps (NW3, 1x3 warp tiles), 384 threads**, PAD4,
  temp regs 80, 4 blocks/SM; at M192 grid=192 blocks = exactly 3 blocks/SM (perfect balance).

GemM-only (us, graph 50): M64 `34.1→26.1` (1.31x), M192 `54.9→45.7` (1.20x),
M256 `78.6→65.6` (1.20x). Tested/rejected: 64x96, 64x128, 96x96, DW=2, BK128,
grid-wave-imbalanced tiles (`tune_lane2_v3/v4.log`).

### 4.2 Down epilogue (bitwise same reduction order)
1 column/thread scalar epilogue (vs 4-col float4) gives 4x more blocks/threads
(helps M64 17→68 blocks) and is barrier-class (`__shared__ volatile _sm_pad` +
`__syncthreads()`). Standalone: M64 `19.0→15.2`, M192 `14.3→10.9`, M256 `21.8→16.7` us;
down gemm+epilogue pair now no transition penalty: M64 `75.2→40.4`, M192 `90.2→55.5`,
M256 `121.7→81.0` us/site (combined retile+epi+class fix).

### 4.3 Fused up+gate for M<=64 (bitwise exact vs MUDNN up + gate_mix)
Verified custom lane-packed WMMA up GEMM is bitwise identical to MUDNN
`torch.mm(lora, up_weight.t())` for all tested M (same K-order mma accumulation).
Fused kernel: BM32 / BH16 (BN=4*BH=64) / BK64 / 4 warps 2x2 / 512 threads; reads
lora, up_weight, xn, writes block_input; does exact gate_mix (`bf16` gate round,
4-stream accumulate order, `__expf`, *0.25, bf16 round). M64: `25.9 us` vs MUDNN
up 27.2 + gate 8.7 = 35.9 us sum, plus eliminates the ~20.9 us no-barrier MUDNN
transition penalty; included in 44.4 us/site total saving. Not used for M>64
(fused kernel 63-83 us vs MUDNN+gate ~51-53 us; kept MUDNN path there).

### 4.4 Retained / rejected
* `combine_norm`: kept original (24.0/28.4 us M192/256; barrier-class already).
  Tested shared-staged/grouped-stream variants: bitwise equal but 1-5 us slower.
* `gate_mix`: kept original math/grid (8.7/15.6/18.4 us M64/192/256); added
  barrier-class dummy shared+sync. Vectorized variants were slower (fewer blocks /
  latency); M64 fused up+gate replaces it.
* `up+gate` fused for M192/256 rejected (slower than MUDNN+gate).
* MLP/dynamic (M=9..1024) down outputs bitwise equal vs lane-packed HC (`test_final.log`).

## 5. Final component table (TrackHH, us/site, graph)
| M | combine | down gemm | down epi | down both | up MUDNN | gate mix | fused up+gate | site graph50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 15.9 | 26.1 | 15.2 | 40.4 | 27.2 | 8.7 | **25.9** | **77.9** |
| 192 | 24.1 | 45.7 | 10.9 | 55.5 | 37.0 | 15.6 | 69.8 (n/a) | **133.5** |
| 256 | 28.4 | 65.6 | 16.7 | 81.0 | 34.8 | 18.4 | 83.5 (n/a) | **177.2** |
Baseline (TrackY, `bench_components_baseline.log`): combine 16.0/24.5/29.2;
down both 75.2/90.2/121.7; up 27.8/36.8/35.6; gate 8.9/14.2/16.9; site graph
124.5/189.0/241.3 (or graph50 122.3/193.0/245.6 in `bench_final2.log`).
M3/M4 small path: 49.77/54.29 us graph50, bitwise identical, no regression.

## 6. Correctness evidence
`test_final.py` → `HH_FINAL_ALL_BITWISE_OK stats_ok=True`:
* M=3,4,64,192,256: hidden/xn/lora/inj/block max_abs=0.0, exact=1.0, cos≈1.0 vs
  both lane-packed HC lane and HC/QSA ref; all mode_combine/use_combine + strided cases
  bitwise; cached==uncached.
* Graph capture + 50 replays and mutated-input replay: maxdiff=0.0 for M=64/192/256.
* Arbitrary M=9,17,63,65,128,130,191,193,257,1024 down partial/lora/inj bitwise vs
  lane-packed HC (`test_arbm.py`: `ARB_M_BITWISE_OK`).
* Env toggle/installer tests: `install(off)=False`, `install(on)=True`; module path
  correct; `QWEN4_HC_LANE2_UPGATE=0` → `_HH_UPGATE=False`, site still bitwise.
All test processes have been run synchronously and exited (no live python/GPU jobs).
