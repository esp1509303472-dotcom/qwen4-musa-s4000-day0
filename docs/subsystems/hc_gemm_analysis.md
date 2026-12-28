# Track X — HC down-projection MUDNN layout / split-K analysis (static only, no GPU run)

Scope: static analysis and a ready-to-run GPU microbenchmark for the HC down projection
in `hc_fused.py`. No MUSA/GPU job was launched and no shared plugin, HC/QSA, backup,
model, or bench file was modified. Deliverables under
`/workspace/qwen4_moe_plugin/track_x_hc_gemm/`:

- `bench_hc_down_layouts.py` — self-contained, GPU-optional, respects
  `MUSA_VISIBLE_DEVICES` (no hardcoded GPU), <200 MB synthetic BF16 memory,
  event timing, numerical checks, ranked table, wave/SM diagnostics, aux costs,
  optional env probe.
- `REPORT.md` — this file.

## 1. Current baseline and target

HC/QSA `hc_fused_site_cached` (`track_f_hc_qsa_epilogue/hc_fused.py`) computes, for
`M > 8`:

1. `hc_large_combine_norm_launch` -> `xn [M,8192]` BF16
2. `lib_wmma.hc_wmma_down_launch` (`hc_wmma_split.mu`, BM=32/BN=32/BK=32, split-K=8
   at M=192) -> `lora [M,256]` + `inj [M,4]`; about **122.9 us/site** at M=192
3. `torch.mm(lora, up_weight.t(), out=gate_ws)` (MUDNN BF16, [M,256] x [256,8192])
   ~38 us/site, ~21 TF/s
4. `hc_large_gate_mix_launch`

The down projection FLOPs are
`2 * M * K * n_down = 2*192*8192*272 = 0.855 GFLOP` (0.805 GFLOP for n=256).
The raw MUDNN `F.linear` baseline measured by HC/QSA is **~175-188 us/site**
(~4.5-4.9 TF/s useful), versus a ~62 TF/s BF16 lm_head peak and ~21 TF/s up GEMM.
Track P estimates ~19 ms/step for 81 HC sites; down is the largest single item.

**Target for a worthwhile integration: >2x faster than the current custom WMMA path,
i.e. <~61.5 us/site at M=192, including any packing/reduction/epilogue cost.**
Beating the older MUDNN 188 us baseline alone is not enough.

## 2. Static root-cause hypotheses

The shape is extreme: M=192, N=256/272, K=8192. Only `ceil(M/tile_m)*ceil(N/tile_n)`
output tiles exist, while each tile walks a long K reduction. Candidate explanations
the benchmark is designed to separate:

1. **Underfilled SMs / large output tile (most likely).** If MUDNN selects a 128x128
   tensor-core tile, `ceil(192/128)*ceil(272/128) = 2*3 = 6 CTAs`, far below the
   S4000 SM count. Then latency is dominated by one CTA's K=8192 loop, not chip peak:
   - padding N to 512/1024 gives 8/16 CTAs and M to 384/512/768 gives 9/12/18 CTAs,
     all potentially still one wave -> **flat latency ~180 us** while useful TF/s
     rises;
   - transposing/orientation does not change the CTA count or K loop -> ~same latency;
   - F2's "175-183 us for padded N256/512 independent of orientation" is exactly
     what one-wave underfill predicts. It does **not** prove layout is irrelevant;
   - `torch.bmm` over split-K batches would multiply the CTA count by `S` if MUDNN's
     batched GEMM schedules batch tiles concurrently, which is the most promising
     MUDNN-only way to fill the chip without a custom kernel or multi-stream code.
2. **MUDNN algorithm/fallback issue for large-K/skinny-N.** If padding M/N increases
   latency linearly, or bmm split-K also gives only ~4-7 TF/s, the selected kernel is
   not exploiting tensor cores well for this shape, independent of CTA count.
3. **Memory traffic / layout overhead.** With 32x32 custom tiles, Track P estimates
   ~55 MB/site traffic and a 123 us memory-bound kernel. MUDNN with large tiles has
   less traffic, so layout/transpose should matter only if it avoids copies or changes
   the selected kernel; `x @ w.t().contiguous()` adds a 4.45 MB per-site transpose copy
   and should lose to a pre-packed `w_t`.
4. **Wave quantization vs flattening.** If latency steps appear when `ceil(CTAs/SM)`
   increments, it is wave quantization; if latency is flat across padding above,
   it is single-wave/underfill. `bench_hc_down_layouts.py` prints both tile-grid
   estimates for 64x64 and 128x128 candidate tiles alongside measured latency.

## 3. What the microbenchmark covers

Default production shape M=192, n_down=272 (use_combine) and 256 (no combine):

- **API/layout:** `F.linear(x,w)`, `x @ w.t()`, `torch.mm(x,w.t())`,
  `torch.mm(..., out=prealloc)`, `F.linear` with zero bias, `torch.addmm` (with and
  without `out=`, and with pre-transposed weight), `x @ w.t().contiguous()` per call,
  pre-transposed contiguous `w_t [8192,n]` with `torch.mm`/`torch.matmul`/`out=`,
  orientation-flipped `w @ x.t()` (and `w @ x_t` contiguous), and n=256 equivalents.
- **M padding / concat:** M=128 (smaller reference), M=192, 256, 384, 512, 768;
  explicit `concat2_M384` and `concat4_M768` with `us/site` divided by 2/4; pre-transposed
  `w_t` at M=384/512/768.
- **N padding:** n=272 and n=256 padded with zero weight rows to 288, 320, 384, 512,
  1024 via `F.linear`; selected pre-transposed and orientation variants at pad 512/1024.
- **Split-K (2/4/8 chunks, FP32 sum -> BF16):**
  - `splitK_views`: strided x/w slices, separate `torch.mm` calls, one sum;
  - `splitK_wtpack`: weight chunks pre-packed contiguous `[S,K/S,n]`, x strided view;
  - `splitK_xwtpack` / `xcopy`: both/one pre-packed; copy-included variant measures
    real per-site packing cost;
  - **`bmm{S}`**: `torch.bmm` with batch=S over K chunks (`x_chunks [S,M,K/S]` x
    `w_chunks [S,K/S,n]`), sum over batch in FP32. This converts split-K into batch
    parallelism in one MUDNN call;
  - `bmm8_xcopy` includes per-site x repack; `bmm8_views` uses non-contiguous permuted
    views; `bmm8_n512pad` tests padded bmm; `bmm8_n256`/`bmm4_n256` for no-combine.
- **Flags/env:** in-process `torch.backends.mudnn.allow_tf32` and
  `torch.backends.musa.matmul.allow_tf32` true/false/both false. `--env-probe` spawns
  fresh child processes for `MUDNN_GROUPGEMM_MULTISTREAM=0/1` and `MUDNN_LOG_LEVEL=0`
  (env read at library init).
- **Aux costs (not ranked):** `w.t().contiguous()` one-time copy, weight chunk pack,
  per-site x chunk pack, and 8-chunk FP32 reduction.
- Every variant is warmed up, event-timed (default 100 iters/trial, median of 3
  trials), compared against an FP32 reference (`max_abs`, rel-L2, cosine), and ranked
  by `us/site`. Memory is kept well under 200 MB by constructing padded weights per
  case and releasing them.

Static library inspection (remote `/usr/local/musa-5.2.0` + `torch_musa` 2.11):
`libmudnn` strings expose only `MUDNN_LOG_LEVEL`, `MUDNN_PROFILING_INFO_JSON_*`,
`MUDNN_PROFILING_ITERS`, `MUDNN_GROUPGEMM_MULTISTREAM`; `torch_musa`/`libmusa_python`
expose `MUSA_LAUNCH_BLOCKING`, `MUBLAS_WORKSPACE_CONFIG`, `TORCH_MUSA_*`.
There is **no dense-GEMM tile/algo/split-K env switch** in the installed libraries;
TF32 flags affect FP32, not BF16. The env probe is therefore expected to show no
effect for dense matmul, but verifies it rather than assuming.

Run (on a free GPU; pick hardware with env, no hardcoded device):

```bash
MUSA_VISIBLE_DEVICES=3 python /workspace/qwen4_moe_plugin/track_x_hc_gemm/bench_hc_down_layouts.py \
  --json /workspace/qwen4_moe_plugin/track_x_hc_gemm/results.json
# optional fresh-process env probe:
MUSA_VISIBLE_DEVICES=3 python /workspace/qwen4_moe_plugin/track_x_hc_gemm/bench_hc_down_layouts.py \
  --env-probe --json /workspace/qwen4_moe_plugin/track_x_hc_gemm/results_env.json
```

Script options: `--iters` (default 100), `--trials` (default 3), `--warmup` (20),
`--device` (optional logical device; leave unset to respect `MUSA_VISIBLE_DEVICES`),
`--json`, `--env-probe`.

## 4. Expected likely findings and decision rules

- **Pre-transposed `w_t` / `out=` / API replacement:** likely small changes unless
  MUDNN dispatches differently; per-call `.contiguous()` almost certainly loses due
  to the 4.45 MB copy. If `w_t` helps, pre-pack it at model load; do not transpose per
  site.
- **M/N padding:** mostly diagnostic. Padding M rows or N columns does wasted FLOPs
  and is not a production fix unless it changes the MUDNN kernel; M padding only
  becomes useful if independent HC sites can be batched, but the 81 HC sites are
  sequential along the network (residual/HC dependency between layers), and serving
  concurrency is already concatenated into M. Treat `concat` as a diagnostic of
  underfill, not as an integration path.
- **Sequential split-K (`splitK_views/wtpack/xcopy`):** each chunk still has the same
  small output-tile grid, so total GEMM time is approximately unchanged plus extra
  launch/reduction overhead; expected to be slower, unless MUDNN picks a better small-K
  kernel. This is still tested to rule it out.
- **Batched split-K (`bmm{S}`):** the key positive candidate. If MUDNN schedules batch
  tiles across SMs, GEMM time should scale down with S while the FP32 sum stays small
  (M*N*S BF16 ~0.84 MB for S=8). `bmm8_xcopy` gives the real per-site net cost
  (x pack + bmm + sum); compare against `aux_pack_x_split8` and `aux_reduce8` to see
  where time goes. If `bmm` itself does not parallelize batch, its latency will be
  ~bmm1 + sum and this path is dead.
- **Flags/env:** expected invariant for BF16; no tuning knob found statically.

**Decision rules after the run:**

1. Valid rows must pass `cos >= 0.9999`, `rel_l2 <= 5e-3`, `max_abs <= 0.25` against
   FP32 reference (split-K BF16 chunk rounding is the main source of small deviation;
   inspect exact `rel_l2`/`cos`, do not rely only on `ok`).
2. Compare `us/site` against **current 123 us/site** (not 188 us). A >2x win means
   **<61.5 us/site**.
3. If `bmm{S}` (prefer `bmm8_xcopy` for realistic packing, and `split8_xcopy` as
   sequential fallback) is <61.5 us/site with good accuracy -> proceed to the conditional
   integration in Section 5. If it is 62-120 us/site, it is a smaller win; weigh
   reduction-cache complexity against a custom WMMA retile.
4. If only padded/concat rows look fast per site, that is underfill evidence, not a
   deployable speedup (unless sites can genuinely be batched, which is not true in the
   current sequential HC chain).
5. If no MUDNN configuration reaches <61.5 us/site, do not replace the WMMA down kernel
   with MUDNN; use Track P's retile plan (`BM=64, BN=128/64, BK=64`, 4 warp-groups,
   double-buffered shared memory, fused reduction+SiLU) to close the gap.

## 5. Conditional integration changes for `hc_fused.py` (only if >2x found)

No changes have been applied. The following is the exact change set to apply under
HC/QSA ownership if the benchmark shows a >2x down speedup.

### 5.1 If batched split-K `torch.bmm` wins (primary candidate)

Current path in `/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue/hc_fused.py`:
- `_select_splits` lines 107-116; `_get_workspaces` lines 119-129 (allocates FP32
  `partial [splits,M,n_down]`).
- large path lines 267-316; current down call lines 285-290:
  `lib_wmma.hc_wmma_down_launch(...)` from `libhc_fused_wmma.so`.
- `n_down` line 189: `272` with combine (`256+4` rounded to multiple of 16), `256` without.
- epilogue contract in `hc_wmma_split.mu` lines 110-132: sum FP32 partials; for
  `col < 256`: `bv = bf16(v)`, `x = bv/4`, `lora = bf16(silu(x))`; for
  `col 256..259` and `use_combine`: `inj = bf16(v)`; cols 260..271 ignored.

Changes:
1. **Guard/fallback:** add an internal/env-gated branch
   (`QWEN4_HC_DOWN_MUDNN_BMM`, default off) so existing WMMA remains the fallback;
   keep `hc_supported` accepting the same contiguous BF16 `down_weight` shape.
2. **One-time packed weight:** cache in module-level dict keyed by
   `(str(device), down_weight.data_ptr(), tuple(down_weight.shape), down_weight._version)`
   a packed BF16 weight `w_bmm [S, K/S, n_pad]` contiguous, with `n_pad = n_down`
   if divisible/aligned for bmm (272 is a multiple of 16; try 272 first, else pad to
   288/512 with zeros; the script's `bmm8_n512pad` tests the fallback). Pack by copying
   `down_weight[:, i*kc:(i+1)*kc].t()` into `w_bmm[i]` (or `[S,n_pad,kc]` if a transposed
   bmm layout wins). This is a model-load/one-time cost, never per site; do it before
   graph capture. Start with `S=8`; script also tests 2/4.
3. **Per-(M, n_down, S, n_pad, device) cached workspace:** add `_get_down_ws(...)`
   returning preallocated:
   - `x_chunks`: BF16 `[S, M, K/S]` (M<=1024, S=8: small);
   - `bmm_out`: BF16 `[S, M, n_pad]`;
   - optional `sum_f32 [M, n_pad]` only if using PyTorch reduction before the epilogue;
   - output buffers already come from callers (`lora_out`, `injection_out`).
   Update `workspace_bytes`/`internal_bytes` (lines 428-438) to account for these
   instead of/in addition to the WMMA `partial` when the bmm path is active. Do all
   allocations before capture; inside graph replay only run the pack copy, bmm, and
   epilogue kernel. Do not call `.contiguous()`, `.t().contiguous()`, `torch.empty`,
   or weight packing inside `hc_fused_site_into` under capture.
4. **Replace the down call in the large path (lines 284-292):**
   - `xn_out` is produced by `hc_large_combine_norm_launch` as `[M,8192]` BF16.
   - Quick per-site pack:
     `x_chunks.copy_(xn_out.view(M, S, K // S).permute(1, 0, 2))`
     (one 3.1 MB copy at M=192; measure with `aux_pack_x_split8`; this is included in
     `bmm8_xcopy`). If this copy is a material fraction of the win, later fuse the
     chunk-major write into `hc_large_combine_norm_launch` (or add a small pack kernel)
     so `xn` is written directly as `[S,M,K/S]`; keep a plain `xn_out` or adjust
     `gate_mix` if it still expects `[M,8192]` stream layout.
   - One batched GEMM: `torch.bmm(x_chunks, w_bmm, out=bmm_out)` on the current stream
     (or explicit stream ptr if using MUSA kernels; PyTorch uses current stream).
   - Reduction + exact epilogue. Current kernel semantics must be preserved:
     sum chunk outputs in FP32; for `col < 256`, round the full sum to BF16
     (`bv = bf16(v)`) before `/4` and SiLU; for `use_combine` cols `256..259`, write
     raw BF16 injection logit; ignore cols `>=260`. Preferred implementation: extend
     or add a small MUSA epilogue kernel (reuse the pattern of
     `hc_wmma_down_epilogue` in `hc_wmma_split.mu`) that reads `bmm_out[S,M,n_pad]`
     BF16, accumulates each chunk as FP32, applies those exact rules, and writes
     `lora [M,256]` / `inj [M,4]`. If prototyping with PyTorch first, use cached
     buffers: `acc = torch.sum(bmm_out, dim=0, dtype=torch.float32)`, then compute
     lora/inj into the caller buffers; verify no allocation inside capture. Note that
     each chunk is BF16-rounded by bmm (unlike the current FP32 partial workspace), so
     validate accuracy against `test_hc_cached_f2.py` / full ref; expect small
     deviation but cos >=0.9999; if unacceptable, use S=4 or keep WMMA.
   - Up projection/gate path (lines 293-316) remains unchanged: it consumes
     `lora_out` BF16 as before; `gate_ws` reuse and `hc_large_gate_mix_launch` stay.
5. **Multi-stream split-K fallback (only if bmm does not parallelize):** if the
   benchmark shows `splitK`/bmm still underfilled but TE/speedup is otherwise good,
   launch S chunk `torch.mm` calls on S cached MUSA streams with event dependencies
   into a cached reduction; this is more complex and less graph-capture-friendly than
   bmm, so do it only with a measured >2x win. Do not start here.
6. **Tests/acceptance before enabling:** run `test_hc_cached_f2.py` at M=3/8/64/192/256,
   both `mode_combine/use_combine` combinations, cached==uncached, and graph capture
   + 50 replays; compare `lora`/`inj`/`block` against the existing HC/QSA/reference
   tolerances. Then `bench_hc_final.py` at M=64/192/256: require down+epi
   **<61.5 us/site at M=192** (from ~123 us; >2x), check memory budget/workspace
   accounting, and keep the WMMA env fallback.

### 5.2 If pre-transposed layout is unexpectedly the winner (>2x)

This is unlikely given F2's ~175-183 us independent-of-orientation result, but if the
sweep shows pre-transposed `w_t` / `out=` is >2x faster than the WMMA path:
- cache `w_t [K, n_down]` BF16 contiguous once at model load (keyed like above);
- in the large path replace the WMMA down call with
  `torch.mm(xn_out, w_t, out=down_buf)` using a cached `down_buf [M,n_down]` BF16;
- add/retain a small epilogue kernel applying the exact current rounding/SiLU/injection
  rules (lines 110-132 of `hc_wmma_split.mu`) because the current WMMA call writes
  `lora_out`/`injection_out` directly; do not add `w.t().contiguous()` per call;
- update workspace accounting and run the same numerical/graph/full-site tests.

### 5.3 If no >2x is found

Keep the current `hc_wmma_split.mu` down kernel and pursue Track P's retile
(`BM=64, BN=128` or `64x64`, `BK=64`, all 128/256 threads issuing WMMA, double-buffered
shared tiles, split-K 4-8 with fused reduction+SiLU epilogue). The script still gives a
clean ranked baseline showing that the gap is MUDNN scheduling/underfill rather than
API/layout.

## 6. Acceptance thresholds summary

| Metric | Current | >2x target |
|---|---:|---:|
| HC down at M=192 (site) | ~123 us (custom WMMA) | **<61.5 us** |
| HC/QSA MUDNN `F.linear` raw baseline | ~175-188 us | reference only |
| 81 sites/step saving if hit | — | >=4.9 ms/step |
| Numerics vs FP32 ref | — | cos >= 0.9999, rel_l2 <= 5e-3, max_abs <= 0.25 (inspect exact) |
| Memory (bench) | — | <200 MB (active), script reports allocated/peak |
| Graph | 50 replays exact in HC/QSA tests | must remain graph-safe; no capture-time alloc/pack |
