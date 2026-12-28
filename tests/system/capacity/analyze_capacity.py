#!/usr/bin/env python3
"""CPU-only capacity / memory audit for Qwen4 TP4 W4A16 + fp8 QSA KV.

Reads existing logs under /workspace/bench only; no GPU calls.
Reproduces vLLM hybrid KV block capacity (block=576, bpr=138, bytes/block
= 3,649,536 B from FP8 QSA KV/V validated model) and prints required utilization.
"""
from __future__ import annotations
import math, re, glob, os

GIB = 2 ** 30
TOTAL_GPU_BYTES = 51_432_370_176  # 47.900 GiB usable on S4000 (47.9 GiB log)
TOTAL_GIB = TOTAL_GPU_BYTES / GIB
L = 69632
BLOCK = 576
BPB = 3_649_536   # fp8 main 11*(576*512 + 144*128*2)
BPR = 138        # ceil(69632/576)=121 + 12 GDN + 4 PLE + 1 ring
PEAK_ACT_GIB = 0.39

def cap(util: float, nonkv_gib: float):
    avail = util * TOTAL_GIB - nonkv_gib
    nb = int(avail * GIB // BPB)
    conc = nb / BPR
    tokens = conc * L
    return avail, nb, conc, tokens

def blocks_for(seq: int) -> int:
    return math.ceil(seq / BLOCK) + 17

def parse_memdbg(path):
    t = open(path, errors="ignore").read()
    lines = re.findall(
        r"Total non KV cache memory: ([\d.]+)GiB; torch peak memory increase: "
        r"([\d.]+)GiB; total consumed \(from mem_get_info\): ([\d.]+)GiB; "
        r"weights memory: ([\d.]+)GiB", t)
    rows = [tuple(map(float, x)) for x in lines]
    avail = [float(x) for x in re.findall(r"Available KV cache memory: ([\d.]+) GiB", t)]
    size = re.findall(r"MUSA KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", t)
    return rows, avail, size

def parse_worker_mem(path):
    t = open(path, errors="ignore").read()
    rows = re.findall(
        r"Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\), "
        r"([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory", t)
    rows = [tuple(map(float, x)) for x in rows]
    kv = re.findall(r"Current kv cache memory in use is ([\d.]+) GiB", t)
    avail = [float(x) for x in re.findall(r"Available KV cache memory: ([\d.]+) GiB", t)]
    size = re.findall(r"MUSA KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", t)
    groups = re.findall(r"kv cache group sizes \(([^)]*)\)", t)
    return rows, [float(x) for x in kv], avail, size, groups

def max_logits_workspace(mb: int):
    width = math.ceil(math.ceil(69632 / 4) / 64) * 64  # 17408
    block_topk = 2048 // 4
    budget = mb * 1024 * 1024
    rows = max(1, budget // (width * 4))
    rows = min(rows, max(1, budget // max(block_topk * 8, 1)))
    logits = budget
    masked = rows * width * 4
    scores = rows * min(block_topk, width) * 4
    indices = rows * min(block_topk, width) * 8
    subchunks_4096 = math.ceil(4096 / rows)
    return dict(mb=mb, width=width, rows=rows, logits_mib=logits / 2**20,
                masked_mib=masked / 2**20, scores_mib=scores / 2**20,
                indices_mib=indices / 2**20,
                total_mib=(logits + masked + scores + indices) / 2**20,
                subchunks=subchunks_4096)

print("=" * 78)
print("fused GDNFG k3 capacity audit (CPU-only; data from /workspace/bench logs)")
print("=" * 78)
print(f"TOTAL_GPU={TOTAL_GIB:.4f} GiB; fp8 KV layout: block={BLOCK}, bpr={BPR}, "
      f"bytes/block={BPB:,} ({BPB/GIB:.4f} GiB)")
print(f"Required live token slots: arithmetic 64*(65536+1024)={64*(65536+1024):,} "
      f"(prompt notes 4,260,608; diff 768 = 12 tok/stream); 64*(65536+1536)={64*(65536+1536):,} "
      f"(matches prompt 4,292,608); margin=4,350,000; 64*69632={64*69632:,}")
for seq in (66560, 67072):
    bpr_s = blocks_for(seq)
    print(f"  exact blocks for 64 x {seq}: bpr(seq)={bpr_s}; need {64*bpr_s} blocks; "
          f"KV bytes={64*bpr_s*BPB/GIB:.2f} GiB/rank")

print("\n--- Observed phase3 clean-start logs ---")
phase3 = [
    ("phase3_memdbg_server.log", "PLE_PINNED=1, fp8, util0.90 (DEBUG profile lines)"),
    ("phase3_ab_nopin_server.log", "PLE_PINNED=0, fp8, util0.90"),
    ("phase3_ab_bf16kv_server.log", "PLE_PINNED=0, fp8, util0.90"),
    ("phase3_ab_bf16kv2_server.log", "PLE_PINNED=0, bf16 KV, util0.90"),
    ("phase3_cand_server.log", "PLE_PINNED=1, fp8, util0.90"),
    ("phase3_diag_server.log", "PLE_PINNED=1, fp8, util0.90"),
]
runs = {}
for fn, desc in phase3:
    p = os.path.join("/workspace/bench", fn)
    if not os.path.exists(p):
        continue
    rows, kv, avail, size, groups = parse_worker_mem(p)
    prof, prof_avail, prof_size = parse_memdbg(p)
    all_rows = rows
    if not all_rows and fn == "phase3_memdbg_server.log":
        # rows are (non_kv, torch_peak_inc, total_consumed, weights)
        all_rows = [(r[2], PEAK_ACT_GIB, 0.08) for r in prof]
    worst_consumed = max((r[0] for r in all_rows), default=float("nan"))
    worst_peak = max((r[1] for r in all_rows), default=PEAK_ACT_GIB)
    worst_nonkv_calc = worst_consumed + PEAK_ACT_GIB if all_rows else float("nan")
    # Prefer measured non_kv from MemoryProfilingResult when present
    worst_nonkv = max((r[0] for r in prof), default=worst_nonkv_calc)
    obs_tokens = int(size[0][0].replace(",", "")) if size else None
    obs_conc = float(size[0][2]) if size else None
    obs_kv = max(kv) if kv else (max(prof_avail) if prof_avail else float("nan"))
    print(f"\n[{fn}] {desc}")
    print(f"  rank consumed GiB: {[round(r[0],2) for r in all_rows]}; "
          f"worst non-KV (consumed+0.39): {worst_nonkv_calc:.2f} GiB")
    if prof:
        print(f"  MemoryProfilingResult (non_kv, torch_peak_inc, consumed, weights): "
              f"{[(round(x[0],2), round(x[1],2), round(x[2],2), round(x[3],2)) for x in prof]}")
    if obs_tokens is not None and not math.isnan(worst_nonkv):
        model_tokens = cap(0.90, worst_nonkv)[3]
        print(f"  observed tokens={obs_tokens:,} ({obs_conc:.2f}x) @0.90; "
              f"block-model from worst non-KV={worst_nonkv:.2f} GiB -> {model_tokens:,.0f} tokens")
    elif obs_tokens is not None:
        print(f"  observed tokens={obs_tokens:,} ({obs_conc:.2f}x) @0.90; "
              f"no per-rank consumed lines in this log")
    if groups:
        print(f"  kv groups={groups[0]}")
    runs[fn] = dict(desc=desc, worst_nonkv=worst_nonkv, obs_tokens=obs_tokens)

print("\n--- Clean-start memory breakdown (phase3_memdbg DEBUG profile) ---")
prof, _, _ = parse_memdbg("/workspace/bench/phase3_memdbg_server.log")
if prof:
    w = max(r[3] for r in prof)
    nonkv = max(r[0] for r in prof)
    torch_peak_inc = max(r[1] for r in prof)
    consumed = max(r[2] for r in prof)
    residual = nonkv - w - torch_peak_inc
    avg_nonkv = sum(r[0] for r in prof) / len(prof)
    avg_resid = avg_nonkv - w - torch_peak_inc
    print(f"max rank non_kv={nonkv:.2f} GiB; avg rank non_kv={avg_nonkv:.2f} GiB; weights={w:.2f} GiB; torch_peak_increase={torch_peak_inc:.2f} GiB")
    print(f"residual 'non-torch' above weights+torch peak = max {residual:.2f} GiB/rank, avg {avg_resid:.2f} GiB/rank "
          f"(matches task note ~8.3 GiB; range across logs ~7.9-10 GiB)")
    print("Known/estimated components:")
    print("  * MUSA runtime/context/MCCL snapshot before weights: 2.09-2.35 GiB "
          "(worker init snapshot non_torch_memory)")
    print("  * CUDAGraph pool captured during profile: 0.08 GiB (first capture 0.20 GiB temp)")
    print("  * QSA topk_indices_buffer (11 QSA owners): 11*4096*2052*4 B = "
          f"{11*4096*2052*4/2**30:.3f} GiB")
    print("  * FastMoE fast_moe workspace cache (all prewarm Ms): ~0.06 GiB; "
          "router fusion/I scratch+fused weights: ~0.25-0.35 GiB")
    print("  * MTP draft BF16 originals retained beside W4A16 copies: ~0.73 GiB "
          "(536MB+134MB BF16 vs 113MB W4A16)")
    print("  * Remainder (~4-5 GiB) not attributable to named plugin allocations: "
          "MUDNN/S4000_ops/runtime internal buffers + torch_musa allocator "
          "fragmentation/residual; rank spread 15.7-18.8 GiB confirms allocator/rank order effects.")
    print("  * Note: PLE_PINNED=1 did NOT produce the theoretical 9.54 GiB TP4 saving "
          "in measured logs; worst-rank delta vs PLE_PINNED=0 is ~0.5-2.4 GiB.")

print("\n--- Capacity vs utilization (block model, L=69632, bpr=138) ---")
scenarios = [
    ("clean_memdbg_pinned_worst16.84", 16.84, "PLE_PINNED=1 clean memdbg worst rank (0.90->3,899,896)"),
    ("needed_threshold_16.5", 16.50, "what non-KV would be needed for margin at 0.96"),
    ("nopin_best_17.78", 17.78, "PLE_PINNED=0 best observed worst-rank (phase3_ab_bf16kv)"),
    ("nopin_typ_18.00", 18.00, "PLE_PINNED=0 typical"),
    ("nopin_worst_19.19", 19.19, "PLE_PINNED=0 worst observed (phase3_ab_nopin worst rank)"),
]
for name, nonkv, note in scenarios:
    print(f"\n### {name}: non_kv={nonkv:.2f} GiB -- {note}")
    print("  util  availGiB  blocks  conc    tokens       vs4.2926M vs4.35M  GPU-peak headroom*")
    for u in (0.90, 0.95, 0.955, 0.96, 0.965, 0.97, 0.98, 1.0):
        a, nb, c, t = cap(u, nonkv)
        head = (1 - u) * TOTAL_GIB - 0.79  # observed peak ~= requested+0.79 GiB at 0.90
        flag = "YES" if t >= 4.35e6 else ("4.2926" if t >= 4292608 else "NO")
        print(f"  {u:4.3f} {a:8.2f} {nb:6d} {c:5.2f} {t:11,.0f} {flag:>8s}           {head:6.2f} GiB")
    for target in (4260608, 4292608, 4350000, 4456448):
        lo, hi = 0.0, 1.5
        for _ in range(70):
            mid = (lo + hi) / 2
            if cap(mid, nonkv)[3] >= target:
                hi = mid
            else:
                lo = mid
        print(f"  required util for tokens >= {target:,}: {hi:.4f}")
    for seq in (66560, 67072):
        need_blocks = 64 * blocks_for(seq)
        need_avail = need_blocks * BPB / GIB
        req_util = (need_avail + nonkv) / TOTAL_GIB
        print(f"  required util for 64 x {seq} ({need_blocks} blocks; avail {need_avail:.2f} GiB): {req_util:.4f}")
    # Max non-KV allowed at safe utils for targets
    for u in (0.955, 0.96, 0.97):
        max_nonkv_42926 = u * TOTAL_GIB - (64 * blocks_for(67072) * BPB / GIB)
        max_nonkv_4350 = u * TOTAL_GIB - (math.ceil(4350000 / L * BPR) * BPB / GIB)
        print(f"  at util {u:.3f}: max non_kv for 64x67072 = {max_nonkv_42926:.2f} GiB; "
              f"for 4.35M token capacity ~{max_nonkv_4350:.2f} GiB")

print("\n--- VLLM_SPARSE_INDEXER_MAX_LOGITS_MB sensitivity (QSA prefill 68K) ---")
for mb in (128, 64, 32):
    r = max_logits_workspace(mb)
    print(f"  MB={mb:3d}: chunk_rows={r['rows']:4d} logits={r['logits_mib']:.1f}MiB "
          f"masked={r['masked_mib']:.1f}MiB scores={r['scores_mib']:.1f}MiB "
          f"indices={r['indices_mib']:.1f}MiB total={r['total_mib']:.1f}MiB "
          f"subchunks/4096={r['subchunks']}")
r128 = max_logits_workspace(128); r64 = max_logits_workspace(64); r32 = max_logits_workspace(32)
for label, r in (("128->64", r64), ("128->32", r32)):
    save = (r128['total_mib'] - r['total_mib']) / 1024
    print(f"  saving {label}: ~{r128['total_mib']-r['total_mib']:.0f} MiB ({save:.3f} GiB) peak prefill temp "
          f"-> ~{save*GIB/BPB/BPR*L:,.0f} capacity tokens at fixed util")
print("  NOTE: J1 workspace requirement at M=256, 68K = 20.71 MB (test_extra) fits 32MB budget; "
      "do not lower below ~24MB or J1 _get_workspace returns None and silently falls back.")
print("  NOTE: 64K prefill chunks: max_num_batched_tokens=4096, 68K prompt ~17 chunks; "
      "subchunks/chunk 3 (128MB) -> 5 (64MB) -> 9 (32MB), so 32MB adds ~3x indexer launch loops (TTFT cost).")

print("\n--- Safe-util / headroom recommendation ---")
print("Observed long1k (phase3_cand) peak GPU mem 44,957/49,152 MiB at util0.90 ->")
print("peak ~= U*47.9 + 0.79 GiB; total headroom at U: (1-U)*47.9 - 0.79 GiB.")
for u in (0.95, 0.955, 0.96, 0.97):
    print(f"  U={u:.3f}: approx peak={u*TOTAL_GIB+0.79:5.2f} GiB; headroom={(1-u)*TOTAL_GIB-0.79:5.2f} GiB")
print("RECOMMENDED: GPU_MEM_UTIL=0.96 (safe ceiling; 1.1-1.4 GiB total headroom incl. 64K prefill).")
print("  PLE_PINNED=0 measured worst-rank non-KV 17.78-19.19 GiB => 0.96 gives ~3.98-4.19M tokens,")
print("  BELOW 4.2926M/4.35M target. Even 0.97 only gives 4.05-4.26M with PLE_PINNED=0 and leaves")
print("  ~0.65 GiB physical headroom (unsafe). 4.35M target requires non-KV <=16.7 GiB @0.96 or")
print("  <=17.3 GiB @0.97; clean-start PLE_PINNED=1 memdbg 16.84 GiB would meet at 0.96-0.97 but")
print("  PLE_PINNED is explicitly disabled. Do not count the theoretical 9.54 GiB PLE saving.")
