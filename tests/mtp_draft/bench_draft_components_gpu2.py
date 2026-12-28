"""Lightweight GPU2 microbenchmarks for MTP draft component estimates.

<200MB extra GPU tensors: E=256 quantized draft-MoE weights (112MB), fc full
weights (16MB), small activations/workspaces.
"""
from __future__ import annotations

import json
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_a_fast_moe")
import qwen4_fast_moe as fm

DEV = torch.device("musa:0")


def _prepopulate_oversized_workspace(M, E=256):
    key = (str(DEV), M, 8, E, 2048, 128)
    if key in fm._WORKSPACE_CACHE:
        return
    routes = M * 8
    min_e = min(routes, E)
    max_padded = routes + 15 * min_e
    fm._WORKSPACE_CACHE[key] = {
        "sorted_ids": torch.empty(max_padded, dtype=torch.int32, device=DEV),
        "expert_ids": torch.empty(max_padded, dtype=torch.int32, device=DEV),
        "num_padded": torch.empty(1, dtype=torch.int32, device=DEV),
        "act": torch.empty((routes, 128), dtype=torch.bfloat16, device=DEV),
        "y": torch.empty((routes, 2048), dtype=torch.bfloat16, device=DEV),
        "max_blocks": max_padded,
    }


def bench_events(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) / iters


def bench_moe(E=256):
    print(f"=== FastMoE fast_moe W4A16 E={E} topk=8 H=2048 I=128 ===")
    torch.manual_seed(0)
    w13 = torch.randint(0, 255, (E, 256, 1024), dtype=torch.uint8, device=DEV)
    s13 = torch.ones(E, 256, 32, dtype=torch.float32, device=DEV)
    w2 = torch.randint(0, 255, (E, 2048, 64), dtype=torch.uint8, device=DEV)
    s2 = torch.ones(E, 2048, 2, dtype=torch.float32, device=DEV)
    for M in (64, 192, 256):
        _prepopulate_oversized_workspace(M, E)
        hid = torch.randn(M, 2048, dtype=torch.bfloat16, device=DEV) * 0.02
        logits = torch.randn(M, E, device=DEV)
        v, ids = torch.topk(logits, 8, dim=-1)
        ids = ids.to(torch.int32).contiguous()
        wts = torch.softmax(v, dim=-1).contiguous()
        out = torch.empty_like(hid)
        ws = fm.get_workspace(M, 8, E, 2048, 128, DEV)
        stream = torch.musa.current_stream().musa_stream
        ms = bench_events(
            lambda: fm.fast_moe(hid, ids, wts, w13, s13, w2, s2, out=out, ws=ws, stream=stream),
            warmup=5, iters=50,
        )
        print(f"  M={M:3d}: {ms:.3f} ms")
        del hid, logits, v, ids, wts, out, ws
    del w13, s13, w2, s2
    torch.musa.empty_cache()


def bench_fc():
    print("=== draft fc_embedding/fc_hidden full local linear (TP4 weights gathered) ===")
    root = "/workspace/models/Qwen4-35B-A3B-W4A16"
    wm = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]
    dev = DEV
    for key in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
        with safe_open(root + "/" + wm[key], framework="pt", device="cpu") as f:
            w = f.get_slice(key)[:].to(dev).contiguous()
        if key.endswith("fc_embedding.weight"):
            shapes = ((64, 2048), (192, 2048))
        else:
            shapes = ((64, 4, 2048), (192, 4, 2048))
        for shp in shapes:
            x = torch.randn(shp, dtype=torch.bfloat16, device=dev) * 0.02
            ms = bench_events(lambda: torch.nn.functional.linear(x, w), warmup=5, iters=50)
            flops = 2 * (int(torch.tensor(shp).prod().item()) // shp[-1]) * 2048 * 2048
            print(f"  {key.split('.')[1]} shape={shp}: {ms:.3f} ms ({flops/8e9:.2f} GFLOP @ {flops/8e9/ms*1000:.0f} GF/s)")
        del w
    torch.musa.empty_cache()


def bench_lmhead_estimate():
    """Estimate draft lm_head local-argmax GEMM from a scaled local vocab shard.

    Actual TP4 local shard is 62080 x 2048 BF16 (254MB) which exceeds the
    200MB GPU2 test budget; time 8192 rows and scale linearly (plus measure
    bandwidth bound column range) to bound the cost.
    """
    print("=== draft lm_head local GEMM estimate (scaled row count) ===")
    rows = 8192
    w = torch.randn(rows, 2048, dtype=torch.bfloat16, device=DEV) * 0.02
    for M in (64, 192):
        x = torch.randn(M, 2048, dtype=torch.bfloat16, device=DEV) * 0.02
        ms = bench_events(lambda: torch.nn.functional.linear(x, w), warmup=3, iters=20)
        scale = 62080 / rows
        print(f"  rows={rows} M={M}: {ms:.3f} ms -> linear-scaled 62080 rows ~{ms*scale:.2f} ms")
        del x
    del w
    torch.musa.empty_cache()


if __name__ == "__main__":
    print(f"device={DEV} initial allocated={torch.musa.memory_allocated()/1e6:.1f} MB")
    bench_moe(256)
    print(f"after moe allocated={torch.musa.memory_allocated()/1e6:.1f} MB")
    bench_fc()
    print(f"after fc allocated={torch.musa.memory_allocated()/1e6:.1f} MB")
    bench_lmhead_estimate()
    print(f"end allocated={torch.musa.memory_allocated()/1e6:.1f} MB")
