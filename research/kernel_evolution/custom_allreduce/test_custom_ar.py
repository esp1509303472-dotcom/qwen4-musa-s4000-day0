#!/usr/bin/env python3
"""Standalone 4-process validation + latency benchmark for Track H Custom AR.

Runs each rank as a separate process (GPU memory << 100MB/rank):
  * correctness for BF16 hidden [M, 2048], M = 3, 64, 192 (>=2 value variants)
  * 500 interleaved calls across the 3 shapes (no hang, bitwise correct)
  * MUSA graph capture + replay with changing inputs (no hang, seq advances)
  * latency comparison: 80 x 768 KiB all_reduce burst vs MCCL
  * all-4-ranks bit-exact equality
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import sys
import time
import traceback

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcar_wrapper import CustomAllreduce  # noqa: E402

SHAPES = [3, 64, 192]
NCOLS = 2048
WORLD = 4
TOL = 0.02


def make_case(M: int, seed: int, rank: int, device: torch.device):
    """Deterministic bf16 inputs for all ranks + exact fixed-order reference."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(M, NCOLS, generator=g, dtype=torch.float32) * 0.5
    xs = [(base + 0.125 * (r + 1)).to(torch.bfloat16) for r in range(WORLD)]
    ref = xs[0].float() + xs[1].float() + xs[2].float() + xs[3].float()
    ref_bf = ref.to(torch.bfloat16)
    x_dev = xs[rank].contiguous().to(device)
    ref_dev = ref_bf.contiguous().to(device)
    return x_dev, ref_dev, ref_bf


def bit_eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def check_out(tag: str, out: torch.Tensor, ref_dev: torch.Tensor,
              ref_cpu: torch.Tensor, errs: list):
    oc = out.detach().to("cpu", non_blocking=False)
    exact = bit_eq(oc, ref_cpu)
    if not exact:
        max_err = float((oc.float() - ref_cpu.float()).abs().max().item())
        nbad = int((oc.view(torch.int16) != ref_cpu.view(torch.int16)).sum().item())
        if max_err > TOL:
            errs.append(f"{tag}: max_err={max_err} nbad={nbad}")
    return exact


def worker(rank: int, port: int, shm_path: str, out_path: str, smoke: bool):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    torch.musa.set_device(rank)
    dev = torch.device(f"musa:{rank}")
    errs = []
    result = {"rank": rank}
    try:
        dist.init_process_group(
            backend="mccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=WORLD,
            timeout=datetime.timedelta(seconds=90),
        )
        # Force MCCL communicator init early; MCCL lazy init can transiently
        # fail with EAGAIN under GPU/agent contention, so retry briefly.
        barrier_ok = False
        last_exc = None
        for attempt in range(20):
            try:
                dist.barrier()
                barrier_ok = True
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(0.5)
        if not barrier_ok:
            raise RuntimeError(f"MCCL init barrier failed after retries: {last_exc}")
        torch.musa.reset_peak_memory_stats()
        ar = CustomAllreduce(rank=rank, world_size=WORLD, device_id=rank,
                             shm_path=shm_path)
        result["shm_bytes"] = int(ar.lib.qcar_get_total_bytes())
        result["max_elems"] = int(ar.max_elems)
        result["blocks"] = int(ar.lib.qcar_get_num_blocks())
        result["slots"] = int(ar.lib.qcar_get_num_slots())

        print(f"[rank{rank}] STAGE dist_init_done shm_init_done", flush=True)
        # Build cases: 2 value variants per shape.
        cases = {}
        for M in SHAPES:
            for v in range(2):
                seed = 1000 + M * 17 + v * 500
                x, ref_dev, ref_cpu = make_case(M, seed, rank, dev)
                cases[(M, v)] = (x, ref_dev, ref_cpu)

        print(f"[rank{rank}] STAGE cases_built", flush=True)
        # --- Single-call correctness per shape/variant ---
        exact_all = True
        max_diff_all = 0.0
        for M in SHAPES:
            for v in range(2):
                x, ref_dev, ref_cpu = cases[(M, v)]
                out = ar.all_reduce(x)
                torch.musa.synchronize()
                ok = check_out(f"M={M},v={v}", out, ref_dev, ref_cpu, errs)
                exact_all = exact_all and ok
                md = float((out.float() - ref_dev.float()).abs().max().item())
                max_diff_all = max(max_diff_all, md)
        print(f"[rank{rank}] STAGE single_done", flush=True)
        result["single_exact"] = bool(exact_all)
        result["single_max_abs_diff"] = max_diff_all
        if smoke:
            # Check all ranks agree bitwise via exact integer checksum sum.
            oc = out.detach().to("cpu")
            bits = oc.reshape(-1).view(torch.int16).to(torch.int64) & 0xFFFF
            idx = torch.arange(bits.numel(), dtype=torch.int64)
            hloc = torch.tensor([
                float(int((bits.sum()) % (1 << 20))),
                float(int(((bits * (idx % 251 + 1)).sum()) % (1 << 20))),
            ], dtype=torch.float32, device=dev)
            hsum = hloc.clone()
            dist.all_reduce(hsum)
            eq = bool(torch.equal(hsum, hloc * WORLD))
            result["smoke_hash_equal"] = eq
            if not eq:
                errs.append("smoke: rank hashes differ")
            result["errors"] = errs
            print(f"[rank{rank}] SMOKE " + json.dumps(result), flush=True)
            ar.close()
            dist.destroy_process_group()
            return

        print(f"[rank{rank}] STAGE interleaved_start", flush=True)
        # --- 500 interleaved calls ---
        t0 = time.perf_counter()
        inter_errs = 0
        last_out = None
        for i in range(500):
            M = SHAPES[i % 3]
            v = (i // 3) % 2
            x, ref_dev, ref_cpu = cases[(M, v)]
            out = ar.all_reduce(x)
            torch.musa.synchronize()
            if not bit_eq(out, ref_dev):
                inter_errs += 1
                if inter_errs <= 3:
                    errs.append(f"interleaved i={i} M={M} v={v} mismatch")
            last_out = out
        torch.musa.synchronize()
        result["interleaved_calls"] = 500
        result["interleaved_mismatches"] = inter_errs
        result["interleaved_s"] = round(time.perf_counter() - t0, 4)
        print(f"[rank{rank}] STAGE interleaved_done mism={inter_errs} s={result['interleaved_s']}", flush=True)

        print(f"[rank{rank}] STAGE graph_start", flush=True)
        # --- Graph capture + replay with changing input ---
        graph_info = {}
        for gi, M in enumerate([192, 64]):
            xA, refA, refA_cpu = cases[(M, 0)]
            xB, refB, refB_cpu = cases[(M, 1)]
            static_in = xA.clone().contiguous()
            side = torch.musa.Stream()
            side.wait_stream(torch.musa.current_stream())
            with torch.musa.stream(side):
                for _ in range(3):
                    ar.all_reduce(static_in)
            torch.musa.current_stream().wait_stream(side)
            torch.musa.synchronize()
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g):
                out_static = ar.all_reduce(static_in)
            torch.musa.synchronize()
            mism = 0
            for k in range(30):
                if k % 2 == 0:
                    static_in.copy_(xB)
                    ref = refB
                else:
                    static_in.copy_(xA)
                    ref = refA
                g.replay()
                torch.musa.synchronize()
                if not bit_eq(out_static, ref):
                    mism += 1
                    if mism <= 3:
                        errs.append(f"graph M={M} replay k={k} mismatch")
            graph_info[f"M{M}"] = {"replays": 30, "mismatches": mism}
            print(f"[rank{rank}] STAGE graph M{M} done mism={mism}", flush=True)
            if gi == 0:
                g192, in192, out192, refs192 = g, static_in, out_static, (refA, refB, xA, xB)
            else:
                g64, in64, out64, refs64 = g, static_in, out_static, (refA, refB, xA, xB)
        # Interleave two graphs
        mism_il = 0
        for k in range(20):
            if k % 2 == 0:
                in192.copy_(refs192[3]); g192.replay(); torch.musa.synchronize()
                if not bit_eq(out192, refs192[1]): mism_il += 1
                in64.copy_(refs64[2]); g64.replay(); torch.musa.synchronize()
                if not bit_eq(out64, refs64[0]): mism_il += 1
            else:
                in192.copy_(refs192[2]); g192.replay(); torch.musa.synchronize()
                if not bit_eq(out192, refs192[0]): mism_il += 1
                in64.copy_(refs64[3]); g64.replay(); torch.musa.synchronize()
                if not bit_eq(out64, refs64[1]): mism_il += 1
        graph_info["interleaved"] = {"iterations": 20, "mismatches": mism_il}
        if mism_il:
            errs.append(f"graph interleaved mismatches={mism_il}")
        result["graph"] = graph_info
        print(f"[rank{rank}] STAGE graph_interleaved_done mism={mism_il}", flush=True)

        print(f"[rank{rank}] STAGE all_equal_start", flush=True)
        # --- All-rank bit-exact equality on [192, 2048] output ---
        x192, ref192_dev, ref192_cpu = cases[(192, 0)]
        out_eq = ar.all_reduce(x192)
        torch.musa.synchronize()
        local_exact = bit_eq(out_eq, ref192_dev)
        oc = out_eq.detach().to("cpu")
        bits = oc.reshape(-1).view(torch.int16).to(torch.int64) & 0xFFFF
        idx = torch.arange(bits.numel(), dtype=torch.int64)
        hloc = torch.tensor([
            float(int((bits.sum()) % (1 << 20))),
            float(int(((bits * (idx % 251 + 1)).sum()) % (1 << 20))),
        ], dtype=torch.float32, device=dev)
        hsum = hloc.clone()
        dist.all_reduce(hsum)
        hashes_equal = bool(torch.equal(hsum, hloc * WORLD))
        all_equal = bool(local_exact and hashes_equal)
        result["all_ranks_bit_exact"] = all_equal
        if not all_equal:
            errs.append(f"all-rank bit-exact equality failed local={local_exact} hashes={hashes_equal}")

        print(f"[rank{rank}] STAGE all_equal_done {all_equal}", flush=True)
        # --- Latency: 80 x 768KiB burst and synced ---
        x = x192
        out_pre = torch.empty_like(x)
        for _ in range(10):
            ar.all_reduce(x, out=out_pre)
        torch.musa.synchronize()

        def custom_trial_burst():
            dist.barrier()
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(80):
                ar.all_reduce(x, out=out_pre)
            torch.musa.synchronize()
            return (time.perf_counter() - t0) * 1000.0

        def custom_trial_alloc():
            dist.barrier()
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(80):
                ar.all_reduce(x)
            torch.musa.synchronize()
            return (time.perf_counter() - t0) * 1000.0

        def custom_trial_synced():
            dist.barrier()
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                ar.all_reduce(x, out=out_pre)
                torch.musa.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / 20.0

        custom_burst = [custom_trial_burst() for _ in range(5)]
        custom_alloc = [custom_trial_alloc() for _ in range(3)]
        custom_synced = [custom_trial_synced() for _ in range(3)]

        # MCCL comparison (in-place all_reduce on same shape/dtype)
        xm = x.clone()
        for _ in range(5):
            dist.all_reduce(xm)
        torch.musa.synchronize()

        def mccl_trial_burst():
            dist.barrier()
            xm.copy_(x)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(80):
                dist.all_reduce(xm)
            torch.musa.synchronize()
            return (time.perf_counter() - t0) * 1000.0

        def mccl_trial_synced():
            dist.barrier()
            xm.copy_(x)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                dist.all_reduce(xm)
                torch.musa.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / 20.0

        mccl_burst = [mccl_trial_burst() for _ in range(5)]
        mccl_synced = [mccl_trial_synced() for _ in range(3)]

        def med(v):
            return sorted(v)[len(v) // 2]

        result["latency"] = {
            "custom_burst_80_ms": custom_burst,
            "custom_burst_80_median_ms": med(custom_burst),
            "custom_burst_per_op_median_ms": med(custom_burst) / 80.0,
            "custom_alloc_burst_80_ms": custom_alloc,
            "custom_alloc_burst_80_median_ms": med(custom_alloc),
            "custom_synced_per_op_median_ms": med(custom_synced),
            "custom_synced_trials_ms": custom_synced,
            "mccl_burst_80_ms": mccl_burst,
            "mccl_burst_80_median_ms": med(mccl_burst),
            "mccl_burst_per_op_median_ms": med(mccl_burst) / 80.0,
            "mccl_synced_per_op_median_ms": med(mccl_synced),
            "mccl_synced_trials_ms": mccl_synced,
        }
        print(f"[rank{rank}] STAGE timing_done", flush=True)
        # Verify custom output after timing still correct
        if not bit_eq(out_pre, ref192_dev):
            errs.append("timing output mismatch")

        peak_alloc = torch.musa.max_memory_allocated() / (1024.0 * 1024.0)
        result["max_memory_allocated_mb"] = peak_alloc
        result["max_memory_reserved_mb"] = torch.musa.max_memory_reserved() / (1024.0 * 1024.0)
        result["errors"] = errs
        result["ok"] = len(errs) == 0
        print(f"[rank{rank}] STAGE finalize", flush=True)

        # Gather per-rank results via small files + barrier (MCCL all_gather is
        # flaky on this build: EAGAIN), then rank0 writes combined JSON.
        rank_file = f"{out_path}.rank{rank}"
        with open(rank_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        dist.barrier()
        if rank == 0:
            ranks = []
            for r in range(WORLD):
                try:
                    with open(f"{out_path}.rank{r}", "r", encoding="utf-8") as f:
                        ranks.append(json.load(f))
                except Exception as e:
                    ranks.append({"rank": r, "read_error": str(e)})
            keys = ["custom_burst_80_median_ms", "custom_burst_per_op_median_ms",
                    "custom_synced_per_op_median_ms",
                    "custom_alloc_burst_80_median_ms",
                    "mccl_burst_80_median_ms", "mccl_burst_per_op_median_ms",
                    "mccl_synced_per_op_median_ms"]
            summary = {}
            for k in keys:
                vals = [r.get("latency", {}).get(k) for r in ranks
                        if isinstance(r.get("latency", {}).get(k), (int, float))]
                if vals:
                    summary[k + "_max"] = max(vals)
                    summary[k + "_mean"] = sum(vals) / len(vals)
            mems = [r.get("max_memory_allocated_mb") for r in ranks
                    if isinstance(r.get("max_memory_allocated_mb"), (int, float))]
            if mems:
                summary["max_memory_allocated_mb_max"] = max(mems)
            summary["all_ok"] = all(r.get("ok") for r in ranks)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"ranks": ranks, "summary": summary}, f, indent=2)
            for r in range(WORLD):
                try:
                    os.unlink(f"{out_path}.rank{r}")
                except OSError:
                    pass

        print(f"[rank{rank}] RESULT " + json.dumps(result), flush=True)
        ar.close()
        dist.destroy_process_group()
    except Exception as exc:
        result["exception"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        print(f"[rank{rank}] EXCEPTION " + json.dumps(result), flush=True)
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="/workspace/qwen4_moe_plugin/track_h_custom_ar/test_custom_ar_results.json")
    args = ap.parse_args()
    # Keep thread count tiny: container cgroup pids.max=2048 shared with other
    # agents; 4 workers x default OpenMP threads can exhaust it (EAGAIN).
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    port = free_port()
    shm_path = f"/dev/shm/qwen4_car_test_{os.getpid()}_{port}.bin"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    os.environ["MTHREADS_VISIBLE_DEVICES"] = "0,1,2,3"
    try:
        mp.spawn(worker, args=(port, shm_path, args.out, args.smoke), nprocs=4, join=True)
    finally:
        try:
            if os.path.exists(shm_path):
                os.unlink(shm_path)
        except OSError:
            pass
    print("TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
