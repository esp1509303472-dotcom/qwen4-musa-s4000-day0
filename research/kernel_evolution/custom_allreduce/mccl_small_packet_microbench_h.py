#!/usr/bin/env python3
"""Standalone MCCL small-packet all_reduce microbenchmark (system).

Workload of interest: 4-GPU, BF16 tensor of shape [192, 2048] (768 KiB),
80 all_reduce calls, sweeping MCCL_PROTO / MCCL_ALGO / MCCL_NTHREADS.

Design notes / safety:
  * MCCL reads most env vars when its communicator is constructed.  Every
    configuration is therefore run in a fresh Python subprocess with the env
    applied BEFORE torch_musa/MCCL is imported.
  * By default the script refuses to run if a live `vllm serve` process or a
    listener on :8000 is detected, so it cannot perturb an online service by
    accident.  Pass --allow-running-service only after the service is stopped.
  * Recommended invocation after the online service is stopped:
      source /workspace/musa_env.sh
      python3 mccl_small_packet_microbench.py \
        --devices 0,1,2,3 \
        --protos LL,LL128,Simple --algos Tree,Ring \
        --nthreads default,256,512 \
        --iters 80 --warmup 10 --trials 3 \
        --out /workspace/qwen4_moe_plugin/track_e_system/mccl_results.json

Observed libmccl 2.11.4 facts (binary strings + tiny 1-rank GPU3 check):
  * Recognized env vars include MCCL_PROTO, MCCL_PROTOS, MCCL_ALGO,
    MCCL_ALGOS, MCCL_NTHREADS, MCCL_LL128_NTHREADS, MCCL_LL128_BUFFSIZE,
    MCCL_LL_BUFFSIZE, MCCL_BUFFSIZE, MCCL_IGNORE_CPU_AFFINITY.
  * MCCL_NTHREADS=128 is rejected (WARN, minimum 256/512 depending on the
    tuning entry); MCCL_NTHREADS=512 was accepted without warning in a
    Tree/LL128 tiny check.  Use 256/512 only as starting points and compare.
  * MCCL_DEBUG=INFO MCCL_DEBUG_SUBSYS=INIT,TUNING prints env/tuning diagnostics
    (use --debug to enable and preserve child warning lines in the result).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from typing import Any, Optional


RESULT_PREFIX = "TRACK_E_MCCL_RESULT "


def _parse_csv_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _parse_shape(value: str) -> tuple[int, int]:
    parts = [int(x) for x in value.lower().replace("x", ",").split(",") if x.strip()]
    if len(parts) != 2 or parts[0] <= 0 or parts[1] <= 0:
        raise argparse.ArgumentTypeError("shape must be e.g. 192,2048 or 192x2048")
    return parts[0], parts[1]


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _vllm_serve_pids() -> list[int]:
    pids: list[int] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "vllm" in cmd and " serve " in f" {cmd} ":
            pids.append(pid)
    return pids


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(
    rank: int,
    world_size: int,
    nrows: int,
    ncols: int,
    dtype_name: str,
    iters: int,
    warmup: int,
    trials: int,
    synced_iters: int,
) -> None:
    # Env is already set by the outer subprocess before this module imports
    # torch / torch_musa.  Set rank/world metadata before process group init.
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    import torch
    import torch_musa  # noqa: F401
    import torch.distributed as dist

    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)

    dtype = getattr(torch, dtype_name)
    elem_size = 2 if dtype_name in ("bfloat16", "float16", "half") else 4
    nbytes = nrows * ncols * elem_size
    x = torch.full(
        (nrows, ncols),
        float(rank + 1),
        dtype=dtype,
        device=f"musa:{rank}",
    )
    expected = float(sum(range(1, world_size + 1)))
    check = x.clone()
    dist.all_reduce(check)
    torch.musa.synchronize()
    try:
        max_err = float((check.float() - expected).abs().max().item())
    except Exception:
        max_err = float("nan")
    check_ok = abs(max_err) <= 0.05

    for _ in range(max(1, warmup)):
        dist.all_reduce(x)
    torch.musa.synchronize()

    def _timed_trial(sync_each: bool, count: int) -> float:
        dist.barrier()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(count):
            dist.all_reduce(x)
            if sync_each:
                torch.musa.synchronize()
        torch.musa.synchronize()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0 / max(count, 1)

    burst_ms: list[float] = []
    for _ in range(max(1, trials)):
        burst_ms.append(_timed_trial(False, max(1, iters)))

    synced_ms: list[Optional[float]] = []
    if synced_iters > 0:
        for _ in range(max(1, trials)):
            synced_ms.append(_timed_trial(True, synced_iters))
    else:
        synced_ms = [None] * max(1, trials)

    def _median(vals: list[float]) -> float:
        s = sorted(vals)
        return s[len(s) // 2]

    burst_median = _median(burst_ms)
    synced_median = _median([v for v in synced_ms if v is not None]) if synced_iters > 0 else None
    payload = {
        "rank": rank,
        "world_size": world_size,
        "shape": [nrows, ncols],
        "bytes": nbytes,
        "dtype": dtype_name,
        "check_ok": check_ok,
        "max_err": max_err,
        "burst_ms_per_allreduce": burst_median,
        "burst_ms_80": burst_median * 80.0,
        "burst_trials_ms": burst_ms,
        "synced_ms_per_allreduce": synced_median,
        "synced_trials_ms": synced_ms,
        "busbw_gbs": (2.0 * nbytes * (world_size - 1) / world_size / (burst_median * 1e-3) / 1e9)
        if burst_median > 0
        else 0.0,
    }
    print(RESULT_PREFIX + json.dumps(payload, sort_keys=True), flush=True)
    dist.destroy_process_group()


def _single_config(args: argparse.Namespace) -> int:
    cfg = json.loads(args.config_json)
    devices = _parse_csv_list(cfg["devices"])
    nrows, ncols = _parse_shape(args.shape)
    world_size = len(devices)
    master_port = _free_tcp_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["WORLD_SIZE"] = str(world_size)
    visible = ",".join(devices)
    os.environ["MUSA_VISIBLE_DEVICES"] = visible
    os.environ["MTHREADS_VISIBLE_DEVICES"] = visible
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    if cfg.get("debug"):
        os.environ["MCCL_DEBUG"] = "INFO"
        os.environ.setdefault("MCCL_DEBUG_SUBSYS", "INIT,TUNING")

    import torch.multiprocessing as mp

    mp.spawn(
        _worker,
        args=(
            world_size,
            nrows,
            ncols,
            args.dtype,
            args.iters,
            args.warmup,
            args.trials,
            args.synced_iters,
        ),
        nprocs=world_size,
        join=True,
    )
    return 0


def _base_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "MCCL_PROTO",
        "MCCL_PROTOS",
        "MCCL_ALGO",
        "MCCL_ALGOS",
        "MCCL_NTHREADS",
        "MCCL_LL128_NTHREADS",
        "MCCL_LL128_BUFFSIZE",
        "MCCL_LL_BUFFSIZE",
        "MCCL_BUFFSIZE",
        "MCCL_DEBUG",
        "MCCL_DEBUG_SUBSYS",
        "MCCL_P2P_DISABLE",
        "MCCL_MIN_NCHANNELS",
        "MCCL_MAX_NCHANNELS",
        "MCCL_GRAPH_REGISTER",
    ):
        env.pop(key, None)
    return env


def _run_sweep(args: argparse.Namespace) -> int:
    if not args.allow_running_service:
        live_pids = _vllm_serve_pids()
        if live_pids or _port_open(args.service_port):
            print(
                "REFUSING to run while a vLLM service is live "
                f"(pids={live_pids}, port:{args.service_port} listening). "
                "Stop the service first or pass --allow-running-service after "
                "you have verified it is safe.",
                file=sys.stderr,
            )
            return 2

    protos = _parse_csv_list(args.protos)
    algos = _parse_csv_list(args.algos)
    nthreads_raw = _parse_csv_list(args.nthreads)
    nthreads_vals: list[Optional[int]] = []
    for tok in nthreads_raw:
        if tok.lower() in ("default", "none", "0", "-1"):
            nthreads_vals.append(None)
        else:
            nthreads_vals.append(int(tok))

    results: list[dict[str, Any]] = []
    out_path = args.out
    if not out_path:
        out_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "mccl_results.json"
        )

    total = len(protos) * len(algos) * len(nthreads_vals)
    idx = 0
    for proto in protos:
        for algo in algos:
            for nthreads in nthreads_vals:
                idx += 1
                cfg = {
                    "devices": args.devices,
                    "proto": proto,
                    "algo": algo,
                    "nthreads": nthreads,
                    "debug": bool(args.debug),
                }
                print(
                    f"[{idx}/{total}] proto={proto} algo={algo} "
                    f"nthreads={nthreads if nthreads is not None else 'default'}",
                    flush=True,
                )
                env = _base_env()
                if proto.lower() != "default":
                    env["MCCL_PROTO"] = proto
                if algo.lower() != "default":
                    env["MCCL_ALGO"] = algo
                if nthreads is not None:
                    env["MCCL_NTHREADS"] = str(nthreads)
                extra = {}
                for tok in (args.extra_env or "").split(";"):
                    tok = tok.strip()
                    if not tok:
                        continue
                    k, _, v = tok.partition("=")
                    extra[k.strip()] = v.strip()
                env.update(extra)
                cfg["extra_env"] = extra
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            os.path.abspath(__file__),
                            "--single",
                            "--config-json",
                            json.dumps(cfg),
                            "--shape",
                            args.shape,
                            "--dtype",
                            args.dtype,
                            "--iters",
                            str(args.iters),
                            "--warmup",
                            str(args.warmup),
                            "--trials",
                            str(args.trials),
                            "--synced-iters",
                            str(args.synced_iters),
                        ],
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=args.timeout_s,
                    )
                    combined = proc.stdout or ""
                    rc = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    combined = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                    rc = 124
                except Exception as exc:
                    combined = f"launch error: {type(exc).__name__}: {exc}\n"
                    rc = 125
                elapsed = time.perf_counter() - t0
                rank_rows = []
                for line in combined.splitlines():
                    if line.startswith(RESULT_PREFIX):
                        try:
                            rank_rows.append(json.loads(line[len(RESULT_PREFIX):]))
                        except Exception:
                            pass
                warn_lines = [
                    ln.strip()
                    for ln in combined.splitlines()
                    if "WARN" in ln and "MCCL" in ln
                ]
                entry: dict[str, Any] = {
                    "config": cfg,
                    "returncode": rc,
                    "elapsed_s": round(elapsed, 3),
                    "rank_results": rank_rows,
                    "warnings": warn_lines[:20],
                }
                if rank_rows:
                    burst = [r["burst_ms_per_allreduce"] for r in rank_rows if r.get("burst_ms_per_allreduce", 0) > 0]
                    synced = [r["synced_ms_per_allreduce"] for r in rank_rows if r.get("synced_ms_per_allreduce") is not None]
                    entry["status"] = "ok" if all(r.get("check_ok") for r in rank_rows) and len(rank_rows) == len(_parse_csv_list(args.devices)) else "check_failed"
                    if burst:
                        entry["burst_ms_per_allreduce_max_rank"] = max(burst)
                        entry["burst_ms_per_allreduce_mean_rank"] = sum(burst) / len(burst)
                        entry["burst_ms_80_max_rank"] = max(burst) * 80.0
                    if synced:
                        entry["synced_ms_per_allreduce_max_rank"] = max(synced)
                else:
                    entry["status"] = "failed"
                    entry["output_tail"] = "\n".join(combined.splitlines()[-25:])
                results.append(entry)
                print(
                    f"    -> status={entry['status']} rc={rc} "
                    f"burst_ms={entry.get('burst_ms_per_allreduce_max_rank')} "
                    f"synced_ms={entry.get('synced_ms_per_allreduce_max_rank')} "
                    f"warnings={len(entry['warnings'])} ({elapsed:.1f}s)",
                    flush=True,
                )
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "shape": args.shape,
                            "dtype": args.dtype,
                            "iters": args.iters,
                            "warmup": args.warmup,
                            "trials": args.trials,
                            "synced_iters": args.synced_iters,
                            "devices": args.devices,
                            "results": results,
                        },
                        f,
                        indent=2,
                    )

    print("\n=== MCCL small-packet matrix summary ===")
    print("proto   algo  nthreads  status       burst_ms/op  synced_ms/op  burst_ms_80  warnings")
    for e in results:
        cfg = e["config"]
        print(
            f"{cfg['proto']:<7} {cfg['algo']:<5} "
            f"{str(cfg['nthreads']) if cfg['nthreads'] is not None else 'default':<9} "
            f"{e['status']:<12} "
            f"{str(round(e.get('burst_ms_per_allreduce_max_rank', 0.0), 4)):<12} "
            f"{str(round(e.get('synced_ms_per_allreduce_max_rank', 0.0), 4)) if e.get('synced_ms_per_allreduce_max_rank') is not None else '-':<13} "
            f"{str(round(e.get('burst_ms_80_max_rank', 0.0), 3)):<12} "
            f"{len(e['warnings'])}"
        )
    if any(e["status"] != "ok" for e in results):
        print("\nSome configurations failed; inspect JSON results for output_tail.", file=sys.stderr)
        return 1
    print(f"\nWrote results to {out_path}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", default="0,1,2,3", help="physical MUSA device ids for the 4 ranks")
    p.add_argument("--shape", default="192,2048", help="tensor shape, e.g. 192,2048 (768 KiB BF16)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--protos", default="LL,LL128,Simple", help="comma list of MCCL_PROTO values")
    p.add_argument("--algos", default="Tree,Ring", help="comma list of MCCL_ALGO values")
    p.add_argument("--nthreads", default="default,256,512", help="comma list; 'default' means unset")
    p.add_argument("--iters", type=int, default=80, help="all_reduce calls per burst trial (default 80)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--synced-iters", type=int, default=20, help="per-op synchronized iterations; 0 disables")
    p.add_argument("--timeout-s", type=float, default=600.0, help="timeout per configuration subprocess")
    p.add_argument("--out", default="", help="JSON result path")
    p.add_argument("--debug", action="store_true", help="enable MCCL_DEBUG=INFO in children")
    p.add_argument("--extra-env", default="", help="semicolon K=V pairs for MCCL env")
    p.add_argument("--allow-running-service", action="store_true")
    p.add_argument("--service-port", type=int, default=8000)
    p.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config-json", default="", help=argparse.SUPPRESS)
    return p


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    if args.single:
        return _single_config(args)
    return _run_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
