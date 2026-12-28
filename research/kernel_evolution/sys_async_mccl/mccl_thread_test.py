#!/usr/bin/env python3
"""Standalone tiny world1 allreduce + native-thread-count probe (MUSA GPU0 only).

Usage: python3 mccl_thread_test.py <label> [json_out]
Reads MCCL_* env from environment (must be set before process start).
No vLLM, no service, no other GPU.
"""
import json, os, sys, time

def nthreads():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except Exception:
        pass
    try:
        return len(os.listdir("/proc/self/task"))
    except Exception:
        return -1

def tnames():
    out = []
    try:
        for tid in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{tid}/comm") as f:
                    out.append(f.read().strip())
            except Exception:
                pass
    except Exception:
        pass
    return out

label = sys.argv[1] if len(sys.argv) > 1 else "run"
json_out = sys.argv[2] if len(sys.argv) > 2 else None
rec = {"label": label, "env": {k: v for k, v in os.environ.items() if k.startswith("MCCL_") or k in ("OMP_NUM_THREADS", "MUSA_VISIBLE_DEVICES")}}
rec["t_start"] = nthreads()

import torch
rec["t_after_torch"] = nthreads()
import torch.distributed as dist
torch.musa.set_device(0)
rec["t_after_set_device"] = nthreads()
x = torch.ones((64, 64), dtype=torch.float32, device="musa")
torch.musa.synchronize()
rec["t_after_alloc"] = nthreads()
try:
    init_file = f"/workspace/tmp/mccl_w1_{os.getpid()}"
    try: os.remove(init_file)
    except FileNotFoundError: pass
    dist.init_process_group(backend="mccl", rank=0, world_size=1, init_method=f"file://{init_file}")
    rec["pg_init_ok"] = True
except Exception as e:
    rec["pg_init_ok"] = False
    rec["error"] = f"{type(e).__name__}: {e}"
    rec["t_after_init"] = nthreads()
    print(json.dumps(rec, indent=2))
    if json_out:
        with open(json_out, "w") as f: json.dump(rec, f, indent=2)
    sys.exit(1)
rec["t_after_init"] = nthreads()

# first all_reduce
val = 2.5
x.fill_(val)
dist.all_reduce(x)
torch.musa.synchronize()
rec["t_after_first_allreduce"] = nthreads()
rec["allreduce_ok"] = bool((x == val).all().item())

# burst timing (small tensors similar to TP allreduce payloads)
sizes = [(64, 64), (256, 256)]
timings = {}
for shape in sizes:
    t = torch.full(shape, 1.0, dtype=torch.float32, device="musa")
    torch.musa.synchronize()
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        dist.all_reduce(t)
    torch.musa.synchronize()
    timings[f"{shape[0]}x{shape[1]}"] = (time.perf_counter() - t0) * 1e6 / n
rec["allreduce_us"] = timings
rec["t_end"] = nthreads()
from collections import Counter
rec["thread_names_sample"] = dict(Counter(tnames()).most_common(20))
try:
    dist.destroy_process_group()
except Exception as e:
    rec["destroy_err"] = str(e)
rec["t_after_destroy"] = nthreads()
print(json.dumps(rec, indent=2))
if json_out:
    with open(json_out, "w") as f: json.dump(rec, f, indent=2)
