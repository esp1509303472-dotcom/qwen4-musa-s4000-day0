#!/usr/bin/env python3
import os, sys, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def matmul_test():
    print("=== torch_musa bfloat16 matmul test ===")
    print("torch:", torch.__version__, "musa available:", torch.musa.is_available(), "device_count:", torch.musa.device_count())
    torch.musa.set_device(0)
    for i in range(torch.musa.device_count()):
        torch.musa.set_device(i)
        name = torch.musa.get_device_name(i)
        cap = torch.musa.get_device_capability(i)
        a = torch.randn(1024, 1024, device=f"musa:{i}", dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device=f"musa:{i}", dtype=torch.bfloat16)
        t0 = time.time()
        c = a @ b
        torch.musa.synchronize()
        dt = (time.time() - t0) * 1000
        ref = (a.float() @ b.float())
        err = (c.float() - ref).abs().max().item()
        print(f"  GPU{i} {name} cap={cap} bf16 1024x1024 matmul OK shape={tuple(c.shape)} dtype={c.dtype} max_err_vs_fp32={err:.4f} time={dt:.1f}ms")

def _worker(rank, world_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29577"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)
    x = torch.full((1024,), float(rank + 1), device=f"musa:{rank}", dtype=torch.bfloat16)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.musa.synchronize()
    v = x[0].item()
    print(f"  rank {rank} all_reduce sum={v} (expected {world_size*(world_size+1)/2}) backend={dist.get_backend()}", flush=True)
    assert abs(v - world_size * (world_size + 1) / 2) < 1e-2
    dist.destroy_process_group()

def dist_test():
    print("=== 4-process torch.distributed mccl all_reduce test ===")
    mp.spawn(_worker, args=(4,), nprocs=4, join=True)
    print("  MCCL 4-process all_reduce OK")

if __name__ == "__main__":
    matmul_test()
    dist_test()
