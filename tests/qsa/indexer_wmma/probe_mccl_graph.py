import os, sys, time, tempfile
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
import torch
import torch.multiprocessing as mp
import torch.distributed as dist


def worker(rank, world_size, init_file):
    os.environ["MUSA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29631")
    torch.musa.set_device(0)
    try:
        dist.init_process_group(backend="mccl", rank=rank, world_size=world_size,
                                init_method=f"file://{init_file}")
        print(f"[rank{rank}] PG init ok ws={world_size} dev={torch.musa.current_device()}", flush=True)
        x = torch.full((2, 4), float(rank + 1), dtype=torch.float32, device="musa")
        dist.all_reduce(x)
        torch.musa.synchronize()
        print(f"[rank{rank}] all_reduce ok {x[0,0].item()}", flush=True)
        inp = torch.full((6, 8), rank + 1, dtype=torch.int32, device="musa")
        out = torch.empty((6 * world_size, 8), dtype=torch.int32, device="musa")
        dist.all_gather_into_tensor(out, inp)
        torch.musa.synchronize()
        ok_eager = bool((out[:6] == 1).all() and (out[6:] == 2).all())
        print(f"[rank{rank}] all_gather_into_tensor eager ok={ok_eager} row0={out[0,0].item()} row6={out[6,0].item()}", flush=True)
        dist.barrier()
        # Graph capture of all_gather_into_tensor with static buffers.
        inp2 = torch.full((6, 8), 3 + rank, dtype=torch.int32, device="musa")
        out2 = torch.zeros((6 * world_size, 8), dtype=torch.int32, device="musa")
        dist.barrier()
        g = torch.musa.MUSAGraph()
        try:
            with torch.musa.graph(g):
                dist.all_gather_into_tensor(out2, inp2)
            torch.musa.synchronize()
            print(f"[rank{rank}] graph capture all_gather returned ok", flush=True)
        except Exception as e:
            print(f"[rank{rank}] graph capture all_gather FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
            try:
                dist.destroy_process_group()
            except Exception:
                pass
            return
        dist.barrier()
        ok_graph = True
        for k in range(5):
            inp2.fill_(10 + rank + k)
            out2.zero_()
            g.replay()
            torch.musa.synchronize()
            exp0 = 10 + k
            exp1 = 11 + k
            good = bool((out2[:6] == exp0).all() and (out2[6:] == exp1).all())
            if not good:
                ok_graph = False
                print(f"[rank{rank}] replay{k} BAD {out2[0,0].item()} {out2[6,0].item()}", flush=True)
        print(f"[rank{rank}] graph replay x5 all_gather ok={ok_graph}", flush=True)
        dist.destroy_process_group()
    except Exception as e:
        print(f"[rank{rank}] FAILED {type(e).__name__}: {str(e)[:500]}", flush=True)
        try:
            dist.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    ws = 2
    init_file = f"/workspace/tmp/mccl_probe_{os.getpid()}"
    try:
        os.remove(init_file)
    except FileNotFoundError:
        pass
    ctx = mp.spawn(worker, args=(ws, init_file), nprocs=ws, join=True)
