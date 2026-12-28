import os, time, torch, torch.multiprocessing as mp, torch.distributed as dist

def worker(rank, ws=4):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29578"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(ws)
    import torch_musa
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=ws)
    res={}
    for shape in [(64,2048),(64,1024),(64,512),(256,2048),(1,2048)]:
        x=torch.randn(shape,dtype=torch.bfloat16,device=f"musa:{rank}")
        for _ in range(10): dist.all_reduce(x)
        torch.musa.synchronize()
        t0=time.perf_counter(); N=100
        for _ in range(N): dist.all_reduce(x)
        torch.musa.synchronize()
        res[str(shape)]=round((time.perf_counter()-t0)/N*1000,3)
    if rank==0: print("all_reduce_ms",res,flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    mp.spawn(worker, nprocs=4, join=True)
