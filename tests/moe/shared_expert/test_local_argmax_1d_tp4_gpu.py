#!/usr/bin/env python3
"""Real 4-GPU MUSA TP4 test of shared-expert 1D packed local-argmax via vLLM GroupCoordinator."""
from __future__ import annotations
import os, sys, socket, json

TRACK = os.path.dirname(os.path.abspath(__file__))
if TRACK not in sys.path:
    sys.path.insert(0, TRACK)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Shard:
    def __init__(self, start, pad):
        self.org_vocab_start_index = int(start)
        self.num_org_vocab_padding = int(pad)


class _MockLM:
    def __init__(self, tp_size, start, pad):
        self.tp_size = int(tp_size)
        self.shard_indices = _Shard(start, pad)


class _MockLP:
    def __init__(self, shard_logits):
        self.shard_logits = shard_logits
        self.scale = 1.0
        self.soft_cap = None
        self.logits_as_input = False

    def _apply_head(self, lm, hidden_states, embedding_bias):
        return self.shard_logits


class _MockModel:
    def __init__(self, lp, lm, d2t=None):
        self.logits_processor = lp
        self.lm_head = lm
        self.draft_id_to_target_id = d2t


def _make_full(rows, shard, vocab, seed, tie=False):
    import torch
    g = torch.Generator().manual_seed(seed)
    full = torch.randn(rows, 4 * shard, generator=g, dtype=torch.float32).to(torch.bfloat16)
    full[:, vocab:] = 1000.0  # poison padding columns
    if tie:
        full[0, :] = -5.0
        full[0, 7] = 1.25
        full[0, 2 * shard + 5] = 1.25  # cross-rank tie -> rank0 id 7
        full[1, :] = -4.0
        full[1, shard + 9] = 2.0
        full[1, shard + 17] = 2.0  # within-rank tie -> first local index
        full[2, :] = -3.0
        full[2, 3 * shard + 2] = 3.0
        full[2, 3 * shard + 20] = 3.0  # rank3 within-rank tie
        full[3, :] = -9.0
        full[3, 2 * shard + 1] = 4.0
        full[3, 3 * shard + 1] = 4.0  # rank2 vs rank3 tie -> rank2
    return full


def _worker(rank, world_size, shard, vocab, port):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("VLLM_DISABLE_CUSTOM_ALL_REDUCE", "1")
    os.environ.setdefault("MCCL_DEBUG", "WARN")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    import torch
    import torch_musa  # noqa: F401
    import torch.distributed as dist
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=world_size)
    try:
        from vllm.distributed.parallel_state import GroupCoordinator
        group = GroupCoordinator(
            group_ranks=[[0, 1, 2, 3]],
            local_rank=rank,
            torch_distributed_backend="mccl",
            use_device_communicator=True,
            group_name="tp",
        )
        import local_argmax_1d as lma
        dev = torch.device(f"musa:{rank}")

        results = {}
        rows = 192
        for name, seed, tie in [("random", 123 + 0, False), ("ties", 456, True), ("padded", 789, False)]:
            full = _make_full(rows, shard, vocab, seed, tie=tie)
            ref_idx = full[:, :vocab].max(dim=-1).indices.to(torch.int64)
            start = rank * shard
            pad = max(0, start + shard - vocab)
            local_shard = full[:, start:start + shard].clone()
            lp = _MockLP(local_shard.to(dev))
            lm = _MockLM(world_size, start, pad)
            model = _MockModel(lp, lm)
            out = lma.local_argmax_ids_1d(
                model,
                torch.empty((rows, 4), dtype=torch.bfloat16, device=dev),
                torch_module=torch,
                get_tp_group_fn=lambda: group,
                warn_fn=lambda msg, exc_info=False: (_ for _ in ()).throw(AssertionError(f"warn: {msg}")),
            )
            torch.musa.synchronize()
            ok = out is not None and torch.equal(out.cpu(), ref_idx)
            results[name] = bool(ok)
            if not ok:
                raise AssertionError(
                    f"rank {rank} {name} mismatch: out={None if out is None else out.cpu().tolist()} "
                    f"ref={ref_idx.tolist()}"
                )
            # Repeated graph-like calls (same collective shape)
            if name == "ties":
                for _ in range(5):
                    out2 = lma.local_argmax_ids_1d(
                        model,
                        torch.empty((rows, 4), dtype=torch.bfloat16, device=dev),
                        torch_module=torch,
                        get_tp_group_fn=lambda: group,
                        warn_fn=lambda *a, **k: None,
                    )
                    torch.musa.synchronize()
                    assert out2 is not None and torch.equal(out2.cpu(), ref_idx)
                results["repeated5"] = True

        # Explicit layout proof: ONE flat 1D dim=0 all_gather, rank-major [tp,2,N].
        full = _make_full(rows, shard, vocab, 2025, tie=True)
        start = rank * shard
        pad = max(0, start + shard - vocab)
        masked = full[:, start:start + shard].clone()
        if pad > 0:
            masked[:, -pad:] = -float("inf")
        vals, idx = masked.max(dim=-1)
        gidx = idx.to(torch.int64) + start
        vals_bits = vals.float().contiguous().view(torch.int32)
        ids_i32 = gidx.to(torch.int32).contiguous()
        local_packed = torch.cat([vals_bits, ids_i32], dim=0).to(dev).contiguous()
        gathered = group.all_gather(local_packed, dim=0)
        torch.musa.synchronize()
        assert gathered.ndim == 1 and gathered.shape[0] == 2 * world_size * rows
        assert gathered.is_contiguous() and gathered.dtype == torch.int32
        gv = gathered.view(world_size, 2, rows).cpu()
        full_list = full[:, :vocab].max(dim=-1).indices.to(torch.int64)
        for r in range(world_size):
            st = r * shard
            pd = max(0, st + shard - vocab)
            ms = full[:, st:st + shard].clone()
            if pd > 0:
                ms[:, -pd:] = -float("inf")
            v_r, i_r = ms.max(dim=-1)
            gi_r = i_r.to(torch.int64) + st
            assert torch.equal(gv[r, 0, :].view(torch.float32), v_r.float()), f"rank {r} vals layout"
            assert torch.equal(gv[r, 1, :].to(torch.int64), gi_r), f"rank {r} ids layout"
        results["layout_proof"] = True
        print(f"TRACK_I_TP4_RESULT rank={rank} " + json.dumps(results, sort_keys=True), flush=True)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    import torch.multiprocessing as mp
    world_size = 4
    shard = 256
    vocab = 1000
    port = _free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    visible = "0,1,2,3"
    os.environ["MUSA_VISIBLE_DEVICES"] = visible
    os.environ["MTHREADS_VISIBLE_DEVICES"] = visible
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    mp.spawn(_worker, args=(world_size, shard, vocab, port), nprocs=world_size, join=True)
    print("TRACK_I_TP4_ALL_PASS")


if __name__ == "__main__":
    main()
