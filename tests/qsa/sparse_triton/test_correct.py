import os, sys, math, time, argparse
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from qsa_sparse_kv import (
    qsa_sparse_attention, warmup_qsa_sparse, is_qsa_sparse_ready,
    _WARMED, _WORKSPACE,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

HEAD_DIM = 256
NUM_Q_HEADS = 4
NUM_KV_HEADS = 1
COMPRESS_RATIO = 4
TOKEN_TOPK = 2048
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO  # 512
OUTPUT_WIDTH = TOKEN_TOPK + COMPRESS_RATIO - 1  # 2051
PACKED_WIDTH = OUTPUT_WIDTH + 1  # 2052


def make_sparse_indices(logical_positions, seq_lens, token_to_req,
                        max_seq_len, mode="random", corr=0.8, seed=0,
                        tail=True):
    """Build packed topk_indices_buffer [M, 2052] matching expand kernel.

    logical_positions: [M] int64 CPU, request-relative position of each query.
    seq_lens: [num_reqs] int CPU.
    token_to_req: [M] int32 CPU.
    """
    M = logical_positions.numel()
    num_reqs = seq_lens.numel()
    device = "cpu"
    max_blocks = (max_seq_len + COMPRESS_RATIO - 1) // COMPRESS_RATIO + 1
    g = torch.Generator().manual_seed(seed)
    idx = torch.full((M, PACKED_WIDTH), -1, dtype=torch.int32)
    # score matrix per row
    base_logits = {}
    for row in range(M):
        r = int(token_to_req[row])
        pos = int(logical_positions[row])
        L = int(seq_lens[r])
        visible = max(0, min((pos + 1) // COMPRESS_RATIO, L // COMPRESS_RATIO))
        complete = min(visible, BLOCK_TOPK)
        if mode == "dense" or visible <= BLOCK_TOPK:
            blocks = torch.arange(complete, dtype=torch.int64)
        else:
            # correlated logits within request
            if mode == "correlated":
                if r not in base_logits:
                    base_logits[r] = torch.randn(max_blocks, generator=g)
                base = base_logits[r][:visible]
                noise = torch.randn(visible, generator=g)
                logits = corr * base.float() + (1.0 - corr) * noise
            else:
                logits = torch.randn(visible, generator=g)
            blocks = torch.topk(logits, k=complete, largest=True, sorted=True).indices
        # expand complete blocks * 4
        n_exp = complete * COMPRESS_RATIO
        if n_exp > 0:
            expanded = blocks[:, None] * COMPRESS_RATIO + torch.arange(
                COMPRESS_RATIO, dtype=torch.int64
            )[None, :]
            idx[row, :n_exp] = expanded.reshape(-1).to(torch.int32)
        # causal open-group tail
        tail_count = 0
        if tail:
            tail_start = ((pos + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
            tail_count = min((pos + 1) - tail_start, COMPRESS_RATIO - 1)
            if tail_count > 0:
                idx[row, n_exp:n_exp + tail_count] = torch.arange(
                    tail_start, tail_start + tail_count, dtype=torch.int32
                )
        valid = n_exp + tail_count
        idx[row, OUTPUT_WIDTH] = valid
    return idx


def make_inputs(query_lens, seq_lens, page_size, *, seed=1,
                block_stride=None, num_blocks=None, share_prefix=0,
                mode="random", corr=0.8, dtype=torch.bfloat16,
                return_cpu_meta=False):
    """Create a QSA batch.

    query_lens: list[int] per request (decode uniform q or prefill chunk len)
    seq_lens: list[int] per request (>= query_len; query tokens are last qlen)
    """
    query_lens = [int(x) for x in query_lens]
    seq_lens_int = [int(x) for x in seq_lens]
    assert len(query_lens) == len(seq_lens_int)
    num_reqs = len(seq_lens_int)
    M = sum(query_lens)
    max_seq = max(seq_lens_int) if seq_lens_int else 0
    pages_per_req = [(L + page_size - 1) // page_size for L in seq_lens_int]
    max_pages = max(pages_per_req) if pages_per_req else 1
    table_width = max(max_pages, 1)
    # physical blocks
    if share_prefix > 0:
        shared = min(share_prefix, max_pages)
        next_block = shared
        # assign unique pages after shared prefix
        total_needed = shared + sum(max(0, p - shared) for p in pages_per_req)
    else:
        shared = 0
        total_needed = sum(pages_per_req)
    if num_blocks is None:
        num_blocks = max(total_needed, 1)
    else:
        num_blocks = int(num_blocks)

    dev = "musa"
    if block_stride is None:
        block_stride = page_size * 2 * HEAD_DIM * NUM_KV_HEADS
    block_stride = int(block_stride)
    kv_page_elems = 2 * HEAD_DIM * NUM_KV_HEADS
    needed = (num_blocks - 1) * block_stride + page_size * kv_page_elems
    torch.manual_seed(seed)
    # fill cache with random bf16 (may be large; sequential chunks to limit peak)
    storage = torch.empty(needed, dtype=torch.bfloat16, device=dev)
    # initialize in chunks to avoid huge temporary allocations
    chunk = 64 * 1024 * 1024
    view_flat = storage
    for start in range(0, needed, chunk):
        end = min(start + chunk, needed)
        view_flat[start:end].normal_(0.0, 1.0)
    cache_view = torch.as_strided(
        storage,
        size=(num_blocks, page_size, NUM_KV_HEADS, kv_page_elems),
        stride=(block_stride, kv_page_elems, page_size * kv_page_elems, 1),
    )
    k_cache, v_cache = cache_view.split(HEAD_DIM, dim=-1)
    # block table
    bt = torch.full((num_reqs, table_width), -1, dtype=torch.int32, device="cpu")
    nxt = shared
    if share_prefix > 0:
        for r in range(num_reqs):
            p = pages_per_req[r]
            for j in range(min(p, shared)):
                bt[r, j] = j
    for r in range(num_reqs):
        p = pages_per_req[r]
        for j in range(min(p, shared), p):
            bt[r, j] = nxt
            nxt += 1
    # token_to_req / logical positions
    token_to_req = torch.empty(M, dtype=torch.int32)
    logical_pos = torch.empty(M, dtype=torch.int64)
    row = 0
    for r in range(num_reqs):
        ql = query_lens[r]
        L = seq_lens_int[r]
        assert L >= ql and ql > 0
        for t in range(ql):
            token_to_req[row] = r
            logical_pos[row] = L - ql + t
            row += 1
    # random q / gate
    torch.manual_seed(seed + 17)
    q = torch.empty((M, NUM_Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    q.normal_(0.0, 1.0)
    gate = torch.empty((M, NUM_Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    gate.normal_(0.0, 1.0)
    idx_cpu = make_sparse_indices(
        logical_pos, torch.tensor(seq_lens_int, dtype=torch.int64),
        token_to_req, max_seq, mode=mode, corr=corr, seed=seed + 100,
    )
    idx = idx_cpu.to(dev)
    bt_dev = bt.to(dev)
    t2r_dev = token_to_req.to(dev)
    if return_cpu_meta:
        return q, k_cache, v_cache, bt_dev, t2r_dev, gate, idx, {
            "bt_cpu": bt, "idx_cpu": idx_cpu, "t2r_cpu": token_to_req,
            "logical_pos": logical_pos, "query_lens": query_lens,
            "seq_lens": seq_lens_int, "page_size": page_size,
            "storage": storage, "k_cache": k_cache, "v_cache": v_cache,
        }
    return q, k_cache, v_cache, bt_dev, t2r_dev, gate, idx


def metrics(out, ref):
    of = out.float()
    rf = ref.float()
    d = (of - rf).abs()
    denom = rf.pow(2).sum().sqrt().clamp_min(1e-20)
    rel_l2 = (d.pow(2).sum().sqrt() / denom).item()
    dot = (of * rf).sum()
    cos = (dot / (of.pow(2).sum().sqrt().clamp_min(1e-20) *
                   rf.pow(2).sum().sqrt().clamp_min(1e-20))).item()
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "rel_l2": rel_l2,
        "cos": cos,
        "nan": bool(torch.isnan(out).any().item()),
    }


def run_case(name, query_lens, seq_lens, page_size, *, seed=1,
             num_splits=4, block_n=64, num_warps=2, num_stages=1,
             en_wmma=True, block_stride=None, num_blocks=None,
             share_prefix=0, mode="random", graph=False, warm=True,
             check_ref=True, timing=False):
    q, k, v, bt, t2r, gate, idx, meta = make_inputs(
        query_lens, seq_lens, page_size, seed=seed,
        block_stride=block_stride, num_blocks=num_blocks,
        share_prefix=share_prefix, mode=mode, return_cpu_meta=True,
    )
    M = q.shape[0]
    out = torch.empty_like(q)
    if warm:
        warmup_qsa_sparse(
            M, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, device=str(q.device),
            num_splits=num_splits, block_n=block_n, num_warps=num_warps,
            num_stages=num_stages, en_wmma=en_wmma, page_size=page_size,
        )
    def fast():
        qsa_sparse_attention(
            q, k, v, idx, bt, t2r, gate, out,
            num_splits=num_splits, block_n=block_n, num_warps=num_warps,
            num_stages=num_stages, en_wmma=en_wmma,
        )
    if check_ref:
        ref = torch.empty_like(q)
        qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, False, ref,
                                   output_gate=gate)
        fast(); torch.musa.synchronize()
        m = metrics(out, ref)
        print(f"[{name}] M={M} page={page_size} splits={num_splits} bn={block_n} "
              f"max_abs={m['max_abs']:.4e} mean_abs={m['mean_abs']:.4e} "
              f"rel_l2={m['rel_l2']:.4e} cos={m['cos']:.6f} nan={m['nan']}",
              flush=True)
    else:
        fast(); torch.musa.synchronize()
        print(f"[{name}] M={M} page={page_size} ran", flush=True)
    if timing:
        for _ in range(5): fast()
        torch.musa.synchronize()
        s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(50): fast()
        e.record(); torch.musa.synchronize()
        ms = s.elapsed_time(e) / 50
        print(f"  [{name}] eager {ms:.4f} ms/layer x10={ms*10:.3f} ms", flush=True)
    if graph:
        # capture once, verify then 50 replays with changing sparse indices/lengths
        fast(); torch.musa.synchronize()
        eager0 = out.clone(); torch.musa.synchronize()
        g = None
        last_exc = None
        for attempt in range(5):
            try:
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g):
                    fast()
                torch.musa.synchronize()
                break
            except Exception as ex:
                last_exc = ex
                g = None
                try: torch.musa.synchronize()
                except Exception: pass
                time.sleep(0.5)
        if g is None:
            raise last_exc
        out.zero_(); torch.musa.synchronize()
        g.replay(); torch.musa.synchronize()
        d0 = (out.float() - eager0.float()).abs().max().item()
        print(f"  [{name}] capture+1 replay diff_vs_eager={d0:.4e}", flush=True)
        # 50 replays with in-place mutation of indices & block table / valid counts
        for it in range(50):
            # mutate valid_count and some indices; rotate block table entries
            if it % 5 == 0:
                new_idx = make_sparse_indices(
                    meta["logical_pos"],
                    torch.tensor(meta["seq_lens"], dtype=torch.int64),
                    meta["t2r_cpu"],
                    max(meta["seq_lens"]),
                    mode="random", seed=seed + 1000 + it,
                )
                idx.copy_(new_idx.to(idx.device))
                bt.copy_(meta["bt_cpu"].to(bt.device))
                # perturb valid counts downwards on some rows to exercise zero/short
                cnt = idx[:, OUTPUT_WIDTH].clone()
                cnt = (cnt * (3 + (it % 5)) // 8).clamp_min(0)
                idx[:, OUTPUT_WIDTH] = cnt
            g.replay()
        torch.musa.synchronize()
        # compare final state against eager on current mutated inputs
        if check_ref:
            ref2 = torch.empty_like(q)
            qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, False, ref2,
                                       output_gate=gate)
        fast(); torch.musa.synchronize()
        eager_last = out.clone(); torch.musa.synchronize()
        out.zero_(); torch.musa.synchronize()
        g.replay(); torch.musa.synchronize()
        graph_last = out.clone(); torch.musa.synchronize()
        if check_ref:
            m2 = metrics(graph_last, ref2)
            m3 = metrics(eager_last, ref2)
            d4 = (graph_last.float() - eager_last.float()).abs().max().item()
            print(f"  [{name}] 50 mutated replays: graph_vs_ref rel_l2={m2['rel_l2']:.4e} "
                  f"max_abs={m2['max_abs']:.4e} cos={m2['cos']:.6f}; "
                  f"eager_vs_ref rel_l2={m3['rel_l2']:.4e}; graph_vs_eager max={d4:.4e}",
                  flush=True)
        else:
            d4 = (graph_last.float() - eager_last.float()).abs().max().item()
            print(f"  [{name}] 50 mutated replays graph_vs_eager max={d4:.4e}", flush=True)
        s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(50):
            g.replay()
        e.record(); torch.musa.synchronize()
        ms = s.elapsed_time(e) / 50
        print(f"  [{name}] graph replay {ms:.4f} ms/layer x10={ms*10:.3f} ms", flush=True)
    del q, k, v, bt, t2r, gate, idx, out, meta
    try:
        torch.musa.empty_cache()
    except Exception:
        pass
    return m if check_ref else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--page-size", type=int, default=544)
    ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--block-n", type=int, default=64)
    ap.add_argument("--warps", type=int, default=2)
    ap.add_argument("--stages", type=int, default=1)
    ap.add_argument("--no-wmma", action="store_true")
    args = ap.parse_args()
    torch.musa.set_device(0)
    en = not args.no_wmma
    kw = dict(num_splits=args.splits, block_n=args.block_n,
              num_warps=args.warps, num_stages=args.stages, en_wmma=en)
    ps = args.page_size
    if args.quick:
        run_case("small_q1_512", [1]*4, [512, 300, 65, 1], ps, seed=1, **kw)
        run_case("small_q3_1500", [3]*4, [1500, 1000, 40, 3], ps, seed=2, **kw)
        run_case("small_q4_mixed", [4]*4, [2048, 3072, 100, 5], ps, seed=3, **kw)
        return
    # main validation cases per task
    page_sizes = [544, 288] if args.full else [ps]
    for page_size in page_sizes:
        for q_len in (1, 3, 4):
            # mixed requests around each target length
            base = [1500, 3072, 32768, 66560]
            for L in base:
                reqs = 4 if L >= 32768 else 8
                seqs = [max(1, L - (i * max(1, L // 23)) % max(1, L // 4))
                        for i in range(reqs)]
                seqs[0] = L
                run_case(f"p{page_size}_q{q_len}_L{L}", [q_len]*reqs, seqs,
                         page_size, seed=10 + L + q_len, **kw)
    if args.full:
        # graph capture test on q3 mixed 3072 and 64K seq
        run_case("graph_p544_q3_3072", [3]*64,
                 [3072 + (i * 7) % 1024 for i in range(64)], 544,
                 seed=77, graph=True, **kw)
        run_case("graph_p288_q4_1500", [4]*64,
                 [1500 + (i * 5) % 512 for i in range(64)], 288,
                 seed=78, graph=True, **kw)


if __name__ == "__main__":
    main()
