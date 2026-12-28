import os, sys, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
MUSA = torch.musa
GATHER_EST_MS = 0.06  # TP4 all_gather [M,512] int32 (~64-256KiB) estimate


def ev_graph(fn, n=25, warm=3):
    for _ in range(warm):
        fn()
    MUSA.synchronize()
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        fn()
    MUSA.synchronize(); g.replay(); MUSA.synchronize()
    s = MUSA.Event(enable_timing=True); e = MUSA.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        g.replay()
    e.record(); MUSA.synchronize()
    return s.elapsed_time(e) / n


def bench_one(q_len, seq_len=66560, page=544, tw=32, world=4, seed=5):
    num_reqs = 64
    M = q_len * num_reqs
    s = T.make_setup(q_len, num_reqs, [seq_len] * num_reqs, page_size=page,
                     table_width=tw, seed=seed)
    fs = s["fake"]; attn = s["attn"]
    # eager warm / allocate full workspace
    T.run_dynamic_eager(s)
    args = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"],
                         s["projected_qk"], s["positions"], s["out"])
    assert args is not None
    columns = args["columns"]
    local_reqs = num_reqs // world
    local_M = local_reqs * q_len
    dev = args["projected_qk"].device
    sws = qdi._get_shard_workspace(dev, M, local_M, columns)
    assert sws is not None
    r0 = 0
    r1 = local_M
    pqk_l = args["projected_qk"][r0:r1]
    pos_l = args["comp_pos"][r0:r1]
    rope_l = args["positions"][r0:r1]
    vis_l = args["visible"][r0:r1]
    bt_l = args["comp_bt"][:local_reqs]
    q_buf_l = sws["q_buf"]; logits_l = sws["logits"]; bi_l = sws["block_indices"]
    q_buf_f = args["ws"]["q_buf"]; logits_f = args["ws"]["logits"]; bi_f = args["ws"]["block_indices"]

    def cache_full():
        qdi._qsa_cache_update_kernel[(M,)](
            args["raw_keys"], args["raw_cache"], args["comp_cache"], args["raw_slot"], args["comp_slot"],
            args["raw_pos"], args["token_to_req"], args["query_start_loc"], args["raw_bt"], args["cos_sin_cache"], args["k_weight"],
            args["raw_keys"].stride(0), args["raw_cache"].stride(0), args["raw_cache"].stride(1),
            args["comp_cache"].stride(0), args["comp_cache"].stride(1), args["raw_bt"].stride(0),
            args["raw_pos"].stride(0), args["token_to_req"].stride(0), args["query_start_loc"].stride(0),
            args["raw_slot"].stride(0), args["comp_slot"].stride(0), args["cos_sin_cache"].stride(0),
            args["raw_page"], args["comp_page"], args["raw_cache"].shape[0], args["comp_cache"].shape[0],
            num_reqs, args["k_eps"], M, COMPRESS_RATIO=4, HEAD_DIM=128, ROTARY_HALF=32, num_warps=1, num_stages=1)

    def qprep_local():
        qdi._qsa_q_prepare_kernel[(local_M,)](
            pqk_l, pos_l, rope_l, args["cos_sin_cache"], args["q_weight"], q_buf_l,
            pqk_l.stride(0), pos_l.stride(0), rope_l.stride(0), q_buf_l.stride(0),
            args["cos_sin_cache"].stride(0), args["cache_rows"], args["q_eps"],
            HEADS=4, HEAD_DIM=128, SHORT_SEQ=2048, num_warps=2, num_stages=1)

    def score_local():
        qdi._fast_score.qsa_score_paged_decode_wmma(
            q_buf_l, args["comp_cache"], bt_l, vis_l, logits_l,
            q_len, columns=columns, short_pos=pos_l, short_seq=2048)

    def select_local():
        qdi._fast_topk.qsa_select_blocks_fast(
            logits_l, vis_l, bi_l, block_topk=512, kmax=columns,
            short_pos=pos_l, short_seq=2048)

    def expand_full():
        qdi._fast_topk.expand_qsa_block_indices_musa(
            bi_f, args["comp_pos"], args["visible"], 4, 2048, args["out"], short_seq=2048)

    res = {}
    for nm, fn in [("cache_full", cache_full), ("qprep_local", qprep_local),
                   ("score_local", score_local), ("select_local", select_local),
                   ("expand_full", expand_full)]:
        res[nm] = ev_graph(fn, n=20, warm=2)
    # D2D copy cost for reference (not a collective)
    def copy_ref():
        bi_f[:local_M].copy_(bi_l)
    res["d2d_copy_ref"] = ev_graph(copy_ref, n=20, warm=2)
    total = (res["cache_full"] + res["qprep_local"] + res["score_local"] +
             res["select_local"] + res["expand_full"])
    total_g = total + GATHER_EST_MS
    print(f"[M={M} q{q_len} localM={local_M} reqs={local_reqs} 64K page{page}] " +
          " ".join(f"{k}={v:.4f}" for k, v in res.items()) +
          f" | local_sum={total:.4f} ms (+gather~{GATHER_EST_MS:.2f})={total_g:.4f} ms "
          f"10L={10*total_g:.2f} ms", flush=True)
    del s
    MUSA.empty_cache()
    return M, res, total_g


def main():
    torch.musa.set_device(0)
    print("=== Single-rank shard local phase bench (fake TP4 split, 64 reqs) ===", flush=True)
    out = {}
    for q_len in (1, 3, 4):
        out[q_len] = bench_one(q_len)
    print("=== summary ===", flush=True)
    for q_len, (M, res, tg) in out.items():
        print(f"M{M}_q{q_len}: local_sum={tg-GATHER_EST_MS:.4f}ms +gather~{GATHER_EST_MS:.2f}ms "
              f"= {tg:.4f}ms/layer -> 10L {10*tg:.2f}ms", flush=True)


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
