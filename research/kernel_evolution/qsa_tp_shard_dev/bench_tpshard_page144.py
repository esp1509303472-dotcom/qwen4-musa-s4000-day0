import os, sys, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "0"
os.environ["QWEN4_QSA_TP_PAGE_SIZE"] = "144"
os.environ["QWEN4_QSA_TP_TABLE_WIDTH"] = "122"
WAVE = "/workspace/qwen4_moe_plugin/wave6_j3_tpshard"
J3 = "/workspace/qwen4_moe_plugin/track_j3_indexer"
sys.path.insert(0, WAVE)
sys.path.insert(0, J3)
import torch
torch.set_num_threads(1)
torch.musa.set_device(0)
MUSA = torch.musa
import test_tpshard_page144 as TP
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
import qsa_tpshard_hook as hook
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig

PAGE = 144
TW = 122
COLS = PAGE * TW  # 17568
WORLD = 4
GATHER_EST_MS = 0.06  # prior estimate for TP4 [M,512] int32 all_gather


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


def bench_one(q_len, seq_len=66560, seed=5):
    num_reqs = 64
    M = q_len * num_reqs
    local_reqs = num_reqs // WORLD
    local_M = local_reqs * q_len
    s = TP.make_setup_lean(q_len, num_reqs, [seq_len] * num_reqs, seed=seed)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    # baseline non-sharded warm & args
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    qdi.reset_tp_context()
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0
    T.run_dynamic_eager(s)
    args = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    assert args is not None and args["shard_ws"] is None and args["columns"] == COLS
    columns = args["columns"]
    dev = pqk.device
    sws = qdi._get_shard_workspace(dev, M, local_M, columns)
    assert sws is not None and tuple(sws["gather_bi"].shape) == (M, 512)
    r0 = 0; r1 = local_M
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
    def copy_ref():
        bi_f[:local_M].copy_(bi_l)
    res["d2d_copy_ref"] = ev_graph(copy_ref, n=20, warm=2)
    local_sum = (res["cache_full"] + res["qprep_local"] + res["score_local"] +
                 res["select_local"] + res["expand_full"])
    total_g = local_sum + GATHER_EST_MS

    # Combined local shard graph through the hardened hook launcher with a
    # graph-safe copy-only simulated all_gather (no allocation, static buffers).
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
    def slice_ag(full, local, group):
        full[r0:r1].copy_(local)
    hook.configure_sim_tp(rank=0, world=WORLD, all_gather=slice_ag)
    args_sh = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    assert args_sh is not None and args_sh["shard_ws"] is not None
    sws2 = args_sh["shard_ws"]
    assert sws2["gather_bi"].data_ptr() == sws["gather_bi"].data_ptr()
    sws2["gather_bi"].zero_()
    T.run_dynamic_eager(s)  # eager warm / READY mark for sharded key
    sws2["gather_bi"].zero_()

    def sharded_local_graph():
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)

    combined = ev_graph(sharded_local_graph, n=25, warm=3)
    print(f"[M={M} q{q_len} localM={local_M} reqs={local_reqs} 64K page{PAGE} tw{TW} cols{columns}] "
          + " ".join(f"{k}={v:.4f}" for k, v in res.items())
          + f" | local_sum={local_sum:.4f}ms +gather~{GATHER_EST_MS:.2f}={total_g:.4f}ms 10L={10*total_g:.2f}ms"
          + f" | combined_local_graph_no_collective={combined:.4f}ms 10L={10*combined:.2f}ms",
          flush=True)
    del s
    MUSA.empty_cache()
    return res, local_sum, combined


def main():
    assert qdi.install() or getattr(qdi, "_INSTALLED", False)
    os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "1"
    os.environ.pop("QWEN4_QSA_FAST_TP_SHARD", None)
    assert hook.install() is True
    print("=== PAGE144 TW122 COLS17568 local shard phase + combined graph bench (64 reqs, 64K) ===", flush=True)
    out = {}
    for q_len in (3, 4):
        out[q_len] = bench_one(q_len)
    print("=== summary ===", flush=True)
    for q_len, (res, ls, comb) in out.items():
        M = q_len * 64
        print(f"M{M}_q{q_len}: local_sum={ls:.4f}ms +gather~{GATHER_EST_MS:.2f}={ls+GATHER_EST_MS:.4f}ms/layer "
              f"10L={10*(ls+GATHER_EST_MS):.2f}ms | combined_no_collective={comb:.4f}ms "
              f"10L={10*comb:.2f}ms", flush=True)


if __name__ == "__main__":
    with set_current_vllm_config(types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
