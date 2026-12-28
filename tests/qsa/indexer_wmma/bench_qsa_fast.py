import os, sys, time, torch, triton
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig

MUSA = torch.musa


def ev_graph(fn, n=25, warm=3):
    for _ in range(warm):
        fn()
    MUSA.synchronize()
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        fn()
    MUSA.synchronize()
    g.replay()
    MUSA.synchronize()
    s = MUSA.Event(enable_timing=True)
    e = MUSA.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        g.replay()
    e.record()
    MUSA.synchronize()
    return s.elapsed_time(e) / n


def time_case(name, q_len, num_reqs, seq_lens, page_size=544, table_width=32, seed=11):
    s = T.make_setup(q_len, num_reqs, seq_lens, page_size=page_size,
                     table_width=table_width, seed=seed)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    def fn():
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    for _ in range(2):
        fn()
    MUSA.synchronize()
    per_layer = ev_graph(fn, n=25, warm=2)
    g10 = MUSA.MUSAGraph()
    for _ in range(2):
        fn()
    MUSA.synchronize()
    with MUSA.graph(g10):
        for _ in range(10):
            fn()
    MUSA.synchronize()
    g10.replay()
    MUSA.synchronize()
    s_ev = MUSA.Event(enable_timing=True)
    e_ev = MUSA.Event(enable_timing=True)
    s_ev.record()
    for _ in range(20):
        g10.replay()
    e_ev.record()
    MUSA.synchronize()
    ten_layer = s_ev.elapsed_time(e_ev) / 20
    ws_mb = max(v["bytes"] for v in qdi._WORKSPACES.values()) / 1e6
    print(f"[{name}] M={s['M']} q_len={q_len} reqs={num_reqs} seq0={seq_lens[0]} page={page_size} "
          f"per_layer={per_layer:.4f} ms  10L_captured={ten_layer:.3f} ms ws={ws_mb:.1f}MB", flush=True)
    return s, per_layer, ten_layer


def components(s, label):
    fs = s["fake"]; attn = s["attn"]
    args = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"],
                         s["projected_qk"], s["positions"], s["out"])
    assert args is not None, "fast path not eligible"
    M = args["M"]; num_reqs = args["num_reqs"]; q_len = args["q_len"]; columns = args["columns"]
    ws = args["ws"]
    q_buf = ws["q_buf"]; logits = ws["logits"]; bi = ws["block_indices"]

    def cache_update():
        qdi._qsa_cache_update_kernel[(M,)](
            args["raw_keys"], args["raw_cache"], args["comp_cache"], args["raw_slot"], args["comp_slot"],
            args["raw_pos"], args["token_to_req"], args["query_start_loc"], args["raw_bt"], args["cos_sin_cache"], args["k_weight"],
            args["raw_keys"].stride(0), args["raw_cache"].stride(0), args["raw_cache"].stride(1),
            args["comp_cache"].stride(0), args["comp_cache"].stride(1), args["raw_bt"].stride(0),
            args["raw_pos"].stride(0), args["token_to_req"].stride(0), args["query_start_loc"].stride(0),
            args["raw_slot"].stride(0), args["comp_slot"].stride(0), args["cos_sin_cache"].stride(0),
            args["raw_page"], args["comp_page"], args["raw_cache"].shape[0], args["comp_cache"].shape[0],
            num_reqs, args["k_eps"], M, COMPRESS_RATIO=4, HEAD_DIM=128, ROTARY_HALF=32,
            num_warps=1, num_stages=1)

    def qprep():
        qdi._qsa_q_prepare_kernel[(M,)](
            args["projected_qk"], args["comp_pos"], args["positions"], args["cos_sin_cache"], args["q_weight"], q_buf,
            args["projected_qk"].stride(0), args["comp_pos"].stride(0), args["positions"].stride(0),
            q_buf.stride(0), args["cos_sin_cache"].stride(0), args["cache_rows"], args["q_eps"],
            HEADS=4, HEAD_DIM=128, SHORT_SEQ=2048, num_warps=2, num_stages=1)

    def score():
        qdi._fast_score.qsa_score_paged_decode_wmma(
            q_buf, args["comp_cache"], args["comp_bt"], args["visible"], logits,
            q_len, columns=columns, short_pos=args["comp_pos"], short_seq=2048)

    def select():
        qdi._fast_topk.qsa_select_blocks_fast(
            logits, args["visible"], bi, block_topk=512, kmax=columns,
            short_pos=args["comp_pos"], short_seq=2048)

    def expand():
        qdi._fast_topk.expand_qsa_block_indices_musa(
            bi, args["comp_pos"], args["visible"], 4, 2048, args["out"], short_seq=2048)

    res = {}
    for nm, fn in [("cache", cache_update), ("qprep", qprep), ("score", score),
                   ("select", select), ("expand", expand)]:
        res[nm] = ev_graph(fn, n=20, warm=2)
    print(f"[{label} components ms/layer] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()) +
          f" sum={sum(res.values()):.4f}", flush=True)
    return res


def main():
    torch.musa.set_device(0)
    cases = []
    for label, q, reqs in [("M192_q3", 3, 64), ("M64_q1", 1, 64), ("M256_q4", 4, 64)]:
        for tag, sl in [("short1500", 1500), ("32k", 32768), ("64k", 66560)]:
            cases.append((f"{label}_{tag}", q, reqs, [sl] * reqs, 544, 32))
    cases.append(("M192_q3_64k_p576", 3, 64, [66560] * 64, 576, 32))
    cases.append(("M192_q3_64k_p288", 3, 64, [66560] * 64, 288, 64))
    for name, q, reqs, seqs, page, tw in cases:
        s, per, ten = time_case(name, q, reqs, seqs, page_size=page, table_width=tw)
        if name in ("M192_q3_short1500", "M192_q3_32k", "M192_q3_64k",
                    "M64_q1_short1500", "M64_q1_32k", "M64_q1_64k",
                    "M256_q4_short1500", "M256_q4_32k", "M256_q4_64k",
                    "M192_q3_64k_p576", "M192_q3_64k_p288"):
            components(s, name)
        del s
        torch.musa.empty_cache()


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
