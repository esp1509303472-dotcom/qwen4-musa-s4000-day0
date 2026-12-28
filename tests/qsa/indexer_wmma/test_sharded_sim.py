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


def run_case(name, q_len, num_reqs, seq_lens, page=544, tw=32, world=4, seed=123):
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    qdi.reset_tp_context()
    s = T.make_setup(q_len, num_reqs, seq_lens, page_size=page, table_width=tw, seed=seed)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    base_raw, base_comp = T.clone_caches(s)
    # Non-sharded full reference run
    T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
    args_full = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    assert args_full is not None and args_full["shard_ws"] is None
    qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    MUSA.synchronize()
    non_out = out.clone(); non_raw = s["raw_kv"].clone(); non_comp = s["comp_kv"].clone()
    non_bi = args_full["ws"]["block_indices"].clone()
    M = s["M"]; local_reqs = num_reqs // world; local_M = local_reqs * q_len
    ok_all = True
    for rank in range(world):
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
        r0 = rank * local_M; r1 = r0 + local_M
        local_bi_saved = {}
        def fake_ag(full, local, group, _rank=rank, _r0=r0, _r1=r1):
            # Simulates the other ranks' gathered local block_indices using
            # the verified non-sharded rows, while using THIS rank's actual
            # locally scored/selected block_indices for its own slice.
            full.copy_(non_bi)
            full[_r0:_r1].copy_(local)
            local_bi_saved["bi"] = local.clone()
        qdi._TP_CTX = {"rank": rank, "world": world, "group": None, "all_gather": fake_ag}
        args_sh = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
        assert args_sh is not None and args_sh["shard_ws"] is not None, "sharded not eligible"
        assert args_sh["local_M"] == local_M and args_sh["local_reqs"] == local_reqs
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        out_same = torch.equal(out, non_out)
        raw_same = torch.equal(s["raw_kv"], non_raw)
        comp_same = torch.equal(s["comp_kv"], non_comp)
        loc = local_bi_saved["bi"]
        lb = s["logical_pos"] if False else None
        # Compare locally selected rows against non-sharded rows only for long rows
        pos_rows = pos[r0:r1]
        long_mask = pos_rows >= 2048
        bi_same = True
        if long_mask.any():
            bi_same = torch.equal(loc[long_mask], non_bi[r0:r1][long_mask])
        guard = (s["logical_pos"][r0:r1] >= 2048)
        ok = out_same and raw_same and comp_same and bi_same
        print(f"[{name}] rank{rank} rows[{r0}:{r1}] out_same={out_same} raw_same={raw_same} "
              f"comp_same={comp_same} local_bi_same={bi_same} OK={ok}", flush=True)
        ok_all &= ok
    # Sharded graph capture/replay with fake collective on rank 1
    if ok_all:
        rank = 1; r0 = rank * local_M; r1 = r0 + local_M
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        def fake_ag2(full, local, group, _r0=r0, _r1=r1):
            full.copy_(non_bi)
            full[_r0:_r1].copy_(local)
        qdi._TP_CTX = {"rank": rank, "world": world, "group": None, "all_gather": fake_ag2}
        T.run_dynamic_eager(s)  # eager warm / readiness mark
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        qdi._TP_CTX = {"rank": rank, "world": world, "group": None, "all_gather": fake_ag2}
        g = MUSA.MUSAGraph()
        with MUSA.graph(g):
            qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        g.replay(); MUSA.synchronize()
        out0 = out.clone(); raw0 = s["raw_kv"].clone(); comp0 = s["comp_kv"].clone()
        bad = 0
        for k in range(10):
            out.fill_(-7)
            g.replay(); MUSA.synchronize()
            if not (torch.equal(out, out0) and torch.equal(s["raw_kv"], raw0)
                    and torch.equal(s["comp_kv"], comp0)):
                bad += 1
        print(f"[{name}] sharded graph capture+10 replays bad={bad} OK={bad==0}", flush=True)
        ok_all &= bad == 0
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    qdi.reset_tp_context()
    del s
    MUSA.empty_cache()
    return ok_all


def run_nondivisible():
    os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
    qdi._TP_CTX = {"rank": 0, "world": 4, "group": None,
                   "all_gather": lambda *a: (_ for _ in ()).throw(RuntimeError("should not gather"))}
    s = T.make_setup(3, 2, [32768, 66560], page_size=544, table_width=32, seed=7)
    args = qdi._eligible(s["fake"], s["attn"], s["raw_meta"], s["comp_meta"],
                         s["projected_qk"], s["positions"], s["out"])
    ok = args is not None and args["shard_ws"] is None
    orig = qdi._ORIG_FORWARD
    qdi._ORIG_FORWARD = lambda *a, **k: (_ for _ in ()).throw(AssertionError("fallback"))
    try:
        qdi._dynamic_forward(s["fake"], s["projected_qk"], s["positions"],
                             out=s["out"], attn=s["attn"])
        MUSA.synchronize()
    except Exception as e:
        print("nondivisible EXC", type(e).__name__, str(e)[:200], flush=True)
        ok = False
    finally:
        qdi._ORIG_FORWARD = orig
        os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
        qdi.reset_tp_context()
    print(f"[nondivisible num_reqs=2 world=4] sharded_off_non_sharded_path OK={ok}", flush=True)
    del s; MUSA.empty_cache()
    return ok


def main():
    torch.musa.set_device(0)
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
           for r in range(64)]
    ok = True
    ok &= run_case("M192_q3_p544_mixed", 3, 64, mix, page=544, tw=32, world=4, seed=151)
    ok &= run_case("M256_q4_p544_64k", 4, 64, [66560] * 64, page=544, tw=32, world=4, seed=152)
    ok &= run_nondivisible()
    print("SHARDED_SIM_ALL_OK:", ok, flush=True)


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
