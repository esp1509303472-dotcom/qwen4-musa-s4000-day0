import os, sys, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
MUSA = torch.musa


def main():
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
    torch.musa.set_device(0)
    before = QSAIndexer.forward
    os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "0"
    import qsa_dynamic_indexer_fast as qdi
    ok_off = (qdi.install() is False) and QSAIndexer.forward is before
    print("env gate off install=False forward_untouched:", ok_off, flush=True)
    os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
    ok_on = qdi.install() is True and QSAIndexer.forward is qdi._dynamic_forward
    print("env gate on install=True:", ok_on, flush=True)
    import test_qsa_fast as T
    # Unsupported page_size=512 must fall back cleanly to original forward.
    s = T.make_setup(3, 8, [3072] * 8, page_size=512, table_width=16, seed=31)
    args = qdi._eligible(s["fake"], s["attn"], s["raw_meta"], s["comp_meta"],
                         s["projected_qk"], s["positions"], s["out"])
    rb, cb = T.clone_caches(s)
    out_ref, rr, cr = T.run_reference(s, rb, cb)
    T.reset_caches(s, rb, cb); s["out"].fill_(-7)
    qdi._dynamic_forward(s["fake"], s["projected_qk"], s["positions"],
                         out=s["out"], attn=s["attn"])
    MUSA.synchronize()
    ok_fb = args is None and torch.equal(s["out"], out_ref) and torch.equal(s["raw_kv"], rr) and torch.equal(s["comp_kv"], cr)
    print("unsupported page512 eligible=None exact_original_fallback:", ok_fb, flush=True)
    del s; MUSA.empty_cache()
    # Capture without eager warmup must raise a clear RuntimeError, not capture wrong path.
    s2 = T.make_setup(3, 8, [1500] * 8, page_size=544, table_width=32, seed=32)
    g = MUSA.MUSAGraph()
    ok_cap = False
    msg = ""
    try:
        with MUSA.graph(g):
            qdi._dynamic_forward(s2["fake"], s2["projected_qk"], s2["positions"],
                                 out=s2["out"], attn=s2["attn"])
    except RuntimeError as e:
        msg = str(e)
        ok_cap = "warmed before graph capture" in msg
    except Exception as e:
        msg = type(e).__name__ + ": " + str(e)
    print("unwarmed capture rejected:", ok_cap, "|", msg[:160], flush=True)
    print("ENV_GATE_OK:", ok_off and ok_on and ok_fb and ok_cap, flush=True)


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
