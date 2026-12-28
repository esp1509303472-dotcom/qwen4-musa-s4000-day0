import os, sys, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
MUSA = torch.musa


def main():
    torch.musa.set_device(0)
    cases = [
        ("M192_q3_p544_64k", 3, 64, [66560] * 64, 544, 32),
        ("M64_q1_p544_64k", 1, 64, [66560] * 64, 544, 32),
        ("M256_q4_p544_64k", 4, 64, [66560] * 64, 544, 32),
        ("M128_q2_p544_32k", 2, 64, [32768] * 64, 544, 32),
        ("M192_q3_p576_64k", 3, 64, [66560] * 64, 576, 32),
        ("M192_q3_p288_32k", 3, 64, [32768] * 64, 288, 32),
    ]
    orig = qdi._ORIG_FORWARD
    ok_all = True
    for name, q_len, reqs, seqs, page, tw in cases:
        s = T.make_setup(q_len, reqs, seqs, page_size=page, table_width=tw, seed=123)
        args = qdi._eligible(s["fake"], s["attn"], s["raw_meta"], s["comp_meta"],
                             s["projected_qk"], s["positions"], s["out"])
        eligible = args is not None
        calls = [0]
        def bad_orig(*a, **k):
            calls[0] += 1
            raise AssertionError("unexpected eager fallback")
        qdi._ORIG_FORWARD = bad_orig
        try:
            qdi._dynamic_forward(s["fake"], s["projected_qk"], s["positions"],
                                 out=s["out"], attn=s["attn"])
            MUSA.synchronize()
            ok = eligible and calls[0] == 0
        except Exception as e:
            print(f"[{name}] EXC {type(e).__name__}: {e}", flush=True)
            ok = False
        finally:
            qdi._ORIG_FORWARD = orig
        print(f"[{name}] eligible={eligible} fallback_calls={calls[0]} OK={ok}", flush=True)
        ok_all &= ok
        del s
        MUSA.empty_cache()
    print("NO_FALLBACK_OK:", ok_all, flush=True)


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
