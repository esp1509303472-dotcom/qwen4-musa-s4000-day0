import os, sys, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
MUSA = torch.musa


def run_case(name, q_len, num_reqs, seq_lens, page_size=544, table_width=32, seed=77):
    s = T.make_setup(q_len, num_reqs, seq_lens, page_size=page_size,
                     table_width=table_width, seed=seed)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    base_raw, base_comp = T.clone_caches(s)
    # eager warm: compiles kernels, allocates workspaces, marks shape ready
    T.run_dynamic_eager(s)
    T.reset_caches(s, base_raw, base_comp)
    out.fill_(-7)
    # reference from the same pre-step cache state
    out_ref, raw_ref, comp_ref = T.run_reference(s, base_raw, base_comp)
    T.reset_caches(s, base_raw, base_comp)
    out.fill_(-7)
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    MUSA.synchronize()
    g.replay()
    MUSA.synchronize()
    ok_ref = T.cmp_results(s, out_ref, raw_ref, comp_ref, s["out"], s["raw_kv"], s["comp_kv"],
                           f"{name} replay0")
    out0 = s["out"].clone()
    raw0 = s["raw_kv"].clone()
    comp0 = s["comp_kv"].clone()
    max_out_diff = 0.0
    max_raw_diff = 0.0
    max_comp_diff = 0.0
    bad = 0
    for k in range(1, 50):
        s["out"].fill_(-7)
        g.replay()
        MUSA.synchronize()
        if not torch.equal(s["out"], out0):
            bad += 1
            max_out_diff = max(max_out_diff, (s["out"].float() - out0.float()).abs().max().item())
        if not torch.equal(s["raw_kv"], raw0):
            bad += 1
            max_raw_diff = max(max_raw_diff, (s["raw_kv"].float() - raw0.float()).abs().max().item())
        if not torch.equal(s["comp_kv"], comp0):
            bad += 1
            max_comp_diff = max(max_comp_diff, (s["comp_kv"].float() - comp0.float()).abs().max().item())
    ok = ok_ref and bad == 0
    print(f"[{name}] ref_ok={ok_ref} 50x_replay_bad={bad} out_diff={max_out_diff} "
          f"raw_diff={max_raw_diff} comp_diff={max_comp_diff} OK={ok}", flush=True)
    del s
    MUSA.empty_cache()
    return ok


def main():
    torch.musa.set_device(0)
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
           for r in range(64)]
    ok = True
    ok &= run_case("M192_q3_p544_mixed", 3, 64, mix, page_size=544, table_width=32, seed=91)
    ok &= run_case("M64_q1_p544_mixed", 1, 64, mix, page_size=544, table_width=32, seed=92)
    ok &= run_case("M256_q4_p544_mixed", 4, 64, mix, page_size=544, table_width=32, seed=93)
    ok &= run_case("M192_q3_p576_64k", 3, 64, [66560] * 64, page_size=576, table_width=32, seed=94)
    print("GRAPH50 ALL OK:", ok, flush=True)


if __name__ == "__main__":
    import types as _types
    with set_current_vllm_config(_types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
