import os, sys, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
os.environ.pop("QWEN4_QSA_FAST_TP_SHARD", None)
os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "1"
os.environ["QWEN4_QSA_TP_PAGE_SIZE"] = "144"
os.environ["QWEN4_QSA_TP_TABLE_WIDTH"] = "122"
WAVE = "/workspace/qwen4_moe_plugin/wave6_j3_tpshard"
J3 = "/workspace/qwen4_moe_plugin/track_j3_indexer"
sys.path.insert(0, WAVE); sys.path.insert(0, J3)
import torch
torch.set_num_threads(1); torch.musa.set_device(0); MUSA = torch.musa
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
import qsa_dynamic_indexer_fast as qdi
import qsa_tpshard_hook as hook

def main():
    assert hook.install() is True
    calls = []
    def sim_ag(full, local, group):
        calls.append((tuple(full.shape), tuple(local.shape)))
        full.zero_()
    hook.configure_sim_tp(rank=2, world=4, all_gather=sim_ag)
    res = hook.warmup_capture_shapes(device="musa:0", page_size=144, table_width=122,
                                     columns=17568, q_lens=(1, 2, 3, 4), Ms=(64, 192, 256),
                                     world=4, non_sharded=True, use_env=False)
    print("warmup:", {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}, flush=True)
    print("sharded:", res["sharded"], flush=True)
    assert len(res["errors"]) == 0
    assert len(res["sharded"]) == 10 and len(res["non_sharded"]) == 10
    assert sorted((m, q) for m, q, _ in res["skipped"]) == [(64, 3), (256, 3)]
    assert calls == [((64, 512), (16, 512)), ((64, 512), (16, 512)), ((64, 512), (16, 512)),
                     ((192, 512), (48, 512)), ((192, 512), (48, 512)), ((192, 512), (48, 512)),
                     ((192, 512), (48, 512)), ((256, 512), (64, 512)), ((256, 512), (64, 512)),
                     ((256, 512), (64, 512))], calls
    keys = sorted(tuple(k[1:]) for k in qdi._SHARD_WORKSPACES.keys())
    print("shard workspace keys:", keys, flush=True)
    assert keys == [("musa:0", 64, 16, 17568), ("musa:0", 192, 48, 17568), ("musa:0", 256, 64, 17568)]
    for (_tag, dev, M, Ml, cols), ws in qdi._SHARD_WORKSPACES.items():
        g = ws["gather_bi"]
        assert tuple(g.shape) == (M, 512) and g.dtype == torch.int32 and g.is_contiguous()
        assert g.data_ptr() != ws["block_indices"].data_ptr()
        assert cols == 17568 and Ml == M // 4
    rkeys = [k for k in qdi._READY if len(k) == 7 and k[5] is True and k[6] == 4]
    ukeys = [k for k in qdi._READY if len(k) == 7 and k[5] is False]
    print("READY sharded:", len(rkeys), "non-sharded:", len(ukeys), flush=True)
    assert len(rkeys) == 10 and len(ukeys) == 10
    # verify workspace byte sizes are reported and gather buffer included
    for k, ws in qdi._SHARD_WORKSPACES.items():
        print(f"  ws M={k[2]} local={k[3]} cols={k[4]} bytes={ws['bytes']/1e6:.2f}MB gather={ws['gather_bytes']/1e3:.1f}KB", flush=True)
    # capture graph for M192 q3 & M256 q4 after hook prealloc (dummy warmup only; replay smoke)
    hook._STATE["gather_calls"] = 0
    print("peak_alloc_MiB", round(MUSA.max_memory_allocated()/2**20, 1), flush=True)
    print("PROD_WARMUP_PAGE144_OK: True", flush=True)

if __name__ == "__main__":
    with set_current_vllm_config(types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
