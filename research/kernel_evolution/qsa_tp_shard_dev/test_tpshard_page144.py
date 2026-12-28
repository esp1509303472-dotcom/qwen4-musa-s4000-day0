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
# Import test_qsa_fast FIRST so its orig_forward is the unpatched vLLM reference
import test_qsa_fast as T
import qsa_dynamic_indexer_fast as qdi
import qsa_tpshard_hook as hook
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
from vllm.models.qwen4_exp.common.qsa_cache import (
    circular_qsa_slot_mapping, compressed_qsa_slot_mapping,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

PAGE = 144
TW = 122
COLS = PAGE * TW  # 17568
RAW_PAGE = 8


def make_setup_lean(q_len, num_reqs, seq_lens, seed=0):
    """Lean equivalent of test_qsa_fast.make_setup (in-place cache init: <1GB)."""
    seq_lens = [int(x) for x in seq_lens]
    M = q_len * num_reqs
    dev = "musa"
    torch.manual_seed(seed)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=dev), q_len
    )
    qsl = torch.arange(0, M + 1, q_len, dtype=torch.int32, device=dev)
    logical_pos = torch.empty(M, dtype=torch.int64, device=dev)
    for r, sl in enumerate(seq_lens):
        for t in range(q_len):
            logical_pos[r * q_len + t] = sl - q_len + t
    positions = logical_pos.clone()
    num_comp_blocks = num_reqs * TW
    raw_bt = torch.empty((num_reqs, 1), dtype=torch.int32, device=dev)
    raw_bt[:, 0] = torch.arange(num_reqs, device=dev, dtype=torch.int32) + 1
    comp_bt = torch.empty((num_reqs, TW), dtype=torch.int32, device=dev)
    for r in range(num_reqs):
        for p in range(TW):
            comp_bt[r, p] = r * TW + p
    raw_storage = torch.zeros((num_reqs + 2, RAW_PAGE, 1, 128), dtype=torch.bfloat16, device=dev)
    comp_storage = torch.zeros((num_comp_blocks + 1, PAGE, 1, 128), dtype=torch.bfloat16, device=dev)
    torch.manual_seed(seed + 17)
    comp_storage.normal_(0.0, 0.5)
    raw_storage.normal_(0.0, 0.3)
    raw_slot = circular_qsa_slot_mapping(raw_bt, token_to_req, logical_pos, RAW_PAGE, query_start_loc=qsl)
    comp_slot = compressed_qsa_slot_mapping(comp_bt, token_to_req, logical_pos, PAGE, 4)
    row_seq = seq_t.index_select(0, token_to_req.long())
    visible = torch.minimum((logical_pos + 1) // 4, row_seq // 4).clamp_min_(0).to(torch.int32)
    common = dict(
        seq_lens=seq_t, query_start_loc=qsl,
        token_to_req=token_to_req, logical_positions=logical_pos,
        visible_blocks=visible, num_actual_tokens=M,
        num_decodes=num_reqs, num_decode_tokens=M,
        num_prefills=0, num_prefill_tokens=0,
        max_query_len=q_len, decode_query_len=q_len,
        max_seq_len=40960,
    )
    raw_meta = types.SimpleNamespace(
        block_table=raw_bt, slot_mapping=raw_slot,
        storage_block_size=RAW_PAGE, compress_ratio=1, **common,
    )
    comp_meta = types.SimpleNamespace(
        block_table=comp_bt, slot_mapping=comp_slot,
        storage_block_size=PAGE, compress_ratio=4, **common,
    )
    qnorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    knorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    torch.manual_seed(seed + 31)
    qnorm.weight.data = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05
    knorm.weight.data = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05
    rotary = T.get_rotary()
    projected_qk = torch.randn(M, 640, dtype=torch.bfloat16, device=dev) * 0.2
    out = torch.full((M, 2052), -7, dtype=torch.int32, device=dev)
    fake = T.FakeSelf(raw_meta, comp_meta, rotary, qnorm, knorm, raw_storage, comp_storage)
    fake.skip_topk = False
    attn = types.SimpleNamespace(use_fused_qsa_prepare=False)
    return dict(
        fake=fake, attn=attn, projected_qk=projected_qk, positions=positions,
        out=out, raw_meta=raw_meta, comp_meta=comp_meta,
        raw_kv=raw_storage, comp_kv=comp_storage,
        logical_pos=logical_pos, visible=visible, token_to_req=token_to_req,
        qsl=qsl, seq_t=seq_t, raw_bt=raw_bt, comp_bt=comp_bt,
        M=M, q_len=q_len, num_reqs=num_reqs,
    )


def run_case(name, q_len, seq_lens, seed):
    num_reqs = 64
    M = q_len * num_reqs
    local_M = M // 4
    local_reqs = num_reqs // 4
    print(f"\n=== {name}: PAGE={PAGE} TW={TW} COLS={COLS} q={q_len} M={M} reqs={num_reqs} ===", flush=True)
    s = make_setup_lean(q_len, num_reqs, seq_lens, seed=seed)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    base_raw, base_comp = T.clone_caches(s)
    # Non-sharded exact baseline (sharding disabled)
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    qdi.reset_tp_context()
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0
    T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
    args0 = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    assert args0 is not None and args0["shard_ws"] is None, "non-sharded baseline ineligible"
    assert args0["columns"] == COLS, f"columns {args0['columns']} != {COLS}"
    qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    MUSA.synchronize()
    non_out = out.clone(); non_raw = s["raw_kv"].clone(); non_comp = s["comp_kv"].clone()
    non_bi = args0["ws"]["block_indices"].clone()
    print(f"  baseline non-sharded cols={args0['columns']} mem={MUSA.memory_allocated()/2**20:.1f}MiB", flush=True)

    # Simulated TP4 correctness: every rank's local scoring/select exact, caches/out exact
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
    ok_all = True
    gather_ptrs = set()
    for rank in range(4):
        r0 = rank * local_M; r1 = r0 + local_M
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        saved = {}
        def fake_ag(full, local, group, _rank=rank, _r0=r0):
            # non_bi supplies other ranks' verified rows; our own slice is real local
            full.copy_(non_bi)
            full[_r0:_r0 + local_M].copy_(local)
            saved["bi"] = local.clone()
        hook.configure_sim_tp(rank=rank, world=4, all_gather=fake_ag)
        args = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
        assert args is not None and args["shard_ws"] is not None, f"rank{rank} sharded ineligible"
        assert args["local_M"] == local_M and args["local_reqs"] == local_reqs
        sws = args["shard_ws"]
        assert tuple(sws["gather_bi"].shape) == (M, 512)
        assert sws["gather_bi"].data_ptr() != args["ws"]["block_indices"].data_ptr()
        gather_ptrs.add(sws["gather_bi"].data_ptr())
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        out_same = torch.equal(out, non_out)
        raw_same = torch.equal(s["raw_kv"], non_raw)
        comp_same = torch.equal(s["comp_kv"], non_comp)
        loc = saved["bi"]
        pos_rows = pos[r0:r1]
        long_mask = pos_rows >= 2048
        bi_same = True
        if long_mask.any():
            bi_same = torch.equal(loc[long_mask], non_bi[r0:r1][long_mask])
        ok = out_same and raw_same and comp_same and bi_same
        ok_all &= ok
        print(f"  rank{rank} rows[{r0}:{r1}] out_exact={out_same} raw_exact={raw_same} "
              f"comp_exact={comp_same} local_bi_exact={bi_same} OK={ok}", flush=True)
    assert len(gather_ptrs) == 1, "gather buffer must be static single allocation"
    print(f"  static gather_buf ptr stable across 4 ranks OK", flush=True)

    # Graph capture + 10 replays (simulated TP4 rank1, graph-safe copy-only gather)
    if ok_all:
        rank = 1; r0 = rank * local_M; r1 = r0 + local_M
        def fake_ag_graphsafe(full, local, group):
            full.copy_(non_bi)
            full[r0:r1].copy_(local)
        hook.configure_sim_tp(rank=rank, world=4, all_gather=fake_ag_graphsafe)
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        # eager warm / READY mark for sharded key
        T.run_dynamic_eager(s)
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        hook.configure_sim_tp(rank=rank, world=4, all_gather=fake_ag_graphsafe)
        g = MUSA.MUSAGraph()
        with MUSA.graph(g):
            qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        g.replay(); MUSA.synchronize()
        ref_ok = (torch.equal(out, non_out) and torch.equal(s["raw_kv"], non_raw)
                  and torch.equal(s["comp_kv"], non_comp))
        bad = 0
        for k in range(10):
            out.fill_(-7)
            g.replay(); MUSA.synchronize()
            if not (torch.equal(out, non_out) and torch.equal(s["raw_kv"], non_raw)
                    and torch.equal(s["comp_kv"], non_comp)):
                bad += 1
        graph_ok = ref_ok and bad == 0
        ok_all &= graph_ok
        print(f"  sharded graph capture+10 replays: replay0_ref_exact={ref_ok} bad={bad} OK={graph_ok}", flush=True)
    peak_mib = MUSA.max_memory_allocated() / 2 ** 20
    print(f"  {name} ok={ok_all} peak_alloc={peak_mib:.1f}MiB", flush=True)
    del s, base_raw, base_comp, non_out, non_raw, non_comp, non_bi
    MUSA.empty_cache()
    return ok_all


def main():
    assert qdi.install() or getattr(QSAIndexer.forward, "_qwen4_qsa_dynamic", False)
    # Hook installed AFTER T import/ qdi install so T.orig_forward is original vLLM
    os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "1"
    os.environ.pop("QWEN4_QSA_FAST_TP_SHARD", None)
    assert hook.install() is True
    # Configure simulated TP4 with hook's auto-configured env gate; prevent get_tp_group
    # from being needed during warmups (we configure per rank explicitly).
    hook._STATE["resolved_world"] = 4
    hook._STATE["configured"] = True
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
           for r in range(64)]
    ok = True
    ok &= run_case("M192_q3_PAGE144_mixed", 3, mix, seed=1441)
    ok &= run_case("M256_q4_PAGE144_64k", 4, [66560] * 64, seed=1442)
    print("PAGE144_TPSHARD_ALL_OK:", ok, flush=True)
    assert ok


if __name__ == "__main__":
    with set_current_vllm_config(types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
