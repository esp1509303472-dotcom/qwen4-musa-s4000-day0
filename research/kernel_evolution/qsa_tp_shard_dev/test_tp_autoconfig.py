import os, sys, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "0"
os.environ["QWEN4_QSA_TP_WARMUP"] = "1"
os.environ["QWEN4_QSA_TP_PAGE_SIZE"] = "136"
os.environ["QWEN4_QSA_TP_TABLE_WIDTH"] = "8"
WAVE = "/workspace/qwen4_moe_plugin/wave6_j3_tpshard"
J3 = "/workspace/qwen4_moe_plugin/track_j3_indexer"
sys.path.insert(0, WAVE)
sys.path.insert(0, J3)
import torch
torch.set_num_threads(1)
torch.musa.set_device(0)
MUSA = torch.musa
import qsa_dynamic_indexer_fast as qdi
import qsa_tpshard_hook as hook
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer
import test_qsa_fast as T

RESULTS = {}
def check(name, cond, extra=""):
    RESULTS[name] = bool(cond)
    print(f"[{'OK' if cond else 'FAIL'}] {name} {extra}", flush=True)
    assert cond, name + " " + extra


class FakeTP:
    def __init__(self, rank, world, group):
        self.rank_in_group = rank
        self.rank = rank
        self.world_size = world
        self.ranks = list(range(world))
        self.unique_name = "fake_tp"
        self.device_group = group


class FakeGroup:
    pass


def test_env_gate_and_install():
    # env off: install returns False and does not touch QSAIndexer
    before = QSAIndexer.forward
    check("env_gate_off_install_false", hook.install() is False)
    check("env_gate_off_forward_untouched", QSAIndexer.forward is before)
    # env on, shard explicitly 0 -> still False
    os.environ["QWEN4_QSA_TP_AUTOCONFIG"] = "1"
    check("shard_explicit_off_install_false", hook.install() is False)
    os.environ.pop("QWEN4_QSA_FAST_TP_SHARD")
    # install with TP group not initialized -> pins sentinel, enables shard env
    import vllm.distributed.parallel_state as ps
    orig_get = ps.get_tp_group
    def raising():
        raise AssertionError("tensor model parallel group is not initialized")
    ps.get_tp_group = raising
    try:
        check("install_true", hook.install() is True)
    finally:
        ps.get_tp_group = orig_get
    check("shard_env_auto_set", os.environ.get("QWEN4_QSA_FAST_TP_SHARD") == "1")
    check("sentinel_pins_world1", qdi._TP_CTX["world"] == 1 and qdi._TP_CTX.get("_qsa_tpshard_disabled"))
    check("get_tp_context_none_under_sentinel", qdi._get_tp_context() is None)
    check("forward_wrapped", getattr(QSAIndexer.forward, "_qwen4_tp_hook", False))
    check("forward_keeps_dynamic_attr", getattr(QSAIndexer.forward, "_qwen4_qsa_dynamic", False))


def test_group_detect_all_ranks():
    import vllm.distributed.parallel_state as ps
    orig_get = ps.get_tp_group
    group = FakeGroup()
    try:
        for r in range(4):
            qdi._TP_CTX = None
            hook._STATE["configured"] = False
            hook._STATE["resolved_world"] = 0
            tp = FakeTP(r, 4, group)
            ps.get_tp_group = lambda _tp=tp: _tp
            ctx = hook.configure_from_tp_group(force=True)
            ok = (ctx["rank"] == r and ctx["world"] == 4 and ctx["group"] is group
                  and qdi._get_tp_context() is ctx)
            print(f"  rank{r} ctx rank={ctx['rank']} world={ctx['world']} group_same={ctx['group'] is group}", flush=True)
            check(f"configure_detect_rank{r}", ok)
    finally:
        ps.get_tp_group = orig_get
    # world=1 disables cleanly
    qdi._TP_CTX = None
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0
    ps.get_tp_group = lambda: FakeTP(0, 1, None)
    try:
        hook.configure_from_tp_group(force=True)
        check("world1_sharding_disabled", qdi._get_tp_context() is None and qdi._TP_CTX["world"] == 1)
    finally:
        ps.get_tp_group = orig_get
    qdi.reset_tp_context()
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0


def test_forward_first_call_autoconfig():
    for fn in ("/workspace/qwen4_moe_plugin/track_j3_indexer/test_qsa_fast.py",):
        assert os.path.isfile(fn)
    import test_qsa_fast as T
    import vllm.distributed.parallel_state as ps
    orig_get = ps.get_tp_group
    group = FakeGroup()
    tp = FakeTP(2, 4, group)
    # reset to unconfigured, make forward non-sharded via env shard=0 for this check
    qdi._TP_CTX = None
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    ps.get_tp_group = lambda: tp
    s = T.make_setup(3, 64, [1500] * 64, page_size=136, table_width=8, seed=3)
    try:
        T.run_dynamic_eager(s)
        ctx = qdi._TP_CTX
        check("first_forward_autoconfigures_rank2",
              ctx is not None and ctx["rank"] == 2 and ctx["world"] == 4 and ctx["group"] is group,
              f"ctx={ctx if ctx is None else (ctx.get('rank'), ctx.get('world'))}")
    finally:
        ps.get_tp_group = orig_get
        os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
        del s
        MUSA.empty_cache()


def test_capture_wrapper_and_warmup():
    import vllm.v1.worker.gpu.cudagraph_utils as cg
    cls = cg.ModelCudaGraphManager
    check("capture_hook_installed", getattr(cls.capture, "_qwen4_j3_tp_hook", False))
    # Test wrapper triggers pre-capture on a dummy class
    called = {}
    orig_pre = hook._pre_capture
    orig_warm = hook.warmup_capture_shapes
    hook._pre_capture = lambda self: called.setdefault("pre", True)
    class Dummy:
        def capture(self, *a, **k):
            return "orig"
    hook._patch_capture_class(Dummy)
    out = Dummy().capture()
    hook._pre_capture = orig_pre
    check("capture_wrapper_calls_precapture", out == "orig" and called.get("pre") is True)

    # Real warmup_capture_shapes for M=64/192/256 q=1..4 with simulated TP4 eager ag
    ag_calls = []
    def sim_ag(full, local, group):
        ag_calls.append((tuple(full.shape), tuple(local.shape)))
        full.zero_()
    hook.configure_sim_tp(rank=1, world=4, all_gather=sim_ag)
    res = hook.warmup_capture_shapes(device="musa:0", page_size=136, table_width=8,
                                     columns=136 * 8, q_lens=(1, 2, 3, 4), Ms=(64, 192, 256),
                                     world=4, non_sharded=True, use_env=False)
    print("  warmup result:", {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}, flush=True)
    check("warmup_no_errors", len(res["errors"]) == 0, repr(res["errors"]))
    check("warmup_sharded_10_shapes", len(res["sharded"]) == 10, repr(res["sharded"]))
    check("warmup_nonsharded_10_shapes", len(res["non_sharded"]) == 10, repr(res["non_sharded"]))
    check("warmup_skipped_m64q3_m256q3",
          sorted((m, q) for m, q, why in res["skipped"]) == [(64, 3), (256, 3)], repr(res["skipped"]))
    check("warmup_collective_calls_10", len(ag_calls) == 10, str(len(ag_calls)))
    check("warmup_gather_shapes", all(f == (m, 512) and l == (m // 4 * q // q if False else (m//4), 512)
                                     for (f, l), (m, q, n) in zip(ag_calls, res["sharded"]))
          or all(f[1] == 512 and l[1] == 512 and f[0] == l[0] * 4 for f, l in ag_calls),
          repr(ag_calls[:3]))
    st = hook.state()
    sws = st["shard_workspaces"]
    check("shard_workspaces_m64_m192_m256", len(sws) == 3, repr(sorted(sws.keys())))
    for (_tag, dev, M, Ml, cols), ws in qdi._SHARD_WORKSPACES.items():
        g = ws.get("gather_bi")
        check(f"gather_buf_static_M{M}",
              g is not None and tuple(g.shape) == (M, 512) and g.dtype == torch.int32
              and g.is_contiguous() and g.data_ptr() != ws["block_indices"].data_ptr(),
              f"shape={None if g is None else tuple(g.shape)}")
    # sharded READY keys mapped (device, M, cols, num_reqs, q, sharded, world)
    ready_sharded = [k for k in qdi._READY if len(k) == 7 and k[5] is True and k[6] == 4]
    ready_unsharded = [k for k in qdi._READY if len(k) == 7 and k[5] is False and k[6] == 1]
    check("ready_sharded_keys_10", len(ready_sharded) == 10, str(len(ready_sharded)))
    check("ready_nonsharded_keys_10", len(ready_unsharded) >= 10, str(len(ready_unsharded)))


def test_static_gather_and_dist_branch():
    # small layout: page136 tw8, q3 64 reqs, seq 3072 long path
    s = T.make_setup(3, 64, [3072] * 64, page_size=136, table_width=8, seed=44)
    fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
    base_raw, base_comp = T.clone_caches(s)
    # non-sharded reference with sharding explicitly off
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
    qdi.reset_tp_context()
    hook._STATE["configured"] = False
    hook._STATE["resolved_world"] = 0
    T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
    args0 = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    assert args0 is not None
    qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    MUSA.synchronize()
    non_out = out.clone(); non_raw = s["raw_kv"].clone(); non_comp = s["comp_kv"].clone()
    non_bi = args0["ws"]["block_indices"].clone()
    os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
    M = s["M"]; local_M = M // 4; rank = 1; r0 = rank * local_M
    full_ws_bi_ptr = args0["ws"]["block_indices"].data_ptr()

    # (A) custom all_gather hook: verify exact static buffer contract
    seen = []
    def ag_hook(full, local, group):
        seen.append((full, local, full.data_ptr(), full is full_ws_bi_sentinel[0]))
        full.copy_(non_bi)
        full[r0:r0 + local_M].copy_(local)
    # Find gather_buf via workspace after eligibility
    T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
    hook.configure_sim_tp(rank=rank, world=4, all_gather=ag_hook)
    args1 = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
    sws = args1["shard_ws"]
    full_ws_bi_sentinel = [args1["ws"]["block_indices"]]
    check("shard_ws_has_gather_bi", sws is not None and "gather_bi" in sws)
    check("gather_buf_shape_dtype",
          tuple(sws["gather_bi"].shape) == (M, 512) and sws["gather_bi"].dtype == torch.int32)
    check("gather_buf_not_aliased",
          sws["gather_bi"].data_ptr() != args1["ws"]["block_indices"].data_ptr())
    qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
    MUSA.synchronize()
    check("custom_hook_called_once", len(seen) == 1)
    check("custom_hook_got_static_gather_bi",
          seen[0][0] is sws["gather_bi"] and seen[0][2] == sws["gather_bi"].data_ptr()
          and not seen[0][3] and seen[0][1] is sws["block_indices"])
    check("custom_hook_out_bit_exact", torch.equal(out, non_out))
    check("custom_hook_raw_comp_exact",
          torch.equal(s["raw_kv"], non_raw) and torch.equal(s["comp_kv"], non_comp))

    # (B) real dist.all_gather_into_tensor branch via monkeypatched function (no dist init/MCCL)
    import torch.distributed as dist
    orig_ag = dist.all_gather_into_tensor
    calls = []
    def fake_dist_ag(output_tensor, input_tensor, group=None, async_op=False):
        calls.append((output_tensor, input_tensor, group, async_op, output_tensor.data_ptr()))
        output_tensor.copy_(non_bi)
        output_tensor[r0:r0 + local_M].copy_(input_tensor)
    dist.all_gather_into_tensor = fake_dist_ag
    try:
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        hook.configure_sim_tp(rank=rank, world=4, all_gather=None)
        # no all_gather hook -> launcher calls dist.all_gather_into_tensor
        seen.clear()
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
    finally:
        dist.all_gather_into_tensor = orig_ag
    sws2 = qdi._SHARD_WORKSPACES[("shard", "musa:0", M, local_M, 1088)]
    check("dist_branch_called_once", len(calls) == 1)
    check("dist_branch_static_out_and_input",
          calls[0][0] is sws2["gather_bi"] and calls[0][1] is sws2["block_indices"]
          and calls[0][2] is None and calls[0][3] is False
          and calls[0][4] == sws["gather_bi"].data_ptr())
    check("dist_branch_out_bit_exact", torch.equal(out, non_out))
    check("dist_branch_caches_exact",
          torch.equal(s["raw_kv"], non_raw) and torch.equal(s["comp_kv"], non_comp))
    # pointer stable after repeated launches
    check("gather_buf_ptr_stable", sws2["gather_bi"].data_ptr() == sws["gather_bi"].data_ptr())
    hook._STATE["gather_calls"] = 0
    del s; MUSA.empty_cache()


def test_uneven_fallback_exact():
    # num_reqs=6, world=4 -> not divisible: must use non-sharded exact path, no gather
    for num_reqs in (2, 6):
        s = T.make_setup(3, num_reqs, [3072] * num_reqs, page_size=136, table_width=8, seed=60 + num_reqs)
        fs = s["fake"]; attn = s["attn"]; pqk = s["projected_qk"]; pos = s["positions"]; out = s["out"]
        base_raw, base_comp = T.clone_caches(s)
        # true original vLLM reference for caches
        out_ref, raw_ref, comp_ref = T.run_reference(s, base_raw, base_comp)
        # baseline non-sharded dynamic path
        os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "0"
        qdi.reset_tp_context()
        hook._STATE["configured"] = False
        hook._STATE["resolved_world"] = 0
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        non_out = out.clone(); non_raw = s["raw_kv"].clone(); non_comp = s["comp_kv"].clone()
        # uneven world=4 run must take the exact same non-sharded path, no gather
        os.environ["QWEN4_QSA_FAST_TP_SHARD"] = "1"
        T.reset_caches(s, base_raw, base_comp); out.fill_(-7)
        ag_called = []
        def must_not_ag(*a, **k):
            ag_called.append(1)
            raise RuntimeError("all_gather must not run for uneven num_reqs")
        hook.configure_sim_tp(rank=0, world=4, all_gather=must_not_ag)
        args = qdi._eligible(fs, attn, s["raw_meta"], s["comp_meta"], pqk, pos, out)
        ok_args = args is not None and args["shard_ws"] is None and args["tp_world"] == 1
        qdi._dynamic_forward(fs, pqk, pos, out=out, attn=attn)
        MUSA.synchronize()
        ref_cache_x = T.cmp_results(s, out_ref, raw_ref, comp_ref, s["out"], s["raw_kv"], s["comp_kv"],
                                    f"uneven_{num_reqs}_vs_orig")
        ok = (ok_args and len(ag_called) == 0 and ref_cache_x
              and torch.equal(out, non_out) and torch.equal(s["raw_kv"], non_raw)
              and torch.equal(s["comp_kv"], non_comp))
        check(f"uneven_num_reqs{num_reqs}_world4_fallback_exact", ok,
              f"args_shard={None if args is None else args['shard_ws']} ag={len(ag_called)}")
        del s; MUSA.empty_cache()


def main():
    test_env_gate_and_install()
    test_group_detect_all_ranks()
    test_forward_first_call_autoconfig()
    test_capture_wrapper_and_warmup()
    test_static_gather_and_dist_branch()
    test_uneven_fallback_exact()
    ok = all(RESULTS.values())
    print(f"AUTOCONFIG_TESTS: {sum(RESULTS.values())}/{len(RESULTS)} OK={ok}", flush=True)
    assert ok


if __name__ == "__main__":
    with set_current_vllm_config(types.SimpleNamespace(
            compilation_config=CompilationConfig(custom_ops=["all"]))):
        main()
