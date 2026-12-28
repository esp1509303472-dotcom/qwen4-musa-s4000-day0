import os, sys, time, random
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "3")
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
sys.path.insert(0, "/workspace/qwen4_moe_plugin/wave6_qsa_cache_mcc")
import torch
torch.musa.set_device(0)
import test_cache_update as T
import qsa_cache_update_musa as native

MUSA = torch.musa

def cap_time(fn, n=100, warm=3, inner=1):
    for _ in range(warm):
        fn()
    MUSA.synchronize()
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        for _ in range(inner):
            fn()
    MUSA.synchronize()
    g.replay(); MUSA.synchronize()
    s = MUSA.Event(enable_timing=True); e = MUSA.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        g.replay()
    e.record(); MUSA.synchronize()
    return s.elapsed_time(e) / (n * inner)


def graph_50_replays():
    # page144, M=192 q_len3, mixed lengths; mutate metadata/keys between replays
    seqs = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (6000 if r % 4 == 2 else 7000))
            for r in range(64)]
    page = 144
    c = T.make_case(3, 64, seqs, page, seed=4242)
    # warmup odd M shapes too
    T.call_triton(c, c["raw_cache"], c["comp_cache"])
    T.call_native(c, c["raw_cache"], c["comp_cache"])
    MUSA.synchronize()
    g = MUSA.MUSAGraph()
    with MUSA.graph(g):
        T.call_native(c, c["raw_cache"], c["comp_cache"])
    MUSA.synchronize()
    ok_all = True
    max_ulp = 0
    rng = random.Random(7)
    for step in range(50):
        # update in place: seq lens, positions, slots, raw keys (same pointers/dtypes)
        new_seqs = [rng.randint(1500, 7000) for _ in range(64)]
        for r, sl in enumerate(new_seqs):
            for t in range(3):
                c["logical_pos"][r * 3 + t] = sl - 3 + t
        rows = torch.arange(c["M"], device="musa")
        req = c["t2r"].long()
        qend = c["qsl"].long().index_select(0, req.clamp_max(c["num_reqs"] - 1) + 1)
        keep = (c["logical_pos"] >= 0) & (rows + c["raw_page"] >= qend)
        raw_slot = c["raw_bt"][:, 0].long().index_select(0, req.clamp_max(c["num_reqs"] - 1)) * c["raw_page"] + c["logical_pos"].remainder(c["raw_page"])
        c["raw_slot"].copy_(torch.where(keep, raw_slot, torch.full_like(raw_slot, -1)))
        cpos = torch.div(c["logical_pos"].clamp_min(0), 4, rounding_mode="floor")
        # reuse comp slots by syncing from position (single physical block per page via generated table width)
        # simplest: shift existing comp_slot only where boundary; keep valid pointers
        # recompute using original mapping would need comp_bt; store it not present; derive from old slot?
        # Instead toggle boundary slots slightly within same valid block range by random valid slots.
        boundary = ((c["logical_pos"] + 1) % 4 == 0) & (c["logical_pos"] >= 0)
        # Generate valid comp slots in block 1..(comp_cache.shape[0]-1), token pos%page
        nblk = c["comp_cache"].shape[0]
        rblk = torch.tensor([rng.randint(1, nblk - 1) for _ in range(c["M"])], device="musa", dtype=torch.int64)
        new_cs = rblk * page + cpos.remainder(page)
        c["comp_slot"].copy_(torch.where(boundary, new_cs, torch.full_like(new_cs, -1)))
        # refresh raw keys in place
        c["raw_keys"].copy_(torch.randn_like(c["raw_keys"]) * 0.2)
        # reference into copies
        raw_t = c["raw_cache"].clone(); comp_t = c["comp_cache"].clone()
        T.call_triton(c, raw_t, comp_t)
        g.replay()
        MUSA.synchronize()
        rdiff = int((raw_t != c["raw_cache"]).sum().item())
        cdiff = int((comp_t != c["comp_cache"]).sum().item())
        ulp = T.bf16_ulp_max(comp_t, c["comp_cache"])
        max_ulp = max(max_ulp, ulp)
        if rdiff or ulp > 1:
            ok_all = False
            print(f"  replay {step} FAIL raw_diff={rdiff} comp_diff={cdiff} ulp={ulp}")
    print(f"[graph 50 replays page=144 M=192] ok={ok_all} max_comp_ulp={max_ulp}")
    return ok_all


def bench():
    print("case                         M   page  triton_ms  native_ms  speedup")
    cases = [
        ("M192_q3_64k_p144", 3, 64, [66560] * 64, 144, 116),
        ("M192_q3_64k_p288", 3, 64, [66560] * 64, 288, 58),
        ("M192_q3_64k_p544", 3, 64, [66560] * 64, 544, 32),
        ("M192_q3_64k_p576", 3, 64, [66560] * 64, 576, 32),
        ("M64_q1_64k_p544", 1, 64, [66560] * 64, 544, 32),
        ("M256_q4_64k_p544", 4, 64, [66560] * 64, 544, 32),
        ("M192_q3_mix_p544", 3, 64, [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560)) for r in range(64)], 544, 32),
    ]
    for name, q, reqs, seqs, page, tw in cases:
        c = T.make_case(q, reqs, seqs, page, seed=11)
        T.call_triton(c, c["raw_cache"], c["comp_cache"])
        T.call_native(c, c["raw_cache"], c["comp_cache"])
        MUSA.synchronize()
        tr = cap_time(lambda: T.call_triton(c, c["raw_cache"], c["comp_cache"]), n=100, inner=1)
        na = cap_time(lambda: T.call_native(c, c["raw_cache"], c["comp_cache"]), n=100, inner=1)
        tr20 = cap_time(lambda: T.call_triton(c, c["raw_cache"], c["comp_cache"]), n=40, inner=20)
        na20 = cap_time(lambda: T.call_native(c, c["raw_cache"], c["comp_cache"]), n=40, inner=20)
        print(f"{name:28s} {c['M']:4d} {page:4d}  {tr:9.5f}  {na:9.5f}  {tr/na:6.2f}x  (20x amort: tr={tr20:.5f} na={na20:.5f})", flush=True)
        del c; MUSA.empty_cache()


if __name__ == "__main__":
    ok = graph_50_replays()
    bench()
    print("GRAPH50_OK:", ok)
