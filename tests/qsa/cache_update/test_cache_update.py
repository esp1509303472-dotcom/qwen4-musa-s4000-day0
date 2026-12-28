import os, sys, time
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "3")
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_j3_indexer")
sys.path.insert(0, "/workspace/qwen4_moe_plugin/wave6_qsa_cache_mcc")
import torch
torch.musa.set_device(0)
import qsa_dynamic_indexer_fast as qdi
import qsa_cache_update_musa as native

assert qdi._qsa_cache_update_kernel is not None, "J3 Triton kernel unavailable"
TRITON = qdi._qsa_cache_update_kernel


def bf16_ulp_max(a, b):
    # a, b bf16 tensors (any shape), compare only where unequal
    if torch.equal(a, b):
        return 0
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ka = torch.where(ai < 0, -(ai & 0x7FFF), ai)
    kb = torch.where(bi < 0, -(bi & 0x7FFF), bi)
    return int((ka - kb).abs().max().item())


def make_case(q_len, num_reqs, seq_lens, page, raw_page=8, seed=0, kw_f32=False,
              qsl_i64=False, t2r_i64=False, edge=False, num_comp_blocks=None):
    dev = "musa"
    torch.manual_seed(seed)
    M = q_len * num_reqs
    seq_lens = [int(x) for x in seq_lens]
    # token_to_req and qsl
    t2r = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int32, device=dev), q_len)
    qsl = torch.arange(0, M + 1, q_len, dtype=torch.int32, device=dev)
    if qsl_i64:
        qsl = qsl.to(torch.int64)
    if t2r_i64:
        t2r = t2r.to(torch.int64)
    logical_pos = torch.empty(M, dtype=torch.int64, device=dev)
    for r, sl in enumerate(seq_lens):
        for t in range(q_len):
            logical_pos[r * q_len + t] = sl - q_len + t
    positions = logical_pos.clone()

    max_seq = max(seq_lens) + 8
    # raw cache one block per req (+ null block)
    num_raw_blocks = num_reqs + 2
    raw_bt = torch.empty((num_reqs, 1), dtype=torch.int32, device=dev)
    raw_bt[:, 0] = torch.arange(num_reqs, device=dev, dtype=torch.int32) + 1
    if num_comp_blocks is None:
        tw = max(4, (max_seq // 4 + page - 1) // page + 1)
        num_comp_blocks = num_reqs * tw + 2
        table_width = tw
    else:
        table_width = max(1, (max_seq // 4 + page - 1) // page + 1)
    comp_bt = torch.empty((num_reqs, table_width), dtype=torch.int32, device=dev)
    # unique physical blocks per (req, page), starting at 1 (block 0 null)
    for r in range(num_reqs):
        for p in range(table_width):
            comp_bt[r, p] = (r * table_width + p) % (num_comp_blocks - 1) + 1
    raw_storage = torch.randn((num_raw_blocks, raw_page, 1, 128), dtype=torch.bfloat16, device=dev) * 0.3
    comp_storage = torch.randn((num_comp_blocks, page, 1, 128), dtype=torch.bfloat16, device=dev) * 0.5
    # slot mappings (mirror qsa_cache semantics)
    req_of_row = t2r.to(torch.int64)
    qend = qsl.to(torch.int64).index_select(0, req_of_row.clamp_max(num_reqs - 1) + 1)
    rows = torch.arange(M, device=dev)
    keep_raw = (logical_pos >= 0) & (rows + raw_page >= qend)
    raw_slot = raw_bt[:, 0].long().index_select(0, req_of_row.clamp_max(num_reqs - 1)) * raw_page + logical_pos.remainder(raw_page)
    raw_slot = torch.where(keep_raw, raw_slot, torch.full_like(raw_slot, -1))
    cpos = torch.div(logical_pos.clamp_min(0), 4, rounding_mode="floor")
    cblk_log = torch.div(cpos, page, rounding_mode="floor")
    cblk_phys = comp_bt.long()[req_of_row.clamp_max(num_reqs - 1), cblk_log.clamp_max(table_width - 1)]
    comp_slot = cblk_phys * page + cpos.remainder(page)
    comp_slot = torch.where((logical_pos >= 0) & ((logical_pos + 1) % 4 == 0), comp_slot, torch.full_like(comp_slot, -1))
    if edge:
        # inject edge rows: invalid slots, invalid req/raw_bt, negative positions
        if M >= 16:
            raw_slot[0] = -1; comp_slot[0] = -1
            raw_slot[1] = num_raw_blocks * raw_page + 3  # out of range
            comp_slot[1] = num_comp_blocks * page + 5
            t2r[2] = -1
            t2r[3] = num_reqs + 2
            logical_pos[-1] = 0
            logical_pos[-2] = 1
            logical_pos[-3] = 2
            raw_slot[-4] = 0  # null block slot (valid per kernel bound)
            comp_slot[-4] = 0
            if M > 8:
                # make some row's raw_bt invalid by temporarily editing a copy? raw_bt is per req
                raw_bt[0, 0] = -1
                raw_bt[1, 0] = num_raw_blocks
    # row-level metadata tensor sizes must be >= M for stride access; kernel bounds checks
    cos_sin = torch.randn((max_seq + 16, 64), dtype=torch.bfloat16, device=dev)
    cos_sin[:, 32:] = cos_sin[:, 32:]  # no-op, values ~N(0,1) fine
    k_weight = torch.randn(128, dtype=(torch.float32 if kw_f32 else torch.bfloat16), device=dev) * 0.05
    raw_keys_full = torch.randn((M, 640), dtype=torch.bfloat16, device=dev) * 0.2
    raw_keys = raw_keys_full[:, 512:]  # stride(0)=640 like J3
    return dict(M=M, num_reqs=num_reqs, q_len=q_len, raw_keys=raw_keys, raw_cache=raw_storage,
                comp_cache=comp_storage, raw_slot=raw_slot, comp_slot=comp_slot,
                logical_pos=logical_pos, t2r=t2r, qsl=qsl, raw_bt=raw_bt,
                cos_sin=cos_sin, k_weight=k_weight, raw_page=raw_page, comp_page=page,
                eps=1e-6)


def call_triton(c, raw_cache, comp_cache, raw_keys=None):
    M = c["M"]
    rk = c["raw_keys"] if raw_keys is None else raw_keys
    TRITON[(M,)](
        rk, raw_cache, comp_cache, c["raw_slot"], c["comp_slot"], c["logical_pos"],
        c["t2r"], c["qsl"], c["raw_bt"], c["cos_sin"], c["k_weight"],
        rk.stride(0), raw_cache.stride(0), raw_cache.stride(1),
        comp_cache.stride(0), comp_cache.stride(1), c["raw_bt"].stride(0),
        c["logical_pos"].stride(0), c["t2r"].stride(0), c["qsl"].stride(0),
        c["raw_slot"].stride(0), c["comp_slot"].stride(0), c["cos_sin"].stride(0),
        c["raw_page"], c["comp_page"], raw_cache.shape[0], comp_cache.shape[0],
        c["num_reqs"], c["eps"], M,
        COMPRESS_RATIO=4, HEAD_DIM=128, ROTARY_HALF=32, num_warps=1, num_stages=1,
    )


def call_native(c, raw_cache, comp_cache, raw_keys=None):
    rk = c["raw_keys"] if raw_keys is None else raw_keys
    native.qsa_cache_update_musa(
        rk, raw_cache, comp_cache, c["raw_slot"], c["comp_slot"], c["logical_pos"],
        c["t2r"], c["qsl"], c["raw_bt"], c["cos_sin"], c["k_weight"],
        c["raw_page"], c["comp_page"], c["num_reqs"], c["eps"], c["M"],
    )


def check(case, label):
    raw_t = case["raw_cache"].clone(); comp_t = case["comp_cache"].clone()
    raw_n = case["raw_cache"].clone(); comp_n = case["comp_cache"].clone()
    call_triton(case, raw_t, comp_t)
    call_native(case, raw_n, comp_n)
    torch.musa.synchronize()
    raw_diff = int((raw_t != raw_n).sum().item())
    comp_diff = int((comp_t != comp_n).sum().item())
    comp_ulp = bf16_ulp_max(comp_t, comp_n)
    raw_ulp = bf16_ulp_max(raw_t, raw_n)
    comp_max = float((comp_t.float() - comp_n.float()).abs().max().item())
    ok = (raw_diff == 0) and (comp_ulp <= 1)
    print(f"[{label}] raw_diff={raw_diff} raw_ulp={raw_ulp} comp_diff={comp_diff} comp_ulp={comp_ulp} comp_max_abs={comp_max:.3e} OK={ok}", flush=True)
    return ok, comp_diff, comp_ulp


if __name__ == "__main__":
    ok_all = True
    # pages x q_len x mixed lengths
    for page in (144, 288, 544, 576, 136):
        for q_len, seqs in [
            (1, [1500, 2048, 3072, 66560] * 16),
            (2, [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560)) for r in range(64)]),
            (3, [3072] * 32 + [66560] * 32),
            (4, [65536] * 8 + [1500] * 8 + [4095] * 8 + [2047] * 8),
        ]:
            num_reqs = len(seqs)
            kw_f32 = (page == 288)
            qsl_i64 = (page == 544)
            t2r_i64 = (page == 576)
            c = make_case(q_len, num_reqs, seqs, page, seed=page + q_len, kw_f32=kw_f32,
                          qsl_i64=qsl_i64, t2r_i64=t2r_i64)
            ok, _, _ = check(c, f"page={page} q={q_len} M={c['M']} kw={'f32' if kw_f32 else 'bf16'} qsl={'i64' if qsl_i64 else 'i32'}")
            ok_all &= ok
            del c
            torch.musa.empty_cache()
    # edge cases
    for page in (144, 576):
        seqs = [4, 1, 2, 3, 1500, 3072, 65536, 8] * 8
        c = make_case(3, len(seqs), seqs, page, seed=999 + page, kw_f32=True, edge=True)
        ok, _, _ = check(c, f"edge page={page} M={c['M']}")
        ok_all &= ok
        del c
    # generic raw page (non-8)
    c = make_case(1, 16, [1500] * 16, 288, raw_page=16, seed=55)
    ok, _, _ = check(c, "raw_page=16 page=288 M=16")
    ok_all &= ok
    print("ALL_CORRECT:", ok_all)
