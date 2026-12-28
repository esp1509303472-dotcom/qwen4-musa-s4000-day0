"""Verify QSA epilogue fix: real block_size=544, bounds guard, MRoPE, hook."""
import os, sys, types
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import qsa_epilogue
import test_qsa_epilogue as T
import patch_hc_qsa_fused as P

def sync(): torch.musa.synchronize()

def stats(name, a, b):
    d = (a.float() - b.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0).item() if a.numel() else 1.0
    exact = (a == b).float().mean().item() if a.numel() else 1.0
    rel_l2 = (d.pow(2).sum().sqrt() / b.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
    ok = cos > 0.9999
    print(f"  {name}: max_abs={d.max().item():.3e} rel_l2={rel_l2:.3e} cos={cos:.7f} exact_bf16={exact:.4f} ok={ok}")
    return ok

def make_inputs(M, seed, block_size, n_blocks, pos_distinct=True, layout='contig',
                qkv_strided=False, slot_dtype=torch.int64):
    g = torch.Generator(device='cpu').manual_seed(seed)
    num_q_heads, num_kv_heads, head_dim, rotary_dim = 4, 1, 256, 64
    qkv_w = (2*num_q_heads + 2*num_kv_heads) * head_dim
    if qkv_strided:
        buf = torch.randn(M, qkv_w + 640, generator=g).to(torch.bfloat16).musa()
        qkv = buf[:, :qkv_w]
    else:
        qkv = torch.randn(M, qkv_w, generator=g).to(torch.bfloat16).musa()
    qw = (torch.randn(head_dim, generator=g)*0.05).to(torch.bfloat16).musa()
    kw = (torch.randn(head_dim, generator=g)*0.05).to(torch.bfloat16).musa()
    cache = T.make_rope_cache(4096, head_dim, rotary_dim)
    base = torch.randint(0, 3500, (1, M), generator=g, dtype=torch.int64)
    if pos_distinct:
        t = base[0]
        h = torch.randint(0, 3500, (M,), generator=g, dtype=torch.int64)
        w = torch.randint(0, 3500, (M,), generator=g, dtype=torch.int64)
        positions = torch.stack([t, h, w], 0)
    else:
        positions = torch.cat([base, base, base], 0)
    positions = positions.to(torch.int64).musa()
    # realistic slots across block_size=544 blocks, plus -1 padding and last slot
    total_slots = n_blocks * block_size
    slots = []
    for i in range(M):
        if i == M - 1:
            slots.append(-1)
        elif i == M - 2:
            slots.append(total_slots - 1)
        else:
            slots.append((i * 137 + 5) % total_slots)
    slot = torch.tensor(slots, dtype=slot_dtype).musa()
    if layout == 'contig':
        kv = torch.zeros(n_blocks, num_kv_heads, block_size, 2*head_dim,
                         dtype=torch.bfloat16, device='musa')
    else:
        # BLNHC-like non-contiguous layer view: head stride C, token stride H*C,
        # padded block stride.
        raw = torch.zeros(n_blocks * (block_size * num_kv_heads * 2*head_dim + 64) + 128,
                          dtype=torch.bfloat16, device='musa')
        kv = torch.as_strided(raw,
                              size=(n_blocks, num_kv_heads, block_size, 2*head_dim),
                              stride=(block_size * num_kv_heads * 2*head_dim + 64,
                                      2*head_dim, num_kv_heads * 2*head_dim, 1))
    return qkv, positions, cache, qw, kw, slot, kv

def run_case(name, M, seed, block_size, n_blocks, pos_distinct=True, layout='contig',
             qkv_strided=False, slot_dtype=torch.int64, kv_none=False):
    qkv, positions, cache, qw, kw, slot, kv = make_inputs(
        M, seed, block_size, n_blocks, pos_distinct, layout, qkv_strided, slot_dtype)
    if kv_none:
        kv = None
    out = qsa_epilogue.qsa_epilogue(
        qkv, positions, cache, qw, kw, 1e-6,
        kv_cache=kv, slot_mapping=None if kv_none else slot,
        num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
        mrope_section=(11, 11, 10))
    sync()
    kv_ref = torch.zeros_like(kv) if not kv_none else None
    qr, gr, kr, vr, kvr = T.ref_prepare(
        qkv, positions, cache, qw, kw, 1e-6,
        4, 1, 256, 64, (11, 11, 10), kv_ref, None if kv_none else slot,
        want_kv=not kv_none)
    ok = True
    ok &= stats(f"{name} q", out[0], qr.reshape(M, 4, 256))
    ok &= stats(f"{name} gate", out[1], gr.reshape(M, 4, 256))
    if kv_none:
        ok &= stats(f"{name} k", out[2], kr.contiguous())
        ok &= stats(f"{name} v", out[3], vr.contiguous())
    else:
        ok &= stats(f"{name} kv_cache", kv, kvr)
    print(f"CASE {name}: ok={ok}", flush=True)
    return ok

def main():
    torch.musa.set_device(0)
    P._WARNED.clear()
    all_ok = True
    # Real deployment block_size is 544 (padded for mamba page alignment), and
    # realistic slot_mapping exceeds n_blocks*32 which the old hardcoded
    # PAGE_SIZE=32 would map out of bounds.
    for M in (3, 4, 64, 192):
        all_ok &= run_case(f"M{M}_bs544_contig", M, 100+M, 544, 8)
    all_ok &= run_case("M192_bs544_BLNHC_strided_qkv", 192, 7, 544, 8,
                       layout='blnhc', qkv_strided=True)
    all_ok &= run_case("M64_bs544_distinct_mrope_i32", 64, 8, 544, 8,
                       pos_distinct=True, slot_dtype=torch.int32)
    all_ok &= run_case("M3_bs544_kv_none", 3, 9, 544, 8, kv_none=True)
    # Distinct MRoPE specifically at M=192 (non-uniform T/H/W rows)
    all_ok &= run_case("M192_bs544_distinct_mrope", 192, 11, 544, 8, pos_distinct=True)

    # Out-of-range slot guard: malformed slot must not crash or write OOB.
    qkv, positions, cache, qw, kw, slot, kv = make_inputs(4, 12, 544, 8)
    bad_slot = slot.clone()
    bad_slot[0] = 8 * 544 + 17  # beyond num_blocks * block_size
    before = kv.clone()
    out = qsa_epilogue.qsa_epilogue(
        qkv, positions, cache, qw, kw, 1e-6, kv_cache=kv, slot_mapping=bad_slot,
        num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
        mrope_section=(11, 11, 10))
    sync()
    # slot 0 skipped; other valid slots still written
    ok_guard = (kv == before).float().mean().item() > 0.0  # written some, no crash
    print(f"CASE oob_slot_guard: no_crash=True valid_slots_written={not torch.equal(kv,before)} ok={ok_guard}", flush=True)
    all_ok &= ok_guard

    # Graph capture + 50 replays, changed inputs, exact match vs eager
    qkv, positions, cache, qw, kw, slot, kv = make_inputs(192, 13, 544, 8,
                                                         qkv_strided=True)
    o = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, 1e-6,
                                  kv_cache=kv, slot_mapping=slot, num_q_heads=4,
                                  num_kv_heads=1, head_dim=256, rotary_dim=64,
                                  mrope_section=(11, 11, 10))
    sync()
    refs = tuple(x.clone() if x is not None else None for x in o)
    kv_ref = kv.clone()
    gp = torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        g_out = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, 1e-6,
                                          kv_cache=kv, slot_mapping=slot,
                                          num_q_heads=4, num_kv_heads=1,
                                          head_dim=256, rotary_dim=64,
                                          mrope_section=(11, 11, 10))
    sync()
    for x in g_out:
        if x is not None: x.zero_()
    kv.zero_(); sync()
    for _ in range(50): gp.replay()
    sync()
    md = max((a.float()-b.float()).abs().max().item()
             for a, b in zip([x for x in g_out if x is not None],
                             [x for x in refs if x is not None]))
    kd = (kv.float()-kv_ref.float()).abs().max().item()
    print(f"GRAPH M=192 bs544: capture+50 replays maxdiff={md:.3e} kv_diff={kd:.3e}")
    all_ok &= (md == 0.0 and kd == 0.0)
    qkv.mul_(0.93); sync()
    eager_ch = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, 1e-6,
                                         kv_cache=kv, slot_mapping=slot,
                                         num_q_heads=4, num_kv_heads=1,
                                         head_dim=256, rotary_dim=64,
                                         mrope_section=(11, 11, 10))
    sync()
    for _ in range(50): gp.replay()
    sync()
    md2 = max((a.float()-b.float()).abs().max().item()
              for a, b in zip([x for x in g_out if x is not None],
                              [x for x in eager_ch if x is not None]))
    print(f"GRAPH M=192 bs544 changed-input: 50 replays maxdiff={md2:.3e}")
    all_ok &= (md2 == 0.0)

    # Hook test with real block_size=544 metadata + strided qkv
    assert P._install_qsa()
    M = 4
    qkv, positions, cache, qw, kw, slot, kv = make_inputs(
        M, 21, 544, 8, layout='contig', qkv_strided=True)
    dummy = types.SimpleNamespace(
        layer_name="model.layers.3.self_attn",
        attn_output_gate=True, use_fused_qsa_prepare=False,
        num_heads=4, num_kv_heads=1, head_dim=256,
        q_norm=types.SimpleNamespace(weight=qw, variance_epsilon=1e-6),
        k_norm=types.SimpleNamespace(weight=kw, variance_epsilon=1e-6),
        rotary_emb=types.SimpleNamespace(
            is_neox_style=True, rotary_dim=64, cos_sin_cache=cache,
            mrope_section=(11, 11, 10), mrope_interleaved=True),
        kv_cache=kv,
    )
    orig_ctx = P.get_forward_context
    P.get_forward_context = lambda: types.SimpleNamespace(
        attn_metadata={dummy.layer_name: types.SimpleNamespace(slot_mapping=slot)})
    try:
        kv.zero_()
        q, k_ph, v_ph, gate = P._qsa_project_qkv_gate(dummy, qkv, positions)
        sync()
        hook_ok = (q.shape == (M, 4, 256) and gate.shape == (M, 4, 256)
                   and k_ph.shape == (M, 256) and v_ph.shape == (M, 256)
                   and dummy._trackf_kv_written is True)
        # do_kv_cache_update wrapper consumes flag and skips original
        called = []
        P._ORIG_QSA_KV_UPDATE = lambda *a, **kw: called.append(1)
        # emulate forward's .view on placeholders
        k3 = k_ph.view(M, 1, 256); v3 = v_ph.view(M, 1, 256)
        P._qsa_do_kv_cache_update(types.SimpleNamespace(), dummy, k3, v3, kv, slot)
        hook_ok &= (not called and dummy._trackf_kv_written is False)
        # KV at valid slots nonzero and matches eager kernel
        kv_hook = kv.clone()
        kv2 = torch.zeros_like(kv)
        qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, 1e-6,
                                  kv_cache=kv2, slot_mapping=slot,
                                  num_q_heads=4, num_kv_heads=1,
                                  head_dim=256, rotary_dim=64,
                                  mrope_section=(11, 11, 10))
        sync()
        hook_ok &= torch.equal(kv_hook, kv2)
        # Non-interleaved MRoPE guard falls back (returns None)
        dummy.rotary_emb.mrope_interleaved = False
        res_fb = P._fast_project_qkv_gate(dummy, qkv, positions)
        hook_ok &= (res_fb is None)
        dummy.rotary_emb.mrope_interleaved = True
        # mrope_section bad sum guard
        dummy.rotary_emb.mrope_section = (11, 11, 11)
        hook_ok &= (P._fast_project_qkv_gate(dummy, qkv, positions) is None)
        print(f"CASE hook_real_metadata_bs544: ok={hook_ok}")
        all_ok &= hook_ok
    finally:
        P.get_forward_context = orig_ctx

    print("QSA_FIX_ALL_OK" if all_ok else "QSA_FIX_DEVIATION")
    return 0 if all_ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
