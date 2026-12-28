"""Standalone GPU3 test of the integration guard/hook logic with dummies."""
import os, sys, types
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import hc_fused, qsa_epilogue
import patch_hc_qsa_fused as P

def sync(): torch.musa.synchronize()

def test_hc_hook():
    # install patches real class; dummy carries the same attributes
    assert P._install_hc()
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    M = 3
    g = torch.Generator().manual_seed(0)
    norm_w = (torch.randn(8192, generator=g) * 0.05).to(torch.bfloat16).musa()
    down_w = (torch.randn(272, 8192, generator=g) * 0.02).to(torch.bfloat16).musa()
    up_w = (torch.randn(8192, 256, generator=g) * 0.02).to(torch.bfloat16).musa()
    res = torch.randn(M, 8192, generator=g).to(torch.bfloat16).musa()
    blk = torch.randn(M, 2048, generator=g).to(torch.bfloat16).musa()
    inj = (torch.randn(M, 4, generator=g) * 0.5).to(torch.bfloat16).musa()
    dummy = types.SimpleNamespace(
        config=types.SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256,
                                     rms_norm_eps=1e-6),
        use_combine=True,
        hc_norm=types.SimpleNamespace(weight=norm_w),
        input_mix_weight_down_block_inject=types.SimpleNamespace(weight=down_w),
        input_mix_weight_up=types.SimpleNamespace(weight=up_w),
    )
    # fast mix
    h, b, i = P._hc_mix(dummy, res)
    sync()
    assert h is res and b.shape == (M, 2048) and i.shape == (M, 4)
    # fast combine_and_mix
    h2, b2, i2 = P._hc_combine_and_mix(dummy, res, blk, inj)
    sync()
    assert h2.shape == (M, 8192) and b2.shape == (M, 2048) and i2.shape == (M, 4)
    # compare against underlying fused site
    h3, xn, lora, i3, b3 = hc_fused.hc_fused_site(
        res, blk, inj, norm_w, down_w, up_w, mode_combine=True, use_combine=True)
    assert torch.equal(b2, b3) and torch.equal(i2, i3) and torch.equal(h2, h3)
    # M>8 must now be accepted (large-M path) up to 1024, and fallback only
    # for genuinely unsupported shapes.
    for MM in (64, 192, 256):
        r2 = torch.randn(MM, 8192, generator=g).to(torch.bfloat16).musa()
        b2 = torch.randn(MM, 2048, generator=g).to(torch.bfloat16).musa()
        i2 = (torch.randn(MM, 4, generator=g) * 0.5).to(torch.bfloat16).musa()
        assert P._hc_fast_ok(dummy, r2, b2, i2, True, True), MM
    big = torch.randn(1025, 8192, generator=g).to(torch.bfloat16).musa()
    assert not P._hc_fast_ok(dummy, big, blk[:1], inj[:1], True, True)
    bad = res[:, :4096].contiguous()
    assert not P._hc_fast_ok(dummy, bad, blk, inj, True, True)
    print("HC_HOOK_OK")

def test_qsa_hook():
    import qwen4_moe_plugin_impl.patch_ple_norm as pn
    pn._install_fused_gemma_norm()
    assert P._install_qsa()
    M = 3
    num_q_heads, num_kv_heads, head_dim, rotary_dim = 4, 1, 256, 64
    g = torch.Generator().manual_seed(0)
    qkv_full = torch.randn(M, (2*num_q_heads + 2*num_kv_heads)*head_dim + 640,
                           generator=g).to(torch.bfloat16).musa()
    # emulate fuse_indexer_projection split view: non-contiguous row stride
    qkv = qkv_full[:, :(2*num_q_heads + 2*num_kv_heads)*head_dim]
    assert qkv.stride(0) == (2*num_q_heads + 2*num_kv_heads)*head_dim + 640
    qw = (torch.randn(head_dim, generator=g) * 0.05).to(torch.bfloat16).musa()
    kw = (torch.randn(head_dim, generator=g) * 0.05).to(torch.bfloat16).musa()
    cache = torch.randn(128, 64, generator=g).to(torch.bfloat16).musa()
    base = torch.randint(0, 100, (1, M), generator=g, dtype=torch.int64)
    positions = torch.cat([base, base, base], 0).to(torch.int64).musa()
    slot = torch.tensor([5, 6, 7], dtype=torch.int64).musa()
    kv = torch.zeros(8, 1, 32, 512, dtype=torch.bfloat16, device='musa')
    dummy = types.SimpleNamespace(
        layer_name="model.layers.3.self_attn",
        attn_output_gate=True,
        use_fused_qsa_prepare=False,
        num_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        q_norm=types.SimpleNamespace(weight=qw, variance_epsilon=1e-6),
        k_norm=types.SimpleNamespace(weight=kw, variance_epsilon=1e-6),
        rotary_emb=types.SimpleNamespace(
            is_neox_style=True, rotary_dim=rotary_dim,
            cos_sin_cache=cache, mrope_section=(11, 11, 10),
            mrope_interleaved=True,
        ),
        kv_cache=kv,
    )
    orig_ctx = P.get_forward_context
    # metadata path: KV written in kernel, do_kv_cache_update skipped
    P.get_forward_context = lambda: types.SimpleNamespace(
        attn_metadata={dummy.layer_name: types.SimpleNamespace(slot_mapping=slot)})
    try:
        q, k_ph, v_ph, gate = P._qsa_project_qkv_gate(dummy, qkv, positions)
        sync()
        assert q.shape == (M, 4, 256) and gate.shape == (M, 4, 256)
        assert k_ph.shape == (M, 256) and v_ph.shape == (M, 256)
        assert dummy._trackf_kv_written is True
        # verify kv cache nonzero at slots
        assert kv[0, 0, 5].abs().sum() > 0 and kv[0, 0, 7].abs().sum() > 0
        # do_kv_cache_update wrapper consumes flag and skips original
        called = []
        P._ORIG_QSA_KV_UPDATE = lambda *a, **kw: called.append(1)
        P._qsa_do_kv_cache_update(types.SimpleNamespace(), dummy, k_ph, v_ph, kv, slot)
        assert not called and dummy._trackf_kv_written is False
        # metadata absent: returns k/v for original do_kv_cache_update
        P.get_forward_context = lambda: None
        P._ORIG_QSA_KV_UPDATE = lambda *a, **kw: called.append(1)
        q2, k2, v2, g2 = P._qsa_project_qkv_gate(dummy, qkv, positions)
        sync()
        assert q2.shape == (M, 4, 256) and k2.shape == (M, 256) and v2.shape == (M, 256)
        assert dummy._trackf_kv_written is False
        # verify match between metadata and no-metadata q/gate
        assert torch.equal(q, q2) and torch.equal(gate, g2)
        print("QSA_HOOK_OK")
    finally:
        P.get_forward_context = orig_ctx

if __name__ == '__main__':
    torch.musa.set_device(0)
    test_hc_hook()
    test_qsa_hook()
