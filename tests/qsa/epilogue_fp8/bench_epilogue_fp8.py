"""Benchmark QSA epilogue fused QSA epilogue BF16/FP8 vs unfused original prepare.

GPU2 only (MUSA_VISIBLE_DEVICES=2).  Uses actual vLLM/MUSA ops and FP8 QSA KV
stores (native reshape_and_cache_flash fp8 and Triton qsa8_reshape_and_cache)
inside repeated-inside-graph timing, matching HC/QSA's methodology.
"""
import argparse
import os
import sys

import torch
import torch_musa

torch.musa.set_device(0)
_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)
sys.path.insert(0, '/workspace/qwen4_moe_plugin')
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_k_8bit_kv')
import qsa_epilogue_fp8 as ep
import qsa_kv8bit as kv8
from vllm import _custom_ops as cops
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope
import qwen4_moe_plugin_impl.patch_ple_norm as pn
pn._install_fused_gemma_norm()

HQ, HK, D, RD = 4, 1, 256, 64
MROPE = (11, 11, 10)


def sync():
    torch.musa.synchronize()


def make_rope_cache(max_pos=4096, rotary_dim=RD, theta=1e7, dtype=torch.bfloat16):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    f = torch.einsum('i,j->ij', t, inv)
    return torch.cat((f.cos(), f.sin()), -1).to(dtype).musa()


class _ManualApply:
    def __call__(self, x, cos, sin):
        return ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True,
                                             enable_fp32_compute=False)


class DummyRotary:
    def __init__(self, cache):
        self.cos_sin_cache = cache
        self.rotary_dim = RD
        self.mrope_section = list(MROPE)
        self.mrope_interleaved = True
        self.is_neox_style = True
        self.dtype = cache.dtype
        self.apply_rotary_emb = _ManualApply()

    def _match_cos_sin_cache_dtype(self, t):
        return self.cos_sin_cache


def gpu_us(fn, reps=50):
    for _ in range(3):
        fn()
    sync()
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(gp):
            for _ in range(reps):
                fn()
    torch.musa.current_stream().wait_stream(s)
    sync()
    ts = []
    for _ in range(3):
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        gp.replay()
        e1.record()
        sync()
        ts.append(e0.elapsed_time(e1) * 1000.0 / reps)
    return min(ts)


def make_inputs(M, page=576, n_blocks=None, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    width = (2 * HQ + 2 * HK) * D
    qkv = torch.randn(M, width, generator=g).to(torch.bfloat16).musa()
    qw = (torch.randn(D, generator=g) * 0.05).to(torch.bfloat16).musa()
    kw = (torch.randn(D, generator=g) * 0.05).to(torch.bfloat16).musa()
    cache = make_rope_cache(4096)
    base = torch.randint(0, 3500, (1, M), generator=g, dtype=torch.int64)
    positions = base.repeat(3, 1).to(torch.int64).musa()
    if n_blocks is None:
        n_blocks = max(4, (M + page - 1) // page + 1)
    total = n_blocks * page
    slots = ((torch.arange(M, dtype=torch.int64) * 137 + 11) % total)
    slot = slots.to(torch.int64).musa()
    # realistic unified multi-layer page strides (FP8 QSA KV exact):
    #   uint8 FP8: 11 * page * (512 + 64) bytes/block
    #   bf16     : 11 * page * (512 + 32) bf16 elements/block
    stride_u8 = 11 * page * (2 * D + D // 4)
    stride_bf = 11 * page * (2 * D + D // 8)
    need_u8 = (n_blocks - 1) * stride_u8 + page * 2 * D
    need_bf = (n_blocks - 1) * stride_bf + page * 2 * D
    raw_u8 = torch.zeros(need_u8, dtype=torch.uint8, device='musa')
    kv_u8 = torch.as_strided(raw_u8, size=(n_blocks, HK, page, 2 * D),
                             stride=(stride_u8, 2 * D, 2 * D, 1))
    raw_bf = torch.zeros(need_bf, dtype=torch.bfloat16, device='musa')
    kv_bf = torch.as_strided(raw_bf, size=(n_blocks, HK, page, 2 * D),
                             stride=(stride_bf, 2 * D, 2 * D, 1))
    return qkv, positions, cache, qw, kw, slot, kv_u8, kv_bf, raw_u8, raw_bf


def bench_case(M, page=576, seed=0):
    eps = 1e-6
    qkv, positions, cache, qw, kw, slot, kv_u8, kv_bf, raw_u8, raw_bf = make_inputs(M, page, seed=seed)
    q_out = torch.empty((M, HQ, D), dtype=torch.bfloat16, device='musa')
    gate_out = torch.empty_like(q_out)
    rotary = DummyRotary(cache)
    q_size, kv_size = HQ * D, HK * D
    scale = torch.tensor(1.0, dtype=torch.float32, device='musa')
    kv_b, kv_v = kv_bf.transpose(1, 2).split(D, dim=-1)
    kc_u8, vc_u8 = kv_u8.transpose(1, 2).split(D, dim=-1)

    def split_gate():
        q_gate, k, v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
        qg = q_gate.view(M, HQ, -1)
        q, gate = torch.chunk(qg, 2, dim=-1)
        return q.reshape(M, -1), gate.reshape(M, -1), k, v

    q_s, gate_s, k_s, v_s = split_gate()

    def base_norm():
        a = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            q_s.view(M, HQ, D), qw, eps, True).view(M, -1)
        b = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            k_s.view(M, HK, D), kw, eps, True).view(M, -1)
        return a, b

    qn_s, kn_s = base_norm()

    def base_rope():
        a = apply_qsa_rope(rotary, positions, qn_s.view(M, HQ, D))
        b = apply_qsa_rope(rotary, positions, kn_s.view(M, HK, D))
        return a, b

    qr_s, kr_s = base_rope()
    k3 = kr_s.reshape(M, HK, D)
    v3 = v_s.reshape(M, HK, D)

    def base_kv_bf16():
        cops.reshape_and_cache_flash(k3, v3, kv_b, kv_v, slot, 'auto', scale, scale)

    def base_kv_native_fp8():
        cops.reshape_and_cache_flash(k3, v3, kc_u8, vc_u8, slot, 'fp8_e4m3', scale, scale)

    def base_kv_triton_fp8():
        kv8.qsa8_reshape_and_cache_unified(k3, v3, kv_u8, slot, k_scale=1.0, v_scale=1.0)

    def base_full_bf16():
        q, gate, k, v = split_gate()
        qn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            q.view(M, HQ, D), qw, eps, True).view(M, -1)
        kn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            k.view(M, HK, D), kw, eps, True).view(M, -1)
        q_r = apply_qsa_rope(rotary, positions, qn.view(M, HQ, D))
        k_r = apply_qsa_rope(rotary, positions, kn.view(M, HK, D))
        cops.reshape_and_cache_flash(k_r.reshape(M, HK, D), v.reshape(M, HK, D),
                                     kv_b, kv_v, slot, 'auto', scale, scale)
        return q_r, gate, k_r, v

    def base_full_fp8_native():
        q, gate, k, v = split_gate()
        qn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            q.view(M, HQ, D), qw, eps, True).view(M, -1)
        kn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            k.view(M, HK, D), kw, eps, True).view(M, -1)
        q_r = apply_qsa_rope(rotary, positions, qn.view(M, HQ, D))
        k_r = apply_qsa_rope(rotary, positions, kn.view(M, HK, D))
        cops.reshape_and_cache_flash(k_r.reshape(M, HK, D), v.reshape(M, HK, D),
                                     kc_u8, vc_u8, slot, 'fp8_e4m3', scale, scale)
        return q_r, gate, k_r, v

    def base_full_fp8_triton():
        q, gate, k, v = split_gate()
        qn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            q.view(M, HQ, D), qw, eps, True).view(M, -1)
        kn = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(
            k.view(M, HK, D), kw, eps, True).view(M, -1)
        q_r = apply_qsa_rope(rotary, positions, qn.view(M, HQ, D))
        k_r = apply_qsa_rope(rotary, positions, kn.view(M, HK, D))
        kv8.qsa8_reshape_and_cache_unified(
            k_r.reshape(M, HK, D), v.reshape(M, HK, D), kv_u8, slot,
            k_scale=1.0, v_scale=1.0)
        return q_r, gate, k_r, v

    def fused_bf16():
        ep.qsa_epilogue_into(
            qkv, positions, cache, qw, kw, eps, q_out, gate_out,
            k_out=None, v_out=None, kv_cache=kv_bf, slot_mapping=slot,
            num_q_heads=HQ, num_kv_heads=HK, head_dim=D, rotary_dim=RD,
            mrope_section=MROPE)

    def fused_fp8():
        ep.qsa_epilogue_into(
            qkv, positions, cache, qw, kw, eps, q_out, gate_out,
            k_out=None, v_out=None, kv_cache=kv_u8, slot_mapping=slot,
            k_scale=1.0, v_scale=1.0,
            num_q_heads=HQ, num_kv_heads=HK, head_dim=D, rotary_dim=RD,
            mrope_section=MROPE)

    fused_bf16(); fused_fp8(); base_full_bf16(); base_full_fp8_native(); base_full_fp8_triton()
    base_kv_bf16(); base_kv_native_fp8(); base_kv_triton_fp8()
    sync()

    comps = [
        ("split+gate_copies", split_gate, 100),
        ("qk_norm_fused x2", base_norm, 100),
        ("rope(apply_qsa_rope) x2", base_rope, 50),
        ("kv_write_bf16", base_kv_bf16, 100),
        ("kv_write_fp8_native", base_kv_native_fp8, 100),
        ("kv_write_fp8_triton", base_kv_triton_fp8, 50),
        ("baseline_prepare_bf16", base_full_bf16, 30),
        ("baseline_prepare_fp8_native", base_full_fp8_native, 30),
        ("baseline_prepare_fp8_triton", base_full_fp8_triton, 30),
        ("fused_epilogue_bf16", fused_bf16, 50),
        ("fused_epilogue_fp8", fused_fp8, 50),
    ]
    times = {}
    print(f"=== M={M} page={page} (repeated-inside-graph GPU us/layer) ===", flush=True)
    for name, fn, reps in comps:
        us = gpu_us(fn, reps)
        times[name] = us
        print(f"  {name:32s}: {us:7.2f} us/layer  x10={us*10/1000:.3f} ms", flush=True)
    for tag, base, fused in (
        ("bf16", "baseline_prepare_bf16", "fused_epilogue_bf16"),
        ("fp8_native", "baseline_prepare_fp8_native", "fused_epilogue_fp8"),
        ("fp8_triton", "baseline_prepare_fp8_triton", "fused_epilogue_fp8"),
    ):
        b, f = times[base], times[fused]
        print(f"  SAVING[{tag}]: {b - f:.2f} us/layer  x10={(b - f) * 10 / 1000:.3f} ms  "
              f"x11={(b - f) * 11 / 1000:.3f} ms", flush=True)
    # verify fused vs baseline outputs/kv match once
    q_f, g_f, k_f, v_f = base_full_bf16()
    sync()
    fused_bf16(); sync()
    dq = (q_out.float() - q_f.reshape(M, HQ, D).float()).abs().max().item()
    print(f"  check bf16 vs baseline: q_max_abs={dq:.3e} "
          f"gate_exact={torch.equal(gate_out, g_f.reshape(M, HQ, D))}", flush=True)
    # cleanup
    del qkv, positions, cache, qw, kw, slot, kv_u8, kv_bf, raw_u8, raw_bf
    del q_out, gate_out, k3, v3, q_s, gate_s, k_s, v_s, qn_s, kn_s, qr_s, kr_s
    torch.musa.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, nargs='+', default=[3, 4, 64, 192, 256])
    ap.add_argument('--pages', type=int, nargs='+', default=[576, 288])
    args = ap.parse_args()
    print(f"device={torch.musa.get_device_name(0)} count={torch.musa.device_count()} "
          f"MUSA_VISIBLE_DEVICES={os.environ.get('MUSA_VISIBLE_DEVICES')}", flush=True)
    for page in args.pages:
        for M in args.m:
            if page == 288 and M not in (64, 192):
                continue
            bench_case(M, page=page)
    print("BENCH_DONE", flush=True)


if __name__ == '__main__':
    main()
