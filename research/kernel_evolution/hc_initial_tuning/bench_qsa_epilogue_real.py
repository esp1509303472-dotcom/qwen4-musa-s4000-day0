"""Realistic MUSA baseline vs fused QSA epilogue benchmark (GPU3 only)."""
import os, sys, argparse
import torch
sys.path.insert(0, robot := '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import qsa_epilogue
import qwen4_moe_plugin_impl.patch_ple_norm as pn
pn._install_fused_gemma_norm()
import vllm._custom_ops as cops
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope

def sync(): torch.musa.synchronize()
def gemma_norm(x, w, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w.float())).to(torch.bfloat16)
class _ManualApply:
    def __call__(self, x, cos, sin):
        return ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True, enable_fp32_compute=False)
class DummyRotary:
    def __init__(self, cache, rotary_dim=64, mrope_section=(11,11,10)):
        self.cos_sin_cache = cache; self.rotary_dim = rotary_dim
        self.mrope_section = list(mrope_section)
        self.mrope_interleaved = True; self.is_neox_style = True
        self.dtype = cache.dtype; self.apply_rotary_emb = _ManualApply()
    def _match_cos_sin_cache_dtype(self, t): return self.cos_sin_cache

def make_rope_cache(max_pos, rotary_dim=64, theta=1e7, dtype=torch.bfloat16):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    f = torch.einsum('i,j->ij', t, inv)
    return torch.cat((f.cos(), f.sin()), -1).to(dtype).musa()

def gpu_us(fn, reps=50):
    for _ in range(3): fn()
    sync()
    s = torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
    gp = torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(gp):
            for _ in range(reps): fn()
    torch.musa.current_stream().wait_stream(s); sync()
    ts = []
    for _ in range(3):
        e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
        e0.record(); gp.replay(); e1.record(); sync()
        ts.append(e0.elapsed_time(e1) * 1000 / reps)
    return min(ts)

def make_inputs(M, seed=0, n_blocks=512, block_size=32, num_q_heads=4, num_kv_heads=1, head_dim=256):
    g = torch.Generator(device='cpu').manual_seed(seed)
    qkv = torch.randn(M, (2*num_q_heads + 2*num_kv_heads)*head_dim, generator=g).to(torch.bfloat16).musa()
    qw = (torch.randn(head_dim, generator=g)*0.05).to(torch.bfloat16).musa()
    kw = (torch.randn(head_dim, generator=g)*0.05).to(torch.bfloat16).musa()
    cache = make_rope_cache(4096)
    base = torch.randint(0, 3500, (1, M), generator=g, dtype=torch.int64)
    positions = torch.cat([base, base, base], 0).to(torch.int64).musa()
    slot = torch.randint(0, n_blocks*block_size, (M,), generator=g, dtype=torch.int64).to(torch.int64).musa()
    if M >= 8:
        slot[-1] = -1
    kv = torch.zeros(n_blocks, num_kv_heads, block_size, 2*head_dim, dtype=torch.bfloat16, device='musa')
    return qkv, positions, cache, qw, kw, slot, kv

def bench(M, iters_reps=30):
    eps = 1e-6
    qkv, positions, cache, qw, kw, slot, kv = make_inputs(M)
    q_out = torch.empty(M, 4, 256, dtype=torch.bfloat16, device='musa')
    gate_out = torch.empty(M, 4, 256, dtype=torch.bfloat16, device='musa')
    k_out = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    v_out = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    rotary = DummyRotary(cache)
    # baseline pieces
    def split_gate():
        q_gate, k, v = qkv.split([2*4*256, 256, 256], dim=-1)
        qg = q_gate.view(M, 4, -1)
        q, gate = torch.chunk(qg, 2, dim=-1)
        return q.reshape(M, -1), gate.reshape(M, -1), k, v
    q_s, gate_s, k_s, v_s = split_gate()
    qn_s = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(q_s.view(M, 4, 256), qw, eps, True).view(M, -1)
    kn_s = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(k_s.view(M, 1, 256), kw, eps, True).view(M, -1)
    qr_s = apply_qsa_rope(rotary, positions, qn_s.view(M, 4, 256))
    kr_s = apply_qsa_rope(rotary, positions, kn_s.view(M, 1, 256))
    kv_b, kv_v = kv.transpose(1, 2).split(256, dim=-1)
    scale = torch.tensor(1.0, dtype=torch.float32, device='musa')
    k3 = kr_s.reshape(M, 1, 256); v3 = v_s.reshape(M, 1, 256)
    def base_norm():
        a = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(q_s.view(M, 4, 256), qw, eps, True).view(M, -1)
        b = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(k_s.view(M, 1, 256), kw, eps, True).view(M, -1)
        return a, b
    def base_rope():
        a = apply_qsa_rope(rotary, positions, qn_s.view(M, 4, 256))
        b = apply_qsa_rope(rotary, positions, kn_s.view(M, 1, 256))
        return a, b
    def base_kv():
        cops.reshape_and_cache_flash(k3, v3, kv_b, kv_v, slot[:M], 'auto', scale, scale)
    def base_full():
        q, gate, k, v = split_gate()
        q_n = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(q.view(M, 4, 256), qw, eps, True).view(M, -1)
        k_n = torch.ops.vllm.qwen4_exp_musa_gemma_rms_norm(k.view(M, 1, 256), kw, eps, True).view(M, -1)
        q_r = apply_qsa_rope(rotary, positions, q_n.view(M, 4, 256))
        k_r = apply_qsa_rope(rotary, positions, k_n.view(M, 1, 256))
        cops.reshape_and_cache_flash(k_r.reshape(M, 1, 256), v.reshape(M, 1, 256),
                                     kv_b, kv_v, slot[:M], 'auto', scale, scale)
        return q_r, gate, k_r, v
    def fused_into():
        qsa_epilogue.qsa_epilogue_into(
            qkv, positions, cache, qw, kw, eps, q_out, gate_out,
            k_out=k_out, v_out=v_out, kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=(11, 11, 10))
    def fused_alloc():
        return qsa_epilogue.qsa_epilogue(
            qkv, positions, cache, qw, kw, eps, kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=(11, 11, 10))
    fused_into(); sync()
    print(f"=== M={M} (actual vLLM/MUSA ops; repeated-inside-graph GPU us/layer) ===")
    comps = [("split+gate_copies", split_gate, 100),
             ("qk_norm_fused_triton x2", base_norm, 100),
             ("rope(gather+triton_mrope) x2", base_rope, 50),
             ("kv_write(reshape_and_cache_flash)", base_kv, 100),
             ("baseline_full_prepare", base_full, max(5, iters_reps)),
             ("fused_epilogue_into", fused_into, 50),
             ("fused_epilogue_alloc", fused_alloc, 50)]
    times = {}
    for name, fn, reps in comps:
        us = gpu_us(fn, reps)
        times[name] = us
        print(f"{name}: {us:.2f} us/layer  x10={us*10/1000:.3f} ms  x11={us*11/1000:.3f} ms")
    b = times["baseline_full_prepare"]; f = times["fused_epilogue_alloc"]
    print(f"SAVING: {b - f:.2f} us/layer  x10={(b-f)*10/1000:.3f} ms  x11={(b-f)*11/1000:.3f} ms")
    # Graph test: alloc-inside-capture, 50 replays, changed input
    outs = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, eps, kv_cache=kv,
                                     slot_mapping=slot, num_q_heads=4, num_kv_heads=1,
                                     head_dim=256, rotary_dim=64, mrope_section=(11,11,10))
    sync(); refs = tuple(x.clone() for x in outs if x is not None); kv_ref = kv.clone()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        g_out = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, eps, kv_cache=kv,
                                          slot_mapping=slot, num_q_heads=4, num_kv_heads=1,
                                          head_dim=256, rotary_dim=64, mrope_section=(11,11,10))
    sync()
    for x in g_out:
        if x is not None: x.zero_()
    kv.zero_(); sync()
    for _ in range(50): g.replay()
    sync()
    cur = tuple(x for x in g_out if x is not None)
    md = max((a.float()-b.float()).abs().max().item() for a, b in zip(cur, refs))
    kd = (kv.float()-kv_ref.float()).abs().max().item()
    print(f"GRAPH M={M}: capture + 50 replays ok maxdiff={md:.3e} kv_diff={kd:.3e}")
    qkv.mul_(0.93); sync()
    eager_ch = qsa_epilogue.qsa_epilogue(qkv, positions, cache, qw, kw, eps, kv_cache=kv,
                                         slot_mapping=slot, num_q_heads=4, num_kv_heads=1,
                                         head_dim=256, rotary_dim=64, mrope_section=(11,11,10))
    sync()
    for _ in range(50): g.replay()
    sync()
    cur = tuple(x for x in g_out if x is not None); refs_ch = tuple(x for x in eager_ch if x is not None)
    md2 = max((a.float()-b.float()).abs().max().item() for a, b in zip(cur, refs_ch))
    print(f"GRAPH M={M}: 50 replays changed-input maxdiff={md2:.3e}")
    qkv.div_(0.93); sync()

if __name__ == '__main__':
    torch.musa.set_device(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, nargs='+', default=[3, 4, 64, 192])
    args = ap.parse_args()
    for M in args.m:
        bench(M)
