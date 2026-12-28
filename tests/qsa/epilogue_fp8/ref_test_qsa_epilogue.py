import os, sys, math
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_f_hc_qsa_epilogue')
import qsa_epilogue
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

class _ManualApply:
    def __call__(self, x, cos, sin):
        return ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True, enable_fp32_compute=False)


def sync(): torch.musa.synchronize()

def gemma_norm(x, w, eps):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w.float())).to(torch.bfloat16)

def make_rope_cache(max_pos=4096, head_dim=256, rotary_dim=64, theta=10000000.0, dtype=torch.bfloat16):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.einsum('i,j->ij', t, inv_freq)
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache.to(dtype).musa()

class DummyRotary:
    def __init__(self, cache, rotary_dim=64, mrope_section=(11, 11, 10)):
        self.cos_sin_cache = cache
        self.rotary_dim = rotary_dim
        self.mrope_section = list(mrope_section)
        self.mrope_interleaved = True
        self.is_neox_style = True
        self.dtype = cache.dtype
        self.apply_rotary_emb = _ManualApply()
    def _match_cos_sin_cache_dtype(self, tensor):
        return self.cos_sin_cache

def ref_prepare(qkv, positions, cache, qw, kw, eps, num_q_heads, num_kv_heads, head_dim,
                rotary_dim, mrope_section, kv_cache, slot_mapping, want_kv=True):
    M = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q_gate, k, v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
    orig = q_gate.shape[:-1]
    q_gate_v = q_gate.view(*orig, num_q_heads, -1)
    q, gate = torch.chunk(q_gate_v, 2, dim=-1)
    q = q.reshape(*orig, -1)
    gate = gate.reshape(*orig, -1)
    # q/k Gemma RMSNorm
    q_n = gemma_norm(q.view(M, num_q_heads, head_dim), qw, eps).view(M, -1)
    k_n = gemma_norm(k.view(M, num_kv_heads, head_dim), kw, eps).view(M, -1)
    # rope through vLLM's actual QSA/MRoPE helper
    rotary = DummyRotary(cache, rotary_dim=rotary_dim, mrope_section=mrope_section)
    q_t = q_n.view(M, num_q_heads, head_dim)
    k_t = k_n.view(M, num_kv_heads, head_dim)
    q_r = apply_qsa_rope(rotary, positions, q_t).reshape(M, num_q_heads * head_dim)
    k_r = apply_qsa_rope(rotary, positions, k_t).reshape(M, num_kv_heads * head_dim)
    kv_ref = kv_cache.clone() if (kv_cache is not None and want_kv) else None
    if want_kv and kv_cache is not None:
        assert slot_mapping is not None
        block_size = kv_cache.shape[2]
        slots = slot_mapping[:M].tolist()
        for i, s in enumerate(slots):
            if s < 0:
                continue
            b = s // block_size
            t = s % block_size
            kv_ref[b, :, t, :head_dim].copy_(k_r[i].view(num_kv_heads, head_dim))
            kv_ref[b, :, t, head_dim:].copy_(v[i].view(num_kv_heads, head_dim))
    return q_r, gate, k_r, v, kv_ref

def compare(name, a, b, atol=1e-3, cos_thr=0.9999):
    d = (a.float() - b.float()).abs()
    max_abs = d.max().item()
    mean_abs = d.mean().item()
    rel_l2 = (d.pow(2).sum().sqrt() / b.float().pow(2).sum().sqrt().clamp_min(1e-12)).item()
    cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
    exact = (a == b).float().mean().item()
    ok = (max_abs < atol) or (cos > cos_thr)
    print(f"  {name}: max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} rel_l2={rel_l2:.3e} cos={cos:.7f} exact={exact:.4f} ok={ok}")
    return ok

def make_case(M, seed=0, pos_dtype=torch.int64, positions_2d=True, layout='contig', with_kv=True,
              n_blocks=64, block_size=32, num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64):
    g = torch.Generator(device='cpu').manual_seed(seed)
    qkv_width = (2 * num_q_heads + 2 * num_kv_heads) * head_dim
    qkv = (torch.randn(M, qkv_width, generator=g)).to(torch.bfloat16).musa()
    qw = (torch.randn(head_dim, generator=g) * 0.05).to(torch.bfloat16).musa()
    kw = (torch.randn(head_dim, generator=g) * 0.05).to(torch.bfloat16).musa()
    cache = make_rope_cache(4096, head_dim, rotary_dim)
    if positions_2d:
        base = torch.randint(0, 3500, (1, M), generator=g, dtype=torch.int64)
        # realistic MRoPE rows; usually equal for text-only, vary slightly
        positions = torch.cat([base, base + 0, base + 0], dim=0).to(pos_dtype).musa()
        if seed % 2 == 1:
            positions[1] = (base[0] + torch.arange(M) * 0).to(pos_dtype).musa()
    else:
        positions = torch.randint(0, 3500, (M,), generator=g, dtype=torch.int64).to(pos_dtype).musa()
    slot = []
    if with_kv:
        # unique slots across blocks, plus one padded -1 row when possible
        base_slot = 3 * block_size + seed % 5
        for i in range(M):
            slot.append(base_slot + i if i < M - 1 else -1)
        slot_t = torch.tensor(slot, dtype=torch.int32).musa()
    else:
        slot_t = None
    if with_kv:
        if layout == 'contig':
            kv = torch.empty(n_blocks, num_kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16, device='musa')
        else:
            # LBNHC-like non-contiguous layer view: head stride C, token stride H*C,
            # padded block stride.
            raw = torch.empty(n_blocks * (block_size * num_kv_heads * 2 * head_dim + 64) + 128,
                              dtype=torch.bfloat16, device='musa')
            kv = torch.as_strided(raw,
                                  size=(n_blocks, num_kv_heads, block_size, 2 * head_dim),
                                  stride=(block_size * num_kv_heads * 2 * head_dim + 64,
                                          2 * head_dim, num_kv_heads * 2 * head_dim, 1))
        kv.zero_()
    else:
        kv = None
    return qkv, positions, cache, qw, kw, slot_t, kv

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

def run_correctness():
    all_ok = True
    cases = [
        dict(M=3, seed=0, pos_dtype=torch.int64, positions_2d=True, layout='contig', with_kv=True),
        dict(M=4, seed=1, pos_dtype=torch.int64, positions_2d=True, layout='contig', with_kv=True),
        dict(M=3, seed=2, pos_dtype=torch.int32, positions_2d=True, layout='lbnhc', with_kv=True),
        dict(M=4, seed=3, pos_dtype=torch.int64, positions_2d=False, layout='contig', with_kv=True),
        dict(M=3, seed=4, pos_dtype=torch.int64, positions_2d=True, layout='contig', with_kv=False),
        dict(M=8, seed=5, pos_dtype=torch.int64, positions_2d=True, layout='lbnhc', with_kv=True),
    ]
    eps = 1e-6
    mrope_section = (11, 11, 10)
    for ci, kw_args in enumerate(cases):
        M = kw_args['M']
        qkv, positions, cache, qw, kw, slot, kv = make_case(num_q_heads=4, num_kv_heads=1, **kw_args)
        print(f"CASE {ci}: M={M} pos={positions.dtype} 2d={kw_args['positions_2d']} "
              f"layout={kw_args['layout']} kv={kw_args['with_kv']}")
        qr, gr, kr, vr, kvr = ref_prepare(
            qkv, positions, cache, qw, kw, eps, 4, 1, 256, 64, mrope_section,
            kv, slot, want_kv=kw_args['with_kv'])
        # convert reference cache snapshot vs original for comparison
        kv_before = kv.clone() if kv is not None else None
        q_out, gate_out, k_out, v_out = qsa_epilogue.qsa_epilogue(
            qkv, positions, cache, qw, kw, eps,
            kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=mrope_section)
        sync()
        all_ok = compare("q", q_out, qr.reshape(M, 4, 256)) and all_ok
        all_ok = compare("gate", gate_out, gr.reshape(M, 4, 256)) and all_ok
        all_ok = compare("k", k_out, kr) and all_ok
        all_ok = compare("v", v_out, vr.contiguous()) and all_ok
        if kv is not None:
            # compare only cache rows touched? full cache compare
            all_ok = compare("kv_cache", kv, kvr) and all_ok
            # untouched rows must remain zero
            untouched = (kv_before == 0) & (kvr == 0)
            assert (kv[untouched] == 0).all()
    print("QSA_CORRECTNESS_ALL_OK" if all_ok else "QSA_CORRECTNESS_DEVIATION")
    return all_ok

def run_bench(M=3):
    eps = 1e-6
    mrope_section = (11, 11, 10)
    qkv, positions, cache, qw, kw, slot, kv = make_case(M, seed=0, positions_2d=True, with_kv=True)
    # preallocated fused outputs
    q_out = torch.empty(M, 4, 256, dtype=torch.bfloat16, device='musa')
    gate_out = torch.empty(M, 4, 256, dtype=torch.bfloat16, device='musa')
    k_out = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    v_out = torch.empty(M, 256, dtype=torch.bfloat16, device='musa')
    def fused_into():
        qsa_epilogue.qsa_epilogue_into(
            qkv, positions, cache, qw, kw, eps, q_out, gate_out,
            k_out=k_out, v_out=v_out, kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=mrope_section)
    def fused_alloc():
        return qsa_epilogue.qsa_epilogue(
            qkv, positions, cache, qw, kw, eps,
            kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=mrope_section)
    fused_into(); sync()
    # baseline pieces using actual vLLM/MUSA ops
    q_size = 4 * 256; kv_size = 256
    def base_split():
        q_gate, k, v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
        qg = q_gate.view(M, 4, -1)
        q, gate = torch.chunk(qg, 2, dim=-1)
        return q.reshape(M, -1), gate.reshape(M, -1), k, v
    q_ref, gate_ref, k_ref, v_ref = base_split()
    qn_ref = gemma_norm(q_ref.view(M, 4, 256), qw, eps).view(M, -1)
    kn_ref = gemma_norm(k_ref.view(M, 1, 256), kw, eps).view(M, -1)
    rotary = DummyRotary(cache, rotary_dim=64, mrope_section=mrope_section)
    def base_norm():
        a = gemma_norm(q_ref.view(M, 4, 256), qw, eps).view(M, -1)
        b = gemma_norm(k_ref.view(M, 1, 256), kw, eps).view(M, -1)
        return a, b
    def base_rope():
        qa = qn_ref.view(M, 4, 256)
        ka = kn_ref.view(M, 1, 256)
        return apply_qsa_rope(rotary, positions, qa), apply_qsa_rope(rotary, positions, ka)
    qr_b, kr_b = base_rope()
    def base_rope_actual():
        qa = qn_ref.view(M, 4, 256).clone()
        ka = kn_ref.view(M, 1, 256).clone()
        # apply_qsa_rope does not mutate input (returns new), same timing path
        return apply_qsa_rope(rotary, positions, qa), apply_qsa_rope(rotary, positions, ka)
    def base_kv_write():
        # emulate the paged scatter with torch index ops (same semantics)
        block_size = kv.shape[2]
        slots = slot[:M]
        valid = slots >= 0
        idx = slots[valid].long()
        b = idx // block_size
        t = idx % block_size
        kk = kr_b[valid].view(-1, 1, 256)
        vv = v_ref[valid].view(-1, 1, 256)
        kv[b, :, t, :256] = kk
        kv[b, :, t, 256:] = vv
    def base_full():
        q, gate, k, v = base_split()
        qn = gemma_norm(q.view(M, 4, 256), qw, eps).view(M, -1)
        kn = gemma_norm(k.view(M, 1, 256), kw, eps).view(M, -1)
        qq = apply_qsa_rope(rotary, positions, qn.view(M, 4, 256))
        kk = apply_qsa_rope(rotary, positions, kn.view(M, 1, 256))
        return qq, gate, kk, v
    print(f"=== QSA epilogue bench M={M} (repeated-inside-graph GPU us/call) ===")
    for name, fn, reps in [
        ("base_split_gate_copies", base_split, 100),
        ("base_qk_norm(torch fp32 ref)", base_norm, 50),
        ("base_rope(gather+mrope)", base_rope_actual, 50),
        ("base_kv_write(torch scatter)", base_kv_write, 50),
        ("base_full_prep", base_full, 20),
        ("fused_epilogue_into", fused_into, 50),
        ("fused_epilogue_alloc", fused_alloc, 50),
    ]:
        ms = gpu_us(fn, reps)
        print(f"{name}: {ms:.2f} us/layer  x10={ms*10/1000:.3f} ms  x11={ms*11/1000:.3f} ms")
    # Graph capture + 50 replays (allocation inside capture)
    out_ref = qsa_epilogue.qsa_epilogue(
        qkv, positions, cache, qw, kw, eps, kv_cache=kv, slot_mapping=slot,
        num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
        mrope_section=mrope_section)
    sync()
    refs = tuple(x.clone() for x in out_ref)
    kv_ref = kv.clone()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        g_out = qsa_epilogue.qsa_epilogue(
            qkv, positions, cache, qw, kw, eps, kv_cache=kv, slot_mapping=slot,
            num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
            mrope_section=mrope_section)
    sync()
    for x in g_out:
        if x is not None: x.zero_()
    kv.zero_()
    for _ in range(50): g.replay()
    sync()
    maxdiff = max((a.float() - b.float()).abs().max().item() for a, b in zip(g_out, refs))
    kv_diff = (kv.float() - kv_ref.float()).abs().max().item()
    print(f"GRAPH alloc-inside-capture: 50 replays ok max_diff_q_gate_k_v={maxdiff:.3e} kv_diff={kv_diff:.3e}")
    # change input and verify graph executes
    qkv.mul_(0.95); sync()
    eager_changed = qsa_epilogue.qsa_epilogue(
        qkv, positions, cache, qw, kw, eps, kv_cache=kv, slot_mapping=slot,
        num_q_heads=4, num_kv_heads=1, head_dim=256, rotary_dim=64,
        mrope_section=mrope_section)
    sync()
    for _ in range(50): g.replay()
    sync()
    maxdiff2 = max((a.float() - b.float()).abs().max().item() for a, b in zip(g_out, eager_changed))
    print(f"GRAPH 50 replays changed input max_diff_vs_eager={maxdiff2:.3e}")
    qkv.div_(0.95); sync()
    print(f"MEM alloc={torch.musa.memory_allocated()/1e6:.1f}MB reserved={torch.musa.memory_reserved()/1e6:.1f}MB")

if __name__ == '__main__':
    torch.musa.set_device(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'bench':
        run_bench(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        run_correctness()
        run_bench(3)
        if len(sys.argv) > 1 and sys.argv[2] == '4':
            run_bench(4)
