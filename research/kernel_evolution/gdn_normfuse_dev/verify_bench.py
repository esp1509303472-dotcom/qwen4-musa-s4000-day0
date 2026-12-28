"""Verify + benchmark Wave6 native MUSA RMSNormGated kernel for Qwen4 GDN.

Modes: verify (shapes/accuracy), graph (capture + 50 replays), bench
(Triton ref vs native RMSNormGated + current fused GDN kernel cost),
all (default).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import types

import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
try:
    torch.set_num_threads(1)
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK_C = "/workspace/qwen4_moe_plugin/track_c_fast_gdn"
for p in (HERE, TRACK_C):
    if p not in sys.path:
        sys.path.insert(0, p)

import gdn_normfuse
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

HD = 128
HV = 8          # TP4 local value heads in Qwen4 GDN
NORM_EPS = 1e-6
ACT = "sigmoid"


def stats(a, b, name):
    af = a.float(); bf = b.float()
    diff = (af - bf).abs()
    denom = (af.norm() * bf.norm()).item()
    cos = (af * bf).sum().item() / denom if denom > 0 else 1.0
    exact = (a == b).float().mean().item() if a.dtype == b.dtype else 0.0
    # bf16 ULP count based on exponent of b
    a_bits = a.view(torch.uint16).to(torch.int32)
    b_bits = b.view(torch.uint16).to(torch.int32)
    ulp = (a_bits - b_bits).abs()
    res = dict(name=name, max_abs=diff.max().item(), mean_abs=diff.mean().item(),
               rmse=diff.pow(2).mean().sqrt().item(), cosine=cos,
               exact_frac=exact, max_ulp=int(ulp.max().item()),
               max_abs_ulp_at_max=float(diff.max().item()))
    print(f"[{name}] max_abs={res['max_abs']:.6g} mean_abs={res['mean_abs']:.6g} "
          f"rmse={res['rmse']:.6g} cos={res['cosine']:.8f} exact={res['exact_frac']:.6f} "
          f"max_ulp={res['max_ulp']}")
    return res


def make_tensor(M, seed=0, strided_z=True, device="musa"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(M, HV, HD, generator=g) * 1.3 + 0.1).to(torch.bfloat16).to(device)
    if strided_z:
        # z laid out as [M, 2*HV*HD] slice [:, HV*HD:] reshaped -> non-contiguous token stride
        zstore = (torch.randn(M, 2 * HV * HD, generator=g) * 1.1 - 0.05).to(torch.bfloat16).to(device)
        z = zstore[:, HV * HD:].view(M, HV, HD)
    else:
        z = (torch.randn(M, HV, HD, generator=g) * 1.1 - 0.05).to(torch.bfloat16).to(device)
    w = (torch.randn(HD, generator=g) * 0.15 + 1.0).to(torch.bfloat16).to(device)
    return x, z, w


def ref_triton(x, z, w, activation=ACT):
    return rmsnorm_fn(x, w, None, z=z, eps=NORM_EPS, group_size=None,
                      norm_before_gate=True, activation=activation)


def ref_torch(x, z, w, activation=ACT, norm_before_gate=True):
    xf = x.float(); zf = z.float(); wf = w.float()
    act = torch.sigmoid(zf) if activation == "sigmoid" else torch.nn.functional.silu(zf)
    if not norm_before_gate:
        xf = xf * act
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = (xf * torch.rsqrt(var + NORM_EPS)) * wf
    if norm_before_gate:
        out = out * act
    return out.to(x.dtype)


def verify_shapes():
    print("=== accuracy vs Triton reference (Qwen4 HD=128, HV=8, sigmoid, eps=1e-6) ===")
    results = []
    for M in (3, 64, 192, 256):
        x, z, w = make_tensor(M, seed=M + 7, strided_z=True)
        ref = ref_triton(x, z, w)
        out = gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation=ACT)
        torch.musa.synchronize()
        results.append(stats(out, ref, f"M={M} strided_z bf16w"))
        ref2 = ref_torch(x, z, w)
        results.append(stats(out, ref2, f"M={M} vs torch fp32"))
        out_c = gdn_normfuse.rmsnorm_gated_bf16(x, z.contiguous(), w, eps=NORM_EPS, activation=ACT)
        torch.musa.synchronize()
        results.append(stats(out_c, ref, f"M={M} contig_z"))
    print("=== B up to 64, q_len 1..4 ===")
    for B in (1, 8, 64):
        for q in (1, 2, 3, 4):
            M = B * q
            x, z, w = make_tensor(M, seed=1000 + M, strided_z=True)
            ref = ref_triton(x, z, w)
            out = gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation=ACT)
            torch.musa.synchronize()
            results.append(stats(out, ref, f"B={B} q={q} M={M}"))
    print("=== extra: silu, fp32 weight, optional bias, norm_before_gate=False (vs torch) ===")
    x, z, w = make_tensor(192, seed=77, strided_z=True)
    wf = w.float(); bias = (torch.randn(HD, device="musa") * 0.1).to(torch.bfloat16)
    for desc, out, ref in [
        ("silu bf16w", gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation="silu"),
         ref_torch(x, z, w, activation="silu")),
        ("sigmoid fp32w", gdn_normfuse.rmsnorm_gated_bf16(x, z, wf, eps=NORM_EPS, activation="sigmoid"),
         ref_torch(x, z, wf, activation="sigmoid")),
    ]:
        torch.musa.synchronize(); results.append(stats(out, ref, desc))
    # bias semantics: out = norm(x)*w + bias, gated after bias (our kernel adds bias then gate)
    xf = x.float(); zf = z.float(); wf2 = w.float(); bf = bias.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    ref_b = (((xf * torch.rsqrt(var + NORM_EPS)) * wf2) + bf) * torch.sigmoid(zf)
    out_b = gdn_normfuse.rmsnorm_gated_bf16(x, z, w, bias=bias, eps=NORM_EPS, activation="sigmoid")
    torch.musa.synchronize(); results.append(stats(out_b, ref_b.to(x.dtype), "bias bf16"))
    out_nbg = gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation="sigmoid",
                                              norm_before_gate=False)
    torch.musa.synchronize()
    results.append(stats(out_nbg, ref_torch(x, z, w, norm_before_gate=False), "norm_before_gate=False"))
    ok = all(r["cosine"] > 0.99999 and r["max_abs"] < 0.1 for r in results)
    print(f"accuracy overall cos>0.99999: {ok}; worst exact={min(r['exact_frac'] for r in results):.6f}, "
          f"worst cos={min(r['cosine'] for r in results):.8f}")
    return results


def graph_test(M=192, replays=50):
    print(f"=== graph capture + {replays} replays (M={M}, prealloc and alloc-capture) ===")
    x, z, w = make_tensor(M, seed=3, strided_z=True)
    xg = x.clone(); zg = z.clone()
    out_g = torch.empty_like(xg)
    out_e = torch.empty_like(xg)
    # warmup
    for _ in range(3):
        gdn_normfuse.rmsnorm_gated_bf16(xg, zg, w, eps=NORM_EPS, activation=ACT, out=out_g)
    torch.musa.synchronize()
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        with torch.musa.graph(g):
            gdn_normfuse.rmsnorm_gated_bf16(xg, zg, w, eps=NORM_EPS, activation=ACT, out=out_g)
    torch.musa.synchronize()
    max_abs = 0.0; exact_all = True; diff_cnt = 0
    for it in range(replays):
        if it % 2 == 0:
            xnew, znew, _ = make_tensor(M, seed=500 + it, strided_z=True)
            xg.copy_(xnew); zg.copy_(znew)
        g.replay()
        gdn_normfuse.rmsnorm_gated_bf16(xg, zg, w, eps=NORM_EPS, activation=ACT, out=out_e)
        torch.musa.synchronize()
        if not torch.equal(out_g, out_e):
            exact_all = False
            diff_cnt += int((out_g != out_e).sum().item())
            max_abs = max(max_abs, (out_g.float() - out_e.float()).abs().max().item())
    print(f"graph replay50 prealloc: equal={exact_all} diff_elems={diff_cnt} max_abs={max_abs}")

    # alloc-inside-capture path (drop-in _output_projection does torch.empty_like)
    boxes = []
    g2 = torch.musa.MUSAGraph()
    stream2 = torch.musa.Stream(); stream2.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream2):
        with torch.musa.graph(g2):
            boxes.append(gdn_normfuse.rmsnorm_gated_bf16(xg, zg, w, eps=NORM_EPS, activation=ACT))
    torch.musa.synchronize()
    out_g2 = boxes[0]
    exact2 = True; diff2 = 0; max_abs2 = 0.0
    for it in range(replays):
        g2.replay()
        gdn_normfuse.rmsnorm_gated_bf16(xg, zg, w, eps=NORM_EPS, activation=ACT, out=out_e)
        torch.musa.synchronize()
        if not torch.equal(out_g2, out_e):
            exact2 = False; diff2 += int((out_g2 != out_e).sum().item())
            max_abs2 = max(max_abs2, (out_g2.float() - out_e.float()).abs().max().item())
    print(f"graph replay50 alloc-capture: equal={exact2} diff_elems={diff2} max_abs={max_abs2}")
    return exact_all, exact2


def time_fn(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
    for rep in range(3):
        s.record()
        for _ in range(iters):
            fn()
        e.record(); e.synchronize()
    ms = s.elapsed_time(e) / iters
    return ms


def bench_norm_shapes():
    print("=== norm timing per layer and 30 layers: Triton RMSNormGated vs native ===")
    rows = []
    for label, M in (("M=3 (B1 q3)", 3), ("M=64 (B64 q1)", 64),
                     ("M=192 (B64 q3)", 192), ("M=256 (B64 q4)", 256)):
        x, z, w = make_tensor(M, seed=11, strided_z=True)
        out = torch.empty_like(x)
        tr = lambda: rmsnorm_fn(x, w, None, z=z, eps=NORM_EPS, group_size=None,
                                norm_before_gate=True, activation=ACT)
        nat_alloc = lambda: gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation=ACT)
        nat_pre = lambda: gdn_normfuse.rmsnorm_gated_bf16(x, z, w, eps=NORM_EPS, activation=ACT, out=out)
        t_tr = time_fn(tr)
        t_na = time_fn(nat_alloc)
        t_np = time_fn(nat_pre)
        rows.append((label, t_tr, t_na, t_np))
        print(f"{label:16s}: triton={t_tr*1000:7.2f} us/L x30={t_tr*30:6.3f} ms | "
              f"native(alloc)={t_na*1000:7.2f} us/L x30={t_na*30:6.3f} ms | "
              f"native(prealloc)={t_np*1000:7.2f} us/L x30={t_np*30:6.3f} ms | "
              f"saving30(alloc)={(t_tr-t_na)*30:6.3f} ms")
    return rows


def bench_track_c():
    """Benchmark current fused GDN full fused kernel (includes RMSNormGated)."""
    print("=== current fused GDN full fused kernel (includes RMSNormGated epilogue) ===")
    try:
        import fast_gdn
    except Exception as ex:
        print(f"cannot import fused GDN fast_gdn: {ex}")
        return {}
    res = {}
    for B, q in ((64, 3), (64, 4)):
        tokens = B * q
        qmax = q
        state_len = q + 2
        num_blocks = B * qmax + 1
        torch.manual_seed(0)
        conv_state = (torch.randn(num_blocks, state_len, 2048, device="musa") * 0.1).to(torch.bfloat16)
        ssm_state = (torch.randn(num_blocks, HV, HD, HD, device="musa") * 0.1).to(torch.bfloat16)
        mixed_qkv = (torch.randn(tokens, 2048, device="musa") * 0.5).to(torch.bfloat16)
        ba = (torch.randn(tokens, 2 * HV, device="musa") * 0.5).to(torch.bfloat16)
        a_view = ba[:, HV:]; b_view = ba[:, :HV]
        zstore = (torch.randn(tokens, 2048 + HV * HD, device="musa") * 0.5).to(torch.bfloat16)
        z_view = zstore[:, 2048:].view(tokens, HV, HD)
        state_indices = torch.zeros((B, qmax), dtype=torch.int32, device="musa")
        for b in range(B):
            for t in range(qmax):
                state_indices[b, t] = 1 + b * qmax + t
        cu_seqlens = torch.tensor([b * q for b in range(B + 1)], dtype=torch.int32, device="musa")
        num_accepted = torch.tensor([1 + (b % qmax) for b in range(B)], dtype=torch.int32, device="musa")
        conv_w = (torch.randn(2048, 4, device="musa") * 0.1).to(torch.bfloat16)
        A_log = torch.randn(HV, device="musa", dtype=torch.float32) * 0.1
        dt_bias = torch.randn(HV, device="musa").to(torch.bfloat16) * 0.1
        norm_w = (torch.randn(HD, device="musa") * 0.15 + 1.0).to(torch.bfloat16)
        out = torch.empty(tokens, HV, HD, dtype=torch.bfloat16, device="musa")
        fn = lambda: fast_gdn.fused_gdn_decode_mtp(
            mixed_qkv, a_view, b_view, A_log, dt_bias, state_indices, cu_seqlens,
            num_accepted, ssm_state, z_view, norm_w, conv_state, conv_w,
            out=out, scale=HD ** -0.5, norm_eps=NORM_EPS, output_gate_activation=ACT)
        t = time_fn(fn, iters=100, warmup=10)
        res[(B, q)] = t
        print(f"fused GDN B={B} q={q}: {t*1000:8.2f} us/L -> x30={t*30:6.3f} ms (bf16 state)")
    return res


def test_integration_patch():
    print("=== integration patch guard sanity (fake layer _output_projection) ===")
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    orig = QwenGatedDeltaNetAttention._output_projection
    gdn_normfuse.install(force=True)
    patched = QwenGatedDeltaNetAttention._output_projection
    print("patched:", patched is not orig, "flag:", getattr(patched, "_wave6_normfuse", False))
    M = 192
    x, z, w = make_tensor(M, seed=9, strided_z=True)
    class TritonNorm:
        def __init__(self, weight):
            self.weight = weight; self.bias = None; self.eps = NORM_EPS
            self.group_size = None; self.norm_before_gate = True; self.activation = ACT
        def __call__(self, xx, zz):
            return rmsnorm_fn(xx, self.weight, None, z=zz, eps=self.eps,
                              group_size=self.group_size,
                              norm_before_gate=self.norm_before_gate,
                              activation=self.activation)
    norm = TritonNorm(w)
    ref = rmsnorm_fn(x, w, None, z=z, eps=NORM_EPS, group_size=None,
                     norm_before_gate=True, activation=ACT)
    ref_flat = ref.flatten(-2)
    class IdOut:
        def __call__(self, t):
            return t, None
    fake = types.SimpleNamespace(norm=norm, layer_norm_epsilon=NORM_EPS, out_proj=IdOut())
    # original path: Triton norm + identity out_proj flatten
    orig_out = orig(fake, x, z)
    # patched path: native norm + identity out_proj flatten
    out = patched(fake, x, z)
    torch.musa.synchronize()
    stats(out, orig_out, "patched _output_projection vs original")
    stats(out, ref_flat, "patched vs triton norm")
    # eligible guard negative cases
    bad = x.float()
    print("eligible bad dtype:", gdn_normfuse.eligible(bad, z, w, eps=NORM_EPS, activation=ACT),
          "bad group:", gdn_normfuse.eligible(x, z, w, eps=NORM_EPS, group_size=64, activation=ACT),
          "bad act:", gdn_normfuse.eligible(x, z, w, eps=NORM_EPS, activation="relu"))
    gdn_normfuse.uninstall()
    print("uninstalled restores original:", QwenGatedDeltaNetAttention._output_projection is orig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["verify", "graph", "bench", "integration", "all"])
    args = ap.parse_args()
    if args.mode in ("verify", "all"):
        verify_shapes()
    if args.mode in ("graph", "all"):
        graph_test(192, 50)
    if args.mode in ("bench", "all"):
        bench_norm_shapes()
        bench_track_c()
    if args.mode in ("integration", "all"):
        test_integration_patch()


if __name__ == "__main__":
    main()
