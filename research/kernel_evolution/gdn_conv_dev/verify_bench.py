import argparse, math, os, sys, time
import torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_conv1d

BASE = "/workspace/models/Qwen4-35B-A3B/"
SHARD_CONV = "model-00031-of-00033.safetensors"
DIM = 2048
W = 4
HK, HV, HD = 4, 8, 128

_conv_w = None
def load_conv_w(device="musa"):
    global _conv_w
    if _conv_w is not None:
        return _conv_w
    from safetensors import safe_open
    with safe_open(BASE + SHARD_CONV, framework="pt", device="cpu") as f:
        cw = f.get_tensor("model.language_model.layers.0.linear_attn.conv1d.weight")
    # TP4 rank0 local shard: q/k 512 each, v 1024 rows
    cw_local = torch.cat([cw[0:512], cw[2048:2560], cw[4096:5120]], 0).reshape(DIM, W)
    _conv_w = cw_local.contiguous().to(device)
    return _conv_w

def stats(a, b, name):
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    denom = (af.norm() * bf.norm()).item()
    cos = (af * bf).sum().item() / denom if denom > 0 else 1.0
    exact = (a == b).float().mean().item() if a.dtype == b.dtype else 0.0
    r = dict(name=name, max_abs=d.max().item(), mean_abs=d.mean().item(),
             cosine=cos, exact=exact, ref_max=af.abs().max().item())
    print(f"[{name}] max_abs={r['max_abs']:.6g} mean_abs={r['mean_abs']:.6g} "
          f"cosine={r['cosine']:.9f} exact={r['exact']:.6f} (ref_max={r['ref_max']:.4g})")
    return r

def ref_conv(*a, **kw):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    return causal_conv1d_update(*a, **kw)

def run_pair(label, x, conv_state, weight, bias=None, activation="silu",
             conv_state_indices=None, num_accepted_tokens=None,
             query_start_loc=None, max_query_len=-1, null_block_id=0, validate_data=False):
    x_ref = x.clone(); st_ref = conv_state.clone()
    x_nat = x.clone(); st_nat = conv_state.clone()
    kw = dict(bias=bias, activation=activation,
              conv_state_indices=conv_state_indices,
              num_accepted_tokens=num_accepted_tokens,
              query_start_loc=query_start_loc, max_query_len=max_query_len,
              null_block_id=null_block_id, validate_data=validate_data)
    out_ref = ref_conv(x_ref, st_ref, weight, **kw)
    out_nat = fast_conv1d.try_native_causal_conv1d_update(x_nat, st_nat, weight, **kw)
    torch.musa.synchronize()
    if out_nat is None:
        print(f"UNSUPPORTED {label}"); return None
    r1 = stats(out_nat, out_ref, f"{label} out")
    r2 = stats(st_nat, st_ref, f"{label} state")
    ok = (r1["cosine"] >= 0.999999 and r2["cosine"] >= 0.999999)
    print(f"  -> {label}: {'PASS' if ok else 'FAIL'}")
    return ok

def make_spec(B, q, seed=0, layout="DS", state_len=None, bands=True):
    torch.manual_seed(seed)
    w = load_conv_w()
    qmax = q
    toks = B * q
    blocks = toks + 1
    sl = qmax + 2 if state_len is None else state_len
    if layout == "DS":
        st = (torch.randn(blocks, DIM, sl, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
        cs = st
    else:
        base = (torch.randn(blocks, sl, DIM, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
        cs = base.transpose(-1, -2)
    x = (torch.randn(toks, DIM, device="musa", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    si = torch.zeros((B, qmax), dtype=torch.int32, device="musa")
    for b in range(B):
        for t in range(qmax):
            si[b, t] = 1 + b * qmax + t
    csi = si[:, 0].contiguous()
    qsl = torch.tensor([b * q for b in range(B + 1)], dtype=torch.int32, device="musa")
    na = torch.tensor([1 + (b % qmax) for b in range(B)], dtype=torch.int32, device="musa") if bands else None
    return x, cs, w, csi, qsl, na, qmax, si

def verify(Bs=(3, 64), qs=(1, 3, 4)):
    all_ok = True
    for B in Bs:
        for q in qs:
            # spec DS
            x, cs, w, csi, qsl, na, qmax, si = make_spec(B, q, seed=B * 10 + q, layout="DS")
            all_ok &= bool(run_pair(f"spec-DS B{B} q{q}", x, cs, w, conv_state_indices=csi,
                                    num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax))
            # spec SD
            x, cs, w, csi, qsl, na, qmax, si = make_spec(B, q, seed=B * 10 + q + 7, layout="SD")
            all_ok &= bool(run_pair(f"spec-SD B{B} q{q}", x, cs, w, conv_state_indices=csi,
                                    num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax))
            # non-spec packed 2D q=1
            if q == 1:
                torch.manual_seed(seed_ := B + 100)
                blocks = B + 2
                st = (torch.randn(blocks, DIM, 6, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
                x2 = (torch.randn(B, DIM, device="musa", dtype=torch.float32) * 0.5).to(torch.bfloat16)
                idx = torch.tensor([0] + [i + 1 for i in range(1, B)], dtype=torch.int32, device="musa")
                all_ok &= bool(run_pair(f"nonspec2D B{B} q1", x2, st, w, conv_state_indices=idx,
                                        validate_data=True))
            # non-spec 3D q=1/3/4
            torch.manual_seed(seed_ := B * 100 + q)
            blocks = B + 2
            st3 = (torch.randn(blocks, DIM, 3, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
            x3 = (torch.randn(B, DIM, q, device="musa", dtype=torch.float32) * 0.5).to(torch.bfloat16)
            idx3 = torch.tensor([1 + (i % (blocks - 1)) for i in range(B)], dtype=torch.int32, device="musa")
            all_ok &= bool(run_pair(f"nonspec3D B{B} q{q}", x3, st3, w, conv_state_indices=idx3))
    # ragged spec qmax=4
    torch.manual_seed(777)
    B, qmax = 8, 4
    Ts = [1, 2, 3, 4, 2, 1, 4, 3]
    toks = sum(Ts)
    blocks = 2 + B * qmax
    st = (torch.randn(blocks, DIM, qmax + 2, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    x = (torch.randn(toks, DIM, device="musa", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    cu = [0]
    for t in Ts: cu.append(cu[-1] + t)
    qsl = torch.tensor(cu, dtype=torch.int32, device="musa")
    si = torch.zeros((B, qmax), dtype=torch.int32, device="musa")
    for b in range(B):
        for t in range(qmax): si[b, t] = 1 + b * qmax + t
    na = torch.tensor([min(Ts[b], 1 + (b % qmax)) for b in range(B)], dtype=torch.int32, device="musa")
    all_ok &= bool(run_pair("ragged-spec B8 qmax4", x, st, w, conv_state_indices=si[:, 0].contiguous(),
                            num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax))
    # bias + no activation, non-spec 2D
    torch.manual_seed(888)
    B = 5
    st = (torch.randn(B + 1, DIM, 3, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    x = (torch.randn(B, DIM, device="musa", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    idx = torch.arange(1, B + 1, dtype=torch.int32, device="musa")
    bias = (torch.randn(DIM, device="musa", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    all_ok &= bool(run_pair("bias-noact B5", x, st, w, bias=bias, activation=None, conv_state_indices=idx))
    # null block skip (spec, first and last seq null)
    x, cs, w, csi, qsl, na, qmax, si = make_spec(6, 3, seed=999)
    csi2 = csi.clone(); csi2[0] = 0; csi2[-1] = 0
    all_ok &= bool(run_pair("null-spec B6 q3", x, cs, w, conv_state_indices=csi2,
                            num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax))
    print("VERIFY_ALL_OK", all_ok)
    return all_ok

def graph_test(B=16, q=3, replays=50, seed=1, layout="DS"):
    x, cs, w, csi, qsl, na, qmax, si = make_spec(B, q, seed=seed, layout=layout)
    def call(xx, ss):
        return fast_conv1d.try_native_causal_conv1d_update(
            xx, ss, w, conv_state_indices=csi, num_accepted_tokens=na,
            query_start_loc=qsl, max_query_len=qmax)
    # warmup
    w_x, w_s = x.clone(), cs.clone()
    for _ in range(3): call(w_x, w_s)
    torch.musa.synchronize()
    x_e, s_e = x.clone(), cs.clone()
    x_g, s_g = x.clone(), cs.clone()
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        with torch.musa.graph(g):
            call(x_g, s_g)
    torch.musa.synchronize()
    for _ in range(replays):
        call(x_e, s_e)
    torch.musa.synchronize()
    for _ in range(replays):
        g.replay()
    torch.musa.synchronize()
    r1 = stats(x_g, x_e, f"graph50 out B{B} q{q} {layout}")
    r2 = stats(s_g, s_e, f"graph50 state B{B} q{q} {layout}")
    ok = (r1["max_abs"] == 0 and r2["max_abs"] == 0)
    print("GRAPH_OK", ok)
    return ok

def bench_isolated(Bs=(64, 3), qs=(1, 3, 4), iters=200):
    results = {}
    for B in Bs:
        for q in qs:
            x, cs, w, csi, qsl, na, qmax, si = make_spec(B, q, seed=123)
            kw = dict(conv_state_indices=csi, num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax)
            xr, sr = x.clone(), cs.clone()
            xn, sn = x.clone(), cs.clone()
            def rfn(): ref_conv(xr, sr, w, **kw)
            def nfn(): fast_conv1d.try_native_causal_conv1d_update(xn, sn, w, **kw)
            for name, fn in (("ref", rfn), ("native", nfn)):
                for _ in range(10): fn()
                torch.musa.synchronize()
                s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
                s.record()
                for _ in range(iters): fn()
                e.record(); e.synchronize()
                ms = s.elapsed_time(e) / iters
                results[(B, q, name)] = ms
                print(f"[iso B{B} q{q} {name}] {ms*1000:.2f} us/layer -> x30={ms*30:.3f} ms")
    return results

def bench_30layer(Bs=(64,), qs=(1, 3, 4), iters=100):
    results = {}
    for B in Bs:
        for q in qs:
            x, cs, w, csi, qsl, na, qmax, si = make_spec(B, q, seed=456)
            layers_ref = [cs.clone() for _ in range(30)]
            layers_nat = [cs.clone() for _ in range(30)]
            xr = x.clone(); xn = x.clone()
            kw = dict(conv_state_indices=csi, num_accepted_tokens=na, query_start_loc=qsl, max_query_len=qmax)
            def step_ref():
                for st in layers_ref: ref_conv(xr, st, w, **kw)
            def step_nat():
                for st in layers_nat: fast_conv1d.try_native_causal_conv1d_update(xn, st, w, **kw)
            for name, fn in (("ref", step_ref), ("native", step_nat)):
                for _ in range(5): fn()
                torch.musa.synchronize()
                s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
                s.record()
                for _ in range(iters): fn()
                e.record(); e.synchronize()
                ms = s.elapsed_time(e) / iters
                results[(B, q, name)] = ms
                print(f"[30L B{B} q{q} {name}] {ms:.4f} ms/step")
            d = results[(B, q, "ref")] - results[(B, q, "native")]
            print(f"[30L B{B} q{q}] delta_saved={d:.4f} ms/step ({results[(B,q,'ref')]/max(results[(B,q,'native')],1e-9):.2f}x)")
    return results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="verify")
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--q", type=int, default=3)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()
    if args.mode == "verify":
        ok = verify()
        sys.exit(0 if ok else 1)
    elif args.mode == "graph":
        ok = graph_test(args.B, args.q)
        sys.exit(0 if ok else 1)
    elif args.mode == "graph_sd":
        ok = graph_test(args.B, args.q, layout="SD")
        sys.exit(0 if ok else 1)
    elif args.mode == "bench_iso":
        bench_isolated(iters=args.iters)
    elif args.mode == "bench_30":
        bench_30layer(iters=min(args.iters, 100))
    else:
        print("modes: verify graph graph_sd bench_iso bench_30")
