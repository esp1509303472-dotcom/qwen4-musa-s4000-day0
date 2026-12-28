"""Tiny GPU2 microbench: fp32 vs bf16 ssm_state path (vectorized vs legacy scalar).

Memory budget kept <200MB (single-layer, B=16 correctness, B=32 timing).
Run: MUSA_VISIBLE_DEVICES=2 MTHREADS_VISIBLE_DEVICES=2 CUDA_VISIBLE_DEVICES=2 python3 bench_state_dtype.py
"""
import ctypes, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_gdn
import verify_bench as vb

HERE = os.path.dirname(os.path.abspath(__file__))
SCALAR_SO = os.path.join(HERE, "libfused_gdn_decode_scalar_bf16.so")

_old = ctypes.CDLL(SCALAR_SO)
for fn in ("gdn_fused_decode_mtp_launch", "gdn_fused_decode_mtp_post_conv_launch"):
    getattr(_old, fn).argtypes = getattr(fast_gdn._lib, fn).argtypes
    getattr(_old, fn).restype = ctypes.c_int


def _conv_logical(inp):
    cs = inp["conv_state"]
    if cs.shape[-1] == inp["mixed_qkv"].shape[-1]:
        return cs.transpose(-1, -2)
    return cs


def launch_full(lib, inp, state, conv_state, out, B, scale=None, eps=vb.NORM_EPS, act=vb.ACT):
    scale = vb.SCALE if scale is None else scale
    cs = _conv_logical({"conv_state": conv_state, "mixed_qkv": inp["mixed_qkv"]})
    args = fast_gdn._fill_common_args(
        inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
        inp["state_indices"][:B], inp["cu_seqlens"][:B + 1], inp["num_accepted"][:B],
        state, inp["z_view"], inp["norm_w"], out,
        scale, eps, fast_gdn._ACT[act], 4, 8, B,
    )
    args += [
        ctypes.c_void_p(cs.data_ptr()),
        ctypes.c_int64(cs.stride(0)), ctypes.c_int64(cs.stride(1)), ctypes.c_int64(cs.stride(2)),
        ctypes.c_void_p(inp["conv_w"].data_ptr()),
        ctypes.c_int(4), ctypes.c_int(8), ctypes.c_int(B),
        ctypes.c_int(inp["state_indices"].shape[1]), ctypes.c_int(cs.shape[-1]),
        ctypes.c_float(scale), ctypes.c_float(eps), ctypes.c_int(fast_gdn._ACT[act]),
        ctypes.c_void_p(torch.musa.current_stream().musa_stream),
    ]
    rc = lib.gdn_fused_decode_mtp_launch(*args)
    if rc != 0:
        raise RuntimeError(f"launch failed {rc}")


def make_inputs_local(B, q, seed=0):
    """Same layout as verify_bench.make_inputs but without randn*temp copies (peak-memory friendly)."""
    torch.manual_seed(seed)
    w = vb.load_weights()
    HV, HD, CONV_DIM, CONV_W = 8, 128, 2048, 4
    qmax = q
    state_len = CONV_W - 1 + (qmax - 1)
    tokens = B * q
    num_blocks = B * qmax + 1
    conv_state = torch.empty(num_blocks, state_len, CONV_DIM, device="musa", dtype=torch.bfloat16).normal_(0.0, 0.1)
    ssm_state = torch.empty(num_blocks, HV, HD, HD, device="musa", dtype=torch.float32).normal_(0.0, 0.1)
    mixed_qkv = torch.empty(tokens, CONV_DIM, device="musa", dtype=torch.bfloat16).normal_(0.0, 0.5)
    ba = torch.empty(tokens, 2 * HV, device="musa", dtype=torch.bfloat16).normal_(0.0, 0.5)
    zstore = torch.empty(tokens, CONV_DIM + HV * HD, device="musa", dtype=torch.bfloat16).normal_(0.0, 0.5)
    state_indices = torch.empty((B, qmax), dtype=torch.int32, device="musa")
    for b in range(B):
        for t in range(qmax):
            state_indices[b, t] = 1 + b * qmax + t
    cu_seqlens = torch.tensor([b * q for b in range(B + 1)], dtype=torch.int32, device="musa")
    num_accepted = torch.tensor([1 + (b % qmax) for b in range(B)], dtype=torch.int32, device="musa")
    out = torch.empty(tokens, HV, HD, dtype=torch.bfloat16, device="musa")
    return dict(
        B=B, q=q, qmax=qmax, state_len=state_len, tokens=tokens, num_blocks=num_blocks,
        conv_state=conv_state, ssm_state=ssm_state, mixed_qkv=mixed_qkv,
        a_view=ba[:, :HV], b_view=ba[:, HV:], a=ba[:, :HV].contiguous(), b=ba[:, HV:].contiguous(),
        z_view=zstore[:, CONV_DIM:].view(tokens, HV, HD),
        state_indices=state_indices, cu_seqlens=cu_seqlens,
        num_accepted=num_accepted, out=out, **w,
    )


def _stats(a, b, name):
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    den = af.norm() * bf.norm()
    cos = (af * bf).sum().item() / den.item() if den.item() > 0 else 1.0
    exact = (a == b).float().mean().item() if a.dtype == b.dtype else 0.0
    print(f"[{name}] max_abs={d.max().item():.6g} mean_abs={d.mean().item():.6g} "
          f"cosine={cos:.8f} exact={exact:.6f}")
    return dict(max_abs=d.max().item(), mean_abs=d.mean().item(), cosine=cos, exact=exact)


def time_launch(lib, inp, state, conv_state, out, B, iters=100, warm=5):
    fn = lambda: launch_full(lib, inp, state, conv_state, out, B)
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / iters


def correctness(q, B=16, seed=0, log=None):
    inp = make_inputs_local(B, q, seed=seed)
    # reuse inp["ssm_state"] as the fp32 run target (no extra fp32 clone)
    fp32_run = inp["ssm_state"]
    bf16_init = fp32_run.to(torch.bfloat16)
    conv_init = inp["conv_state"].clone()
    out = torch.empty_like(inp["out"])

    # fp32 optimized (mutates fp32_run in place)
    s_f = fp32_run; c_f = conv_init.clone(); o_f = out.clone()
    launch_full(fast_gdn._lib, inp, s_f, c_f, o_f, B)
    # bf16 optimized (vectorized)
    s_v = bf16_init.clone(); c_v = conv_init.clone(); o_v = out.clone()
    launch_full(fast_gdn._lib, inp, s_v, c_v, o_v, B)
    # bf16 legacy scalar
    s_s = bf16_init.clone(); c_s = conv_init.clone(); o_s = out.clone()
    launch_full(_old, inp, s_s, c_s, o_s, B)
    torch.musa.synchronize()

    print(f"\n=== correctness q={q} B={B} (single step, fresh states) ===")
    res = {}
    res["bf16_vec_vs_scalar_out"] = _stats(o_v, o_s, "bf16 vec vs scalar out")
    res["bf16_vec_vs_scalar_ssm"] = _stats(s_v, s_s, "bf16 vec vs scalar ssm_state")
    res["bf16_vec_vs_scalar_conv"] = _stats(c_v, c_s, "bf16 vec vs scalar conv_state")
    res["bf16_vs_fp32_out"] = _stats(o_v, o_f, "bf16 vec vs fp32 out (cos>0.9999)")
    res["bf16_vs_fp32_ssm"] = _stats(s_v.float(), s_f, "bf16 vec state vs fp32 state")
    res["bf16_vs_fp32_conv"] = _stats(c_v, c_f, "bf16 vs fp32 conv_state")
    return res


def correctness_vs_reference_bf16(q=3, B=8, seed=0):
    """Compare optimized bf16 kernel vs original vLLM Triton branch with bf16 state."""
    inp = make_inputs_local(B, q, seed=seed)
    ssm_ref = inp["ssm_state"].to(torch.bfloat16).clone()
    conv_ref = inp["conv_state"].clone()
    _, out_ref = vb.reference_branch(inp, conv_ref, ssm_ref)
    ssm_our = inp["ssm_state"].to(torch.bfloat16).clone()
    conv_our = inp["conv_state"].clone()
    out_our = torch.empty_like(inp["out"])
    launch_full(fast_gdn._lib, inp, ssm_our, conv_our, out_our, B)
    torch.musa.synchronize()
    print(f"\n=== bf16 vectorized vs Triton reference branch (bf16 state), q={q} B={B} ===")
    _stats(out_our, out_ref, "out vs Triton bf16")
    _stats(ssm_our, ssm_ref, "ssm_state vs Triton bf16")
    _stats(conv_our, conv_ref, "conv_state vs Triton bf16")


def _make_stream():
    last = None
    for _ in range(20):
        try:
            return torch.musa.Stream()
        except RuntimeError as e:
            last = e
            time.sleep(0.2)
    raise last


def graph_test(B=8, q=3, seed=2, replays=50):
    inp = make_inputs_local(B, q, seed=seed)
    print(f"\n=== MUSA Graph capture + {replays} replays, q={q} B={B} ===")
    stream = _make_stream()
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        ssm0 = inp["ssm_state"].to(dtype) if dtype == torch.bfloat16 else inp["ssm_state"].clone()
        conv0 = inp["conv_state"].clone()
        out_t = torch.empty_like(inp["out"])
        # warmup on throwaway copies
        sw, cw, ow = ssm0.clone(), conv0.clone(), out_t.clone()
        for _ in range(3):
            launch_full(fast_gdn._lib, inp, sw, cw, ow, B)
        torch.musa.synchronize()
        ssm_g, conv_g, out_g = ssm0.clone(), conv0.clone(), out_t.clone()
        ssm_e, conv_e, out_e = ssm0.clone(), conv0.clone(), out_t.clone()
        stream.wait_stream(torch.musa.current_stream())
        g = torch.musa.MUSAGraph()
        with torch.musa.stream(stream):
            with torch.musa.graph(g):
                launch_full(fast_gdn._lib, inp, ssm_g, conv_g, out_g, B)
        torch.musa.synchronize()
        for _ in range(replays):
            launch_full(fast_gdn._lib, inp, ssm_e, conv_e, out_e, B)
        torch.musa.synchronize()
        for _ in range(replays):
            g.replay()
        torch.musa.synchronize()
        print(f"-- graph dtype={name} --")
        _stats(ssm_g.float(), ssm_e.float(), f"graph50 {name} ssm")
        _stats(conv_g.float(), conv_e.float(), f"graph50 {name} conv")
        _stats(out_g.float(), out_e.float(), f"graph50 {name} out")
        print(f"graph {name} capture + {replays} replays OK (no hang)")


def timing(q, B=32, iters=100):
    inp = make_inputs_local(B, q, seed=0)
    fp32_state = inp["ssm_state"]
    bf16_state = fp32_state.to(torch.bfloat16)
    conv = inp["conv_state"]
    out = inp["out"]
    print(f"\n=== timing q={q} B={B} iters={iters} (ms/layer) ===")
    res = {}
    for label, lib, state in (
        ("fp32_opt", fast_gdn._lib, fp32_state),
        ("bf16_vec_opt", fast_gdn._lib, bf16_state),
        ("bf16_scalar_old", _old, bf16_state),
        ("fp32_old", _old, fp32_state),
        ("bf16_vec_opt_run2", fast_gdn._lib, bf16_state),
        ("fp32_opt_run2", fast_gdn._lib, fp32_state),
    ):
        state.normal_(0.0, 0.1)
        conv.normal_(0.0, 0.1)
        ms = time_launch(lib, inp, state, conv, out, B, iters=iters)
        res[label] = ms
        print(f"  {label:20s}: {ms:.4f} ms/layer  (x30={ms*30:.3f} ms)")
    print(f"  speedup bf16_vec vs fp32_opt: {res['fp32_opt']/res['bf16_vec_opt']:.3f}x")
    print(f"  speedup bf16_vec vs bf16_scalar_old: {res['bf16_scalar_old']/res['bf16_vec_opt']:.3f}x")
    fp32_sample = fp32_state.view(-1)[:65536]
    bf16_sample = bf16_state.view(-1)[:65536]
    print(f"  state finite (64k sample): fp32={torch.isfinite(fp32_sample).all().item()} "
          f"bf16={torch.isfinite(bf16_sample).all().item()}")
    return res


def main():
    torch.musa.synchronize()
    start_free, total = torch.musa.mem_get_info(0)
    peak_alloc = [0.0]
    peak_reserved = [0.0]

    def track(tag):
        alloc = torch.musa.memory_allocated() / 1e6
        max_alloc = torch.musa.max_memory_allocated() / 1e6
        reserved = torch.musa.memory_reserved() / 1e6
        max_reserved = torch.musa.max_memory_reserved() / 1e6
        peak_alloc[0] = max(peak_alloc[0], max_alloc)
        peak_reserved[0] = max(peak_reserved[0], max_reserved)
        free, _ = torch.musa.mem_get_info(0)
        print(f"[mem] {tag}: phase_peak_alloc={max_alloc:.1f}MB phase_peak_reserved={max_reserved:.1f}MB "
              f"(live_alloc={alloc:.1f}MB, global_peak_alloc={peak_alloc[0]:.1f}MB, gpu_free={free/1e6:.0f}MB)")

    def phase(tag, fn):
        torch.musa.reset_peak_memory_stats()
        fn()
        track(tag)
        if hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()

    # Phases separated and measured with the torch_musa allocator peak.
    for q in (3, 4):
        phase(f"correctness q={q} B=8", lambda q=q: correctness(q, B=8, seed=0))
    phase("reference bf16 check q=3 B=8", lambda: correctness_vs_reference_bf16(q=3, B=8, seed=0))
    phase("graph tests B=8 q=3", lambda: graph_test(B=8, q=3, replays=50))
    for q in (3, 4):
        phase(f"timing q={q} B=32", lambda q=q: timing(q, B=32, iters=100))
    print(f"\nTOTAL PEAK EXTRA GPU MEMORY: torch_peak_alloc={peak_alloc[0]:.1f} MB, "
          f"torch_peak_reserved={peak_reserved[0]:.1f} MB (limit 200 MB)")


if __name__ == "__main__":
    main()
