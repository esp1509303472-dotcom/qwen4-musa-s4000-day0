import argparse, copy, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_gdn

BASE = "/workspace/models/Qwen4-35B-A3B/"
SHARD_CONV = "model-00031-of-00033.safetensors"
SHARD_PARAM = "model-00033-of-00033.safetensors"

# Real TP4 rank0 shapes for one linear-attention layer
HK = 4          # local key/query heads
HV = 8          # local value heads
HD = 128
CONV_DIM = HK * HD * 2 + HV * HD  # 2048
CONV_W = 4
SCALE = HD ** -0.5
NORM_EPS = 1e-6
ACT = "sigmoid"

_weights = None

def load_weights(device="musa"):
    global _weights
    if _weights is not None:
        return _weights
    from safetensors import safe_open
    with safe_open(BASE + SHARD_CONV, framework="pt", device="cpu") as f:
        cw = f.get_tensor("model.language_model.layers.0.linear_attn.conv1d.weight")
    with safe_open(BASE + SHARD_PARAM, framework="pt", device="cpu") as f:
        A_log = f.get_tensor("model.language_model.layers.0.linear_attn.A_log")
        dt_bias = f.get_tensor("model.language_model.layers.0.linear_attn.dt_bias")
        norm_w = f.get_tensor("model.language_model.layers.0.linear_attn.norm.weight")
    # TP rank0 shard of conv weight: q/k each 512 rows, v 1024 rows
    cw_local = torch.cat([cw[0:512], cw[2048:2560], cw[4096:5120]], 0).reshape(CONV_DIM, CONV_W)
    # A_log is a float32 parameter in vLLM (initialized fp32, loaded from bf16 ckpt)
    A_log_local = A_log[:HV].float().contiguous().to(device)
    dt_local = dt_bias[:HV].contiguous().to(device)      # bf16
    nw_local = norm_w.contiguous().to(device)            # bf16
    cw_local = cw_local.contiguous().to(device)          # bf16
    _weights = dict(conv_w=cw_local, A_log=A_log_local, dt_bias=dt_local, norm_w=nw_local)
    return _weights


def make_inputs(B, q, seed=0, device="musa", stride_tests=True):
    torch.manual_seed(seed)
    w = load_weights(device)
    qmax = q
    state_len = CONV_W - 1 + (qmax - 1)  # = q + 2
    tokens = B * q
    num_blocks = B * qmax + 1  # block 0 null
    conv_state = (torch.randn(num_blocks, state_len, CONV_DIM, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    ssm_state = torch.randn(num_blocks, HV, HD, HD, device=device, dtype=torch.float32) * 0.1
    mixed_qkv = (torch.randn(tokens, CONV_DIM, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    # pack a/b with row stride 2*HV like in_proj_ba split views (non-contiguous)
    ba = (torch.randn(tokens, 2 * HV, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    b_view = ba[:, :HV]
    a_view = ba[:, HV:]
    # pack z with row stride (qkv/z packed) like mixed_qkvz split, non-contiguous row
    zstore = (torch.randn(tokens, CONV_DIM + HV * HD, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    z_view = zstore[:, CONV_DIM:].view(tokens, HV, HD)
    state_indices = torch.zeros((B, qmax), dtype=torch.int32, device=device)
    for b in range(B):
        for t in range(qmax):
            state_indices[b, t] = 1 + b * qmax + t
    cu_seqlens = torch.arange(0, (B + 1) * qmax, qmax, dtype=torch.int32, device=device) if False else torch.tensor(
        [b * q for b in range(B + 1)], dtype=torch.int32, device=device)
    num_accepted = torch.tensor([1 + (b % qmax) for b in range(B)], dtype=torch.int32, device=device)
    out = torch.empty(tokens, HV, HD, dtype=torch.bfloat16, device=device)
    return dict(
        B=B, q=q, qmax=qmax, state_len=state_len, tokens=tokens, num_blocks=num_blocks,
        conv_state=conv_state, ssm_state=ssm_state, mixed_qkv=mixed_qkv,
        a_view=a_view, b_view=b_view, a=a_view.contiguous(), b=b_view.contiguous(),
        z_view=z_view, state_indices=state_indices, cu_seqlens=cu_seqlens,
        num_accepted=num_accepted, out=out, **w,
    )


def reference_branch(inp, conv_state=None, ssm_state=None):
    """Exact original vLLM spec-decode fallback branch on bf16 tensors."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

    B, qmax, tokens = inp["B"], inp["qmax"], inp["tokens"]
    conv_state = inp["conv_state"] if conv_state is None else conv_state
    ssm_state = inp["ssm_state"] if ssm_state is None else ssm_state
    mq = inp["mixed_qkv"].clone()  # causal_conv1d_update writes in place
    conv_view = conv_state.transpose(-1, -2)  # (blocks, dim, state_len)
    conv_out = causal_conv1d_update(
        mq, conv_view, inp["conv_w"], None, "silu",
        conv_state_indices=inp["state_indices"][:B, 0].contiguous(),
        num_accepted_tokens=inp["num_accepted"][:B].contiguous(),
        query_start_loc=inp["cu_seqlens"][:B + 1].contiguous(),
        max_query_len=qmax, validate_data=False,
    )
    # rearrange_mixed_qkv equivalent
    q_dim = HK * HD; k_dim = HK * HD; v_dim = HV * HD
    query, key, value = torch.split(conv_out, [q_dim, k_dim, v_dim], dim=-1)
    fused = torch.cat([query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0)
    qs = tokens * q_dim; ks = tokens * k_dim
    q_c = fused[0:qs].view(1, tokens, HK, HD)
    k_c = fused[qs:qs + ks].view(1, tokens, HK, HD)
    v_c = fused[qs + ks:].view(1, tokens, HV, HD)

    core, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=inp["A_log"], a=inp["a"], b=inp["b"], dt_bias=inp["dt_bias"],
        q=q_c, k=k_c, v=v_c, initial_state=ssm_state, inplace_final_state=True,
        cu_seqlens=inp["cu_seqlens"][:B + 1].contiguous(),
        ssm_state_indices=inp["state_indices"][:B].contiguous(),
        num_accepted_tokens=inp["num_accepted"][:B].contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    out = rmsnorm_fn(core.squeeze(0), inp["norm_w"], None, z=inp["z_view"], eps=NORM_EPS,
                     group_size=None, norm_before_gate=True, activation=ACT)
    return conv_out, out


def stats(a, b, name):
    af = a.float(); bf = b.float()
    diff = (af - bf).abs()
    denom = (af.norm() * bf.norm()).item()
    cos = (af * bf).sum().item() / denom if denom > 0 else 1.0
    exact = (a == b).float().mean().item() if a.dtype == b.dtype else 0.0
    res = dict(name=name, max_abs=diff.max().item(), mean_abs=diff.mean().item(),
               rmse=diff.pow(2).mean().sqrt().item(), cosine=cos,
               exact_frac=exact, ref_max=af.abs().max().item())
    print(f"[{name}] max_abs={res['max_abs']:.6g} mean_abs={res['mean_abs']:.6g} "
          f"rmse={res['rmse']:.6g} cosine={res['cosine']:.8f} exact={res['exact_frac']:.6f} "
          f"(ref_max={res['ref_max']:.4g})")
    return res


def verify(B, q, seed=0, do_post=True):
    inp = make_inputs(B, q, seed=seed)
    w = load_weights()
    # reference
    ssm_ref = inp["ssm_state"].clone()
    conv_ref = inp["conv_state"].clone()
    conv_out_ref, out_ref = reference_branch(inp, conv_ref, ssm_ref)
    # full fused
    ssm_our = inp["ssm_state"].clone()
    conv_our = inp["conv_state"].clone()
    out_our = torch.empty_like(inp["out"])
    fast_gdn.fused_gdn_decode_mtp(
        inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
        inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
        ssm_our, inp["z_view"], inp["norm_w"], conv_our, inp["conv_w"],
        out=out_our, scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT,
    )
    torch.musa.synchronize()
    res = {}
    res["conv"] = stats(conv_our, conv_ref, f"conv_state B{B} q{q}")
    res["ssm"] = stats(ssm_our, ssm_ref, f"ssm_state  B{B} q{q}")
    res["out"] = stats(out_our, out_ref, f"out        B{B} q{q}")
    if do_post:
        ssm_p = inp["ssm_state"].clone()
        out_p = torch.empty_like(inp["out"])
        # post-conv contract takes post-conv mixed_qkv (strided a/b + z as in fused path)
        fast_gdn.fused_gdn_decode_post_conv_mtp(
            conv_out_ref, inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
            inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
            ssm_p, inp["z_view"], inp["norm_w"], out=out_p,
            scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT,
        )
        torch.musa.synchronize()
        res["post_ssm"] = stats(ssm_p, ssm_ref, f"post ssm   B{B} q{q}")
        res["post_out"] = stats(out_p, out_ref, f"post out   B{B} q{q}")
    return res


def bench_one(inp, iters=100, which="all"):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn
    B, qmax, tokens = inp["B"], inp["qmax"], inp["tokens"]
    conv_view = inp["conv_state"].transpose(-1, -2)
    q_dim = HK * HD; k_dim = HK * HD; v_dim = HV * HD
    results = {}

    def ref_layer():
        mq = inp["mixed_qkv"].clone()
        conv_out = causal_conv1d_update(
            mq, conv_view, inp["conv_w"], None, "silu",
            conv_state_indices=inp["state_indices"][:B, 0].contiguous(),
            num_accepted_tokens=inp["num_accepted"][:B].contiguous(),
            query_start_loc=inp["cu_seqlens"][:B + 1].contiguous(),
            max_query_len=qmax, validate_data=False,
        )
        query, key, value = torch.split(conv_out, [q_dim, k_dim, v_dim], dim=-1)
        fused = torch.cat([query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0)
        qs = tokens * q_dim; ks = tokens * k_dim
        q_c = fused[0:qs].view(1, tokens, HK, HD)
        k_c = fused[qs:qs + ks].view(1, tokens, HK, HD)
        v_c = fused[qs + ks:].view(1, tokens, HV, HD)
        core, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=inp["A_log"], a=inp["a"], b=inp["b"], dt_bias=inp["dt_bias"],
            q=q_c, k=k_c, v=v_c, initial_state=inp["ssm_state"], inplace_final_state=True,
            cu_seqlens=inp["cu_seqlens"][:B + 1].contiguous(),
            ssm_state_indices=inp["state_indices"][:B].contiguous(),
            num_accepted_tokens=inp["num_accepted"][:B].contiguous(),
            use_qk_l2norm_in_kernel=True,
        )
        return rmsnorm_fn(core.squeeze(0), inp["norm_w"], None, z=inp["z_view"], eps=NORM_EPS,
                          group_size=None, norm_before_gate=True, activation=ACT)

    def our_full():
        fast_gdn.fused_gdn_decode_mtp(
            inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
            inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
            inp["ssm_state"], inp["z_view"], inp["norm_w"], inp["conv_state"], inp["conv_w"],
            out=inp["out"], scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT,
        )

    def our_post():
        fast_gdn.fused_gdn_decode_post_conv_mtp(
            inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
            inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
            inp["ssm_state"], inp["z_view"], inp["norm_w"], out=inp["out"],
            scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT,
        )

    fn_map = {"ref": ref_layer, "full": our_full, "post": our_post}
    for name in (["ref", "full", "post"] if which == "all" else which):
        fn = fn_map[name]
        for _ in range(5):
            fn()
        torch.musa.synchronize()
        s = torch.musa.Event(enable_timing=True); e = torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        e.synchronize()
        ms = s.elapsed_time(e) / iters
        res = dict(name=name, iters=iters, ms_per_layer=ms, x30_ms=ms * 30)
        print(f"[bench q={inp['q']} B={inp['B']} {name}] {ms:.4f} ms/layer -> x30={ms*30:.3f} ms")
        results[name] = res
    return results


def graph_test(B=16, q=3, replays=50, seed=1):
    inp = make_inputs(B, q, seed=seed)
    # warmup on throwaway copies, then clone identical initial state for graph & eager
    ssm_warm = inp["ssm_state"].clone()
    conv_warm = inp["conv_state"].clone()
    out_warm = torch.empty_like(inp["out"])
    for _ in range(3):
        fast_gdn.fused_gdn_decode_mtp(
            inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
            inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
            ssm_warm, inp["z_view"], inp["norm_w"], conv_warm, inp["conv_w"],
            out=out_warm, scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT)
    torch.musa.synchronize()
    ssm_eager = inp["ssm_state"].clone()
    conv_eager = inp["conv_state"].clone()
    out_eager = torch.empty_like(inp["out"])
    ssm_g = inp["ssm_state"].clone()
    conv_g = inp["conv_state"].clone()
    out_g = torch.empty_like(inp["out"])
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        with torch.musa.graph(g):
            fast_gdn.fused_gdn_decode_mtp(
                inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
                inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
                ssm_g, inp["z_view"], inp["norm_w"], conv_g, inp["conv_w"],
                out=out_g, scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT)
    torch.musa.synchronize()
    # eager baseline iterations
    for _ in range(replays):
        fast_gdn.fused_gdn_decode_mtp(
            inp["mixed_qkv"], inp["a_view"], inp["b_view"], inp["A_log"], inp["dt_bias"],
            inp["state_indices"], inp["cu_seqlens"], inp["num_accepted"],
            ssm_eager, inp["z_view"], inp["norm_w"], conv_eager, inp["conv_w"],
            out=out_eager, scale=SCALE, norm_eps=NORM_EPS, output_gate_activation=ACT)
    torch.musa.synchronize()
    for _ in range(replays):
        g.replay()
    torch.musa.synchronize()
    res = {}
    res["graph_ssm"] = stats(ssm_g, ssm_eager, f"graph50 ssm B{B} q{q}")
    res["graph_conv"] = stats(conv_g, conv_eager, f"graph50 conv B{B} q{q}")
    res["graph_out"] = stats(out_g, out_eager, f"graph50 out B{B} q{q}")
    print(f"graph capture + {replays} replays completed without hang")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--q", type=int, default=3)
    ap.add_argument("--mode", default="verify")
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()
    if args.mode == "verify":
        verify(args.batch, args.q)
    elif args.mode == "bench":
        inp = make_inputs(args.batch, args.q, seed=0)
        bench_one(inp, args.iters)
    elif args.mode == "graph":
        graph_test(args.batch, args.q)
    else:
        print("modes: verify bench graph")
