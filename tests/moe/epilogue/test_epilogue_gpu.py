"""Wave6 epilogue fusion validation + benchmark (GPU3, no service)."""
from __future__ import annotations
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch = __import__("torch")
torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
TI = "/workspace/qwen4_moe_plugin/track_i_shared_expert_1d"
TA = "/workspace/qwen4_moe_plugin/track_a_fast_moe"
for p in (HERE, TI, TA):
    if p not in sys.path:
        sys.path.insert(0, p)
import wave6_epilogue_small as w6
import track_i_small as ti_small
from layer_weights import LayerNonRoutedWeights, H, E, I_LOCAL
import layer_utils as talu
import qwen4_fast_moe as tafm

torch.musa.set_device(0)


def cos64(a, b):
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


def bf16_ulp_stats(a, b):
    ai = a.contiguous().view(torch.int16).to(torch.int32)
    bi = b.contiguous().view(torch.int16).to(torch.int32)
    # map sign-magnitude to ordered int
    def ord16(x):
        return torch.where(x < 0, -32768 - x, x)
    d = (ord16(ai) - ord16(bi)).abs()
    neq = int((d != 0).sum().item())
    return int(d.max().item()), neq, int(d.numel())


def time_fn(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / iters * 1000.0  # us


def graph_time(fn, replays=50, warmup=5):
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(s):
        with torch.musa.graph(g):
            out = fn()
    torch.musa.current_stream().wait_stream(s)
    for _ in range(warmup):
        g.replay()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(replays):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    us = e0.elapsed_time(e1) / replays * 1000.0
    return us, out


class _Lin:
    def __init__(self, w):
        self.weight = w
        self.bias = None


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    lw = LayerNonRoutedWeights(rank=0, layer=0, device="musa")
    fused_w = lw.fused
    w13, s13, w2, s2 = talu.load_layer_tensors(rank=0, device="musa", layer=0)
    gen = torch.Generator(device="cpu").manual_seed(11)
    results = {}
    for M in (3, 64, 192, 256):
        ws = tafm.get_workspace(M, 8, 256, 2048, 128, "musa")
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).musa().contiguous()
        # routed_out reference from FastMoE fast MoE
        fused_out = torch.nn.functional.linear(x, fused_w)
        router_logits = fused_out[:, :E].contiguous()
        vals, ids = torch.topk(torch.softmax(router_logits.float(), dim=-1), 8, dim=-1)
        topk_w = vals.to(torch.float32).contiguous()
        topk_ids = ids.to(torch.int32).contiguous()
        routed_base = torch.empty_like(x)
        tafm.launch(x, topk_ids, topk_w, w13, s13, w2, s2, routed_base, ws=ws,
                    stream=torch.musa.current_stream().musa_stream)
        torch.musa.synchronize()
        # realistic act/gate from shared-expert post_gemm
        router_b = torch.empty((M, E), dtype=torch.bfloat16, device="musa")
        act = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device="musa")
        gate = torch.empty((M,), dtype=torch.bfloat16, device="musa")
        ti_small.post_gemm(fused_out, router_b, act, gate, router_n=E, inter_n=I_LOCAL)
        torch.musa.synchronize()

        # ---- accuracy ----
        sd_ref = torch.nn.functional.linear(act, lw.down)
        r_ref = routed_base.clone()
        ti_small.epilogue(r_ref, sd_ref, gate)
        r_a = routed_base.clone()
        w6.epilogue_nobar(r_a, sd_ref, gate)
        r_b = routed_base.clone()
        w6.fused_down_epilogue(r_b, act, lw.down, gate)
        torch.musa.synchronize()
        eq_a = torch.equal(r_a, r_ref)
        eq_b_full = torch.equal(r_b, r_ref)
        max_abs_b = (r_b.float() - r_ref.float()).abs().max().item()
        ulp_max, neq, total = bf16_ulp_stats(r_b, r_ref)
        cos_b = cos64(r_b, r_ref)
        # also compare shared_down itself: derive fused sd by setting routed=0 (bf16 add zero exact? out = bf16(0 + t) = t)
        r_sd = torch.zeros_like(routed_base)
        w6.fused_down_epilogue(r_sd, act, lw.down, gate)
        # undo gate scaling to recover sd not trivial; instead compare with routed = bf16(-t)? skip.
        print(f"M={M} acc: A_bit_exact={eq_a} B_bit_equal={eq_b_full} max_abs={max_abs_b:.4e} "
              f"ulp_max={ulp_max} neq={neq}/{total} cos64={cos_b:.12f}")

        # ---- graph exactness: 50 replays vs eager ----
        def tail_base():
            sd = torch.nn.functional.linear(act, lw.down)
            rr = routed_base.clone()
            ti_small.epilogue(rr, sd, gate)
            return rr
        def tail_nobar():
            sd = torch.nn.functional.linear(act, lw.down)
            rr = routed_base.clone()
            w6.epilogue_nobar(rr, sd, gate)
            return rr
        def tail_fused():
            rr = routed_base.clone()
            w6.fused_down_epilogue(rr, act, lw.down, gate)
            return rr
        us_g_base, out_g_base = graph_time(tail_base)
        us_g_nobar, out_g_nobar = graph_time(tail_nobar)
        us_g_fused, out_g_fused = graph_time(tail_fused)
        assert torch.equal(out_g_nobar, r_ref), "nobar graph replay mismatch"
        assert torch.equal(out_g_base, r_ref), "base graph mismatch"
        # fused: eager r_b vs graph output; deterministic
        assert torch.equal(out_g_fused, r_b), "fused graph replay mismatch"
        # 50 replays explicit check already done inside graph_time (out after replays)
        us_e_base = time_fn(tail_base)
        us_e_nobar = time_fn(tail_nobar)
        us_e_fused = time_fn(tail_fused)
        print(f"M={M} tail eager us: base={us_e_base:.2f} nobar={us_e_nobar:.2f} fused={us_e_fused:.2f} | "
              f"graph50 us: base={us_g_base:.2f} nobar={us_g_nobar:.2f} fused={us_g_fused:.2f}")

        # ---- full layer pipeline (routed experts + tail) ----
        def step_base():
            fo = torch.nn.functional.linear(x, fused_w)
            rb = torch.empty((M, E), dtype=torch.bfloat16, device="musa")
            act_s = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device="musa")
            gate_s = torch.empty((M,), dtype=torch.bfloat16, device="musa")
            ti_small.post_gemm(fo, rb, act_s, gate_s, router_n=E, inter_n=I_LOCAL)
            v, idt = torch.topk(torch.softmax(rb.float(), dim=-1), 8, dim=-1)
            out = torch.empty_like(x)
            tafm.launch(x, idt.to(torch.int32), v.to(torch.float32), w13, s13, w2, s2, out,
                        ws=ws, stream=torch.musa.current_stream().musa_stream)
            sd = torch.nn.functional.linear(act_s, lw.down)
            ti_small.epilogue(out, sd, gate_s)
            return out
        def step_nobar():
            fo = torch.nn.functional.linear(x, fused_w)
            rb = torch.empty((M, E), dtype=torch.bfloat16, device="musa")
            act_s = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device="musa")
            gate_s = torch.empty((M,), dtype=torch.bfloat16, device="musa")
            ti_small.post_gemm(fo, rb, act_s, gate_s, router_n=E, inter_n=I_LOCAL)
            v, idt = torch.topk(torch.softmax(rb.float(), dim=-1), 8, dim=-1)
            out = torch.empty_like(x)
            tafm.launch(x, idt.to(torch.int32), v.to(torch.float32), w13, s13, w2, s2, out,
                        ws=ws, stream=torch.musa.current_stream().musa_stream)
            sd = torch.nn.functional.linear(act_s, lw.down)
            w6.epilogue_nobar(out, sd, gate_s)
            return out
        def step_fused():
            fo = torch.nn.functional.linear(x, fused_w)
            rb = torch.empty((M, E), dtype=torch.bfloat16, device="musa")
            act_s = torch.empty((M, I_LOCAL), dtype=torch.bfloat16, device="musa")
            gate_s = torch.empty((M,), dtype=torch.bfloat16, device="musa")
            ti_small.post_gemm(fo, rb, act_s, gate_s, router_n=E, inter_n=I_LOCAL)
            v, idt = torch.topk(torch.softmax(rb.float(), dim=-1), 8, dim=-1)
            out = torch.empty_like(x)
            tafm.launch(x, idt.to(torch.int32), v.to(torch.float32), w13, s13, w2, s2, out,
                        ws=ws, stream=torch.musa.current_stream().musa_stream)
            w6.fused_down_epilogue(out, act_s, lw.down, gate_s)
            return out
        us_f_base = time_fn(step_base, iters=100, warmup=20)
        us_f_nobar = time_fn(step_nobar, iters=100, warmup=20)
        us_f_fused = time_fn(step_fused, iters=100, warmup=20)
        ug_f_base, o_base = graph_time(step_base)
        ug_f_nobar, o_nobar = graph_time(step_nobar)
        ug_f_fused, o_fused = graph_time(step_fused)
        print(f"M={M} full-layer eager us: base={us_f_base:.2f} nobar={us_f_nobar:.2f} fused={us_f_fused:.2f} | "
              f"graph50 us: base={ug_f_base:.2f} nobar={ug_f_nobar:.2f} fused={ug_f_fused:.2f}")
        print(f"M={M} full-layer graph delta: nobar={ug_f_base-ug_f_nobar:+.2f}us/layer "
              f"fused={ug_f_base-ug_f_fused:+.2f}us/layer | x40: nobar={(ug_f_base-ug_f_nobar)*40/1000:+.3f}ms "
              f"fused={(ug_f_base-ug_f_fused)*40/1000:+.3f}ms | out equal base/nobar={torch.equal(o_base,o_nobar)} "
              f"base/fused={torch.equal(o_base,o_fused)}")
        results[M] = dict(acc_b_exact=eq_b_full, acc_b_max_abs=max_abs_b,
                          acc_b_cos=cos_b, acc_b_ulp=ulp_max,
                          tail_e=(us_e_base, us_e_nobar, us_e_fused),
                          tail_g=(us_g_base, us_g_nobar, us_g_fused),
                          full_e=(us_f_base, us_f_nobar, us_f_fused),
                          full_g=(ug_f_base, ug_f_nobar, ug_f_fused))
    print("DONE")


if __name__ == "__main__":
    main()
