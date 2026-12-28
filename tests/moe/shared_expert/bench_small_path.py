"""GPU2 timing: shared-expert fused small path vs baseline (real TP4 weights, M=64/192)."""
from __future__ import annotations
import os, sys, time, torch
TRACK = os.path.dirname(os.path.abspath(__file__))
if TRACK not in sys.path:
    sys.path.insert(0, TRACK)
import track_i_small as tsmall
from layer_weights import LayerNonRoutedWeights, H, E, I_LOCAL

torch.musa.set_device(0)


def cos64(a, b):
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


def baseline_small(x, lw, routed):
    r_logits = torch.nn.functional.linear(x, lw.gate)
    gu = torch.nn.functional.linear(x, lw.gu)
    g, u = gu[:, :I_LOCAL], gu[:, I_LOCAL:]
    act = torch.nn.functional.silu(g) * u
    gate = torch.nn.functional.linear(x, lw.shared_gate)
    down = torch.nn.functional.linear(act, lw.down)
    shared = torch.sigmoid(gate) * down
    out = routed + shared
    return r_logits, out


def fused_small(x, lw, wf, scratch, routed_out):
    fused = torch.nn.functional.linear(x, wf)
    tsmall.post_gemm(fused, scratch['router'], scratch['act'], scratch['gate'],
                     router_n=E, inter_n=I_LOCAL)
    down = torch.nn.functional.linear(scratch['act'], lw.down)
    tsmall.epilogue(routed_out, down, scratch['gate'])
    return scratch['router'], routed_out


def time_loop(fn, iters=300, warmup=30):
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
    return e0.elapsed_time(e1) / iters


def main():
    lw = LayerNonRoutedWeights(rank=0, device='musa')
    wf = lw.fused
    gen = torch.Generator(device='cpu').manual_seed(7)
    for M in (64, 192):
        x = (torch.randn(M, H, generator=gen) * 0.5).to(torch.bfloat16).musa().contiguous()
        routed = (torch.randn(M, H, generator=gen) * 0.1).to(torch.bfloat16).musa().contiguous()
        routed_out = routed.clone()
        scratch = {
            'router': torch.empty(M, E, dtype=torch.bfloat16, device='musa'),
            'act': torch.empty(M, I_LOCAL, dtype=torch.bfloat16, device='musa'),
            'gate': torch.empty(M, dtype=torch.bfloat16, device='musa'),
        }
        r_ref, out_ref = baseline_small(x, lw, routed)
        r_f, out_f = fused_small(x, lw, wf, scratch, routed_out.clone())
        torch.musa.synchronize()
        assert torch.equal(r_f, r_ref), "router mismatch"
        bit = torch.equal(out_f, out_ref)
        print(f"M={M} numerics: router_bit={torch.equal(r_f, r_ref)} final_bit={bit} "
              f"max_abs={(out_f.float()-out_ref.float()).abs().max().item():.3e} cos64={cos64(out_f,out_ref):.12f}")
        base_ms = time_loop(lambda: baseline_small(x, lw, routed))
        fused_ms = time_loop(lambda: fused_small(x, lw, wf, scratch, routed_out))
        # note: fused modifies routed_out in-place each iter; timing unaffected
        print(f"M={M} small-path: baseline={base_ms*1000:.2f} us  fused={fused_ms*1000:.2f} us  "
              f"delta={((base_ms-fused_ms)*1000):.2f} us/layer  x41={((base_ms-fused_ms)*41):.3f} ms/step  "
              f"speedup={base_ms/fused_ms:.2f}x")
    print("done, mem MB", torch.musa.memory_allocated()/1e6, "peak", torch.musa.max_memory_allocated()/1e6)


if __name__ == "__main__":
    main()
