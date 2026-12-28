import os, sys, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track_i_small as t
from layer_weights import LayerNonRoutedWeights, H, E, I_LOCAL

torch.musa.set_device(0)

def cos(a,b):
    af,bf=a.float(),b.float()
    return float((af*bf).sum()/(af.norm()*bf.norm()+1e-20))

def run_rank(rank, M, seed):
    lw = LayerNonRoutedWeights(rank=rank, device='musa')
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16).musa()
    routed = (torch.randn(M, H, generator=g) * 0.1).to(torch.bfloat16).musa()

    # baseline
    r_logits = torch.nn.functional.linear(x, lw.gate)
    gu = torch.nn.functional.linear(x, lw.gu)
    g_h, u_h = gu[:, :I_LOCAL], gu[:, I_LOCAL:]
    act_ref = torch.nn.functional.silu(g_h) * u_h
    gate_ref = torch.nn.functional.linear(x, lw.shared_gate)  # [M,1]
    down_ref = torch.nn.functional.linear(act_ref, lw.down)
    shared_ref = torch.sigmoid(gate_ref) * down_ref
    out_ref = routed + shared_ref

    # fused path (mimic plugin kernels)
    wf = lw.fused
    fused = torch.nn.functional.linear(x, wf)
    router_out = torch.empty(M, E, dtype=torch.bfloat16, device='musa')
    act_out = torch.empty(M, I_LOCAL, dtype=torch.bfloat16, device='musa')
    gate_out = torch.empty(M, dtype=torch.bfloat16, device='musa')
    t.post_gemm(fused, router_out, act_out, gate_out, router_n=E, inter_n=I_LOCAL)
    down_out = torch.nn.functional.linear(act_out, lw.down)
    out_fused = routed.clone()
    t.epilogue(out_fused, down_out, gate_out)
    torch.musa.synchronize()

    eq_r = torch.equal(router_out, r_logits)
    eq_a = torch.equal(act_out, act_ref)
    eq_g = torch.equal(gate_out, gate_ref[:, 0])
    eq_d = torch.equal(down_out, down_ref)
    eq_o = torch.equal(out_fused, out_ref)
    max_o = (out_fused.float() - out_ref.float()).abs().max().item()
    c = cos(out_fused, out_ref)
    print(f"rank={rank} M={M} seed={seed} router_eq={eq_r} act_eq={eq_a} gate_eq={eq_g} down_eq={eq_d} final_eq={eq_o} max_abs={max_o:.3e} cos={c:.9f}")
    return eq_r, eq_a, eq_o, max_o, c

all_ok = True
for rank in range(4):
    for M in (64, 192):
        for seed in (0, 1, 2):
            eq_r, eq_a, eq_o, max_o, c = run_rank(rank, M, seed)
            all_ok &= eq_r and eq_a and (eq_o or c > 0.999999)
print('ALL_OK', all_ok)
