import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track_i_small as t

torch.musa.set_device(0)
M = 192
E = 256
H = 2048
I = 128
stride = 528
g = torch.Generator(device='cpu').manual_seed(123)
x = torch.randn(M, H, generator=g).to(torch.bfloat16).musa()
w_r = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16).musa()
w_gu = (torch.randn(2 * I, H, generator=g) * 0.02).to(torch.bfloat16).musa()
w_g = (torch.randn(1, H, generator=g) * 0.02).to(torch.bfloat16).musa()
w_down = (torch.randn(H, I, generator=g) * 0.02).to(torch.bfloat16).musa()
w_fused = torch.zeros(stride, H, dtype=torch.bfloat16, device='musa')
w_fused[:E].copy_(w_r)
w_fused[E:E + 2 * I].copy_(w_gu)
w_fused[E + 2 * I:E + 2 * I + 1].copy_(w_g)
w_fused = w_fused.contiguous()

# baseline
r_logits = torch.nn.functional.linear(x, w_r)
gu = torch.nn.functional.linear(x, w_gu)
gate_ref = torch.nn.functional.linear(x, w_g)[:, 0].contiguous()
g_ref, u_ref = gu[:, :I], gu[:, I:]
act_ref = torch.nn.functional.silu(g_ref) * u_ref
down_ref = torch.nn.functional.linear(act_ref, w_down)
shared_ref = torch.sigmoid(gate_ref.unsqueeze(1)) * down_ref
routed = torch.randn(M, H, device='musa').to(torch.bfloat16)
out_ref = routed + shared_ref

# fused
fused = torch.nn.functional.linear(x, w_fused)
router_out = torch.empty(M, E, dtype=torch.bfloat16, device='musa')
act_out = torch.empty(M, I, dtype=torch.bfloat16, device='musa')
gate_out = torch.empty(M, dtype=torch.bfloat16, device='musa')
t.post_gemm(fused, router_out, act_out, gate_out, router_n=E, inter_n=I)
down_out = torch.nn.functional.linear(act_out, w_down)
routed_out = routed.clone()
t.epilogue(routed_out, down_out, gate_out)
torch.musa.synchronize()

def stats(name, a, b):
    af, bf = a.float(), b.float()
    cos = float((af*bf).sum() / (af.norm()*bf.norm() + 1e-12))
    diff = (af-bf).abs()
    print(f"{name}: bit_equal={torch.equal(a,b)} max_abs={diff.max().item():.6e} mean_abs={diff.mean().item():.6e} cos={cos:.9f} neq={(a!=b).sum().item()}/{a.numel()}")
    if not torch.equal(a,b):
        row = (a!=b).nonzero()[0].tolist()
        print("  first diff idx", row, "fw", a[tuple(row)].float().item(), "ref", b[tuple(row)].float().item())

stats('router_logits', router_out, r_logits)
stats('act', act_out, act_ref)
stats('gate', gate_out, gate_ref)
stats('down', down_out, down_ref)
stats('final', routed_out, out_ref)
