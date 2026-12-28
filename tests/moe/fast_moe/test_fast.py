import torch, torch_musa, time, json, sys
from layer_utils import load_layer_tensors, make_inputs, cosine, rel_err_stats, naive_moe, H, E, I_TP, N13
from qwen4_fast_moe import fast_moe, allocate_workspace, workspace_sizes
import vllm._custom_ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
import S4000_ops

torch.manual_seed(0)
w13, s13, w2, s2 = load_layer_tensors(0, device='musa')

def run_baseline(hidden, topk_ids, topk_weights):
    M = hidden.shape[0]; top_k = topk_ids.shape[1]
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, 32, E, None)
    inter1 = torch.empty(M, top_k, N13, dtype=torch.bfloat16, device='musa')
    S4000_ops.fused_moe(hidden, w13, inter1, None, s13, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, False, top_k, True,
                        32, 32, 64, 1, 64, use_swigelu=False, num_tokens=M, expert_map=None)
    inter2 = torch.empty(M*top_k, I_TP, dtype=torch.bfloat16, device='musa')
    torch.ops._C.silu_and_mul(inter2, inter1.view(-1, N13))
    inter3 = torch.empty(M, top_k, H, dtype=torch.bfloat16, device='musa')
    S4000_ops.fused_moe(inter2, w2, inter3, None, s2, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, True, 1, True,
                        32, 32, 64, 1, 64, use_swigelu=False, num_tokens=M, expert_map=None)
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    torch.ops._moe_C.moe_sum(inter3, out, None, None)
    return out

def time_fn(fn, n=100, warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1)/n  # ms

for M, top_k in [(192,8),(64,8),(1,8),(7,8),(8,8),(31,8)]:
    hidden, topk_ids, topk_weights = make_inputs(M=M, top_k=top_k, seed=1, device='musa')
    ws = allocate_workspace(M, top_k, E, H, I_TP, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    fast_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2, out=out, ws=ws)
    torch.musa.synchronize()
    base = run_baseline(hidden, topk_ids, topk_weights)
    torch.musa.synchronize()
    print(f"\nM={M} topk={top_k}: fast vs S4000_ops baseline cos={cosine(out, base):.7f} stats={rel_err_stats(out, base)}")
    print(f"   max_abs={float((out.float()-base.float()).abs().max()):.6f} mean_abs={float((out.float()-base.float()).abs().mean()):.6f}")
    if M <= 64:
        ref = naive_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2)
        torch.musa.synchronize()
        print(f"   fast vs naive fp32 cos={cosine(out, ref):.7f}  base vs naive cos={cosine(base, ref):.7f}")
    if M in (192,64):
        t_fast = time_fn(lambda: fast_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2, out=out, ws=ws), n=100)
        t_base = time_fn(lambda: run_baseline(hidden, topk_ids, topk_weights), n=50)
        print(f"   timing: fast={t_fast:.4f} ms/layer -> 40L={t_fast*40:.2f} ms | baseline={t_base:.4f} ms/layer -> 40L={t_base*40:.2f} ms | speedup={t_base/t_fast:.2f}x")
