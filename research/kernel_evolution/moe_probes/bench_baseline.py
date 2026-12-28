import torch, torch_musa, time, json
from layer_utils import load_layer_tensors, make_inputs, cosine, rel_err_stats, naive_moe, H, E, I_TP, N13
import S4000_ops
import vllm._custom_ops  # register torch.ops._C/_moe_C
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

torch.manual_seed(0)
print("loading actual layer0 tensors (rank0 TP4)...")
w13, s13, w2, s2 = load_layer_tensors(0, device='musa')
print("shapes:", w13.shape, w13.dtype, s13.shape, s13.dtype, w2.shape, w2.dtype, s2.shape, s2.dtype)
print("contig:", w13.is_contiguous(), s13.is_contiguous(), w2.is_contiguous(), s2.is_contiguous())

def sum_topk(inter3, out):
    torch.ops._moe_C.moe_sum(inter3, out, None, None)

def run_s4000(hidden, topk_ids, topk_weights, block_m=32, return_inter=False):
    M = hidden.shape[0]; top_k = topk_ids.shape[1]
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_m, E, None)
    inter1 = torch.empty(M, top_k, N13, dtype=torch.bfloat16, device='musa')
    S4000_ops.fused_moe(hidden, w13, inter1, None, s13, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, False, top_k, True,
                        block_m, 32, 64, 1, 64, use_swigelu=False, num_tokens=M, expert_map=None)
    inter2 = torch.empty(M*top_k, I_TP, dtype=torch.bfloat16, device='musa')
    # silu_and_mul
    torch.ops._C.silu_and_mul(inter2, inter1.view(-1, N13))
    inter3 = torch.empty(M, top_k, H, dtype=torch.bfloat16, device='musa')
    S4000_ops.fused_moe(inter2, w2, inter3, None, s2, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, True, 1, True,
                        block_m, 32, 64, 1, 64, use_swigelu=False, num_tokens=M, expert_map=None)
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    sum_topk(inter3, out)
    if return_inter:
        return out, sorted_ids, expert_ids, num_post
    return out

for M in [192]:
    hidden, topk_ids, topk_weights = make_inputs(M=M, top_k=8, seed=1, device='musa')
    out, sorted_ids, expert_ids, num_post = run_s4000(hidden, topk_ids, topk_weights, return_inter=True)
    torch.musa.synchronize()
    cnt = torch.bincount(topk_ids.flatten().long(), minlength=E)
    nb8 = ((cnt + 7)//8).sum().item()
    nb32 = num_post.item()//32
    print(f"M={M}: num_post(M32)={num_post.item()} blocks32={nb32} blocks_M8={nb8} padded_rows_M8={nb8*8} routes={M*8}")
    ref = naive_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2)
    torch.musa.synchronize()
    print(f"baseline vs naive: cos={cosine(out, ref):.7f} stats={rel_err_stats(out, ref)}")
    print("out sample", out[0,:6].float().tolist(), "ref", ref[0,:6].float().tolist())

    # Timing
    def time_fn(fn, n=50, warm=5):
        for _ in range(warm): fn()
        torch.musa.synchronize()
        ev0=torch.musa.Event(enable_timing=True); ev1=torch.musa.Event(enable_timing=True)
        ev0.record()
        for _ in range(n): fn()
        ev1.record(); torch.musa.synchronize()
        return ev0.elapsed_time(ev1)/n
    t_full = time_fn(lambda: run_s4000(hidden, topk_ids, topk_weights))
    # breakdown single components
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, 32, E, None)
    inter1 = torch.empty(M, 8, N13, dtype=torch.bfloat16, device='musa')
    inter2 = torch.empty(M*8, I_TP, dtype=torch.bfloat16, device='musa')
    inter3 = torch.empty(M, 8, H, dtype=torch.bfloat16, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    t_align = time_fn(lambda: moe_align_block_size(topk_ids, 32, E, None), n=100)
    t_w13 = time_fn(lambda: S4000_ops.fused_moe(hidden, w13, inter1, None, s13, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, False, 8, True, 32,32,64,1,64, use_swigelu=False, num_tokens=M), n=100)
    t_act = time_fn(lambda: torch.ops._C.silu_and_mul(inter2, inter1.view(-1, N13)), n=100)
    t_w2 = time_fn(lambda: S4000_ops.fused_moe(inter2, w2, inter3, None, s2, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, True, 1, True, 32,32,64,1,64, use_swigelu=False, num_tokens=M), n=100)
    t_sum = time_fn(lambda: sum_topk(inter3, out), n=100)
    print(f"timing M={M}: full={t_full*1000:.3f}ms/iter | align={t_align*1000:.4f} w13={t_w13*1000:.3f} act={t_act*1000:.4f} w2={t_w2*1000:.3f} sum={t_sum*1000:.4f} (sum={((t_align+t_w13+t_act+t_w2+t_sum)*1000):.3f})")
    print(f"40-layer x full = {t_full*40:.2f} ms")
