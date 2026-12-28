import os, sys, ctypes, torch, torch_musa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layer_utils import load_layer_tensors, make_inputs, cosine, rel_err_stats, H, E, I_TP
import qwen4_fast_moe as q3

print("loading weights...")
w13, s13, w2, s2 = load_layer_tensors(0, device='musa')

# BM8 production lib reference (read-only load)
bm8_path = "/workspace/qwen4_moe_plugin/track_a_fast_moe/libqwen4_fast_moe.so"
lib8 = ctypes.CDLL(bm8_path)
lib8.qwen4_fast_moe_launch.argtypes = q3._get_lib().qwen4_fast_moe_launch.argtypes
lib8.qwen4_fast_moe_launch.restype = ctypes.c_int

def ws_bm8(M, topk=8, E=256, H=2048, I=128, device='musa'):
    routes = M * topk; min_e = min(routes, E)
    max_padded = routes + 7 * min_e; max_blocks = max_padded // 8
    return dict(max_blocks=max_blocks,
                sorted_ids=torch.empty(max_blocks*8, dtype=torch.int32, device=device),
                expert_ids=torch.empty(max_blocks, dtype=torch.int32, device=device),
                num_padded=torch.empty(1, dtype=torch.int32, device=device),
                act=torch.empty(routes, I, dtype=torch.bfloat16, device=device),
                y=torch.empty(routes, H, dtype=torch.bfloat16, device=device))

def call_lib(lib, hidden, ids, w, out, ws, M, topk=8):
    stream = torch.musa.current_stream().musa_stream
    rc = lib.qwen4_fast_moe_launch(
        hidden.data_ptr(), ids.data_ptr(), w.data_ptr(),
        w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
        ws['sorted_ids'].data_ptr(), ws['expert_ids'].data_ptr(), ws['num_padded'].data_ptr(),
        ws['act'].data_ptr(), ws['y'].data_ptr(),
        int(M), int(topk), E, H, I_TP, 0, int(stream))
    return rc

for M in [1, 7, 8, 16, 31, 64]:
    hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
    out3 = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    ws3 = q3.allocate_workspace(M, 8, E, H, I_TP, device='musa')
    rc3 = q3.launch(hidden, ids, w, w13, s13, w2, s2, out3, ws=ws3)
    torch.musa.synchronize()
    out8 = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    ws8 = ws_bm8(M)
    rc8 = call_lib(lib8, hidden, ids, w, out8, ws8, M)
    torch.musa.synchronize()
    blocks3 = ws3['num_padded'].item() // 16
    blocks8 = ws8['num_padded'].item() // 8
    c = cosine(out3, out8)
    st = rel_err_stats(out3, out8)
    print(f"M={M:3d} rc3={rc3} rc8={rc8} blocks3={blocks3} blocks8={blocks8} finite={torch.isfinite(out3).all().item()} "
          f"cos={c:.8f} max_abs={st['max_abs']:.6f} mean_abs={st['mean_abs']:.6f} exact={torch.equal(out3,out8)}")
