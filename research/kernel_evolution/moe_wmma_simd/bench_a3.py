import os, sys, ctypes, torch, torch_musa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layer_utils import load_layer_tensors, make_inputs, cosine, H, E, I_TP
import qwen4_fast_moe as q3

print("loading weights...")
w13, s13, w2, s2 = load_layer_tensors(0, device='musa')
lib3 = q3._get_lib()
lib3.qwen4_fast_moe_debug.argtypes = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib3.qwen4_fast_moe_debug.restype = ctypes.c_int
lib8 = ctypes.CDLL("/workspace/qwen4_moe_plugin/track_a_fast_moe/libqwen4_fast_moe.so")
lib8.qwen4_fast_moe_launch.argtypes = lib3.qwen4_fast_moe_launch.argtypes
lib8.qwen4_fast_moe_launch.restype = ctypes.c_int
lib8.qwen4_fast_moe_debug.argtypes = lib3.qwen4_fast_moe_debug.argtypes
lib8.qwen4_fast_moe_debug.restype = ctypes.c_int

def tm(fn, n=100, warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1) / n

def ws_bm8(M, topk=8, E=256, H=2048, I=128, device='musa'):
    routes = M * topk; min_e = min(routes, E)
    max_blocks = (routes + 7 * min_e) // 8
    return dict(max_blocks=max_blocks,
                sorted_ids=torch.empty(max_blocks*8, dtype=torch.int32, device=device),
                expert_ids=torch.empty(max_blocks, dtype=torch.int32, device=device),
                num_padded=torch.empty(1, dtype=torch.int32, device=device),
                act=torch.empty(routes, I, dtype=torch.bfloat16, device=device),
                y=torch.empty(routes, H, dtype=torch.bfloat16, device=device))

for M in [192, 256, 64, 3]:
    hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
    ws3 = q3.allocate_workspace(M, 8, E, H, I_TP, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    ws8 = ws_bm8(M)
    out8 = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    stream = torch.musa.current_stream().musa_stream
    args3 = (hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
             w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
             ws3['sorted_ids'].data_ptr(), ws3['expert_ids'].data_ptr(), ws3['num_padded'].data_ptr(),
             ws3['act'].data_ptr(), ws3['y'].data_ptr(), M, 8, E, H, I_TP, 0, stream)
    args8 = (hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
             w2.data_ptr(), s2.data_ptr(), out8.data_ptr(),
             ws8['sorted_ids'].data_ptr(), ws8['expert_ids'].data_ptr(), ws8['num_padded'].data_ptr(),
             ws8['act'].data_ptr(), ws8['y'].data_ptr(), M, 8, E, H, I_TP, 0, stream)
    assert lib3.qwen4_fast_moe_launch(*args3) == 0
    assert lib8.qwen4_fast_moe_launch(*args8) == 0
    torch.musa.synchronize()
    c = cosine(out, out8)
    ts3 = [tm(lambda i=i: lib3.qwen4_fast_moe_debug(*args3, i)) for i in range(4)]
    tf3 = tm(lambda: lib3.qwen4_fast_moe_launch(*args3))
    ts8 = [tm(lambda i=i: lib8.qwen4_fast_moe_debug(*args8, i)) for i in range(4)]
    tf8 = tm(lambda: lib8.qwen4_fast_moe_launch(*args8))
    b3 = ws3['num_padded'].item() // 16
    b8 = ws8['num_padded'].item() // 8
    print(f"M={M:3d}: BM16 blocks={b3} full={tf3:.4f}ms (40L={tf3*40:.2f}) align={ts3[0]:.4f} w13={ts3[1]:.4f} w2={ts3[2]:.4f} red={ts3[3]:.4f} cos_vs_bm8={c:.7f}")
    print(f"       BM8  blocks={b8} full={tf8:.4f}ms (40L={tf8*40:.2f}) align={ts8[0]:.4f} w13={ts8[1]:.4f} w2={ts8[2]:.4f} red={ts8[3]:.4f} | speedup={tf8/tf3:.3f}x")
