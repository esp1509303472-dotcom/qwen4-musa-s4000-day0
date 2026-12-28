import torch, torch_musa, ctypes, time, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layer_utils import (load_layer_tensors, make_inputs, cosine, rel_err_stats,
                         naive_moe, H, E, I_TP, N13)
from qwen4_fast_moe import fast_moe, launch, allocate_workspace, workspace_sizes, _get_lib
import S4000_ops, vllm._custom_ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

print("=== FastMoE single-warp SIMD WMMA BM16 verification & benchmark ===")
print(f"primary lib: {os.path.abspath('libqwen4_fast_moe.so')} (lane-packed fragment SMEM; required bf16x2 0x43004300u unpack)")
free, total = torch.musa.mem_get_info()
print(f"device: {torch.musa.get_device_properties(0).name}  mem_free={free/1e9:.2f}GB total={total/1e9:.2f}GB")
torch.manual_seed(0)
w13, s13, w2, s2 = load_layer_tensors(0, device='musa')
print("w13", tuple(w13.shape), w13.dtype, "| s13", tuple(s13.shape), s13.dtype)
print("w2 ", tuple(w2.shape), w2.dtype, "| s2 ", tuple(s2.shape), s2.dtype)

def run_baseline(hidden, topk_ids, topk_weights):
    M = hidden.shape[0]; top_k = topk_ids.shape[1]
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, 32, E, None)
    inter1 = torch.empty(M, top_k, N13, dtype=torch.bfloat16, device='musa')
    S4000_ops.fused_moe(hidden, w13, inter1, None, s13, topk_weights, topk_ids,
                        sorted_ids, expert_ids, num_post, False, top_k, True,
                        32, 32, 64, 1, 64, use_swigelu=False, num_tokens=M, expert_map=None)
    inter2 = torch.empty(M * top_k, I_TP, dtype=torch.bfloat16, device='musa')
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
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1) / n

lib = _get_lib()
lib.qwen4_fast_moe_debug.argtypes = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.qwen4_fast_moe_debug.restype = ctypes.c_int
lib8 = ctypes.CDLL("/workspace/qwen4_moe_plugin/track_a_fast_moe/libqwen4_fast_moe.so")
lib8.qwen4_fast_moe_launch.argtypes = lib.qwen4_fast_moe_launch.argtypes
lib8.qwen4_fast_moe_launch.restype = ctypes.c_int
lib8.qwen4_fast_moe_debug.argtypes = lib.qwen4_fast_moe_debug.argtypes
lib8.qwen4_fast_moe_debug.restype = ctypes.c_int

def ws_bm8(M):
    routes = M * 8; min_e = min(routes, E); mb = (routes + 7 * min_e) // 8
    return dict(sorted_ids=torch.empty(mb*8, dtype=torch.int32, device='musa'),
                expert_ids=torch.empty(mb, dtype=torch.int32, device='musa'),
                num_padded=torch.empty(1, dtype=torch.int32, device='musa'),
                act=torch.empty(routes, I_TP, dtype=torch.bfloat16, device='musa'),
                y=torch.empty(routes, H, dtype=torch.bfloat16, device='musa'))

print("\n=== 1. Numerical alignment vs S4000_ops W4A16 baseline + BM8 ===")
results = {}
for M in [192, 256, 64, 3]:
    hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
    ws = allocate_workspace(M, 8, E, H, I_TP, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    fast_moe(hidden, ids, w, w13, s13, w2, s2, out=out, ws=ws)
    torch.musa.synchronize()
    base = run_baseline(hidden, ids, w)
    torch.musa.synchronize()
    out8 = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    ws8 = ws_bm8(M); st = torch.musa.current_stream().musa_stream
    rc8 = lib8.qwen4_fast_moe_launch(
        hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), out8.data_ptr(), ws8['sorted_ids'].data_ptr(),
        ws8['expert_ids'].data_ptr(), ws8['num_padded'].data_ptr(), ws8['act'].data_ptr(),
        ws8['y'].data_ptr(), M, 8, E, H, I_TP, 0, st)
    torch.musa.synchronize()
    c = cosine(out, base); stt = rel_err_stats(out, base)
    cb = cosine(out, out8); stb = rel_err_stats(out, out8)
    rec = dict(M=M, cos_vs_base=c, **stt, cos_vs_bm8=cb, max_abs_vs_bm8=stb['max_abs'])
    line = (f"M={M:3d}: vs_S4000_ops cos={c:.7f} max_abs={stt['max_abs']:.6f} mean_abs={stt['mean_abs']:.6f} | "
            f"vs_BM8 cos={cb:.7f} max_abs={stb['max_abs']:.6f} rc8={rc8}")
    if M <= 64:
        ref = naive_moe(hidden, ids, w, w13, s13, w2, s2)
        torch.musa.synchronize()
        cn = cosine(out, ref); cb2 = cosine(base, ref)
        line += f" | vs_naive_fp32={cn:.7f} base_vs_naive={cb2:.7f}"
        rec['vs_naive'] = cn
    print(line); results[M] = rec
    assert c > 0.99995, f"cosine vs baseline below threshold at M={M}: {c}"
    assert torch.isfinite(out).all()

hidden, ids, w_bf = make_inputs(M=64, top_k=8, seed=3, device='musa', weights_dtype=torch.bfloat16)
_, _, w_f32 = make_inputs(M=64, top_k=8, seed=3, device='musa', weights_dtype=torch.float32)
ws = allocate_workspace(64, 8, E, H, I_TP, device='musa')
out = torch.empty(64, H, dtype=torch.bfloat16, device='musa')
fast_moe(hidden, ids, w_bf, w13, s13, w2, s2, out=out, ws=ws); torch.musa.synchronize()
base = run_baseline(hidden, ids, w_f32); torch.musa.synchronize()
cbf = cosine(out, base)
print(f"bf16 topk_weights M=64: cos={cbf:.7f} (weights_bf16 flag path)")
assert cbf > 0.99995

print("\n=== 2. Timing (100 iterations/layer) ===")
timing = {}
for M in [192, 256, 64, 3]:
    hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
    ws = allocate_workspace(M, 8, E, H, I_TP, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    fast_moe(hidden, ids, w, w13, s13, w2, s2, out=out, ws=ws); torch.musa.synchronize()
    stream = torch.musa.current_stream().musa_stream
    args3 = (hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
             w2.data_ptr(), s2.data_ptr(), out.data_ptr(), ws['sorted_ids'].data_ptr(),
             ws['expert_ids'].data_ptr(), ws['num_padded'].data_ptr(), ws['act'].data_ptr(),
             ws['y'].data_ptr(), M, 8, E, H, I_TP, 0, stream)
    def dbg(which, args=args3):
        return lib.qwen4_fast_moe_debug(*args, which)
    ts = {nm: time_fn(lambda i=i: dbg(i), n=100, warm=10) for i, nm in enumerate(['align','w13','w2','reduce'])}
    tf = time_fn(lambda: fast_moe(hidden, ids, w, w13, s13, w2, s2, out=out, ws=ws), n=100, warm=10)
    ws8 = ws_bm8(M); out8 = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    args8 = (hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
             w2.data_ptr(), s2.data_ptr(), out8.data_ptr(), ws8['sorted_ids'].data_ptr(),
             ws8['expert_ids'].data_ptr(), ws8['num_padded'].data_ptr(), ws8['act'].data_ptr(),
             ws8['y'].data_ptr(), M, 8, E, H, I_TP, 0, stream)
    lib8.qwen4_fast_moe_launch(*args8); torch.musa.synchronize()
    ts8 = {nm: time_fn(lambda i=i: lib8.qwen4_fast_moe_debug(*args8, i), n=100, warm=10) for i, nm in enumerate(['align','w13','w2','reduce'])}
    tf8 = time_fn(lambda: lib8.qwen4_fast_moe_launch(*args8), n=100, warm=10)
    blocks = ws['num_padded'].item() // 16
    blocks8 = ws8['num_padded'].item() // 8
    timing[M] = dict(full=tf, bm8_full=tf8, blocks=blocks, bm8_blocks=blocks8, **ts)
    print(f"M={M:3d} A3 blocks={blocks}: full={tf:.4f} ms/layer -> 40L={tf*40:.2f} ms | "
          f"BM8 blocks={blocks8}: full={tf8:.4f} ms/layer -> 40L={tf8*40:.2f} ms | ratio={tf/tf8:.3f}x")
    print(f"         A3 breakdown: align={ts['align']:.4f} w13={ts['w13']:.4f} w2={ts['w2']:.4f} reduce={ts['reduce']:.4f}")
    print(f"         BM8 breakdown: align={ts8['align']:.4f} w13={ts8['w13']:.4f} w2={ts8['w2']:.4f} reduce={ts8['reduce']:.4f}")

print("\n=== 3. MUSA Graph capture + 50 replays with mutated inputs ===")
graph_res = {}
for M in [192, 256, 64]:
    hidden, ids, w = make_inputs(M=M, top_k=8, seed=11, device='musa')
    ws = allocate_workspace(M, 8, E, H, I_TP, device='musa')
    out = torch.empty(M, H, dtype=torch.bfloat16, device='musa')
    fast_moe(hidden, ids, w, w13, s13, w2, s2, out=out, ws=ws); torch.musa.synchronize()
    ref = out.clone(); torch.musa.synchronize()
    g = None
    for attempt in range(10):
        try:
            g = torch.musa.MUSAGraph(); break
        except Exception as e:
            print("  graph/stream create retry:", e); time.sleep(1)
    with torch.musa.graph(g):
        fast_moe(hidden, ids, w, w13, s13, w2, s2, out=out, ws=ws)
    torch.musa.synchronize()
    out.zero_(); torch.musa.synchronize()
    g.replay(); torch.musa.synchronize()
    eq0 = torch.equal(out, ref)
    hidden2, ids2, w2w = make_inputs(M=M, top_k=8, seed=17, device='musa')
    hidden.copy_(hidden2); ids.copy_(ids2); w.copy_(w2w); torch.musa.synchronize()
    out.zero_(); torch.musa.synchronize()
    g.replay(); torch.musa.synchronize()
    fast_moe(hidden, ids, w, w13, s13, w2, s2, out=ref, ws=ws); torch.musa.synchronize()
    eq1 = torch.equal(out, ref); cos1 = cosine(out, ref)
    for _ in range(50):
        g.replay()
    torch.musa.synchronize()
    tg = time_fn(lambda: g.replay(), n=100, warm=10)
    graph_res[M] = dict(capture_equal=bool(eq0), mutated_equal=bool(eq1), mutated_cos=cos1, replay_ms=tg)
    print(f"M={M:3d}: capture replay exact={eq0}, mutated-input exact={eq1} cos={cos1:.7f}, "
          f"50 replays OK, graph replay={tg:.4f} ms/layer -> 40L={tg*40:.2f} ms")
    assert eq0 and eq1

print("\n=== SUMMARY ===")
print(json.dumps(dict(numerics={str(k): v for k, v in results.items()},
                      timing={str(k): v for k, v in timing.items()},
                      graph={str(k): v for k, v in graph_res.items()}), indent=2))
print("ALL CHECKS PASSED")
