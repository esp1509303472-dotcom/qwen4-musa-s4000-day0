import ctypes, os, sys, time, json
import torch, torch_musa
from layer_utils import load_layer_tensors, make_inputs, cosine, rel_err_stats, H, E, I_TP, N13

torch.set_num_threads(1)

ARGTYPES = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p]
DBG_ARGTYPES = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]

def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.qwen4_fast_moe_launch.argtypes = ARGTYPES
    lib.qwen4_fast_moe_launch.restype = ctypes.c_int
    lib.qwen4_fast_moe_debug.argtypes = DBG_ARGTYPES
    lib.qwen4_fast_moe_debug.restype = ctypes.c_int
    return lib

def workspace_sizes(M, topk=8, E=256, H=2048, I=128):
    routes = M * topk
    min_e = min(routes, E)
    max_padded = routes + 7 * min_e
    return max_padded // 8

def alloc_ws(M):
    mb = workspace_sizes(M)
    return dict(
        sorted_ids=torch.full((mb*8,), -1, dtype=torch.int32, device='musa'),
        expert_ids=torch.zeros((mb,), dtype=torch.int32, device='musa'),
        num_padded=torch.zeros((1,), dtype=torch.int32, device='musa'),
        act=torch.empty((M*8, 128), dtype=torch.bfloat16, device='musa'),
        y=torch.empty((M*8, 2048), dtype=torch.bfloat16, device='musa'),
    )

def launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws, which=None):
    stream = torch.musa.current_stream().musa_stream
    M = hidden.shape[0]
    wbf = 1 if w.dtype == torch.bfloat16 else 0
    if which is None:
        return lib.qwen4_fast_moe_launch(
            hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
            w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
            ws['sorted_ids'].data_ptr(), ws['expert_ids'].data_ptr(), ws['num_padded'].data_ptr(),
            ws['act'].data_ptr(), ws['y'].data_ptr(),
            M, 8, 256, 2048, 128, wbf, stream)
    return lib.qwen4_fast_moe_debug(
        hidden.data_ptr(), ids.data_ptr(), w.data_ptr(), w13.data_ptr(), s13.data_ptr(),
        w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
        ws['sorted_ids'].data_ptr(), ws['expert_ids'].data_ptr(), ws['num_padded'].data_ptr(),
        ws['act'].data_ptr(), ws['y'].data_ptr(),
        M, 8, 256, 2048, 128, wbf, stream, which)

def graph_time(lib, inputs, w13, s13, w2, s2, ws, M, n=50, warm=5):
    hidden, ids, w = inputs
    out = torch.empty((M, 2048), dtype=torch.bfloat16, device='musa')
    for _ in range(warm):
        launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws)
    torch.musa.synchronize()
    g = None
    for _ in range(10):
        try:
            g = torch.musa.MUSAGraph(); break
        except Exception:
            time.sleep(0.5)
    with torch.musa.graph(g):
        launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws)
    torch.musa.synchronize()
    for _ in range(warm):
        g.replay()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        g.replay()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1) / n, out

def time_fn(fn, n=100, warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1) / n

def main():
    paths = sys.argv[1:]
    libs = [(p, load_lib(p)) for p in paths]
    print("loading weights...", flush=True)
    w13, s13, w2, s2 = load_layer_tensors(0, device='musa')
    torch.musa.synchronize()
    for M in [3, 64, 192, 256]:
        hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
        ref = None
        for p, lib in libs:
            ws = alloc_ws(M)
            out = torch.empty((M, 2048), dtype=torch.bfloat16, device='musa')
            rc = launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws)
            torch.musa.synchronize()
            assert rc == 0, (p, rc)
            if ref is None:
                ref = out.clone()
                print(f"M={M} rc={rc} blocks={ws['num_padded'].item()//8}")
            else:
                neq = (out != ref).sum().item()
                maxd = (out.float() - ref.float()).abs().max().item()
                ninf = (~torch.isfinite(out)).sum().item()
                print(f"  {os.path.basename(p)}: exact_eq={neq==0} neq={neq} max_abs={maxd:.6g} cos={cosine(out, ref):.8f} nonfinite={ninf}")
    for M in [64, 192, 256, 3]:
        hidden, ids, w = make_inputs(M=M, top_k=8, seed=11, device='musa')
        for p, lib in libs:
            ws = alloc_ws(M)
            t, _ = graph_time(lib, (hidden, ids, w), w13, s13, w2, s2, ws, M, n=50, warm=8)
            print(f"GRAPH50 M={M:3d} {os.path.basename(p)}: {t*1000:8.2f} us/layer  40L={t*40:.3f} ms")
    for M in [192, 64, 256]:
        hidden, ids, w = make_inputs(M=M, top_k=8, seed=1, device='musa')
        for p, lib in libs:
            ws = alloc_ws(M)
            out = torch.empty((M, 2048), dtype=torch.bfloat16, device='musa')
            launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws)
            torch.musa.synchronize()
            ts = {}
            for i, nm in enumerate(['align', 'w13', 'w2', 'reduce']):
                launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws, which=0)
                torch.musa.synchronize()
                ts[nm] = time_fn(lambda i=i: launch(lib, hidden, ids, w, w13, s13, w2, s2, out, ws, which=i), n=100, warm=10)
            print(f"DBG M={M:3d} {os.path.basename(p)}: align={ts['align']*1000:.1f} w13={ts['w13']*1000:.1f} w2={ts['w2']*1000:.1f} reduce={ts['reduce']*1000:.1f} us")

if __name__ == '__main__':
    main()
