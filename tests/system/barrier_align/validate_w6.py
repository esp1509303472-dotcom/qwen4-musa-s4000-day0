import ctypes, os, sys, time
import torch
assert torch.musa.is_available(), "no musa"
torch.musa.set_device(0)
dev = torch.device("musa")
M, RN, IN, K = 8, 256, 128, 8
stride = 520
def load(path):
    lib = ctypes.CDLL(path)
    lib.qwen4_track_w_router_post_gemm_launch.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    lib.qwen4_track_w_router_post_gemm_launch.restype = ctypes.c_int
    return lib
orig = load("/workspace/qwen4_moe_plugin/track_w_router_fusion/build/libqwen4_track_w_router.so")
pat  = load("/workspace/qwen4_moe_plugin/wave6_dummy_smem/build/libqwen4_track_w_router_w6.so")
barlib = ctypes.CDLL("/workspace/qwen4_moe_plugin/track_hh_hc_retile/libbar_test.so")
barlib.launch_bar.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
barlib.launch_bar.restype = ctypes.c_int
torch.manual_seed(0)
fused = torch.randn(M, stride, device=dev, dtype=torch.bfloat16)
outs = {}
for name, lib in (("orig", orig), ("pat", pat)):
    r = torch.empty(M, RN, device=dev, dtype=torch.bfloat16)
    a = torch.empty(M, IN, device=dev, dtype=torch.bfloat16)
    g = torch.empty(M, device=dev, dtype=torch.bfloat16)
    w = torch.empty(M, K, device=dev, dtype=torch.float32)
    ids = torch.empty(M, K, device=dev, dtype=torch.int32)
    outs[name] = [r, a, g, w, ids]
barout = torch.empty(64, device=dev, dtype=torch.float32)
def stream_ptr(): return int(torch.musa.current_stream().musa_stream)
def launch(lib, o):
    rc = lib.qwen4_track_w_router_post_gemm_launch(fused.data_ptr(), o[0].data_ptr(), o[1].data_ptr(), o[2].data_ptr(), o[3].data_ptr(), o[4].data_ptr(), 0, M, RN, IN, stride, K, 1, ctypes.c_void_p(stream_ptr()))
    assert rc == 0, rc
# correctness warmup/compare
launch(orig, outs["orig"]); launch(pat, outs["pat"]); torch.musa.synchronize()
for nm, t in zip(("router","act","gate","w","ids"), zip(outs["orig"], outs["pat"])):
    a,b = t
    print(f"bitwise {nm}: equal={torch.equal(a,b)} maxdiff={(a.float()-b.float()).abs().max().item()}")
print("launch_bar rc=", barlib.launch_bar(2, barout.data_ptr(), 1000, ctypes.c_void_p(stream_ptr())))
torch.musa.synchronize()
def measure(lib, o, pairs=20, reps=50, tries=3):
    def fn():
        for _ in range(pairs):
            barlib.launch_bar(2, barout.data_ptr(), 1000, ctypes.c_void_p(stream_ptr()))
            launch(lib, o)
    fn(); torch.musa.synchronize()
    gp = torch.musa.MUSAGraph()
    with torch.musa.graph(gp):
        fn()
    ts = []
    for _ in range(tries):
        e0 = torch.musa.Event(enable_timing=True); e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(reps): gp.replay()
        e1.record(); torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1)*1000.0/reps)
    return min(ts)
to = measure(orig, outs["orig"]); tp = measure(pat, outs["pat"])
# bar-only reference: pairs=20 barrier launches (same count) and W-only 20 launches
def measure_bar(pairs=20, reps=50):
    def fn():
        for _ in range(pairs): barlib.launch_bar(2, barout.data_ptr(), 1000, ctypes.c_void_p(stream_ptr()))
    fn(); torch.musa.synchronize(); gp=torch.musa.MUSAGraph()
    with torch.musa.graph(gp): fn()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True); e0.record()
    for _ in range(reps): gp.replay()
    e1.record(); torch.musa.synchronize(); return e0.elapsed_time(e1)*1000.0/reps
tb = measure_bar()
print(f"graph20pairs=40 kernels: ORIG(barrier<->non) {to:.2f} us/replay; PATCHED(barrier<->barrier) {tp:.2f} us/replay; saved {to-tp:.2f} us across 39 transitions ({(to-tp)/39:.2f} us/transition); bar-only20 {tb:.2f} us")
