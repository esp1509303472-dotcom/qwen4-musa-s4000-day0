import torch, torch_musa, ctypes, time
print("torch musa init...")
free,total = torch.musa.mem_get_info()
print(f"mem free={free/1e9:.2f}GB total={total/1e9:.2f}GB")
lib = ctypes.CDLL('./libmicrobench.so')
lib.launch_bw.argtypes=[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.launch_fma.argtypes=[ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.launch_lds.argtypes=[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def time_calls(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    ev0=torch.musa.Event(enable_timing=True); ev1=torch.musa.Event(enable_timing=True)
    ev0.record()
    for _ in range(n): fn()
    ev1.record(); torch.musa.synchronize()
    return ev0.elapsed_time(ev1)/n/1000.0  # seconds

stream = torch.musa.current_stream().musa_stream
# 128MB buffer
nbytes = 128*1024*1024
buf = torch.empty(nbytes//16, 4, dtype=torch.int32, device='musa')
out = torch.zeros(4, dtype=torch.float32, device='musa')
n4 = nbytes//16
for blocks, threads in [(64*4, 256), (64*8, 256), (64*16, 128), (256, 512)]:
    t = time_calls(lambda: lib.launch_bw(buf.data_ptr(), out.data_ptr(), n4, 1, blocks, threads, stream), n=10)
    print(f"BW blocks={blocks} threads={threads}: {t*1e3:.3f} ms  {nbytes/t/1e9:.1f} GB/s")
# FMA
for blocks, threads in [(64*4, 256), (64*8, 256), (64*16, 128), (64*4, 512)]:
    iters=20000
    t = time_calls(lambda: lib.launch_fma(out.data_ptr(), iters, blocks, threads, stream), n=5)
    # each thread 8 FMA per iter
    flops = blocks*threads*iters*8*2
    print(f"FMA blocks={blocks} threads={threads}: {t*1e3:.3f} ms  {flops/t/1e12:.2f} TFLOP/s")
# LDS
inp = torch.randn(8*64, dtype=torch.float32, device='musa')
for blocks, threads in [(64*4, 128), (64*8, 256)]:
    iters=20000
    t = time_calls(lambda: lib.launch_lds(inp.data_ptr(), out.data_ptr(), iters, blocks, threads, stream), n=5)
    loads = blocks*threads*iters*8
    print(f"LDS blocks={blocks} threads={threads}: {t*1e3:.3f} ms  {loads/t/1e9:.1f} Gload/s  ({loads*4/t/1e9:.1f} GB/s)")
