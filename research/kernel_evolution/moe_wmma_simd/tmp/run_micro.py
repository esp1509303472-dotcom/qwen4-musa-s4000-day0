import torch, torch_musa, ctypes, time
lib=ctypes.CDLL('./libmicro.so')
lib.launch_mma.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p]
lib.launch_unpack.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
def tm(fn,n=20,warm=5):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1)/n
inp=torch.randn(16*80+64*80,dtype=torch.bfloat16,device='musa')
out=torch.zeros(128*512,dtype=torch.float32,device='musa')
st=torch.musa.current_stream().musa_stream
for blocks in [1,64,192,320]:
    for all128 in [0,1]:
        iters=2000
        t=tm(lambda: lib.launch_mma(inp.data_ptr(),out.data_ptr(),blocks,iters,all128,st),n=10,warm=3)
        mma=blocks*iters*4
        print(f"mma blocks={blocks} all128={all128}: t={t:.4f} ms, mma/s={mma/t/1e6:.2f}M, per-SM mma/cycle={mma/(t*1e-3*1.79e9*min(blocks,64)):.3f}")
# unpack
inw=torch.randint(0,2**31-1,(128,),dtype=torch.int32,device='musa')
sc=torch.ones(128,dtype=torch.float32,device='musa')
outu=torch.zeros(128,dtype=torch.int32,device='musa')
for blocks in [64,192,320,512]:
    iters=2000
    t=tm(lambda: lib.launch_unpack(inw.data_ptr(),sc.data_ptr(),outu.data_ptr(),blocks,iters,st),n=10,warm=3)
    words=blocks*128*iters
