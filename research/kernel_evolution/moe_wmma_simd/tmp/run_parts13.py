import sys, os, ctypes, torch, torch_musa
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_a3_wmma_simd')
from layer_utils import load_layer_tensors, make_inputs, H, E, I_TP
w13,s13,w2,s2=load_layer_tensors(0,device='musa')
lib=ctypes.CDLL(sys.argv[1])
lib.qwen4_fast_moe_launch.argtypes=[ctypes.c_void_p]*13+[ctypes.c_int]*5+[ctypes.c_int,ctypes.c_void_p]
lib.qwen4_fast_moe_debug.argtypes=[ctypes.c_void_p]*13+[ctypes.c_int]*5+[ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
def tm(fn,n=100,warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1)/n
M=192
hidden,ids,w=make_inputs(M=M,top_k=8,seed=1,device='musa')
mb=(M*8+15*min(M*8,E))//16
ws=dict(sorted_ids=torch.empty(mb*16,dtype=torch.int32,device='musa'),expert_ids=torch.empty(mb,dtype=torch.int32,device='musa'),
        num_padded=torch.empty(1,dtype=torch.int32,device='musa'),act=torch.empty(M*8,I_TP,dtype=torch.bfloat16,device='musa'),
        y=torch.empty(M*8,H,dtype=torch.bfloat16,device='musa'))
out=torch.empty(M,H,dtype=torch.bfloat16,device='musa')
st=torch.musa.current_stream().musa_stream
args=(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),
      ws['sorted_ids'].data_ptr(),ws['expert_ids'].data_ptr(),ws['num_padded'].data_ptr(),ws['act'].data_ptr(),ws['y'].data_ptr(),
      M,8,E,H,I_TP,0,st)
lib.qwen4_fast_moe_debug(*args,0); lib.qwen4_fast_moe_debug(*args,1); torch.musa.synchronize()
t=tm(lambda: lib.qwen4_fast_moe_debug(*args,1))
print(f"{os.path.basename(sys.argv[1])}: w13={t:.4f} ms")
