import sys, os, ctypes, torch, torch_musa
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_a3_wmma_simd')
from layer_utils import load_layer_tensors, make_inputs, cosine, rel_err_stats, H, E, I_TP
import qwen4_fast_moe as q3
w13,s13,w2,s2=load_layer_tensors(0,device='musa')
so=sys.argv[1]; M=int(sys.argv[2]) if len(sys.argv)>2 else 192
lib=ctypes.CDLL(so)
base_args=q3._get_lib().qwen4_fast_moe_launch.argtypes
lib.qwen4_fast_moe_launch.argtypes=base_args; lib.qwen4_fast_moe_launch.restype=ctypes.c_int
lib.qwen4_fast_moe_debug.argtypes=[ctypes.c_void_p]*13+[ctypes.c_int]*5+[ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
def tm(fn,n=100,warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    e0=torch.musa.Event(enable_timing=True); e1=torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.musa.synchronize()
    return e0.elapsed_time(e1)/n
lib8=ctypes.CDLL('/workspace/qwen4_moe_plugin/track_a_fast_moe/libqwen4_fast_moe.so')
lib8.qwen4_fast_moe_launch.argtypes=base_args; lib8.qwen4_fast_moe_launch.restype=ctypes.c_int
for M in [int(x) for x in (sys.argv[3].split(',') if len(sys.argv)>3 else ['8','192'])]:
    hidden,ids,w=make_inputs(M=M,top_k=8,seed=1,device='musa')
    ws3=q3.allocate_workspace(M,8,E,H,I_TP,device='musa')
    out=torch.empty(M,H,dtype=torch.bfloat16,device='musa')
    mb8=(M*8+7*min(M*8,E))//8
    ws8=dict(sorted_ids=torch.empty(mb8*8,dtype=torch.int32,device='musa'),expert_ids=torch.empty(mb8,dtype=torch.int32,device='musa'),
             num_padded=torch.empty(1,dtype=torch.int32,device='musa'),act=torch.empty(M*8,I_TP,dtype=torch.bfloat16,device='musa'),
             y=torch.empty(M*8,H,dtype=torch.bfloat16,device='musa'))
    out8=torch.empty(M,H,dtype=torch.bfloat16,device='musa')
    st=torch.musa.current_stream().musa_stream
    args=(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),
          ws3['sorted_ids'].data_ptr(),ws3['expert_ids'].data_ptr(),ws3['num_padded'].data_ptr(),ws3['act'].data_ptr(),ws3['y'].data_ptr(),
          M,8,E,H,I_TP,0,st)
    args8=(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out8.data_ptr(),
           ws8['sorted_ids'].data_ptr(),ws8['expert_ids'].data_ptr(),ws8['num_padded'].data_ptr(),ws8['act'].data_ptr(),ws8['y'].data_ptr(),
           M,8,E,H,I_TP,0,st)
    rc=lib.qwen4_fast_moe_launch(*args); torch.musa.synchronize()
    rc8=lib8.qwen4_fast_moe_launch(*args8); torch.musa.synchronize()
    c=cosine(out,out8); stt=rel_err_stats(out,out8)
    if M>=192:
        ts=[tm(lambda i=i: lib.qwen4_fast_moe_debug(*args,i)) for i in range(4)]
        tf=tm(lambda: lib.qwen4_fast_moe_launch(*args))
        tf8=tm(lambda: lib8.qwen4_fast_moe_launch(*args8))
        print(f"{os.path.basename(so)} M={M}: rc={rc} blocks={ws3['num_padded'].item()//16} cos={c:.8f} max_abs={stt['max_abs']:.5f} full={tf:.4f} (40L={tf*40:.2f}) align={ts[0]:.4f} w13={ts[1]:.4f} w2={ts[2]:.4f} red={ts[3]:.4f} vs BM8={tf8:.4f} speedup={tf8/tf:.3f}x")
    else:
        print(f"{os.path.basename(so)} M={M}: rc={rc} cos={c:.8f} max_abs={stt['max_abs']:.5f} finite={torch.isfinite(out).all().item()}")
