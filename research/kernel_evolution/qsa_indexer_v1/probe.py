import os, time, torch
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0")
print("dev", torch.cuda.get_device_name(0), torch.cuda.current_device())
print("has musa", hasattr(torch,'musa'))
import triton, triton.language as tl
from vllm.triton_utils import HAS_TRITON, tl as vtl, triton as vtriton
print("triton", triton.__version__, HAS_TRITON)

@triton.jit
def add_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK)
    m=offs<n
    x=tl.load(x_ptr+offs,mask=m); tl.store(y_ptr+offs,x+1,mask=m)
x=torch.arange(1024,device='musa',dtype=torch.int32)
y=torch.empty_like(x)
add_k[(4,)](x,y,1024,BLOCK=256)
torch.musa.synchronize(); print("triton ok", int(y[-1]))

# topk bench
for M,K in [(192,17408),(192,10336),(64,17408),(256,17408)]:
    torch.manual_seed(0)
    logits=torch.randn((M,K),device='musa',dtype=torch.float32)
    # warm
    for _ in range(2):
        v,i=torch.topk(logits,512,dim=-1,largest=True,sorted=True)
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        v,i=torch.topk(logits,512,dim=-1,largest=True,sorted=True)
    e.record(); torch.musa.synchronize()
    print(f"topk M={M} K={K}: {s.elapsed_time(e)/10:.4f} ms")
    # graph capture topk
    global _out_v,_out_i
    _out_v=torch.empty((M,512),device='musa',dtype=torch.float32)
    _out_i=torch.empty((M,512),device='musa',dtype=torch.int64)
    torch.topk(logits,512,dim=-1,largest=True,sorted=True,out=(_out_v,_out_i))
    torch.musa.synchronize()
    try:
        g=torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            torch.topk(logits,512,dim=-1,largest=True,sorted=True,out=(_out_v,_out_i))
        torch.musa.synchronize()
        print("  topk graph capture OK")
    except Exception as ex:
        print("  topk graph capture FAIL", type(ex).__name__, ex)
