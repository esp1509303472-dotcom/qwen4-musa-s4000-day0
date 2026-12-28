import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm.triton_utils import tl, triton
from qsa_sparse_kv import e4m3_to_bf16

@triton.jit
def dec_int(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); offs = pid*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr+offs, mask=offs<n, other=0)
    y = e4m3_to_bf16(x).to(tl.float32)
    tl.store(out_ptr+offs, y, mask=offs<n)

@triton.jit
def dec_f32(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); offs = pid*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr+offs, mask=offs<n, other=0)
    y = x.to(tl.float32)
    tl.store(out_ptr+offs, y, mask=offs<n)

@triton.jit
def dec_f32_bf16(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); offs = pid*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr+offs, mask=offs<n, other=0)
    y = x.to(tl.float32).to(tl.bfloat16)
    tl.store(out_ptr+offs, y, mask=offs<n)

@triton.jit
def dec_lut(x_ptr, lut_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); offs = pid*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr+offs, mask=offs<n, other=0).to(tl.int32)
    y = tl.load(lut_ptr + x, mask=offs<n, other=0.0)
    tl.store(out_ptr+offs, y, mask=offs<n)

def bench(fn):
    for _ in range(5): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(20): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/20

if __name__ == "__main__":
    torch.musa.set_device(0)
    N=64*1024*1024  # 64M elements
    u8=torch.randint(0,256,(N,),dtype=torch.uint8,device='musa')
    fp8=u8.view(torch.float8_e4m3fn)
    out=torch.empty(N,dtype=torch.float32,device='musa')
    outb=torch.empty(N,dtype=torch.bfloat16,device='musa')
    # build LUT by running dec_int on 256 byte values
    lut_idx=torch.arange(256,dtype=torch.uint8,device='musa')
    lut=torch.empty(256,dtype=torch.float32,device='musa')
    try:
        dec_int[(1,)](lut_idx, lut, 256, BLOCK=256, num_warps=2); torch.musa.synchronize()
        print("lut built",lut[:4].tolist(),flush=True)
    except Exception as ex:
        print("lut build fail",ex,flush=True); lut=None
    tests=[("int->f32", lambda: dec_int[(triton.cdiv(N,1024),)](u8,out,N,BLOCK=1024,num_warps=4)),
           ("fp8->f32", lambda: dec_f32[(triton.cdiv(N,1024),)](fp8,out,N,BLOCK=1024,num_warps=4)),
           ("fp8->f32->bf16", lambda: dec_f32_bf16[(triton.cdiv(N,1024),)](fp8,outb,N,BLOCK=1024,num_warps=4))]
    if lut is not None:
        tests.append(("lut->f32", lambda: dec_lut[(triton.cdiv(N,1024),)](u8,lut,out,N,BLOCK=1024,num_warps=4)))
    for name,fn in tests:
        try:
            fn(); torch.musa.synchronize()
            ms=bench(fn)
            print(f"{name}: {ms:.3f} ms  {N/ms/1e6:.1f} Gelem/s",flush=True)
        except Exception as ex:
            print(f"{name} FAIL {type(ex).__name__}: {str(ex)[:200]}",flush=True)
