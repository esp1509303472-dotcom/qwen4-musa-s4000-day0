import os, sys, traceback
import torch
import torch_musa
torch.musa.set_device(0)
from vllm.triton_utils import HAS_TRITON, tl, triton
print("HAS_TRITON", HAS_TRITON, "triton", triton.__version__)

@triton.jit
def cast_fp8_to_bf16(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0.0)
    y = x.to(tl.bfloat16)
    tl.store(dst_ptr + offs, y, mask=m)

@triton.jit
def cast_fp8_to_fp16(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0.0)
    y = x.to(tl.float16)
    tl.store(dst_ptr + offs, y, mask=m)

@triton.jit
def cast_bf16_to_fp8(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0.0)
    y = x.to(tl.float8e4nv)
    tl.store(dst_ptr + offs, y, mask=m)

@triton.jit
def cast_uint8_to_bf16(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src_ptr + offs, mask=m, other=0)
    y = x.to(tl.bfloat16)
    tl.store(dst_ptr + offs, y, mask=m)

def run(name, fn):
    print("=== ", name, flush=True)
    try:
        fn()
        torch.musa.synchronize()
        print("OK", name, flush=True)
    except Exception as e:
        print("FAIL", name, type(e).__name__, e, flush=True)
        traceback.print_exc()

n=128
# create fp8 bytes from CPU reference using CPU torch
vals = torch.randn(n, dtype=torch.bfloat16)
ref8 = vals.to(torch.float8_e4m3fn)
u8 = ref8.view(torch.uint8)
src_fp8 = u8.to('musa').view(torch.float8_e4m3fn)
dst_bf16 = torch.empty(n, dtype=torch.bfloat16, device='musa')
dst_fp16 = torch.empty(n, dtype=torch.float16, device='musa')
src_bf16 = vals.to('musa')
dst_fp8 = torch.empty(n, dtype=torch.uint8, device='musa').view(torch.float8_e4m3fn)
dst_bf16_from_u8 = torch.empty(n, dtype=torch.bfloat16, device='musa')

def f1():
    cast_fp8_to_bf16[(triton.cdiv(n, 64),)](src_fp8, dst_bf16, n, BLOCK=64, num_warps=2)
    torch.musa.synchronize()
    ref = ref8.to(torch.bfloat16).float()
    got = dst_bf16.cpu().float()
    print('maxdiff', (got-ref).abs().max().item(), 'naN', torch.isnan(got).any().item())

def f2():
    cast_fp8_to_fp16[(triton.cdiv(n,64),)](src_fp8, dst_fp16, n, BLOCK=64, num_warps=2)
    torch.musa.synchronize()
    ref = ref8.to(torch.float16).float()
    got = dst_fp16.cpu().float()
    print('maxdiff', (got-ref).abs().max().item(), 'nan', torch.isnan(got).any().item())

def f3():
    cast_bf16_to_fp8[(triton.cdiv(n,64),)](src_bf16, dst_fp8, n, BLOCK=64, num_warps=2)
    torch.musa.synchronize()
    got = dst_fp8.view(torch.uint8).cpu()
    ref = ref8.view(torch.uint8).cpu()
    print('byte mismatches', (got != ref).sum().item(), 'got head', got[:8].tolist(), 'ref head', ref[:8].tolist())

def f4():
    # interpret fp8 bytes as uint8? test raw uint8 load/cast to bf16 (expected numeric not decode)
    cast_uint8_to_bf16[(triton.cdiv(n,64),)](u8.to('musa'), dst_bf16_from_u8, n, BLOCK=64, num_warps=2)
    torch.musa.synchronize()
    print('head', dst_bf16_from_u8.cpu()[:4].tolist())

run('fp8_to_bf16', f1)
run('fp8_to_fp16', f2)
run('bf16_to_fp8', f3)
run('uint8_to_bf16', f4)
