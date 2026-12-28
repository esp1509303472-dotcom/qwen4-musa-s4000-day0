import torch, torch_musa
torch.musa.set_device(0)
from vllm.triton_utils import tl, triton

@triton.jit
def dec_current(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0).to(tl.int32)
    sign = (b >> 7) & 1; exp = (b >> 3) & 0xF; mant = b & 0x7
    normal_bits = (sign << 15) | ((exp + 120) << 7) | (mant << 4)
    normal_bf = normal_bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
    sub_mag = mant.to(tl.float32) * 0.001953125
    sub_f = tl.where(sign != 0, -sub_mag, sub_mag)
    sub_bf = sub_f.to(tl.bfloat16)
    out = tl.where(exp == 0, sub_bf, normal_bf)
    is_nan = (exp == 15) & (mant == 7)
    nan_bf = tl.full((), 0x7FC0, tl.int16).to(tl.bfloat16, bitcast=True)
    out = tl.where(is_nan, nan_bf, out)
    tl.store(dst + offs, out, mask=m)

@triton.jit
def dec_int(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0).to(tl.int32)
    sign = (b >> 7) & 1; exp = (b >> 3) & 0xF; mant = b & 0x7
    normal_bits = (sign << 15) | ((exp + 120) << 7) | (mant << 4)
    normal_bf = normal_bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
    exp_sub = tl.where(mant >= 4, 120, tl.where(mant >= 2, 119, 118))
    frac_sub = tl.where(mant >= 4, (mant - 4) << 5, tl.where(mant >= 2, (mant - 2) << 6, 0))
    sub_bits = tl.where(mant == 0, sign << 15, (sign << 15) | (exp_sub << 7) | frac_sub)
    sub_bf = sub_bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
    out = tl.where(exp == 0, sub_bf, normal_bf)
    is_nan = (exp == 15) & (mant == 7)
    nan_bf = tl.full((), 0x7FC0, tl.int16).to(tl.bfloat16, bitcast=True)
    out = tl.where(is_nan, nan_bf, out)
    tl.store(dst + offs, out, mask=m)

@triton.jit
def dec_lut(src, lut, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0)
    out = tl.load(lut + b, mask=m, other=0.0)
    tl.store(dst + offs, out, mask=m)

def bench(name, fn, src, dst, iters=30):
    for _ in range(5): fn()
    torch.musa.synchronize(); s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    ms=s.elapsed_time(e)/iters
    print(f'{name}: {ms:.4f} ms  ({src.numel()/1e6:.1f}M decodes -> {src.numel()/ms/1e6:.1f} G/s)', flush=True)
    return ms

# accuracy all 256 bytes
u256=torch.arange(256,dtype=torch.uint8,device='musa')
lut_cpu=torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)
lut=lut_cpu.to('musa')
for name,k in [('current',dec_current),('int',dec_int)]:
    dst=torch.empty(256,dtype=torch.bfloat16,device='musa')
    k[(1,)](u256,dst,256,BLOCK=256,num_warps=4); torch.musa.synchronize()
    got=dst.cpu(); ref=lut_cpu
    print(name,'nan match',(torch.isnan(got)==torch.isnan(ref)).sum().item(),'finite maxdiff',(got[torch.isfinite(got)].float()-ref[torch.isfinite(ref)].float()).abs().max().item())

N=2*1024*1024
src=torch.randint(0,256,(N,),dtype=torch.uint8,device='musa')
dst=torch.empty(N,dtype=torch.bfloat16,device='musa')
G=triton.cdiv(N,512)
t1=bench('bit_bf16_current', lambda: dec_current[(G,)](src,dst,N,BLOCK=512,num_warps=4), src,dst)
t2=bench('bit_bf16_int', lambda: dec_int[(G,)](src,dst,N,BLOCK=512,num_warps=4), src,dst)
t3=bench('lut', lambda: dec_lut[(G,)](src,lut,dst,N,BLOCK=512,num_warps=4), src,dst)
print('ratios int/current', t2/t1, 'lut/current', t3/t1)
