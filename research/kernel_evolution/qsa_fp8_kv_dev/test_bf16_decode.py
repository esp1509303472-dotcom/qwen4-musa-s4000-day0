import torch, torch_musa
torch.musa.set_device(0)
from vllm.triton_utils import tl, triton

@triton.jit
def dec_bf16_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0).to(tl.int32)
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    mant = b & 0x7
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

n=256
u = torch.arange(n, dtype=torch.uint8)
# use all bytes 0..255
u = u.to('musa')
out = torch.empty(n, dtype=torch.bfloat16, device='musa')
try:
    dec_bf16_kernel[(1,)](u, out, n, BLOCK=256, num_warps=4)
    torch.musa.synchronize()
    got = out.cpu()
    ref = u.cpu().view(torch.float8_e4m3fn).to(torch.bfloat16)
    fin = torch.isfinite(ref) & torch.isfinite(got)
    print('OK nan match', (torch.isnan(got)==torch.isnan(ref)).sum().item(), 'finite maxdiff', (got[fin].float()-ref[fin].float()).abs().max().item())
except Exception as e:
    import traceback; traceback.print_exc()
