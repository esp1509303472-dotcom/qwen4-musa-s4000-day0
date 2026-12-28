import torch, torch_musa
torch.musa.set_device(0)
from vllm.triton_utils import tl, triton

@triton.jit
def _e4m3_to_fp32(b):
    u = b.to(tl.int32)
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    normal_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    normal = normal_bits.to(tl.float32, bitcast=True)
    sub_mag = mant.to(tl.float32) * 0.001953125
    sub = tl.where(sign != 0, -sub_mag, sub_mag)
    out = tl.where(exp == 0, sub, normal)
    is_nan = (exp == 15) & (mant == 7)
    nan_bits = 0x7fc00000
    nan_val = tl.full((), nan_bits, tl.int32).to(tl.float32, bitcast=True)
    return tl.where(is_nan, nan_val, out)

@triton.jit
def _fp32_to_e4m3(x, scale):
    x = x / scale
    xb = x.to(tl.int32, bitcast=True)
    sign = (xb >> 31) & 1
    ax = tl.abs(x)
    ax = tl.minimum(ax, 448.0)
    ab = ax.to(tl.int32, bitcast=True)
    exp32 = (ab >> 23) & 0xFF
    mant23 = ab & 0x7FFFFF
    rem = mant23 & 0xFFFFF
    m3 = mant23 >> 20
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) != 0))
    m3 = m3 + round_up.to(tl.int32)
    carry = m3 >> 3
    m3 = m3 & 7
    e4 = exp32 - 120 + carry
    # clamp e4 <= 15; for e4==15 mant3 max 6 (448); rounding clamp
    over = e4 > 15
    e4 = tl.minimum(e4, 15)
    m3 = tl.where(e4 >= 15, tl.minimum(m3, 6), m3)
    normal_byte = (sign << 7) | (e4 << 3) | m3
    sub_step = 0.001953125
    sub_m = tl.floor(ax / sub_step + 0.5).to(tl.int32)
    carry_sub = sub_m >= 8
    sub_m = tl.where(carry_sub, 0, sub_m)
    sub_byte = (sign << 7) | tl.where(carry_sub, 8, sub_m)
    is_sub = ax < 0.015625
    byte = tl.where(is_sub, sub_byte, normal_byte)
    is_nan = (xb & 0x7FFFFFFF) > 0x7F800000
    byte = tl.where(is_nan, 0x7F | (sign << 7), byte)
    return byte.to(tl.uint8)

@triton.jit
def decode_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0)
    v = _e4m3_to_fp32(b)
    tl.store(dst + offs, v, mask=m)

@triton.jit
def encode_kernel(src, dst, scale, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src + offs, mask=m, other=0.0).to(tl.float32)
    y = _fp32_to_e4m3(x, scale)
    tl.store(dst + offs, y, mask=m)

def main():
    torch.manual_seed(1)
    # edge + random finite
    edges = torch.tensor([0.0, -0.0, 1.0, -1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 448.0, -448.0, 500.0, 1000.0,
                          0.015625, 0.0078125, 0.001953125, 0.0009765625, -0.001953125, 1e-6,
                          float('nan'), float('inf'), float('-inf')], dtype=torch.float32)
    rnd = torch.randn(4096, dtype=torch.float32) * torch.exp(torch.randn(4096) * 1.5)
    vals = torch.cat([edges, rnd]).contiguous()
    ref_bytes = vals.to(torch.float8_e4m3fn).view(torch.uint8)
    # on GPU
    xg = vals.to('musa')
    out_u8 = torch.empty(vals.numel(), dtype=torch.uint8, device='musa')
    encode_kernel[(triton.cdiv(vals.numel(), 256),)](xg, out_u8, 1.0, vals.numel(), BLOCK=256, num_warps=4)
    torch.musa.synchronize()
    got = out_u8.cpu()
    n = vals.numel()
    mism = (got != ref_bytes)
    print('encode mismatches', mism.sum().item(), 'of', n)
    if mism.any():
        idx = torch.nonzero(mism)[:20].flatten()
        for i in idx:
            print(i, vals[i].item(), 'got', hex(int(got[i])), 'ref', hex(int(ref_bytes[i])))
    # decode accuracy vs CPU fp8 decode
    dst = torch.empty(vals.numel(), dtype=torch.float32, device='musa')
    decode_kernel[(triton.cdiv(n,256),)](ref_bytes.to('musa'), dst, n, BLOCK=256, num_warps=4)
    torch.musa.synchronize()
    dec = dst.cpu()
    ref_dec = ref_bytes.view(torch.float8_e4m3fn).to(torch.float32)
    finite = torch.isfinite(ref_dec) & torch.isfinite(dec)
    print('decode nan mismatch', (torch.isnan(dec)!=torch.isnan(ref_dec)).sum().item())
    print('decode max diff finite', (dec[finite]-ref_dec[finite]).abs().max().item())
    # scale test
    for scale in (0.5, 2.0):
        out_u8.zero_()
        encode_kernel[(triton.cdiv(n,256),)](xg, out_u8, scale, n, BLOCK=256, num_warps=4)
        torch.musa.synchronize()
        ref_s = (vals/scale).to(torch.float8_e4m3fn).view(torch.uint8)
        print('scale', scale, 'mismatch', (out_u8.cpu()!=ref_s).sum().item())

main()
