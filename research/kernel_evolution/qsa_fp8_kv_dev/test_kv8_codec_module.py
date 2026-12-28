import torch, torch_musa
import qsa_kv8bit as kv8
# CPU reference table for all 256 bytes
ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16)
# use the helper compiled as a kernel via a tiny wrapper
from vllm.triton_utils import tl, triton
@triton.jit
def dec_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(src + offs, mask=m, other=0)
    tl.store(dst + offs, kv8.e4m3_to_bf16(b), mask=m)
@triton.jit
def enc_kernel(src, dst, scale, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(src + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(dst + offs, kv8.fp32_to_e4m3(x, scale), mask=m)
torch.musa.set_device(0)
u = torch.arange(256, dtype=torch.uint8, device='musa')
out = torch.empty(256, dtype=torch.bfloat16, device='musa')
dec_kernel[(1,)](u, out, 256, BLOCK=256, num_warps=4); torch.musa.synchronize()
got = out.cpu()
fin = torch.isfinite(ref) & torch.isfinite(got)
print('decode all256 nan_match', (torch.isnan(got)==torch.isnan(ref)).sum().item(),
      'finite_maxdiff', (got[fin].float()-ref[fin].float()).abs().max().item())
# encode random finite + edges incl subnormal, NaN, overflow
torch.manual_seed(0)
edges = torch.tensor([0.0,-0.0,0.0009765625,0.001953125,0.005859375,0.015625,1.1,448.0,-448.0,float('nan')], dtype=torch.float32)
rnd = torch.randn(4096)*torch.exp(torch.randn(4096)*1.3)
vals = torch.cat([edges, rnd]).clamp(-448,448)
refb = vals.to(torch.float8_e4m3fn).view(torch.uint8)
ob = torch.empty(vals.numel(), dtype=torch.uint8, device='musa')
enc_kernel[(triton.cdiv(vals.numel(),256),)](vals.to('musa'), ob, 1.0, vals.numel(), BLOCK=256, num_warps=4)
torch.musa.synchronize()
gotb = ob.cpu()
print('encode random+edges mismatches', int((gotb!=refb).sum()), '/', vals.numel())
if (gotb!=refb).any():
    idx=torch.nonzero(gotb!=refb)[:10].flatten()
    for i in idx: print(' ', vals[i].item(), 'got',hex(int(gotb[i])),'ref',hex(int(refb[i])))
