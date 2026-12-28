import torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
torch.manual_seed(0)
page=32; num_blocks=4; D=256; M=16
key=torch.randn(M, 1, D, dtype=torch.bfloat16, device='musa')
val=torch.randn(M, 1, D, dtype=torch.bfloat16, device='musa')
slot=torch.arange(M, dtype=torch.int64, device='musa')
ks=torch.tensor(1.0, dtype=torch.float32, device='musa')
vs=torch.tensor(1.0, dtype=torch.float32, device='musa')
storage=torch.zeros(num_blocks*page*512, dtype=torch.uint8, device='musa')
kv=torch.as_strided(storage, size=(num_blocks,1,page,512), stride=(page*512,512,512,1))
kc,vc=kv.transpose(1,2).split(D, dim=-1)
ops.reshape_and_cache_flash(key, val, kc, vc, slot, 'fp8_e4m3', ks, vs)
torch.musa.synchronize()
got_k = kc[0,:M,0,:].view(torch.uint8).cpu()
got_v = vc[0,:M,0,:].view(torch.uint8).cpu()
# CPU reference from same bf16 values
ref_k = key[:,0,:].cpu().to(torch.float8_e4m3fn).view(torch.uint8)
ref_v = val[:,0,:].cpu().to(torch.float8_e4m3fn).view(torch.uint8)
print('k byte exact match frac', (got_k==ref_k).float().mean().item())
print('v byte exact match frac', (got_v==ref_v).float().mean().item())
print('k got head', got_k[0,:8].tolist(), 'ref', ref_k[0,:8].tolist())
print('v got head', got_v[0,:8].tolist(), 'ref', ref_v[0,:8].tolist())
# decode stored bytes on CPU via torch fp8 -> bf16 and compare to original
dk = got_k.view(torch.float8_e4m3fn).to(torch.bfloat16).float()
dv = got_v.view(torch.float8_e4m3fn).to(torch.bfloat16).float()
ok = key[:,0,:].cpu().float(); ov = val[:,0,:].cpu().float()
print('decoded K rel_l2', ((dk-ok).pow(2).sum().sqrt()/ok.pow(2).sum().sqrt()).item())
print('decoded V rel_l2', ((dv-ov).pow(2).sum().sqrt()/ov.pow(2).sum().sqrt()).item())
print('max abs K', (dk-ok).abs().max().item(), 'V', (dv-ov).abs().max().item())
# test with scale 0.5: op divides by scale, kernel should multiply by scale; decode*0.5
ks2=torch.tensor(0.5,dtype=torch.float32,device='musa')
kv.zero_(); ops.reshape_and_cache_flash(key, val, kc, vc, slot, 'fp8_e4m3', ks2, vs)
torch.musa.synchronize()
got_k2=kc[0,:M,0,:].view(torch.uint8).cpu()
dk2=got_k2.view(torch.float8_e4m3fn).to(torch.bfloat16).float()*0.5
print('scale0.5 K rel_l2', ((dk2-ok).pow(2).sum().sqrt()/ok.pow(2).sum().sqrt()).item(), 'bytes head', got_k2[0,:4].tolist())
