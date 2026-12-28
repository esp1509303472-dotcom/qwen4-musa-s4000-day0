import torch, torch_musa, traceback
torch.musa.set_device(0)
from vllm import _custom_ops as ops
print('loaded custom ops')

torch.manual_seed(0)
page=32; num_blocks=4; nh=1; D=256
# key/value source [M, nh, D]
M=16
key=torch.randn(M, nh, D, dtype=torch.bfloat16, device='musa')
val=torch.randn(M, nh, D, dtype=torch.bfloat16, device='musa')
slot=torch.arange(M, dtype=torch.int64, device='musa')
k_scale=torch.tensor(1.0, dtype=torch.float32, device='musa')
v_scale=torch.tensor(1.0, dtype=torch.float32, device='musa')

def make_kv(dtype, stride_elems=None, pages=None):
    pages = pages or page
    if stride_elems is None:
        stride_elems = pages*512
    storage = torch.zeros((num_blocks-1)*stride_elems + pages*512, dtype=dtype, device='musa')
    view = torch.as_strided(storage, size=(num_blocks,1,pages,512), stride=(stride_elems,512,512,1))
    return storage, view

for label,dtype,kvdt,stride in [
    ('bf16_contig', torch.bfloat16, 'auto', None),
    ('bf16_strided', torch.bfloat16, 'auto', 10000),
    ('fp8_contig', torch.uint8, 'fp8_e4m3', None),
    ('fp8_strided', torch.uint8, 'fp8_e4m3', 10000),
]:
    print('===',label,flush=True)
    try:
        storage, kv = make_kv(dtype, stride)
        kc, vc = kv.transpose(1,2).split(D, dim=-1)
        print('dtype', dtype, 'kv shape', tuple(kv.shape), 'kc stride', kc.stride())
        ops.reshape_and_cache_flash(key[:M], val[:M], kc, vc, slot, kvdt, k_scale, v_scale)
        torch.musa.synchronize()
        print('OK', label, flush=True)
        if dtype==torch.bfloat16:
            # check first 4 slots at block0
            got_k=kc[0,:4,0,:].cpu().float()
            ref_k=key[:4,0,:].cpu().float()
            print('  maxdiff k', (got_k-ref_k).abs().max().item())
        else:
            b=kc[0,:4,0,:].view(torch.uint8).cpu()
            print('  bytes head', b[0,:8].tolist(), 'nonzero', (b!=0).sum().item())
        del storage,kv,kc,vc
    except Exception as e:
        print('FAIL', label, type(e).__name__, str(e)[:1000], flush=True)
        traceback.print_exc()
