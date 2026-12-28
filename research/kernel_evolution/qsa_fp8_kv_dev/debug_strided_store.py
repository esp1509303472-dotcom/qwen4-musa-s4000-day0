import torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
import qsa_kv8bit as kv8
torch.manual_seed(4)
page=32; nb=4; D=256; M=4
key=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
val=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
# slots in different blocks
slot=torch.tensor([0, page+3, 2*page+7, 3*page+1], dtype=torch.int64, device='musa')
stride=7777
needed=(nb-1)*stride + page*512
s_nat=torch.zeros(needed,dtype=torch.uint8,device='musa')
s_tri=torch.zeros(needed,dtype=torch.uint8,device='musa')
kv_nat=torch.as_strided(s_nat,size=(nb,1,page,512),stride=(stride,512,512,1))
kv_tri=torch.as_strided(s_tri,size=(nb,1,page,512),stride=(stride,512,512,1))
kcn,vcn=kv_nat.transpose(1,2).split(D,dim=-1)
kct,vct=kv_tri.transpose(1,2).split(D,dim=-1)
ks=torch.tensor(1.0,dtype=torch.float32,device='musa')
ops.reshape_and_cache_flash(key,val,kcn,vcn,slot,'fp8_e4m3',ks,ks)
kv8.qsa8_reshape_and_cache(key,val,kct,vct,slot,k_scale=1.0,v_scale=1.0)
torch.musa.synchronize()
ref_k=key[:,0,:].cpu().to(torch.float8_e4m3fn).view(torch.uint8)
for i,sl in enumerate(slot.cpu().tolist()):
    blk=sl//page; off=sl%page
    n=kcn[blk,off,0,:].view(torch.uint8).cpu()
    t=kct[blk,off,0,:].view(torch.uint8).cpu()
    print('slot',sl,'blk',blk,'off',off,'native==ref',torch.equal(n,ref_k[i]),'triton==ref',torch.equal(t,ref_k[i]), 'n_head', n[:4].tolist(),'t_head',t[:4].tolist(),'ref',ref_k[i,:4].tolist())
# check where native wrote if wrong: contiguous?
print('native mismatch total storage nonzero blocks', [(b, int((s_nat[b*stride:b*stride+page*512]!=0).sum())) for b in range(nb)])
print('triton nonzero blocks', [(b, int((s_tri[b*stride:b*stride+page*512]!=0).sum())) for b in range(nb)])
