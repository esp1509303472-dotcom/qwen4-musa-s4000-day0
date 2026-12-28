import torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
import qsa_kv8bit as kv8

torch.manual_seed(3)
page=32; num_blocks=8; D=256; M=128
key=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
val=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
slot=torch.arange(M,dtype=torch.int64,device='musa')
# make some slots invalid/out-of-range to test masking
slot[5]=-1; slot[17]=num_blocks*page+10
for stride_mode, stride in [('contig', page*512), ('strided', 7777), ('bigstride', 3649536)]:
    for scale in (1.0, 0.5, 2.0):
        print('===', stride_mode, 'scale', scale, flush=True)
        # keep bigstride allocation small: only 3 blocks if huge
        nb = 3 if stride > 100000 else num_blocks
        needed = (nb-1)*stride + page*512
        s1 = torch.zeros(needed, dtype=torch.uint8, device='musa')
        s2 = torch.zeros(needed, dtype=torch.uint8, device='musa')
        kv1 = torch.as_strided(s1, size=(nb,1,page,512), stride=(stride,512,512,1))
        kv2 = torch.as_strided(s2, size=(nb,1,page,512), stride=(stride,512,512,1))
        kc1,vc1 = kv1.transpose(1,2).split(D, dim=-1)
        kc2,vc2 = kv2.transpose(1,2).split(D, dim=-1)
        ks=torch.tensor(scale,dtype=torch.float32,device='musa')
        vs=torch.tensor(scale,dtype=torch.float32,device='musa')
        ops.reshape_and_cache_flash(key,val,kc1,vc1,slot,'fp8_e4m3',ks,vs)
        kv8.qsa8_reshape_and_cache(key, val, kc2, vc2, slot, k_scale=scale, v_scale=scale)
        # wait signature is (key,value,key_cache,value_cache,slot)
        torch.musa.synchronize()
        # compare storage bytes
        # count only valid slots
        valid_mask = (slot>=0) & (slot<nb*page)
        slots_list = slot.cpu().tolist()
        diffs=0; total=0; maxdiff=0
        for si in range(len(slots_list)):
            if not valid_mask[si]: continue
            blk = slots_list[si]//page; off=slots_list[si]%page
            b1 = kc1[blk,off,0,:].view(torch.uint8).cpu()
            b2 = kc2[blk,off,0,:].view(torch.uint8).cpu()
            diffs += int((b1!=b2).sum()); total += b1.numel()
            # also value
            b1v = vc1[blk,off,0,:].view(torch.uint8).cpu()
            b2v = vc2[blk,off,0,:].view(torch.uint8).cpu()
            diffs += int((b1v!=b2v).sum()); total += b1v.numel()
        print('  byte mismatches triton_vs_native', diffs, '/', total, flush=True)
        if stride_mode=='contig':
            # compare to CPU reference
            ref_k = (key[:,0,:].cpu().float()/scale).to(torch.float8_e4m3fn).view(torch.uint8)
            got_k = torch.stack([kc2[slots_list[i]//page, slots_list[i]%page,0,:].view(torch.uint8).cpu() for i in range(len(slots_list)) if valid_mask[i]])
            ref_k_valid = ref_k[valid_mask.cpu()]
            diffs_cpu = int((got_k!=ref_k_valid).sum())
            print('  byte mismatches triton_vs_cpu', diffs_cpu, '/', got_k.numel())
        del s1,s2,kv1,kv2,kc1,vc1,kc2,vc2
