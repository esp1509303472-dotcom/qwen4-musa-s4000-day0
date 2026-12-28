import torch, torch_musa, traceback
torch.musa.set_device(0)
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
# tiny valid fp8 cache view: page 32, 1 block, 1 kv head, head_dim 256
page=32; B=1; D=256
storage=torch.zeros(B*page*512, dtype=torch.uint8, device='musa')
kv=torch.as_strided(storage, size=(B,1,page,512), stride=(page*512,512,512,1))
kf,vf=kv.transpose(1,2).split(D,dim=-1)
kf=kf.view(torch.float8_e4m3fn); vf=vf.view(torch.float8_e4m3fn)
q=torch.zeros(1,4,D,dtype=torch.bfloat16,device='musa')
gate=torch.zeros_like(q); out=torch.empty_like(q)
bt=torch.zeros(1,1,dtype=torch.int32,device='musa')
t2r=torch.zeros(1,dtype=torch.int32,device='musa')
li=torch.full((1,2052),-1,dtype=torch.int32,device='musa'); li[0,0]=0; li[0,2051]=1
try:
    qsa_sparse_paged_attention(q,kf,vf,li,bt,t2r,False,out,k_scale=1.0,v_scale=1.0,output_gate=gate)
    torch.musa.synchronize()
    print('NATIVE QSA FP8 COMPILE/RUN: OK')
except Exception as e:
    print('NATIVE QSA FP8 COMPILE/RUN: FAIL', type(e).__name__, str(e)[:1000])
    traceback.print_exc()
