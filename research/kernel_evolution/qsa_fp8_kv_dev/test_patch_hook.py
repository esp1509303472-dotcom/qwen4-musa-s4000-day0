import os, sys, types, traceback
import torch, torch_musa
torch.musa.set_device(0)
from vllm import _custom_ops as ops
import qsa_kv8bit as kv8
import patch_qsa_kv8bit as p8

PAGE=64; D=256; NB=2; M=4

def make_kv(seed=5):
    torch.manual_seed(seed)
    key=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
    val=torch.randn(M,1,D,dtype=torch.bfloat16,device='musa')
    slot=torch.arange(M,dtype=torch.int64,device='musa')
    stride=10000
    s=torch.zeros((NB-1)*stride+PAGE*512,dtype=torch.uint8,device='musa')
    kv=torch.as_strided(s,size=(NB,1,PAGE,512),stride=(stride,512,512,1))
    return key,val,slot,kv

# --- direct hook tests with sentinel origs ---
key,val,slot,kv=make_kv()
kc,vc=kv.transpose(1,2).split(D,dim=-1)
# reference bytes from native C++ op
kv_ref=torch.zeros_like(kv)
kcr,vcr=kv_ref.transpose(1,2).split(D,dim=-1)
ks=torch.tensor(1.0,dtype=torch.float32,device='musa')
ops.reshape_and_cache_flash(key,val,kcr,vcr,slot,'fp8_e4m3',ks,ks)

dummy_self=types.SimpleNamespace(kv_cache_dtype='fp8_e4m3', head_size=D,
    alibi_slopes=None, sinks=None, sliding_window=(-1,-1), dcp_world_size=1)
dummy_layer=types.SimpleNamespace(_k_scale_float=1.0,_v_scale_float=1.0)

sentinel=[]
p8._ORIG_KV_UPDATE=lambda *a, **k: sentinel.append('orig_update') or 'ORIG'
p8._ORIG_FORWARD=lambda *a, **k: sentinel.append('orig_fwd') or 'ORIG'

# BF16 path delegates to orig
bf16_kv=torch.zeros((NB,1,PAGE,512),dtype=torch.bfloat16,device='musa')
r=p8._do_kv_cache_update_8bit(dummy_self,dummy_layer,key,val,bf16_kv,slot)
print('bf16 delegate update:', r, sentinel)
sentinel.clear()

# fp8 triton store
os.environ['QWEN4_QSA_KV8BIT_STORE']='triton'
p8._do_kv_cache_update_8bit(dummy_self,dummy_layer,key,val,kv,slot)
torch.musa.synchronize()
print('triton store hook matches native bytes:', torch.equal(kv.view(torch.uint8), kv_ref.view(torch.uint8)), 'orig called:', sentinel)
sentinel.clear()
# fp8 native store
os.environ['QWEN4_QSA_KV8BIT_STORE']='native'
p8._do_kv_cache_update_8bit(dummy_self,dummy_layer,key,val,kv,slot)
print('native store hook called orig:', sentinel)
os.environ['QWEN4_QSA_KV8BIT_STORE']='triton'

# forward hook: build small attention inputs
torch.manual_seed(9)
q=torch.randn(1,4,D,dtype=torch.bfloat16,device='musa')
gate=torch.randn_like(q)
out=torch.empty_like(q)
bt=torch.zeros((1,1),dtype=torch.int32,device='musa')
t2r=torch.zeros((1,),dtype=torch.int32,device='musa')
li=torch.full((1,2050),-1,dtype=torch.int32,device='musa')
li[0,:4]=torch.tensor([0,1,2,3],dtype=torch.int32,device='musa')
li[0,2049]=4
# fill slots 0..3 in kv (already in block0)
dummy_layer2=types.SimpleNamespace(topk_indices_buffer=li,_k_scale_float=1.0,_v_scale_float=1.0)
md=types.SimpleNamespace(num_actual_tokens=1, block_table=bt)
r=p8._forward_qsa_8bit(dummy_self,dummy_layer2,q,None,None,kv,md,out,t2r,False,gate,None,None)
ref=kvb=torch.empty_like(q)
kc2,vc2=kv.transpose(1,2).split(D,dim=-1)
kv8.qsa8_sparse_paged_attention(q,kc2,vc2,li,bt,t2r,False,ref,k_scale=1.0,v_scale=1.0,output_gate=gate)
torch.musa.synchronize()
print('forward hook matches direct:', torch.equal(out,ref), 'orig called:', sentinel)
# bf16 forward delegates
out2=torch.empty_like(q)
r=p8._forward_qsa_8bit(dummy_self,dummy_layer2,q,None,None,bf16_kv,md,out2,t2r,False,gate,None,None)
print('bf16 delegate forward:', r, sentinel)

# --- try installing on real vLLM QSA class ---
try:
    import vllm.models.qwen4_exp.nvidia.model as _m  # noqa
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
    ok=p8.install(force=True)
    print('real install:', ok, 'patched:', getattr(Qwen4ExpQSAFlashAttentionImpl,'_trackk_kv8bit_patched',False),
          'forward_is_hook:', Qwen4ExpQSAFlashAttentionImpl.forward_qsa is p8._forward_qsa_8bit,
          'update_is_hook:', Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update is p8._do_kv_cache_update_8bit)
except Exception as e:
    print('real install/import skipped:', type(e).__name__, str(e)[:300])
    traceback.print_exc()
