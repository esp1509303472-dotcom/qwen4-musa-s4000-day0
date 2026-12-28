import os, sys, math
import torch, torch_musa
torch.musa.set_device(0)
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8')
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_k_8bit_kv')
import qsa_epilogue_fp8 as ep
import qsa_kv8bit as kv8
from vllm import _custom_ops as ops
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope

def sync(): torch.musa.synchronize()
def make_rope_cache(max_pos=4096, rotary_dim=64, theta=1e7, dtype=torch.bfloat16):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    f = torch.einsum('i,j->ij', t, inv)
    return torch.cat((f.cos(), f.sin()), -1).to(dtype).musa()
class _ManualApply:
    def __call__(self, x, cos, sin):
        return ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True, enable_fp32_compute=False)
class DummyRotary:
    def __init__(self, cache, rotary_dim=64, mrope_section=(11,11,10)):
        self.cos_sin_cache=cache; self.rotary_dim=rotary_dim
        self.mrope_section=list(mrope_section); self.mrope_interleaved=True
        self.is_neox_style=True; self.dtype=cache.dtype; self.apply_rotary_emb=_ManualApply()
    def _match_cos_sin_cache_dtype(self, t): return self.cos_sin_cache
def gemma_norm(x,w,eps):
    xf=x.float(); inv=torch.rsqrt(xf.pow(2).mean(dim=-1,keepdim=True)+eps)
    return (xf*inv*(1.0+w.float())).to(torch.bfloat16)

M=3; HQ=4; HK=1; D=256; RD=64; P=576; NB=8
g=torch.Generator(device='cpu').manual_seed(100+M)
qkv=torch.randn(M,(2*HQ+2*HK)*D,generator=g).to(torch.bfloat16).musa()
qw=(torch.randn(D,generator=g)*0.05).to(torch.bfloat16).musa()
kw=(torch.randn(D,generator=g)*0.05).to(torch.bfloat16).musa()
cache=make_rope_cache(4096)
base=torch.randint(0,3500,(1,M),generator=g,dtype=torch.int64)
h=torch.randint(0,3500,(M,),generator=g,dtype=torch.int64)
w=torch.randint(0,3500,(M,),generator=g,dtype=torch.int64)
pos=torch.stack([base[0],h,w],0).to(torch.int64).musa()
slots=[(i*137+5)%(NB*P) for i in range(M)]; slots[-1]=-1
slot=torch.tensor(slots,dtype=torch.int64).musa()
stride=11*P*(512+64)  # fp8 unified bytes/block
import math
needed=(NB-1)*stride + P*512
raw=torch.zeros(needed,dtype=torch.uint8,device='musa')
kv=torch.as_strided(raw,size=(NB,HK,P,2*D),stride=(stride,2*D,2*D,1))
# reference prepare
q_size=HQ*D; kv_size=HK*D
q_gate,k,v=qkv.split([2*q_size,kv_size,kv_size],dim=-1)
qg=q_gate.view(M,HQ,-1); qr,gate=torch.chunk(qg,2,dim=-1)
qr=qr.reshape(M,-1); gate=gate.reshape(M,-1)
qn=gemma_norm(qr.view(M,HQ,D),qw,1e-6).view(M,-1)
kn=gemma_norm(k.view(M,HK,D),kw,1e-6).view(M,-1)
rot=DummyRotary(cache)
q_r=apply_qsa_rope(rot,pos,qn.view(M,HQ,D)).reshape(M,HQ,D)
k_r=apply_qsa_rope(rot,pos,kn.view(M,HK,D)).reshape(M,HK,D)
v_r=v.view(M,HK,D)
# references caches
for scale in (1.0, 0.5, 2.0):
    kv_t=torch.zeros_like(kv); kv_n=torch.zeros_like(kv)
    kv8.qsa8_reshape_and_cache_unified(k_r,v_r,kv_t,slot,k_scale=scale,v_scale=scale)
    kc,vc=kv_n.transpose(1,2).split(D,dim=-1)
    sc=torch.tensor(scale,dtype=torch.float32,device='musa')
    ops.reshape_and_cache_flash(k_r,v_r,kc,vc,slot,'fp8_e4m3',sc,sc)
    torch.musa.synchronize()
    # our outputs
    q_o,gate_o,k_o,v_o=ep.qsa_epilogue(qkv,pos,cache,qw,kw,1e-6,kv_cache=kv,slot_mapping=slot,
        k_scale=scale,v_scale=scale,num_q_heads=HQ,num_kv_heads=HK,head_dim=D,rotary_dim=RD,mrope_section=(11,11,10))
    sync()
    eqq=torch.equal(q_o,q_r); eqg=torch.equal(gate_o,gate); eqk=torch.equal(k_o,k_r.reshape(M,HK*D)); eqv=torch.equal(v_o,v_r.reshape(M,HK*D))
    # compare only touched slots bytes + full storage raw for valid slots (others zero)
    # full raw compare works because all zero initially and both write same slots
    bt=torch.equal(kv.view(torch.uint8),kv_t.view(torch.uint8))
    bn=torch.equal(kv.view(torch.uint8),kv_n.view(torch.uint8))
    print(f'scale={scale} q={eqq} gate={eqg} k={eqk} v={eqv} kv_triton={bt} kv_native={bn} triton_vs_native={torch.equal(kv_t.view(torch.uint8),kv_n.view(torch.uint8))}')
    if not bt:
        a=kv.view(torch.uint8); b=kv_t.view(torch.uint8)
        idx=(a!=b).nonzero()[:10]
        print('diff idx',idx.tolist())
