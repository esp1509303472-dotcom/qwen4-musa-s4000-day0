import os, torch, math
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
M='/workspace/models/Qwen4-35B-A3B'
OUT='/workspace/debug/ple_ref'; os.makedirs(OUT, exist_ok=True)
cfg=AutoConfig.from_pretrained(M, trust_remote_code=True)
model=Qwen4ExpForConditionalGeneration.from_pretrained(M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cpu').eval()
ple=model.model.language_model.layers[1].ple
ids=torch.tensor([[760,6511,314,9338,369]])
x_v=torch.load('/workspace/debug/vllm/L01_input.pt',map_location='cpu').reshape(1,5,8192).to(torch.bfloat16)
x_c=torch.load('/workspace/debug/cpu/L01_in.pt',map_location='cpu').reshape(1,5,8192).to(torch.bfloat16)
def save(n,t):
    if isinstance(t,(tuple,list)): t=t[0]
    torch.save(t.detach().cpu(), f'{OUT}/{n}.pt')
with torch.no_grad():
    for tag,x in [('v',x_v),('c',x_c)]:
        emb=ple.ple_embedding(ids,None)
        key=ple.key_proj(emb)
        value=ple.value_proj(emb)
        key_normed=ple.norm_key(key).unflatten(-1,(4,2048))
        query_normed=ple.norm_query(x).unflatten(-1,(4,2048))
        gate=(key_normed*query_normed).sum(dim=-1,keepdim=True)/math.sqrt(2048)
        gate=gate.abs().clamp_min(1e-6).sqrt()*gate.sign()
        gated=torch.sigmoid(gate)*value.unsqueeze(-2)
        gated_flat=gated.flatten(-2)
        conv_in=ple.norm_conv(gated_flat)
        conv_out=ple._short_conv(conv_in,None)
        delta=gated_flat+conv_out
        full=x+delta
        model_delta=ple(x,ids,None,conv_mask=None)
        save(f'emb_{tag}',emb); save(f'key_{tag}',key); save(f'value_{tag}',value)
        save(f'gate_{tag}',gate); save(f'gated_{tag}',gated_flat); save(f'conv_in_{tag}',conv_in)
        save(f'conv_out_{tag}',conv_out); save(f'delta_{tag}',delta); save(f'full_{tag}',full)
        save(f'model_delta_{tag}',model_delta)
        print(tag,'emb',tuple(emb.shape),'gate',float(gate.float().mean()),'gated_norm',gated_flat.float().norm().item(),'conv_in_norm',conv_in.float().norm().item(),'conv_out_norm',conv_out.float().norm().item(),'delta norm',delta.float().norm().item())
        print(tag,'recon vs ple() rel',((delta-model_delta).float().norm()/model_delta.float().norm()).item())
        if tag=='c':
            saved=torch.load('/workspace/debug/cpu/L01_ple_out.pt',map_location='cpu').reshape(1,5,8192).float()
            print('c vs saved cpu ple_out rel',((delta.float()-saved).norm()/saved.norm()).item(),'cos',torch.nn.functional.cosine_similarity(delta.float().reshape(1,-1),saved.reshape(1,-1)).item())
            print('per-token cos',[round(torch.nn.functional.cosine_similarity(delta[0,i:i+1],saved[0,i:i+1]).item(),4) for i in range(5)])
