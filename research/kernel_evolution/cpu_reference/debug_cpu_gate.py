import torch, torch.nn.functional as F
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
M='/workspace/models/Qwen4-35B-A3B'
cfg=AutoConfig.from_pretrained(M, trust_remote_code=True)
model=Qwen4ExpForConditionalGeneration.from_pretrained(M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cpu').eval()
blk=model.model.language_model.layers[0].mlp
print('gate weight', tuple(blk.shared_expert_gate.weight.shape), blk.shared_expert_gate.weight.dtype, 'norm', blk.shared_expert_gate.weight.float().norm().item(), 'has nan', torch.isnan(blk.shared_expert_gate.weight).any().item())
x=torch.load('/workspace/debug/vllm/L00_mlp_in.pt',map_location='cpu').to(torch.bfloat16)
with torch.no_grad():
    logits=blk.shared_expert_gate(x).float().reshape(-1)
    g=torch.sigmoid(logits)
    print('cpu gate logits', logits.tolist())
    print('cpu gate sig', g.tolist())
    ratios=[1.1662,1.2699,1.2903,1.1285,1.228]
    print('implied vllm g = ratio*g_c:', [round(float(ratios[i]*g[i]),5) for i in range(5)])
    print('0.5/g_c:', [round(float(0.5/g[i]),4) for i in range(5)])
