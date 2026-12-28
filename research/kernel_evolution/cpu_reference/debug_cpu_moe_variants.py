import os, torch, torch.nn.functional as F
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
M='/workspace/models/Qwen4-35B-A3B'
cfg=AutoConfig.from_pretrained(M, trust_remote_code=True)
print('cfg norm_topk_prob', getattr(cfg.text_config,'norm_topk_prob','MISSING'), flush=True)
model=Qwen4ExpForConditionalGeneration.from_pretrained(M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cpu').eval()
blk=model.model.language_model.layers[0].mlp
def ld(p): return torch.load(p,map_location='cpu')
x_v=ld('/workspace/debug/vllm/L00_mlp_in.pt').to(torch.bfloat16)
x_c=ld('/workspace/debug/cpu/L00_mlp_in.pt').reshape(5,2048).to(torch.bfloat16)
out_v=ld('/workspace/debug/vllm/L00_mlp_out.pt').float().reshape(5,2048)
out_c=ld('/workspace/debug/cpu/L00_mlp_out.pt').float().reshape(5,2048)
def cmp(a,b,label):
    a=a.float().reshape(-1); b=b.float().reshape(-1)
    print(f"{label:38s} rel={(a-b).norm()/(b.norm()+1e-12):.5f} cos={F.cosine_similarity(a[None],b[None]).item():.5f} max={(a-b).abs().max():.4f} norm={a.norm():.4f}/{b.norm():.4f}")
with torch.no_grad():
    for name,x in [('v_input',x_v),('c_input',x_c)]:
        print('===',name,'===')
        gl=F.linear(x, blk.gate.weight)
        probs=F.softmax(gl.float(), dim=-1)
        topv, topi=torch.topk(probs, blk.gate.top_k, dim=-1)
        normv=topv/topv.sum(-1,keepdim=True)
        w_bf16=normv.to(gl.dtype)
        routed=blk.experts(x, topi, w_bf16)
        shared=blk.shared_expert(x)
        gate_sig=torch.sigmoid(blk.shared_expert_gate(x))
        shared_gated=shared*gate_sig
        ref=routed+shared_gated
        cmp(ref, out_v if name=='v_input' else out_c, 'ref vs gpu_out')
        print('routed norm', routed.norm().item(), 'shared norm', shared.norm().item(), 'shared_gated norm', shared_gated.norm().item(), 'gate_sig mean', gate_sig.mean().item())
        if name=='v_input':
            print('topi row0', topi[0].tolist(), 'top weights row0', [round(float(v),5) for v in normv[0]])
            cmp(routed+shared, out_v, 'ref shared_ungated')
            cmp(routed, out_v, 'routed only')
            cmp(shared_gated, out_v, 'shared_gated only')
            # unnormalized router weights
            routed_un=blk.experts(x, topi, topv.to(gl.dtype))
            cmp(routed_un+shared_gated, out_v, 'router unnormalized')
            # router weights fp32 passed
            routed_f32w=blk.experts(x, topi, normv.float())
            cmp(routed_f32w+shared_gated, out_v, 'router weights fp32')
            # routed with flipped gate/up halves
            E=blk.experts.num_experts; N=blk.experts.intermediate_dim
            gu=blk.experts.gate_up_proj
            gu_flip=torch.cat([gu[:,N:,:], gu[:,:N,:]], dim=1)
            blk.experts.gate_up_proj=gu_flip
            routed_flip=blk.experts(x, topi, w_bf16)
            blk.experts.gate_up_proj=gu
            cmp(routed_flip+shared_gated, out_v, 'routed gate/up flipped')
            # shared expert gate/up swapped
            d=blk.shared_expert
            shared_flip=d.down_proj(F.silu(d.up_proj(x))*d.gate_proj(x))
            cmp(routed+shared_flip*gate_sig, out_v, 'shared gate/up swapped')
            # shared gate 2*sigmoid
            cmp(routed+shared*(2*gate_sig), out_v, 'shared 2*sigmoid')
            # shared sigmoid on scalar mean etc
            # Try gate on topk logits normalization using logits? softmax topk == normalized probs
            # Try vllm out decomposition difference
            diff=out_v-ref
            print('diff norm', diff.norm().item(), 'ref norm', ref.norm().item(), 'diff cos with routed', F.cosine_similarity(diff.reshape(1,-1), routed.float().reshape(1,-1)).item(), 'with shared', F.cosine_similarity(diff.reshape(1,-1), shared_gated.float().reshape(1,-1)).item())
            # ratio per token
            print('per-token rel ref-vs-gpu:', [round(((ref[i]-out_v[i]).norm()/out_v[i].norm()).item(),4) for i in range(5)])
