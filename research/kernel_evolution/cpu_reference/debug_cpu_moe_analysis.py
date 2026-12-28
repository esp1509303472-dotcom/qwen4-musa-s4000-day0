import os, torch, torch.nn.functional as F
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
M='/workspace/models/Qwen4-35B-A3B'
cfg=AutoConfig.from_pretrained(M, trust_remote_code=True)
model=Qwen4ExpForConditionalGeneration.from_pretrained(M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cpu').eval()
blk=model.model.language_model.layers[0].mlp
def ld(p): return torch.load(p,map_location='cpu')
x=ld('/workspace/debug/vllm/L00_mlp_in.pt').to(torch.bfloat16)
out_v=ld('/workspace/debug/vllm/L00_mlp_out.pt').float().reshape(5,2048)
out_c=ld('/workspace/debug/cpu/L00_mlp_out.pt').float().reshape(5,2048)
with torch.no_grad():
    gl=F.linear(x, blk.gate.weight)
    probs=F.softmax(gl.float(), dim=-1)
    topv, topi=torch.topk(probs, blk.gate.top_k, dim=-1)
    normv=topv/topv.sum(-1,keepdim=True)
    w=normv.to(gl.dtype)
    routed=blk.experts(x, topi, w).float()
    shared=blk.shared_expert(x).float()
    gate_sig=torch.sigmoid(blk.shared_expert_gate(x)).float()
    shared_gated=(shared*gate_sig).float()
    ref=(routed+shared_gated)
    print('CPU ref on v_input vs CPU stored out:', ((ref-out_c).norm()/out_c.norm()).item())
    print('out_v norm', out_v.norm().item(), 'routed', routed.norm().item(), 'shared_gated', shared_gated.norm().item(), 'ref', ref.norm().item())
    # least squares per whole tensor
    A=torch.stack([routed.reshape(-1), shared_gated.reshape(-1)],dim=1)
    y=out_v.reshape(-1)
    sol=torch.linalg.lstsq(A, y).solution
    pred=A@sol
    print('global lstsq coeffs [routed, shared_gated]:', sol.tolist(), 'resid_rel', ((pred-y).norm()/y.norm()).item())
    # per token coeffs
    print('per-token lstsq:')
    for i in range(5):
        Ai=torch.stack([routed[i], shared_gated[i]],dim=1)
        yi=out_v[i]
        si=torch.linalg.lstsq(Ai,yi).solution
        pi=Ai@si
        print(i, 'coeff', [round(float(v),4) for v in si], 'resid_rel', round(float((pi-yi).norm()/yi.norm()),4), 'cos_routed', round(F.cosine_similarity(out_v[i:i+1],routed[i:i+1]).item(),4), 'cos_shared', round(F.cosine_similarity(out_v[i:i+1],shared_gated[i:i+1]).item(),4))
    # correlations
    print('global cos out_v-routed', F.cosine_similarity(out_v.reshape(1,-1), routed.reshape(1,-1)).item())
    print('global cos out_v-shared', F.cosine_similarity(out_v.reshape(1,-1), shared_gated.reshape(1,-1)).item())
    print('cos out_v-ref', F.cosine_similarity(out_v.reshape(1,-1), ref.reshape(1,-1)).item())
    # simulate partial shared TP: slice intermediate dim into 4 and sum partials
    d=blk.shared_expert
    # compute per-rank partial shared expert outputs (chunks of intermediate 512)
    gp=d.gate_proj.weight; up=d.up_proj.weight; dp=d.down_proj.weight
    partials=[]
    for r in range(4):
        sl=slice(r*128,(r+1)*128)
        h=F.silu(x.float()@gp[sl].float().T)*(x.float()@up[sl].float().T)
        o=h@dp[:,sl].float().T
        partials.append(o*gate_sig)
    for r in range(4):
        cmp=(routed+partials[r])
        print('single rank shared',r,'rel', round(((cmp-out_v).norm()/out_v.norm()).item(),4))
    # missing one rank shared
    for r in range(4):
        cmp=routed+sum(partials[j] for j in range(4) if j!=r)
        print('missing shared rank',r,'rel',round(((cmp-out_v).norm()/out_v.norm()).item(),4))
    # routed partials: chunk of intermediate 512? routed intermediate dim 512 also
    # compute routed per rank not trivial via experts; use weights manually for topi
    gu=blk.experts.gate_up_proj; down=blk.experts.down_proj
    rpart=[torch.zeros_like(routed) for _ in range(4)]
    for e in range(256):
        hit=(topi==e)
        if not hit.any(): continue
        tok,slot=torch.where(hit)
        xe=x[tok].float()
        g=xe@gu[e,:512].float().T; u=xe@gu[e,512:].float().T
        act=F.silu(g)*u
        for r in range(4):
            sl=slice(r*128,(r+1)*128)
            o=(act[:,sl]@down[e,:,sl].float().T)*normv[tok,slot,None].float()
            rpart[r].index_add_(0,tok,o)
    print('routed partial norm ratios to full:', [round((p.norm()/routed.norm()).item(),4) for p in rpart])
    for r in range(4):
        cmp=sum(rpart[j] for j in range(4) if j!=r)+shared_gated
        print('missing routed rank',r,'rel',round(((cmp-out_v).norm()/out_v.norm()).item(),4))
    # check vllm = sum of 4 routed partial with maybe only 1 shared rank etc combos? skip
