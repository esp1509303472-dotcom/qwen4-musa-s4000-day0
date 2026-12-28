import json, torch, sys
from safetensors import safe_open
root="/workspace/models/Qwen4-35B-A3B-W4A16"
wm=json.load(open(root+"/model.safetensors.index.json"))["weight_map"]
dev=torch.device("musa:0")
def load(key):
    with safe_open(root+"/"+wm[key],framework="pt",device="cpu") as f:
        return f.get_slice(key)[:]
for key in ("mtp.fc_embedding.weight","mtp.fc_hidden.weight"):
    w=load(key).to(dev).contiguous()
    print(key, w.shape, w.dtype)
    for M,lead in ((192,()), (64,()), (192,(4,))):
        torch.manual_seed(0)
        if lead:
            x=torch.randn((M,)+lead+(2048,),dtype=torch.bfloat16,device=dev)
        else:
            x=torch.randn(M,2048,dtype=torch.bfloat16,device=dev)
        shards=[w[r*512:(r+1)*512] for r in range(4)]
        local=[torch.nn.functional.linear(x, s) for s in shards]
        gathered=torch.cat(local, dim=-1)
        full=torch.nn.functional.linear(x, w)
        eq=torch.equal(gathered, full)
        diff=(gathered.float()-full.float()).abs().max().item()
        print(f"  shape={tuple(x.shape)} bit_equal={eq} max_diff={diff}")
