#!/usr/bin/env python3
import os, time, json
import torch
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoTokenizer, AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration

M = "/workspace/models/Qwen4-35B-A3B"
OUT = "/workspace/debug/cpu"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
ids = tok("The capital of France is", return_tensors="pt").input_ids
print("ids:", ids.tolist(), flush=True)
assert ids.tolist() == [[760, 6511, 314, 9338, 369]], ids.tolist()
cfg = AutoConfig.from_pretrained(M, trust_remote_code=True)
t0 = time.time()
model = Qwen4ExpForConditionalGeneration.from_pretrained(
    M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)
lm = model.model.language_model
print("lm class:", type(lm), "layers:", len(lm.layers), flush=True)
print("model.lm_head:", type(getattr(model, "lm_head", None)), flush=True)

def first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            t = first_tensor(y)
            if t is not None:
                return t
    if isinstance(x, dict):
        for y in x.values():
            t = first_tensor(y)
            if t is not None:
                return t
    return None

def save(name, x):
    t = first_tensor(x)
    if t is not None:
        torch.save(t.detach().to("cpu"), os.path.join(OUT, name + ".pt"))

def add_hook(mod, name, is_idx=False):
    def pre(_m, args, kwargs):
        t = first_tensor((args, kwargs))
        if t is not None:
            save(name + "_in", t)
    def post(_m, args, kwargs, out):
        t = first_tensor(out)
        if t is not None:
            save(name + "_out", t)
        if is_idx:
            save(name + "_mask", out)
    mod.register_forward_pre_hook(pre, with_kwargs=True)
    mod.register_forward_hook(post, with_kwargs=True)

add_hook(lm.embed_tokens, "embedding")
for i, layer in enumerate(lm.layers):
    L = f"L{i:02d}"
    add_hook(layer, L)
    attn = getattr(layer, "linear_attn", None)
    if attn is None:
        attn = layer.self_attn
    add_hook(attn, f"{L}_attn")
    add_hook(layer.mlp, f"{L}_mlp")
    if getattr(layer, "ple", None) is not None:
        add_hook(layer.ple, f"{L}_ple")
    if getattr(layer, "self_attn", None) is not None and getattr(layer.self_attn, "indexer", None) is not None:
        add_hook(layer.self_attn.indexer, f"{L}_indexer", is_idx=True)

with torch.no_grad():
    out = model(input_ids=ids, use_cache=False)
save("final_logits", out.logits)
print("forward done; logits shape", tuple(out.logits.shape), flush=True)
vals, idx = torch.topk(out.logits[0, -1].float().cpu(), 5)
print("CPU top5:", [(int(i), tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(vals, idx)], flush=True)
print("CPU_DEBUG_DONE", flush=True)
