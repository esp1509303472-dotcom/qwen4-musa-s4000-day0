#!/usr/bin/env python3
import os, time, torch
from vllm.plugins import load_general_plugins
load_general_plugins()
from transformers import AutoTokenizer, AutoConfig
from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
M="/workspace/models/Qwen4-35B-A3B"
tok=AutoTokenizer.from_pretrained(M, trust_remote_code=True)
cfg=AutoConfig.from_pretrained(M, trust_remote_code=True)
t0=time.time()
print("loading model on CPU...", flush=True)
model=Qwen4ExpForConditionalGeneration.from_pretrained(
    M, config=cfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu")
model.eval()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)
prompt="The capital of France is"
ids=tok(prompt, return_tensors="pt").input_ids
print("prompt ids:", ids.tolist(), "decode:", repr(tok.decode(ids[0].tolist())), flush=True)
with torch.no_grad():
    out=model(input_ids=ids, use_cache=False)
logits=out.logits[0,-1].float()
vals, idx=torch.topk(logits, 10)
print("last-token top10:", [(int(i), tok.decode([int(i)]), round(float(v),3)) for v,i in zip(vals,idx)], flush=True)
# quick greedy generation
with torch.no_grad():
    gen=model.generate(ids, max_new_tokens=12, do_sample=False)
print("greedy completion:", repr(tok.decode(gen[0].tolist())), flush=True)
# chat prompt check
msgs=[{"role":"user","content":"What is 2 + 2? Reply with the number only."}]
chat_ids=tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", reasoning_effort="off")["input_ids"]
print("chat prompt len:", chat_ids.shape[-1], flush=True)
with torch.no_grad():
    gen2=model.generate(chat_ids, max_new_tokens=16, do_sample=False)
print("chat completion:", repr(tok.decode(gen2[0].tolist())), flush=True)
print("CPU_REF_DONE", flush=True)
