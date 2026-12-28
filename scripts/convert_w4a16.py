#!/usr/bin/env python3
"""Convert the 40 base Qwen4-35B-A3B routed-MoE experts to CT pack-quantized
symmetric W4A16 (uint4b8, nibble+8) in a NEW dir; all else + SRC stay untouched.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import torch
from safetensors import safe_open
from safetensors.torch import save_file
SRC = os.environ.get("MODEL_SRC", "./models/Qwen4-35B-A3B")
DST = os.environ.get("MODEL_DST", "./models/Qwen4-35B-A3B-W4A16")
BITS = int(os.environ.get("QWEN4_QBITS", "4"))      # 4 default (fastest S4000), 8 = W8A16 fallback
GROUP = int(os.environ.get("QWEN4_QGROUP", "64"))  # S4000 W4A16 supports 64/128
NPROC = int(os.environ.get("QWEN4_NPROC", "4"))    # CPU mmap workers
TTHREADS = int(os.environ.get("QWEN4_TORCH_THREADS", "8"))
PF, OFF = 32 // BITS, 1 << (BITS - 1)
QMAX, QMIN = (1 << (BITS - 1)) - 1, -(1 << (BITS - 1))
QSCALE = ((1 << BITS) - 1) / 2.0                   # 7.5 (W4) / 127.5 (W8)
SUFFIXES = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
def is_base_expert(name):
    if not name.startswith("model.language_model.layers.") or not name.endswith(SUFFIXES):
        return False
    try:
        idx = int(name.split(".layers.", 1)[1].split(".", 1)[0])
    except (IndexError, ValueError):
        return False
    return 0 <= idx < 40
def quantize(name, w):
    assert w.dtype == torch.bfloat16 and w.ndim == 3, (name, w.dtype, tuple(w.shape))
    e, n, k = w.shape
    assert k % GROUP == 0 and k % PF == 0, (name, tuple(w.shape))
    x = w.to(torch.float32).reshape(e, n, k // GROUP, GROUP)
    amax = x.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / QSCALE, torch.ones_like(amax)).to(torch.bfloat16)
    q = torch.round(torch.clamp(x / scale.float().unsqueeze(-1), QMIN, QMAX)).to(torch.int16)
    u = (q + OFF).to(torch.uint8).reshape(e, n, k // PF, PF).to(torch.int32)
    packed = torch.zeros((e, n, k // PF), dtype=torch.int32)
    for i in range(PF):
        packed |= (u[..., i] << (i * BITS))
    return {name + "_packed": packed.contiguous(), name + "_scale": scale.contiguous()}
def process_shard(job):
    src, dst = job
    torch.set_num_threads(TTHREADS)
    out, mapping = {}, {}
    with safe_open(src, framework="pt", device="cpu") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            if is_base_expert(name):
                q = quantize(name, t); out.update(q)
                mapping.update({key: os.path.basename(dst) for key in q})
            else:
                out[name] = t if t.is_contiguous() else t.contiguous()
                mapping[name] = os.path.basename(dst)
    save_file(out, dst, metadata={"format": "pt"})
    return mapping
def main():
    dst = sys.argv[1] if len(sys.argv) > 1 else DST
    if os.path.exists(dst):
        raise SystemExit(f"refusing to touch existing directory: {dst}")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    os.makedirs(dst)
    with open(os.path.join(SRC, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    work, keep = [], set()
    for fn in sorted(set(wm.values())):
        if any(is_base_expert(k) for k, v in wm.items() if v == fn):
            work.append((os.path.join(SRC, fn), os.path.join(dst, fn)))
        else:
            os.symlink(os.path.join(SRC, fn), os.path.join(dst, fn)); keep.add(fn)
    for entry in os.listdir(SRC):
        if entry in ("config.json", "model.safetensors.index.json") or entry.endswith(".safetensors"):
            continue
        os.symlink(os.path.join(SRC, entry), os.path.join(dst, entry))
    with open(os.path.join(SRC, "config.json")) as f:
        cfg = json.load(f)
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "config_groups": {"group_0": {
            "targets": ["RoutedExperts"],
            "weights": {"num_bits": BITS, "type": "int", "symmetric": True,
                        "strategy": "group", "group_size": GROUP, "dynamic": False, "actorder": None},
            "input_activations": None, "output_activations": None}},
        "ignore": ["re:^mtp\\."],
    }
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    new_wm = {k: v for k, v in wm.items() if v in keep}
    with ProcessPoolExecutor(max_workers=min(NPROC, len(work))) as ex:
        for mapping in ex.map(process_shard, work):
            new_wm.update(mapping)
    total = sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst) if f.endswith(".safetensors"))
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_wm.items()))}, f, indent=2)
    print(f"Wrote {dst}: {len(new_wm)} tensors, bits={BITS}, group={GROUP}")
if __name__ == "__main__":
    main()
