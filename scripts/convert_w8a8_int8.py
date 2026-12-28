#!/usr/bin/env python3
"""Convert the 40 base Qwen4-35B-A3B routed-MoE expert tensors from BF16 to a
compressed-tensors pre-quantized W8A8 INT8 checkpoint in a NEW directory.
Source directory and source shards are never modified.
"""
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = os.environ.get("MODEL_SRC", "./models/Qwen4-35B-A3B")
DST = os.environ.get("MODEL_DST", "./models/Qwen4-35B-A3B-W8A8-INT8")
NPROC = int(os.environ.get("QWEN4_NPROC", "4"))
TTHREADS = int(os.environ.get("QWEN4_TORCH_THREADS", "8"))

NUM_LAYERS = 40
QMAX = 127
SCALE_EPS = 1e-12
WEIGHT_SUFFIXES = {
    ".mlp.experts.gate_up_proj": (256, 1024, 2048),
    ".mlp.experts.down_proj": (256, 2048, 512),
}


def base_expert_suffix(name: str) -> Optional[str]:
    if not name.startswith("model.language_model.layers."):
        return None
    tail = name[len("model.language_model.layers."):]
    layer_str, sep, rest = tail.partition(".")
    if not sep or not layer_str.isdigit():
        return None
    layer_idx = int(layer_str)
    if not (0 <= layer_idx < NUM_LAYERS):
        return None
    suffix = "." + rest
    return suffix if suffix in WEIGHT_SUFFIXES else None


def quantize_channel_symmetric(w: torch.Tensor):
    if w.dtype != torch.bfloat16 or w.ndim != 3:
        raise ValueError(f"expected 3-D bfloat16 tensor, got {tuple(w.shape)} {w.dtype}")
    w_f32 = w.to(torch.float32)
    amax = w_f32.abs().amax(dim=-1, keepdim=True)
    scale = (amax / float(QMAX)).clamp_min(SCALE_EPS)
    q = torch.round(w_f32 / scale).clamp(-QMAX, QMAX).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def quantize_weight(name: str, w: torch.Tensor, suffix: str) -> dict:
    expected = WEIGHT_SUFFIXES[suffix]
    if tuple(w.shape) != expected:
        raise ValueError(f"{name}: expected shape {expected}, got {tuple(w.shape)}")
    if w.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected bfloat16 source, got {w.dtype}")
    q, scale = quantize_channel_symmetric(w)
    assert tuple(scale.shape) == (expected[0], expected[1], 1) and scale.dtype == torch.float32
    return {name: q.contiguous(), f"{name}_scale": scale.contiguous()}


def process_shard(job):
    src, dst, basename = job
    torch.set_num_threads(TTHREADS)
    out, mapping = {}, {}
    with safe_open(src, framework="pt", device="cpu") as f:
        for name in f.keys():
            tensor = f.get_tensor(name)
            suffix = base_expert_suffix(name)
            if suffix is not None:
                q = quantize_weight(name, tensor, suffix)
                out.update(q)
                mapping.update({key: basename for key in q})
            else:
                out[name] = tensor if tensor.is_contiguous() else tensor.contiguous()
                mapping[name] = basename
    save_file(out, dst, metadata={"format": "pt"})
    return mapping


def safetensors_data_nbytes(path: str) -> int:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return max((entry["data_offsets"][1] for key, entry in header.items() if key != "__metadata__"), default=0)


def validate_written_shards(work) -> None:
    for _src, dst_path, basename in work:
        with safe_open(dst_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                shape = tuple(sl.get_shape())
                dtype = sl.get_dtype()
                suffix = base_expert_suffix(key)
                if suffix is not None:
                    if dtype != "I8" or shape != WEIGHT_SUFFIXES[suffix]:
                        raise RuntimeError(f"{basename}:{key}: bad {dtype} {shape}")
                    continue
                if key.endswith("_scale"):
                    base_key = key[: -len("_scale")]
                    base_suffix = base_expert_suffix(base_key)
                    if base_suffix is not None:
                        exp = (WEIGHT_SUFFIXES[base_suffix][0], WEIGHT_SUFFIXES[base_suffix][1], 1)
                        if dtype != "F32" or shape != exp:
                            raise RuntimeError(f"{basename}:{key}: bad scale {dtype} {shape}")
                        continue
                if key.startswith("mtp.") and key.endswith(tuple(WEIGHT_SUFFIXES)):
                    if dtype != "BF16":
                        raise RuntimeError(f"{basename}:{key}: MTP not BF16")


def main() -> None:
    dst = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DST)
    src = os.path.abspath(SRC)
    if os.path.lexists(dst):
        raise SystemExit(f"refusing to touch existing destination: {dst}")
    if not os.path.isdir(src):
        raise SystemExit(f"source directory not found: {src}")
    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        src_wm = json.load(f)["weight_map"]
    source_shards = sorted(set(src_wm.values()))
    base_keys = {k for k in src_wm if base_expert_suffix(k) is not None}
    expected_keys = {f"model.language_model.layers.{layer}.mlp.experts.{proj}"
                     for layer in range(NUM_LAYERS) for proj in ("gate_up_proj", "down_proj")}
    if base_keys != expected_keys:
        raise SystemExit("unexpected base routed-expert tensor set")
    rewrite_shards = {src_wm[k] for k in base_keys}
    missing = [fn for fn in source_shards if not os.path.isfile(os.path.join(src, fn))]
    if missing:
        raise SystemExit(f"missing source shards: {missing[:5]}")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    os.makedirs(dst)
    for fn in source_shards:
        if fn not in rewrite_shards:
            os.symlink(os.path.join(src, fn), os.path.join(dst, fn))
    for entry in sorted(os.listdir(src)):
        if entry in ("config.json", "model.safetensors.index.json") or entry.endswith(".safetensors"):
            continue
        os.symlink(os.path.join(src, entry), os.path.join(dst, entry))
    work = [(os.path.join(src, fn), os.path.join(dst, fn), fn) for fn in sorted(rewrite_shards)]
    new_wm = {k: v for k, v in src_wm.items() if v not in rewrite_shards}
    with ProcessPoolExecutor(max_workers=max(1, min(NPROC, len(work)))) as ex:
        for mapping in ex.map(process_shard, work):
            new_wm.update(mapping)
    expected_new_keys = set(src_wm) | {f"{k}_scale" for k in base_keys}
    if set(new_wm) != expected_new_keys:
        raise RuntimeError(f"weight_map mismatch got {len(new_wm)} expected {len(expected_new_keys)}")
    validate_written_shards(work)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "config_groups": {"group_0": {
            "targets": ["RoutedExperts"],
            "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": False, "actorder": None},
            "input_activations": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "token", "dynamic": True},
            "output_activations": None,
        }},
        "ignore": ["re:^mtp\\."],
    }
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    total_size = sum(safetensors_data_nbytes(os.path.join(dst, fn)) for fn in sorted(set(new_wm.values())))
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(new_wm.items()))}, f, indent=2)
    print(f"Wrote {dst}: tensors={len(new_wm)}, total_size={total_size}, rewritten={len(work)}")


if __name__ == "__main__":
    main()
