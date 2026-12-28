"""CPU tests for MTP draft W4A16 quantization exactness and layout."""
from __future__ import annotations

import json
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
from patch_mtp_draft_w4a16_moe import quantize_w4a16_group64


def _slice(root, key, idx=slice(0, 1)):
    wm = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]
    with safe_open(root + "/" + wm[key], framework="pt", device="cpu") as f:
        return f.get_slice(key)[idx]


def _dequant(packed, scale):
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    q = q.reshape(*q.shape[:-1], scale.shape[-1], 64).float()
    return (q * scale.float().unsqueeze(-1)).reshape(*q.shape[:-2], q.shape[-2] * 64)


def test_exact_target_checkpoint():
    bf_root = "/workspace/models/Qwen4-35B-A3B"
    w4_root = "/workspace/models/Qwen4-35B-A3B-W4A16"
    for name, k_bf, k_p, k_s in (
        (
            "gate_up",
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            "model.language_model.layers.0.mlp.experts.gate_up_proj_packed",
            "model.language_model.layers.0.mlp.experts.gate_up_proj_scale",
        ),
        (
            "down",
            "model.language_model.layers.0.mlp.experts.down_proj",
            "model.language_model.layers.0.mlp.experts.down_proj_packed",
            "model.language_model.layers.0.mlp.experts.down_proj_scale",
        ),
    ):
        bf = _slice(bf_root, k_bf)
        packed_ckpt = _slice(w4_root, k_p).contiguous().view(torch.uint8)
        scale_ckpt = _slice(w4_root, k_s).float()
        packed, scale = quantize_w4a16_group64(bf)
        assert packed.shape == packed_ckpt.shape, (name, packed.shape, packed_ckpt.shape)
        assert scale.shape == scale_ckpt.shape
        assert torch.equal(packed, packed_ckpt), f"{name} packed mismatch"
        assert torch.equal(scale, scale_ckpt), f"{name} scale mismatch"
        print(f"PASS target checkpoint exact match: {name} {tuple(packed.shape)}")


def test_mtp_expert_error():
    root = "/workspace/models/Qwen4-35B-A3B-W4A16"
    for name, key in (
        ("mtp_gate_up", "mtp.layers.0.mlp.experts.gate_up_proj"),
        ("mtp_down", "mtp.layers.0.mlp.experts.down_proj"),
    ):
        bf = _slice(root, key)
        packed, scale = quantize_w4a16_group64(bf)
        deq = _dequant(packed, scale)
        err = (deq - bf.float()).abs()
        rel = err.norm() / (bf.float().norm() + 1e-12)
        print(
            f"PASS quantized {name} shape={tuple(bf.shape)}->{tuple(packed.shape)} "
            f"max_abs={err.max().item():.5f} rel_l2={rel.item():.5f}"
        )
        assert rel.item() < 0.12


def test_roundtrip_random():
    torch.manual_seed(0)
    for shape in ((7, 128), (4, 5, 256), (3, 64)):
        w = torch.randn(shape, dtype=torch.bfloat16)
        packed, scale = quantize_w4a16_group64(w)
        deq = _dequant(packed, scale)
        rel = (deq - w.float()).norm() / (w.float().norm() + 1e-12)
        assert rel < 0.15, (shape, rel)
        assert packed.dtype == torch.uint8 and scale.dtype == torch.float32
        assert packed.shape == (*shape[:-1], shape[-1] // 2)
        assert scale.shape == (*shape[:-1], shape[-1] // 64)
        # zeros stay finite / zero after dequant
        z = torch.zeros(2, 64, dtype=torch.bfloat16)
        pz, sz = quantize_w4a16_group64(z)
        assert torch.isfinite(sz).all() and (pz == 0x88).all()
    print("PASS random roundtrip shapes/zp/zeros")


if __name__ == "__main__":
    test_exact_target_checkpoint()
    test_mtp_expert_error()
    test_roundtrip_random()
    print("ALL MTP DRAFT W4A16 CPU TESTS PASSED")
