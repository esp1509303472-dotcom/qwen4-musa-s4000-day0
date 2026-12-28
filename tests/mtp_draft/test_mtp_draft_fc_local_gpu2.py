"""GPU2 test: MTP draft fc_embedding/fc_hidden local full linear patch.

Uses the actual checkpoint mtp.fc_embedding.weight / mtp.fc_hidden.weight
(2 x 8 MB) and a fake 4-rank TP group to verify:
  * gathered [2048,2048] weights replace per-rank [512,2048] shards
  * local F.linear output is bit-identical to shard-local F.linear + rank concat
    for 2-D [M,2048] and 3-D [M,4,2048] (hc_count=4) inputs
  * guards skip unsupported modules (bias/wrong shape)
  * idempotence.
"""
from __future__ import annotations

import json
import sys
import types

import torch
from safetensors import safe_open

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")
import patch_mtp_draft_fc_local as pfc


class FakeTPGroup:
    def __init__(self, full_weight):
        self.world_size = 4
        self.rank_in_group = 0
        self.full = full_weight
        self.calls = 0

    def all_gather(self, local_w, dim=-1):
        self.calls += 1
        assert dim == 0
        rows = self.full.shape[0] // 4
        assert torch.equal(local_w, self.full[self.rank_in_group * rows : (self.rank_in_group + 1) * rows])
        return self.full


class FakeColumnLinear(torch.nn.Module):
    def __init__(self, full_weight, rank=0):
        super().__init__()
        self.tp_size = 4
        self.tp_rank = rank
        self.input_size = 2048
        self.output_size = 2048
        self.gather_output = True
        self.bias = None
        self.skip_bias_add = False
        self.return_bias = False
        rows = full_weight.shape[0] // 4
        self.weight = torch.nn.Parameter(
            full_weight[rank * rows : (rank + 1) * rows].clone(), requires_grad=False
        )
        self.old_forward_calls = 0

    def forward(self, x):
        self.old_forward_calls += 1
        return torch.nn.functional.linear(x, self.weight)


def load_weight(key):
    root = "/workspace/models/Qwen4-35B-A3B-W4A16"
    wm = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]
    with safe_open(root + "/" + wm[key], framework="pt", device="cpu") as f:
        return f.get_slice(key)[:]


def main():
    assert pfc.install() is True
    dev = torch.device("musa:0")
    w_emb = load_weight("mtp.fc_embedding.weight").to(dev).contiguous()
    w_hid = load_weight("mtp.fc_hidden.weight").to(dev).contiguous()
    assert w_emb.shape == (2048, 2048) and w_emb.dtype == torch.bfloat16
    assert w_hid.shape == (2048, 2048) and w_hid.dtype == torch.bfloat16

    mod_emb = FakeColumnLinear(w_emb)
    mod_hid = FakeColumnLinear(w_hid)
    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(fc_embedding=mod_emb, fc_hidden=mod_hid)
    )
    group = FakeTPGroup(w_emb)  # full slice used by sanity check; any full works for both? need per module full
    # Fake group must return the matching full weight per call; use a group adapter.
    class GroupAdapter:
        def __init__(self):
            self.world_size = 4
            self.rank_in_group = 0
            self.calls = 0
            self.next_full = None
        def all_gather(self, local_w, dim=-1):
            self.calls += 1
            return self.next_full
    ga = GroupAdapter()
    # optimize calls all_gather in order fc_embedding then fc_hidden; adapt by inspecting local slice match
    def all_gather(local_w, dim=-1):
        ga.calls += 1
        for full in (w_emb, w_hid):
            rows = full.shape[0] // 4
            if torch.equal(local_w, full[0:rows]):
                return full
        raise AssertionError("unknown shard")
    ga.all_gather = all_gather

    patched = pfc.optimize_draft_model(fake_model, tp_group=ga)
    assert patched == 2, patched
    assert ga.calls == 2
    assert mod_emb.gather_output is False and mod_hid.gather_output is False
    assert tuple(mod_emb.weight.shape) == (2048, 2048)
    assert tuple(mod_hid.weight.shape) == (2048, 2048)
    assert mod_emb._qwen4_fc_local_optimized and mod_hid._qwen4_fc_local_optimized
    print("PASS gathered full weights installed for fc_embedding/fc_hidden")

    torch.manual_seed(0)
    for name, mod, full in (("fc_embedding", mod_emb, w_emb), ("fc_hidden", mod_hid, w_hid)):
        for shape in ((192, 2048), (64, 2048), (192, 4, 2048)):
            x = torch.randn(shape, dtype=torch.bfloat16, device=dev)
            shards = [full[r * 512 : (r + 1) * 512] for r in range(4)]
            ref = torch.cat([torch.nn.functional.linear(x, s) for s in shards], dim=-1)
            out = mod(x)
            assert torch.equal(out, ref), f"{name} {shape}: max diff {(out.float()-ref.float()).abs().max().item()}"
            assert out.shape == (*shape[:-1], 2048)
            assert mod.old_forward_calls == 0
        print(f"PASS {name}: bit-identical local linear for 2D/3D shapes (max_diff=0)")

    # Unsupported guard: bias present -> skipped, forward untouched.
    bad = FakeColumnLinear(w_emb)
    bad.bias = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    mock = types.SimpleNamespace(model=types.SimpleNamespace(fc_embedding=bad, fc_hidden=None))
    assert pfc.optimize_draft_model(mock, tp_group=ga) == 0
    assert not getattr(bad, "_qwen4_fc_local_optimized", False)
    assert tuple(bad.weight.shape) == (512, 2048)
    print("PASS unsupported module (bias) skipped safely")

    # Idempotence.
    n = pfc.optimize_draft_model(fake_model, tp_group=ga)
    assert n == 2 and tuple(mod_emb.weight.shape) == (2048, 2048)
    print("PASS optimize_draft_model idempotent")
    print(f"GPU memory allocated: {torch.musa.memory_allocated() / 1e6:.1f} MB")
    print("ALL TRACK_D2 MTP FC-LOCAL GPU2 TESTS PASSED")


if __name__ == "__main__":
    main()
