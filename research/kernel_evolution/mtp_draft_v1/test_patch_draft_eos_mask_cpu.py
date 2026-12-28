"""CPU unit test for draft EOS/stop-token masking logic.

Run:
    source /workspace/musa_env.sh
    python /workspace/qwen4_moe_plugin/track_d_mtp_fast/test_patch_draft_eos_mask_cpu.py
"""
from __future__ import annotations

import sys
import types

import numpy as np
import torch

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d_mtp_fast")
import patch_draft_eos_mask as patch  # noqa: E402


class FakeShardIndices:
    def __init__(self, start, end, padding=0):
        self.org_vocab_start_index = start
        self.org_vocab_end_index = end
        self.num_org_vocab_padding = padding


class FakeLMHead:
    def __init__(self, weight, start, end, padding=0):
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.shard_indices = FakeShardIndices(start, end, padding)
        self.tp_size = 1


class FakeLogitsProcessor:
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        return hidden_states @ lm_head.weight.t()


class FakeModel:
    def __init__(self, lm_head):
        self.lm_head = lm_head
        self.logits_processor = FakeLogitsProcessor()


def _setup_fake_lmhead(start=100, end=105, hidden=4):
    # Local logits columns correspond to global ids [start, end).
    torch.manual_seed(1)
    weight = torch.randn(end - start, hidden)
    lm = FakeLMHead(weight, start, end)
    return lm, FakeModel(lm)


class FakeSampler:
    def __init__(self, n=8):
        self.sampling_states = types.SimpleNamespace(max_num_reqs=n)


class FakeRunner:
    def __init__(self, sampler):
        self.sampler = sampler


class FakeSpeculator:
    def __init__(self, model, runner):
        self.model = model
        self._qwen4_runner = runner


def _sp(ignore_eos, stops, eos=None):
    all_stop = set(stops)
    if eos is not None:
        all_stop.add(eos)
    return types.SimpleNamespace(
        ignore_eos=ignore_eos,
        stop_token_ids=list(stops),
        all_stop_token_ids=all_stop,
        eos_token_id=eos,
    )


def main():
    patch._TORCH = torch
    patch._LMHEAD = types.SimpleNamespace(
        _resolve_head=lambda model: (model.logits_processor, model.lm_head),
        _warn_once=lambda *a, **k: None,
    )

    # 1) Request param capture + active-batch all-ignore-eos check.
    sampler = FakeSampler()
    sampler.sampling_states.max_num_reqs = 8
    patch._record_request_params(sampler, 0, _sp(True, [248044], eos=248044))
    patch._record_request_params(sampler, 2, _sp(True, [248044, 99], eos=248044))
    patch._record_request_params(sampler, 3, _sp(False, [77], eos=None))
    runner = FakeRunner(sampler)
    lm, model = _setup_fake_lmhead()
    spec = FakeSpeculator(model, runner)
    batch_all = types.SimpleNamespace(idx_mapping_np=np.array([0, 2]))
    active, stops = patch._active_batch_mask_state(spec, batch_all)
    assert active is True and stops == (99, 248044), (active, stops)
    batch_mixed = types.SimpleNamespace(idx_mapping_np=np.array([0, 3]))
    active, stops = patch._active_batch_mask_state(spec, batch_mixed)
    assert active is False and stops == ()
    batch_empty = types.SimpleNamespace(idx_mapping_np=np.array([]))
    active, stops = patch._active_batch_mask_state(spec, batch_empty)
    assert active is False

    # 2) Persistent local mask contents.
    mask = patch._ensure_draft_stop_mask(spec)
    assert mask is not None and mask.dtype == torch.bool and mask.shape == (5,)
    patch._refresh_draft_stop_mask(spec, True, (101, 104, 200))
    expected = torch.tensor([False, True, False, False, True])
    assert torch.equal(mask.cpu(), expected), mask
    sig = spec._qwen4_draft_stop_mask_sig
    patch._refresh_draft_stop_mask(spec, True, (101, 104, 200))
    assert spec._qwen4_draft_stop_mask_sig == sig
    patch._refresh_draft_stop_mask(spec, False, ())
    assert torch.equal(mask.cpu(), torch.zeros(5, dtype=torch.bool))

    # 3) Masked argmax excludes stop token and returns global shard id.
    hidden = torch.zeros(2, 4)
    lm.weight.data.zero_()
    # Row 0: local argmax id 1 (global 101) is mask target; next best id 3 (103).
    lm.weight.data[1, 0] = 5.0
    lm.weight.data[3, 0] = 3.0
    # Row 1: local argmax id 4 (global 104) is mask target; next best id 0 (100).
    lm.weight.data[4, 1] = 5.0
    lm.weight.data[0, 1] = 2.0
    hidden[0, 0] = 1.0
    hidden[1, 1] = 1.0
    local_mask = torch.tensor([False, True, False, False, True])
    top_masked = patch._masked_local_argmax_ids(model, hidden, local_mask)
    assert top_masked.tolist() == [103, 100], top_masked
    top_unmasked = patch._masked_local_argmax_ids(model, hidden, None)
    assert top_unmasked.tolist() == [101, 104], top_unmasked

    # 4) Target/non-draft path is untouched when no active draft mask is set.
    calls = []

    def orig(model_, hidden_, step=0):
        calls.append((hidden_.shape[0], step))
        return torch.tensor([7])

    patch._ORIG_LOCAL_ARGMAX = orig
    patch._ACTIVE_MASK = None
    out = patch._patched_local_argmax_ids(model, hidden, spec_step_idx=1)
    assert out.tolist() == [7] and calls == [(2, 1)]
    patch._ACTIVE_MASK = local_mask
    out = patch._patched_local_argmax_ids(model, hidden, spec_step_idx=1)
    assert out.tolist() == [103, 100]
    patch._ACTIVE_MASK = None

    print("ALL DRAFT EOS MASK CPU TESTS PASSED")


if __name__ == "__main__":
    main()
