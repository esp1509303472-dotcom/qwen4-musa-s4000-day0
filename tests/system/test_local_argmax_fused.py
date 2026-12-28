#!/usr/bin/env python3
"""CPU unit tests for system fused local-argmax overlay."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

TRACK_DIR = os.path.dirname(os.path.abspath(__file__))
if TRACK_DIR not in sys.path:
    sys.path.insert(0, TRACK_DIR)

import patch_lmhead_greedy_fused as fused  # noqa: E402
import qwen4_moe_plugin_impl.patch_lmhead_greedy as base  # noqa: E402

# Install-time context normally provided by patch_lmhead_greedy.install().
base._torch = torch
base._np = np


class _Shard:
    def __init__(self, start: int, pad: int):
        self.org_vocab_start_index = int(start)
        self.num_org_vocab_padding = int(pad)


class _MockLM:
    def __init__(self, tp_size: int, start: int, pad: int):
        self.tp_size = int(tp_size)
        self.shard_indices = _Shard(start, pad)


class _MockLP:
    def __init__(self, logits: torch.Tensor, reuse: bool = False, scale=1.0, soft_cap=None):
        self.logits = logits
        self.reuse = reuse
        self.scale = scale
        self.soft_cap = soft_cap
        self.logits_as_input = False
        self.last = None

    def _apply_head(self, lm, hidden_states, embedding_bias):
        out = self.logits if self.reuse else self.logits.clone()
        self.last = out
        return out


class _MockModel:
    def __init__(self, lp, lm, d2t=None):
        self.logits_processor = lp
        self.lm_head = lm
        self.draft_id_to_target_id = d2t


class _MockGroup:
    def __init__(self, caller_rank: int, expected_pairs: list[torch.Tensor]):
        self.caller_rank = caller_rank
        self.expected_pairs = expected_pairs
        self.calls: list[torch.Tensor] = []

    def all_gather(self, tensor: torch.Tensor, dim: int = -1):
        self.calls.append(tensor.clone())
        assert dim == -1, f"unexpected gather dim {dim}"
        exp = self.expected_pairs[self.caller_rank]
        assert tensor.shape == exp.shape, (tensor.shape, exp.shape)
        assert torch.allclose(tensor[..., 0], exp[..., 0], atol=1e-3, rtol=0.0)
        assert torch.equal(tensor[..., 1], exp[..., 1])
        return torch.cat(self.expected_pairs, dim=-1)


class _RaisingGroup:
    def __init__(self):
        self.calls = 0

    def all_gather(self, tensor, dim=-1):
        self.calls += 1
        raise RuntimeError("injected collective failure")


def _local_pair(logits: torch.Tensor, start: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    masked = logits.clone()
    if pad > 0:
        masked[..., -pad:] = -float("inf")
    vals, idx = masked.max(dim=-1)
    global_idx = idx.to(torch.int64) + start
    return torch.stack([vals.float(), global_idx.to(torch.float32)], dim=-1), global_idx


def _make_case(row_count=5, seed=7):
    # TP=4, padded per-rank shard 256, real vocab 1000 (rank 3 has 24 pad cols).
    tp = 4
    shard = 256
    vocab = 1000
    g = torch.Generator().manual_seed(seed)
    full = torch.randn((row_count, tp * shard), generator=g, dtype=torch.bfloat16)
    # Poison padding columns (global ids >= vocab) with huge values.
    full[:, vocab:] = 1000.0
    # Add ties: row 0 has equal maxima in rank0 and rank2; row1 has within-rank tie.
    full[0, :] = -5.0
    full[0, 17] = 1.0
    full[0, 600] = 1.0
    full[1, :] = -5.0
    full[1, 10] = 2.0
    full[1, 20] = 2.0
    pairs = []
    for r in range(tp):
        start = r * shard
        pad = max(0, start + shard - vocab)
        pair, _ = _local_pair(full[:, start:start + shard].clone(), start, pad)
        pairs.append(pair)
    ref_vals, ref_idx = full[:, :vocab].max(dim=-1)
    return full, tp, shard, vocab, pairs, ref_idx.to(torch.int64)


def test_exact_equivalence_all_ranks():
    full, tp, shard, vocab, pairs, ref_idx = _make_case()
    for r in range(tp):
        start = r * shard
        pad = max(0, start + shard - vocab)
        lp = _MockLP(full[:, start:start + shard], reuse=False)
        lm = _MockLM(tp, start, pad)
        model = _MockModel(lp, lm)
        group = _MockGroup(r, pairs)
        out = fused.fused_local_argmax_ids(
            model,
            torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
            torch_module=torch,
            get_tp_group_fn=lambda g=group: g,
            warn_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected warn")),
        )
        assert out is not None and out.shape == ref_idx.shape
        assert torch.equal(out, ref_idx), f"rank {r} mismatch: {out} vs {ref_idx}"
        assert len(group.calls) == 1, f"expected ONE all_gather, got {len(group.calls)}"
        assert group.calls[0].shape == (full.shape[0], 2)


def test_inplace_padding_mask_avoids_clone():
    full, tp, shard, vocab, pairs, ref_idx = _make_case(seed=11)
    r = 3  # padded shard
    start = r * shard
    pad = start + shard - vocab
    lp = _MockLP(full[:, start:start + shard], reuse=True)
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm)
    group = _MockGroup(r, pairs)
    out = fused.fused_local_argmax_ids(
        model,
        torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: group,
        warn_fn=lambda *a, **k: None,
    )
    assert torch.equal(out, ref_idx)
    # reuse=True means the same tensor object is returned by _apply_head; if
    # the in-place path ran, its pad region is now -inf.
    assert lp.last is not None
    assert torch.isinf(lp.last[..., -pad:]).all() and (lp.last[..., -pad:] < 0).all()


def test_clone_fallback_when_inplace_forbidden():
    class _ReadOnlyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def __setitem__(self, key, val):
            raise RuntimeError("read-only tensor")

        def clone(self, *args, **kwargs):
            return self.as_subclass(torch.Tensor).clone(*args, **kwargs)

    full, tp, shard, vocab, pairs, ref_idx = _make_case(seed=13)
    r = 3
    start = r * shard
    pad = start + shard - vocab
    ro = _ReadOnlyTensor(full[:, start:start + shard].clone())
    lp = _MockLP(ro, reuse=False)
    # Force the exact object (not .clone()) to exercise the except branch.
    lp._apply_head = lambda lm, h, b: ro  # type: ignore[method-assign]
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm)
    group = _MockGroup(r, pairs)
    out = fused.fused_local_argmax_ids(
        model,
        torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: group,
        warn_fn=lambda *a, **k: None,
    )
    assert torch.equal(out, ref_idx)
    assert len(group.calls) == 1


def test_tp1_and_d2t_mapping():
    full = torch.randn((3, 32), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3))
    lp = _MockLP(full)
    lm = _MockLM(1, 0, 0)
    d2t = torch.arange(32, dtype=torch.int64) + 100
    model = _MockModel(lp, lm, d2t=d2t)
    out = fused.fused_local_argmax_ids(
        model,
        torch.empty((3, 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: (_ for _ in ()).throw(AssertionError("no TP gather expected")),
        warn_fn=lambda *a, **k: None,
    )
    base_ids = full.max(dim=-1).indices.to(torch.int64)
    assert torch.equal(out, base_ids + d2t[base_ids])


def test_collective_exception_returns_none_and_warns():
    full, tp, shard, vocab, pairs, ref_idx = _make_case()
    lp = _MockLP(full[:, 0:shard])
    lm = _MockLM(tp, 0, 0)
    model = _MockModel(lp, lm)
    group = _RaisingGroup()
    warnings = []
    out = fused.fused_local_argmax_ids(
        model,
        torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: group,
        warn_fn=lambda msg, exc_info=False: warnings.append(msg),
    )
    assert out is None
    assert len(warnings) == 1
    assert group.calls == 1


def test_large_vocab_bound_falls_back():
    lp = _MockLP(torch.randn((2, 8), dtype=torch.bfloat16))
    start = (1 << 24) - 4
    lm = _MockLM(4, start, 0)
    model = _MockModel(lp, lm)
    fallback_calls = []

    def fallback(*args):
        fallback_calls.append(args)
        return torch.tensor([1234], dtype=torch.int64)

    out = fused.fused_local_argmax_ids(
        model,
        torch.empty((2, 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: (_ for _ in ()).throw(AssertionError("must not gather")),
        warn_fn=lambda *a, **k: None,
        fallback_fn=fallback,
    )
    assert torch.equal(out, torch.tensor([1234], dtype=torch.int64))
    assert len(fallback_calls) == 1


def test_repeated_graph_like_calls_one_gather_each():
    full, tp, shard, vocab, pairs, ref_idx = _make_case(seed=17)
    r = 2
    start = r * shard
    pad = max(0, start + shard - vocab)
    lp = _MockLP(full[:, start:start + shard])
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm)
    group = _MockGroup(r, pairs)
    for _ in range(3):
        out = fused.fused_local_argmax_ids(
            model,
            torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
            torch_module=torch,
            get_tp_group_fn=lambda: group,
            warn_fn=lambda *a, **k: None,
        )
        assert torch.equal(out, ref_idx)
    assert len(group.calls) == 3


def test_install_overlay_idempotent_and_wrapped():
    original = base._model_local_argmax_ids
    base._model_local_argmax_ids = original  # ensure known state
    fused._INSTALLED = False
    fused._ORIGINAL = None
    try:
        assert fused.install_fused() is True
        patched = base._model_local_argmax_ids
        assert patched is not original
        assert getattr(patched, "_qwen4_fused_patch", False)
        assert fused.install_fused() is True
        assert base._model_local_argmax_ids is patched
    finally:
        base._model_local_argmax_ids = original
        fused._INSTALLED = False
        fused._ORIGINAL = None


def main():
    tests = [
        test_exact_equivalence_all_ranks,
        test_inplace_padding_mask_avoids_clone,
        test_clone_fallback_when_inplace_forbidden,
        test_tp1_and_d2t_mapping,
        test_collective_exception_returns_none_and_warns,
        test_large_vocab_bound_falls_back,
        test_repeated_graph_like_calls_one_gather_each,
        test_install_overlay_idempotent_and_wrapped,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
