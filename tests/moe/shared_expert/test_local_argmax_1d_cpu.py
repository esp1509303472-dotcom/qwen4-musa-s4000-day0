#!/usr/bin/env python3
"""CPU unit tests for shared-expert 1D contiguous packed local-argmax overlay."""
from __future__ import annotations
import os, sys, torch
TRACK = os.path.dirname(os.path.abspath(__file__))
if TRACK not in sys.path:
    sys.path.insert(0, TRACK)
import local_argmax_1d as lma
import qwen4_moe_plugin_impl.patch_lmhead_greedy as base

base._torch = torch


class _Shard:
    def __init__(self, start, pad):
        self.org_vocab_start_index = int(start)
        self.num_org_vocab_padding = int(pad)


class _MockLM:
    def __init__(self, tp_size, start, pad):
        self.tp_size = int(tp_size)
        self.shard_indices = _Shard(start, pad)


class _MockLP:
    def __init__(self, logits, scale=1.0, soft_cap=None):
        self.logits = logits
        self.scale = scale
        self.soft_cap = soft_cap
        self.logits_as_input = False

    def _apply_head(self, lm, hidden_states, embedding_bias):
        return self.logits.clone()


class _MockModel:
    def __init__(self, lp, lm, d2t=None):
        self.logits_processor = lp
        self.lm_head = lm
        self.draft_id_to_target_id = d2t


def _masked_shard(full, start, shard, pad):
    x = full[:, start:start + shard].clone()
    if pad > 0:
        x[:, -pad:] = -float("inf")
    return x


def _expected_packed(full, tp, shard, vocab):
    out = []
    for r in range(tp):
        start = r * shard
        pad = max(0, start + shard - vocab)
        x = _masked_shard(full, start, shard, pad)
        vals, idx = x.max(dim=-1)
        gidx = idx.to(torch.int64) + start
        packed = torch.cat([vals.float().contiguous().view(torch.int32), gidx.to(torch.int32)], dim=0)
        out.append(packed)
    return out


class _MockGroup:
    """Simulates GroupCoordinator.all_gather(input, dim=0) for 1D inputs."""
    def __init__(self, caller_rank, expected_packed):
        self.caller_rank = caller_rank
        self.expected_packed = expected_packed
        self.calls = 0
        self.received = []

    def all_gather(self, tensor, dim=0):
        self.calls += 1
        self.received.append(tensor.clone())
        assert dim == 0, f"expected dim=0, got {dim}"
        assert tensor.ndim == 1, f"expected 1D packed tensor, got {tensor.shape}"
        assert tensor.is_contiguous(), "packed tensor must be contiguous"
        assert tensor.dtype == torch.int32, f"packed dtype {tensor.dtype}"
        exp = self.expected_packed[self.caller_rank]
        assert tensor.shape == exp.shape == (2 * (exp.numel() // 2),)
        n = exp.numel() // 2
        assert torch.equal(tensor[:n].view(torch.float32), exp[:n].view(torch.float32))
        assert torch.equal(tensor[n:], exp[n:])
        return torch.cat(self.expected_packed, dim=0).contiguous()


class _RaisingGroup:
    def __init__(self):
        self.calls = 0

    def all_gather(self, tensor, dim=0):
        self.calls += 1
        raise RuntimeError("injected collective failure")


def _make_case(rows=5, seed=7):
    tp = 4
    shard = 256
    vocab = 1000
    g = torch.Generator().manual_seed(seed)
    full = torch.randn(rows, tp * shard, generator=g, dtype=torch.float32).to(torch.bfloat16)
    full[:, vocab:] = 1000.0  # poison padding columns
    # Deterministic tie cases:
    full[0, :] = -5.0
    full[0, 17] = 1.0
    full[0, 600] = 1.0  # cross-rank tie: rank0 wins (first)
    full[1, :] = -5.0
    full[1, 10] = 2.0
    full[1, 20] = 2.0  # within-rank tie: first local index
    full[2, :] = -7.5
    full[2, 999] = 0.5
    # keep row 3 random; row 4 tie across rank2 and rank3
    if rows > 4:
        full[4, :] = -3.0
        full[4, 512 + 3] = 4.0
        full[4, 768 + 7] = 4.0  # rank2 wins
    expected_packed = _expected_packed(full, tp, shard, vocab)
    masked = full[:, :vocab]
    ref_idx = masked.max(dim=-1).indices.to(torch.int64).to(torch.int64)
    return full, tp, shard, vocab, expected_packed, ref_idx


def _call_rank(full, rank, tp, shard, vocab, expected_packed, d2t=None, warn=None):
    start = rank * shard
    pad = max(0, start + shard - vocab)
    lp = _MockLP(full[:, start:start + shard].clone())
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm, d2t=d2t)
    group = _MockGroup(rank, expected_packed)
    out = lma.local_argmax_ids_1d(
        model,
        torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch,
        get_tp_group_fn=lambda: group,
        warn_fn=warn or (lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected warning"))),
    )
    return out, group


def test_exact_equivalence_all_ranks_and_packed_layout():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case()
    for r in range(tp):
        out, group = _call_rank(full, r, tp, shard, vocab, expected_packed)
        assert out is not None and out.shape == ref_idx.shape and out.dtype == torch.int64
        assert torch.equal(out, ref_idx), f"rank {r}: {out.tolist()} vs {ref_idx.tolist()}"
        assert group.calls == 1, f"expected ONE all_gather, got {group.calls}"
        assert group.received[0].numel() == 2 * full.shape[0]
    print("PASS exact_equivalence_all_ranks_and_packed_layout")


def test_tie_semantics_cross_and_within_rank():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case(rows=6, seed=99)
    assert ref_idx[0].item() == 17
    assert ref_idx[1].item() == 10
    assert ref_idx[4].item() == 512 + 3
    for r in range(tp):
        out, group = _call_rank(full, r, tp, shard, vocab, expected_packed)
        assert torch.equal(out, ref_idx)
        assert group.calls == 1
    print("PASS tie_semantics_cross_and_within_rank")


def test_padding_mask_does_not_affect_selection():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case(rows=4, seed=5)
    assert ref_idx[3].item() < vocab
    r = 3  # padded shard
    out, group = _call_rank(full, r, tp, shard, vocab, expected_packed)
    assert torch.equal(out, ref_idx)
    print("PASS padding_mask_does_not_affect_selection")


def test_repeated_graph_like_calls_one_gather_each():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case(rows=5, seed=17)
    r = 2
    start, pad = r * shard, 0
    lp = _MockLP(full[:, start:start + shard].clone())
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm)
    group = _MockGroup(r, expected_packed)
    outs = []
    for _ in range(5):
        out = lma.local_argmax_ids_1d(
            model,
            torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
            torch_module=torch,
            get_tp_group_fn=lambda: group,
            warn_fn=lambda *a, **k: None,
        )
        outs.append(out)
    assert group.calls == 5
    for out in outs:
        assert torch.equal(out, ref_idx)
        assert torch.equal(out, outs[0])
    print("PASS repeated_graph_like_calls_one_gather_each")


def test_tp1_and_d2t_mapping():
    fd = torch.randn((3, 32), dtype=torch.float32).to(torch.bfloat16)
    lp = _MockLP(fd)
    lm = _MockLM(1, 0, 0)
    d2t = torch.arange(32, dtype=torch.int64) + 100
    model = _MockModel(lp, lm, d2t=d2t)
    out = lma.local_argmax_ids_1d(
        model, torch.empty((3, 4), dtype=torch.bfloat16), torch_module=torch,
        get_tp_group_fn=lambda: (_ for _ in ()).throw(AssertionError("no gather expected")),
        warn_fn=lambda *a, **k: None,
    )
    base_ids = fd.max(dim=-1).indices.to(torch.int64)
    assert torch.equal(out, base_ids + d2t[base_ids])
    # TP4 + d2t
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case(rows=4, seed=3)
    d2t4 = torch.arange(vocab, dtype=torch.int64) + 7
    out, group = _call_rank(full, 1, tp, shard, vocab, expected_packed, d2t=d2t4)
    assert torch.equal(out, ref_idx + d2t4[ref_idx])
    print("PASS tp1_and_d2t_mapping")


def test_collective_exception_returns_none_and_warns():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case()
    lp = _MockLP(full[:, 0:shard].clone())
    lm = _MockLM(tp, 0, 0)
    model = _MockModel(lp, lm)
    group = _RaisingGroup()
    warnings = []
    out = lma.local_argmax_ids_1d(
        model, torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch, get_tp_group_fn=lambda: group,
        warn_fn=lambda msg, exc_info=False: warnings.append(msg),
    )
    assert out is None and group.calls == 1 and len(warnings) == 1
    print("PASS collective_exception_returns_none_and_warns")


def test_unexpected_gather_shape_returns_none():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case()
    class _BadGroup:
        def __init__(self): self.calls = 0
        def all_gather(self, tensor, dim=0):
            self.calls += 1
            return torch.zeros((tensor.numel(),), dtype=torch.int32)  # wrong length
    lp = _MockLP(full[:, 0:shard].clone())
    lm = _MockLM(tp, 0, 0)
    model = _MockModel(lp, lm)
    g = _BadGroup()
    warnings = []
    out = lma.local_argmax_ids_1d(
        model, torch.empty((full.shape[0], 4), dtype=torch.bfloat16),
        torch_module=torch, get_tp_group_fn=lambda: g,
        warn_fn=lambda msg, exc_info=False: warnings.append(msg),
    )
    assert out is None and g.calls == 1 and len(warnings) == 1
    print("PASS unexpected_gather_shape_returns_none")


def test_empty_rows():
    lp = _MockLP(torch.empty((0, 8)))
    lm = _MockLM(4, 0, 0)
    model = _MockModel(lp, lm)
    out = lma.local_argmax_ids_1d(
        model, torch.empty((0, 4), dtype=torch.bfloat16), torch_module=torch,
        get_tp_group_fn=lambda: (_ for _ in ()).throw(AssertionError("no gather")),
    )
    assert out is not None and out.shape == (0,) and out.dtype == torch.int64
    print("PASS empty_rows")


def test_install_overlay_idempotent_and_wrapped():
    orig = base._model_local_argmax_ids
    lma._INSTALLED = False
    lma._ORIGINAL = None
    try:
        assert lma.install() is True
        patched = base._model_local_argmax_ids
        assert patched is not orig
        assert getattr(patched, "_qwen4_local_argmax_1d", False)
        assert lma.install() is True
        assert base._model_local_argmax_ids is patched
    finally:
        lma.restore()
        assert base._model_local_argmax_ids is orig
    print("PASS install_overlay_idempotent_and_wrapped")


def test_installed_overlay_uses_single_1d_gather():
    full, tp, shard, vocab, expected_packed, ref_idx = _make_case(rows=5, seed=31)
    rank = 1
    start = rank * shard
    pad = max(0, start + shard - vocab)
    lp = _MockLP(full[:, start:start + shard].clone())
    lm = _MockLM(tp, start, pad)
    model = _MockModel(lp, lm)
    group = _MockGroup(rank, expected_packed)
    orig_get = getattr(base, "_get_tp_group", None)
    orig_torch = getattr(base, "_torch", None)
    orig_fn = base._model_local_argmax_ids
    lma._INSTALLED = False
    lma._ORIGINAL = None
    try:
        base._torch = torch
        base._get_tp_group = lambda: group
        assert lma.install() is True
        out = base._model_local_argmax_ids(model, torch.empty((full.shape[0], 4), dtype=torch.bfloat16))
        assert out is not None and torch.equal(out, ref_idx)
        assert group.calls == 1
    finally:
        lma.restore()
        assert base._model_local_argmax_ids is orig_fn
        if orig_get is not None:
            base._get_tp_group = orig_get
        base._torch = orig_torch
    print("PASS installed_overlay_uses_single_1d_gather")


def main():
    tests = [
        test_exact_equivalence_all_ranks_and_packed_layout,
        test_tie_semantics_cross_and_within_rank,
        test_padding_mask_does_not_affect_selection,
        test_repeated_graph_like_calls_one_gather_each,
        test_tp1_and_d2t_mapping,
        test_collective_exception_returns_none_and_warns,
        test_unexpected_gather_shape_returns_none,
        test_empty_rows,
        test_install_overlay_idempotent_and_wrapped,
        test_installed_overlay_uses_single_1d_gather,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
            import traceback; traceback.print_exc()
    print(f"\n{len(tests)-failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
