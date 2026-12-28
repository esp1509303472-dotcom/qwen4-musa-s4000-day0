"""CPU-only tests for router fusion router softmax/top-k semantics.

Run on a CPU login/shell (no MUSA/GPU job, no vllm service):

    python3 test_router_topk_cpu.py

Validates the pure CPU/torch mock (router_topk_mock.mock_vllm_topk_gating)
bit-for-bit against an independent scalar float32 loop reference for edge
cases (ties, near-ties, -inf, NaN/+inf, magnitudes, padding, renormalize,
k=1/3/8), and checks larger M=64/192/256 shapes against deterministic
stable-argsort/torch-softmax expectations.
"""
from __future__ import annotations

import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from router_topk_mock import (
    E,
    mock_vllm_topk_gating,
    scalar_vllm_topk_gating,
)


def _assert_bit_equal(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    assert a.dtype == b.dtype, (label, a.dtype, b.dtype)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    if a.dtype == torch.float32:
        ab = a.detach().contiguous().view(torch.int32)
        bb = b.detach().contiguous().view(torch.int32)
        if not torch.equal(ab, bb):
            idx = (ab != bb).nonzero()[0].tolist()
            raise AssertionError(
                f"{label}: bit mismatch at {idx}: "
                f"{a[tuple(idx)].item()!r} ({hex(int(ab[tuple(idx)]) & 0xFFFFFFFF)}) vs "
                f"{b[tuple(idx)].item()!r} ({hex(int(bb[tuple(idx)]) & 0xFFFFFFFF)})"
            )
    else:
        assert torch.equal(a, b), (label, a, b)


def _check_scalar(name, logits, k, *, renormalize=True, is_padding=None):
    w_mock, i_mock = mock_vllm_topk_gating(
        logits, k, renormalize=renormalize, is_padding=is_padding
    )
    w_ref, i_ref = scalar_vllm_topk_gating(
        logits, k, renormalize=renormalize, is_padding=is_padding
    )
    _assert_bit_equal(w_mock, w_ref, f"{name} weights")
    _assert_bit_equal(i_mock, i_ref, f"{name} ids")
    assert w_mock.dtype == torch.float32 and i_mock.dtype == torch.int32
    assert w_mock.shape == (int(logits.shape[0]), int(k))
    assert i_mock.shape == (int(logits.shape[0]), int(k))
    assert w_mock.is_contiguous() and i_mock.is_contiguous()
    return w_mock, i_mock


def test_exact_ties():
    # All-equal row -> uniform softmax, tie picks lowest experts 0..7.
    logits = torch.zeros(1, E, dtype=torch.bfloat16)
    w, ids = _check_scalar("ties_zero", logits, 8)
    assert ids[0].tolist() == list(range(8)), ids
    assert torch.equal(w, torch.full((1, 8), 0.125, dtype=torch.float32)), w

    # Ties across lanes and within lanes: 10 equal top experts, others -inf.
    rows = []
    top = [2, 3, 10, 11, 64, 65, 130, 131, 250, 251]
    rows.append([float("-inf")] * E)
    for e in top:
        rows[-1][e] = 1.0
    rows.append([float("-inf")] * E)
    for e in [8, 9, 10, 11, 12, 13, 14, 15]:  # all 8 slots of lane 1
        rows[-1][e] = 3.0
    rows.append([float("-inf")] * E)
    for e in [5, 6, 7, 40, 100, 200, 201, 202, 255]:  # 9 tied max experts
        rows[-1][e] = -2.5
    logits = torch.tensor(rows, dtype=torch.bfloat16)
    w, ids = _check_scalar("ties_multi", logits, 8)
    assert ids[0].tolist() == [2, 3, 10, 11, 64, 65, 130, 131], ids[0].tolist()
    assert ids[1].tolist() == list(range(8, 16)), ids[1].tolist()
    assert ids[2].tolist() == [5, 6, 7, 40, 100, 200, 201, 202], ids[2].tolist()
    # Renorm over ties with -inf siblings: weights are exactly 1/8-ish; sum to 1.
    for r in range(3):
        assert abs(float(w[r].sum()) - 1.0) < 1e-6, (r, w[r])
    print("PASS test_exact_ties")


def test_near_ties():
    # BF16 ULP neighbors: 1.0 (0x3f80) < 1.0078125 (0x3f81) < 1.015625 (0x3f82)
    rows = [[float("-inf")] * E for _ in range(2)]
    rows[0][200] = 1.0
    rows[0][100] = 1.0078125
    rows[0][0] = 0.9921875
    rows[1][8] = 1.0
    rows[1][9] = 1.0078125  # same lane as 8
    rows[1][200] = 1.0  # tie with 8 at lower value than 9
    rows[1][100] = 1.015625
    logits = torch.tensor(rows, dtype=torch.bfloat16)
    w, ids = _check_scalar("near_ties", logits, 3)
    assert ids[0].tolist() == [100, 200, 0], ids[0].tolist()
    assert ids[1].tolist() == [100, 9, 8], ids[1].tolist()

    # Random near-tie perturbations: every pair (2i, 2i+1) differs by <=1 ULP.
    torch.manual_seed(7)
    base = (torch.randn(1, E) * 3.0).to(torch.bfloat16)
    vals = base.view(torch.int16).clone()
    vals[0, 1::2] = vals[0, ::2]  # exact duplicates -> ties
    add = torch.randint(0, 2, (E // 2,), dtype=torch.int16)
    vals[0, 1::2] = vals[0, 1::2] + add
    logits = vals.view(torch.bfloat16)
    w, ids = _check_scalar("near_ties_random", logits, 8)
    fvals = logits.float()
    expect = torch.argsort(-fvals, dim=1, stable=True)[:, :8].to(torch.int32)
    assert torch.equal(ids, expect), (ids, expect)
    print("PASS test_near_ties")


def test_special_values():
    rows = []
    # -inf mixed with finite
    row = [0.25] * E
    for e in range(0, E, 13):
        row[e] = float("-inf")
    rows.append(row)
    # all -inf
    rows.append([float("-inf")] * E)
    # all NaN
    rows.append([float("nan")] * E)
    # partial NaN
    row = [0.5] * E
    row[17] = float("nan")
    rows.append(row)
    # +inf
    row = [0.0] * E
    row[9] = float("inf")
    rows.append(row)
    # +inf and -inf mixed
    row = [0.0] * E
    row[9] = float("inf")
    row[10] = float("-inf")
    rows.append(row)
    logits = torch.tensor(rows, dtype=torch.bfloat16)
    w, ids = _check_scalar("special", logits, 8)
    assert ids[0].tolist() == [1, 2, 3, 4, 5, 6, 7, 8], ids[0].tolist()
    for r in (1, 2, 3, 4, 5):
        assert ids[r].tolist() == list(range(8)), (r, ids[r].tolist())
        assert torch.all(w[r] == 0.0), (r, w[r])
    assert torch.isfinite(w).all()
    print("PASS test_special_values")


def test_magnitudes():
    torch.manual_seed(11)
    for scale in (1e-3, 1.0, 1e2, 1e4, 1e30):
        logits = (torch.randn(3, E) * scale).to(torch.bfloat16)
        # add huge row-wise offsets that must cancel via max subtraction
        logits[1] = (logits[1].float() + 5000.0).to(torch.bfloat16)
        logits[2] = (logits[2].float() - 5000.0).to(torch.bfloat16)
        w, ids = _check_scalar(f"mag_{scale:g}", logits, 8)
        assert torch.isfinite(w).all(), (scale, w)
        assert abs(float(w.float().sum(dim=-1).mean()) - 1.0) < 1e-5, (scale, w)
        fvals = logits.float()
        expect = torch.argsort(-fvals, dim=1, stable=True)[:, :8].to(torch.int32)
        # The kernel selects on post-softmax probabilities; at large scales
        # lower logits underflow to 0 and selection falls back to lowest-index
        # zero ties.  The first selection is always the max logit (lowest tie).
        assert torch.equal(ids[:, 0], expect[:, 0]), (scale, ids[:, 0], expect[:, 0])
        if scale <= 1.0:
            # For non-underflow scales, probabilities preserve logit order.
            assert torch.equal(ids, expect), (scale, ids, expect)
    # Varying magnitudes per row
    rows = []
    for scale in (1e-2, 1.0, 1e3, 1e10):
        rows.append((torch.randn(E) * scale).to(torch.bfloat16))
    w, ids = _check_scalar("mag_rows", torch.stack(rows), 8)
    assert torch.isfinite(w).all()
    print("PASS test_magnitudes")


def test_renormalize_and_k():
    torch.manual_seed(13)
    logits = (torch.randn(3, E) * 2.0).to(torch.bfloat16)
    for k in (1, 3, 8):
        for renorm in (True, False):
            w, ids = _check_scalar(
                f"k{k}_renorm{renorm}", logits, k, renormalize=renorm
            )
            if renorm:
                assert abs(float(w.sum(dim=-1).mean()) - 1.0) < 1e-6
            fvals = logits.float()
            expect = torch.argsort(-fvals, dim=1, stable=True)[:, :k].to(torch.int32)
            assert torch.equal(ids, expect), (k, renorm, ids, expect)
    print("PASS test_renormalize_and_k")


def test_padding_mask():
    torch.manual_seed(17)
    logits = (torch.randn(3, E) * 1.5).to(torch.bfloat16)
    pad = torch.tensor([False, True, False])
    w_nopad, ids_nopad = mock_vllm_topk_gating(logits, 8, renormalize=True)
    w, ids = _check_scalar("padding", logits, 8, is_padding=pad)
    assert ids[1].tolist() == [-1] * 8, ids[1].tolist()
    assert torch.equal(w, w_nopad)
    assert torch.equal(ids[0], ids_nopad[0]) and torch.equal(ids[2], ids_nopad[2])
    print("PASS test_padding_mask")


def test_large_shapes():
    torch.manual_seed(23)
    for M in (64, 192, 256):
        logits = (torch.randn(M, E) * 2.5).to(torch.bfloat16)
        w, ids = mock_vllm_topk_gating(logits, 8, renormalize=True)
        fvals = logits.float()
        expect = torch.argsort(-fvals, dim=1, stable=True)[:, :8].to(torch.int32)
        assert torch.equal(ids, expect), (M, "ids mismatch")
        # weights match renormalized top-k softmax (allowing exp/order rounding)
        sel_logits = fvals.gather(1, expect.long())
        ref_w = torch.softmax(sel_logits, dim=-1)
        max_diff = float((w - ref_w).abs().max())
        assert max_diff < 1e-5, (M, max_diff)
        assert (w >= 0).all() and torch.isfinite(w).all()
        assert abs(float(w.sum(dim=-1).min()) - 1.0) < 1e-5
        assert abs(float(w.sum(dim=-1).max()) - 1.0) < 1e-5
        # all-equal row tie behavior at scale
        ties = torch.zeros(M, E, dtype=torch.bfloat16)
        wt, idt = mock_vllm_topk_gating(ties, 8, renormalize=True)
        assert torch.equal(idt, torch.arange(8, dtype=torch.int32).expand(M, 8))
        assert torch.equal(wt, torch.full((M, 8), 0.125, dtype=torch.float32))
    print("PASS test_large_shapes")


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    assert E == 256
    test_exact_ties()
    test_near_ties()
    test_special_values()
    test_magnitudes()
    test_renormalize_and_k()
    test_padding_mask()
    test_large_shapes()
    print("ALL TRACK W CPU ROUTER MOCK TESTS PASSED")


if __name__ == "__main__":
    main()
