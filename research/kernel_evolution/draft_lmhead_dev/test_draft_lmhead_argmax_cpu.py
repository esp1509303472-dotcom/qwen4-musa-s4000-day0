# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for wave6 draft_lmhead_argmax (mock torch TP group)."""

import os
import sys
import types
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import draft_lmhead_argmax as mod  # noqa: E402

mod._TORCH = torch
mod._NP = np


class UnquantizedEmbeddingMethod:
    pass


class FakeShardIndices:
    def __init__(self, start, end, pad=0):
        self.org_vocab_start_index = start
        self.org_vocab_end_index = end
        self.num_org_vocab_padding = pad


class FakeLP:
    def __init__(self, scale=1.0, soft_cap=None):
        self.scale = scale
        self.soft_cap = soft_cap
        self.logits_as_input = False
        self.head_dtype = None

    def _apply_head(self, lm, hidden_states, embedding_bias=None):
        assert embedding_bias is None
        return torch.nn.functional.linear(hidden_states, lm.weight)


class FakeLM:
    def __init__(self, weight, shard_indices, tp_size, quant=True):
        self.weight = weight
        self.shard_indices = shard_indices
        self.tp_size = tp_size
        self.quant_method = UnquantizedEmbeddingMethod() if quant else object()


class FakeModel:
    def __init__(self, lp, lm, d2t=None):
        self.logits_processor = lp
        self.lm_head = lm
        self.draft_id_to_target_id = d2t


class FakeTPGroup:
    """all_gather(dim=0) concatenates precomputed rank-major parts."""

    def __init__(self, parts):
        self.parts = parts
        self.calls = 0
        self.inputs = []

    def all_gather(self, tensor, dim=0):
        assert dim == 0
        self.calls += 1
        self.inputs.append(tensor.clone())
        return torch.cat(self.parts, dim=0)


class FakeGroupOneDim:
    """Simple fake group for TP=1 semantics; also catches full-logit gather."""

    def __init__(self):
        self.calls = 0

    def all_gather(self, tensor, dim=0):
        self.calls += 1
        if torch.is_floating_point(tensor):
            raise AssertionError("full-vocab floating all_gather must not happen")
        return tensor


def make_rank_models(full_logits_weight, tp_size, pad_last=0, start_vocab=0):
    """Shard a [V, K] weight matrix into tp contiguous vocab shards."""
    V = full_logits_weight.shape[0]
    base = V // tp_size
    models = []
    starts = []
    ends = []
    pos = 0
    for r in range(tp_size):
        size = base if r < tp_size - 1 else V - base * (tp_size - 1)
        w = full_logits_weight[pos:pos + size]
        pad = pad_last if r == tp_size - 1 else 0
        if pad:
            # Poison padding columns; they must never win.
            w = torch.cat([w, torch.full((pad, w.shape[1]), 1e4, dtype=w.dtype)], dim=0)
        si = FakeShardIndices(start_vocab + pos, start_vocab + pos + size, pad)
        models.append(FakeModel(FakeLP(), FakeLM(w, si, tp_size)))
        starts.append(start_vocab + pos)
        ends.append(start_vocab + pos + size)
        pos += size
    return models, starts, ends


def local_packed_part(torch, model, hidden, chunk_cols=0):
    lp, lm = model.logits_processor, model.lm_head
    vals, idx = mod._local_argmax(torch, lp, lm, hidden, chunk_cols)
    start = int(lm.shard_indices.org_vocab_start_index)
    gidx = idx.to(torch.int64) + start
    vals_f = vals.float().contiguous().reshape(-1)
    return torch.cat([vals_f.view(torch.int32), gidx.to(torch.int32).contiguous()], dim=0)


def run_tp_sim(full_logits_weight, hidden, tp_size, pad_last=0, chunk_cols=0):
    models, starts, ends = make_rank_models(full_logits_weight, tp_size, pad_last=pad_last)
    parts = [local_packed_part(torch, m, hidden, chunk_cols=chunk_cols) for m in models]
    group = FakeTPGroup(parts)
    outs = []
    for r, m in enumerate(models):
        out = mod.local_argmax_ids(
            m, hidden, torch_module=torch,
            get_tp_group_fn=lambda g=group: g,
            chunk_cols=chunk_cols,
        )
        outs.append(out)
    return outs, group, parts


class TestDraftLocalArgmax(unittest.TestCase):
    def test_tp1_sizes_and_vocab_248320(self):
        torch.manual_seed(0)
        V, K = 1024, 8
        W = torch.randn(V, K, dtype=torch.bfloat16)
        for M in (0, 1, 3, 4, 64, 192, 256):
            H = torch.randn(M, K, dtype=torch.bfloat16)
            model = FakeModel(FakeLP(), FakeLM(W, FakeShardIndices(0, V), 1))
            out = mod.local_argmax_ids(model, H, torch_module=torch)
            ref = torch.nn.functional.linear(H, W).argmax(dim=-1) if M else torch.empty(0, dtype=torch.int64)
            self.assertEqual(out.shape[0], M)
            self.assertTrue(torch.equal(out, ref), f"M={M}")
        # Real 248320 vocab, TP=1, M=3 and M=64.
        W2 = torch.randn(248320, 4, dtype=torch.bfloat16)
        m2 = FakeModel(FakeLP(), FakeLM(W2, FakeShardIndices(0, 248320), 1))
        for M in (3, 64):
            H2 = torch.randn(M, 4, dtype=torch.bfloat16)
            out = mod.local_argmax_ids(m2, H2, torch_module=torch)
            ref = torch.nn.functional.linear(H2, W2).argmax(dim=-1)
            self.assertTrue(torch.equal(out, ref), f"V=248320 M={M}")

    def test_tp4_all_sizes_equivalence_and_single_1d_gather(self):
        torch.manual_seed(1)
        V, K = 1008, 8
        W = torch.randn(V, K, dtype=torch.bfloat16)
        H_list = {M: torch.randn(M, K, dtype=torch.bfloat16) for M in (1, 3, 4, 64, 192, 256)}
        for M, H in H_list.items():
            outs, group, parts = run_tp_sim(W, H, tp_size=4)
            ref = torch.nn.functional.linear(H, W).argmax(dim=-1)
            for r, out in enumerate(outs):
                self.assertTrue(torch.equal(out, ref), f"M={M} rank={r}")
            self.assertEqual(group.calls, 4)  # exactly one gather per rank
            for inp in group.inputs:
                self.assertEqual(inp.ndim, 1)
                self.assertEqual(inp.dtype, torch.int32)
                self.assertEqual(inp.shape[0], 2 * M)
                self.assertTrue(inp.is_contiguous())

    def test_padding_excluded_and_chunked_equivalence(self):
        torch.manual_seed(2)
        V, K = 1000, 8
        W = torch.randn(V, K, dtype=torch.bfloat16)
        for M in (3, 64, 192, 256):
            H = torch.randn(M, K, dtype=torch.bfloat16)
            ref = torch.nn.functional.linear(H, W).argmax(dim=-1)
            for chunk in (0, 64, 256, 1024):
                outs, group, _ = run_tp_sim(W, H, tp_size=4, pad_last=7, chunk_cols=chunk)
                for r, out in enumerate(outs):
                    self.assertTrue(torch.equal(out, ref), f"M={M} chunk={chunk} rank={r}")
                self.assertEqual(group.calls, 4)

    def test_exact_ties_within_and_across_ranks(self):
        torch.manual_seed(3)
        V, K = 64, 2
        H = torch.zeros(1, K, dtype=torch.float32)
        H[0, 0] = 1.0
        rows = [
            [0.0] * 64,
        ]
        # Row 0: within-rank tie at local ids 10 and 11 (values 5.0).
        logits = rows[0][:]
        logits[10] = logits[11] = 5.0
        logits[0] = 4.0
        # Rank0 = 0..15 -> expects 10.
        W = torch.tensor([[v, 0.0] for v in logits], dtype=torch.float32)
        outs, _, _ = run_tp_sim(W, H, tp_size=4)
        expect = torch.tensor([10], dtype=torch.int64)
        for out in outs:
            self.assertTrue(torch.equal(out, expect))

        # Row 1: cross-rank tie rank0 id 5 and rank2 id 33 both 7.0 -> 5.
        logits = [0.0] * 64
        logits[5] = 7.0
        logits[33] = 7.0
        W = torch.tensor([[v, 0.0] for v in logits], dtype=torch.float32)
        outs, _, _ = run_tp_sim(W, H, tp_size=4)
        for out in outs:
            self.assertTrue(torch.equal(out, torch.tensor([5], dtype=torch.int64)))

        # Row 2: cross-rank tie rank1 id 20 and rank3 id 55 both 9.0 -> 20.
        logits = [0.0] * 64
        logits[20] = 9.0
        logits[55] = 9.0
        W = torch.tensor([[v, 0.0] for v in logits], dtype=torch.float32)
        outs, _, _ = run_tp_sim(W, H, tp_size=4)
        for out in outs:
            self.assertTrue(torch.equal(out, torch.tensor([20], dtype=torch.int64)))

        # Row 3: NaN first occurrence at id 20 (rank1) vs id 55 (rank3).
        logits = [0.0] * 64
        logits[20] = float("nan")
        logits[55] = float("nan")
        logits[10] = 3.0
        W = torch.tensor([[v, 0.0] for v in logits], dtype=torch.float32)
        ref = (H @ W.float().t()).argmax(dim=-1)
        outs, _, _ = run_tp_sim(W, H, tp_size=4)
        for out in outs:
            self.assertTrue(torch.equal(out, ref), f"{out} vs {ref}")

    def test_soft_cap_scale_d2t(self):
        torch.manual_seed(4)
        V, K = 1008, 8
        W = torch.randn(V, K, dtype=torch.float32)
        H = torch.randn(64, K, dtype=torch.float32)
        d2t = torch.arange(V, dtype=torch.int64) + 10
        lp = FakeLP(scale=0.5, soft_cap=7.0)
        models, starts, ends = make_rank_models(W, 4)
        for m in models:
            m.logits_processor = lp
            m.draft_id_to_target_id = d2t
        parts = [local_packed_part(torch, m, H) for m in models]
        group = FakeTPGroup(parts)
        ref_logits = torch.tanh((H @ W.t()) / 7.0) * 7.0 * 0.5
        ref = ref_logits.argmax(dim=-1)
        ref = ref + d2t[ref]
        for m in models:
            out = mod.local_argmax_ids(
                m, H, torch_module=torch, get_tp_group_fn=lambda g=group: g
            )
            self.assertTrue(torch.equal(out, ref))

    def test_fallback_on_bad_collective_and_no_full_float_gather(self):
        torch.manual_seed(5)
        V, K = 64, 4
        W = torch.randn(V, K)
        H = torch.randn(3, K)
        models, starts, ends = make_rank_models(W, 4)
        # TP=1 must never issue a float gather.
        m1 = FakeModel(FakeLP(), FakeLM(W, FakeShardIndices(0, V), 1))
        g = FakeGroupOneDim()
        out = mod.local_argmax_ids(
            m1, H, torch_module=torch, get_tp_group_fn=lambda: g
        )
        self.assertEqual(g.calls, 0)
        self.assertTrue(torch.equal(out, (H @ W.t()).argmax(dim=-1)))

        class BadGroup:
            def all_gather(self, t, dim=0):
                return torch.zeros(1, dtype=torch.int32)

        res = mod.local_argmax_ids(
            models[0], H, torch_module=torch,
            get_tp_group_fn=lambda: BadGroup(),
        )
        self.assertIsNone(res)
        # Two-gather fallback helper must reproduce full argmax.
        parts_v = []
        parts_i = []
        for r, m in enumerate(models):
            vals, idx = mod._local_argmax(
                torch, m.logits_processor, m.lm_head, H, 0
            )
            parts_v.append(vals.float().contiguous().reshape(-1))
            gidx = idx.to(torch.int64) + starts[r]
            parts_i.append(gidx.to(torch.int32).contiguous().reshape(-1))

        class TwoGatherGroup:
            def all_gather(self, t, dim=0):
                if t.shape[0] == H.shape[0]:
                    if t.dtype == torch.float32:
                        return torch.cat(parts_v, dim=0)
                    return torch.cat(parts_i, dim=0)
                return torch.zeros(1, dtype=torch.int32)

        g2 = TwoGatherGroup()
        lv = parts_v[0]
        gi = parts_i[0].to(torch.int64)
        top2 = mod._two_gather_reduce(torch, lv, gi, 4, g2)
        self.assertTrue(torch.equal(top2, torch.nn.functional.linear(H, W).argmax(dim=-1)))

    def test_guards_and_sample_draft_wrapper(self):
        os.environ.pop(mod.ENV_STRICT_GREEDY, None)
        ok = types.SimpleNamespace(
            draft_logits=None, draft_watermarker=None, dp_size=1,
            acceptance_estimator=None, enable_adaptive_verification=False,
            pcp_manager=None, vllm_config=None, speculative_config=None,
            _w6_all_greedy_temp=True,
        )
        self.assertTrue(mod._draft_fast_ok(ok, None))
        ok._w6_all_greedy_temp = False
        self.assertFalse(mod._draft_fast_ok(ok, None))
        os.environ[mod.ENV_STRICT_GREEDY] = "0"
        self.assertTrue(mod._draft_fast_ok(ok, None))
        os.environ.pop(mod.ENV_STRICT_GREEDY, None)
        self.assertFalse(mod._draft_fast_ok(ok, torch.zeros(1)))
        ok2 = types.SimpleNamespace(**vars(ok))
        ok2.draft_logits = torch.zeros(1)
        self.assertFalse(mod._draft_fast_ok(ok2, None))
        ok3 = types.SimpleNamespace(**vars(ok))
        ok3.draft_watermarker = object()
        self.assertFalse(mod._draft_fast_ok(ok3, None))
        ok4 = types.SimpleNamespace(**vars(ok))
        ok4.speculative_config = types.SimpleNamespace(draft_sample_method="probabilistic")
        self.assertFalse(mod._draft_fast_ok(ok4, None))
        ok5 = types.SimpleNamespace(**vars(ok))
        ok5._w6_capturing = True
        ok5._w6_capture_local = True
        self.assertTrue(mod._draft_fast_ok(ok5, None))
        ok5._w6_capture_local = False
        self.assertFalse(mod._draft_fast_ok(ok5, None))

        class DummySpec:
            def __init__(self):
                self.model = FakeModel(
                    FakeLP(),
                    FakeLM(torch.randn(16, 4), FakeShardIndices(0, 16), 1),
                )
                self._w6_all_greedy_temp = True
                self.calls = 0

            def sample_draft(self, hidden_states, sample_src_positions, idx_mapping,
                             temperature, seeds, draft_step, draft_logits,
                             spec_step_idx=0):
                self.calls += 1
                return torch.full((hidden_states.shape[0],), 99, dtype=torch.int64)

        mod._install_draft_patch(DummySpec)
        spec = DummySpec()
        H = torch.randn(3, 4)
        out = spec.sample_draft(
            H, None, None, None, None, None, None, 0
        )
        expected = (H @ spec.model.lm_head.weight.t()).argmax(dim=-1)
        self.assertEqual(spec.calls, 0)
        self.assertTrue(torch.equal(out, expected))
        # Non-greedy draft_logits -> original fallback.
        out2 = spec.sample_draft(
            H, None, None, None, None, None, torch.zeros(1), 0
        )
        self.assertEqual(spec.calls, 1)
        self.assertTrue(torch.equal(out2, torch.full((3,), 99, dtype=torch.int64)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
