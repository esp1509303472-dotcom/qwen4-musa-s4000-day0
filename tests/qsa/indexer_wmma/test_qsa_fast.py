import os, sys, types, time, math
os.environ.setdefault("MUSA_VISIBLE_DEVICES", "1")
os.environ["QWEN4_QSA_DYNAMIC_INDEXER"] = "1"
HERE = "/workspace/qwen4_moe_plugin/track_j3_indexer"
sys.path.insert(0, HERE)
import torch
torch.musa.set_device(0)

from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer, _gemma_rmsnorm, apply_qsa_rope
from vllm.models.qwen4_exp.common.qsa_cache import (
    circular_qsa_slot_mapping, compressed_qsa_slot_mapping,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope

import qsa_dynamic_indexer_fast as qdi
orig_forward = QSAIndexer.forward
assert qdi.install()
if not getattr(orig_forward, '_qwen4_qsa_dynamic', False):
    assert qdi._ORIG_FORWARD is orig_forward

PAGE = 136
PTW = 128
RAW_PAGE = 8


class FakeRawCache:
    def __init__(self, kv):
        self.kv_cache = kv
        self.key_cache = kv
        self.rope_position_cache = None


class FakeCompCache:
    def __init__(self, kv):
        self.kv_cache = kv
        self.prefix = "fake.compressed_key_cache"


class FakeSelf:
    def __init__(self, raw_meta, comp_meta, rotary, qnorm, knorm, raw_kv, comp_kv):
        self.index_n_heads = 4
        self.index_kv_heads = 1
        self.index_head_dim = 128
        self.token_topk = 2048
        self.compress_ratio = 4
        self.skip_topk = False
        self.indexer_dtype = torch.bfloat16
        self.rotary_emb = rotary
        self.q_layernorm = qnorm
        self.k_layernorm = knorm
        self.raw_key_cache = FakeRawCache(raw_kv)
        self.compressed_key_cache = FakeCompCache(comp_kv)
        self._raw_meta = raw_meta
        self._comp_meta = comp_meta

    @property
    def output_width(self):
        return self.token_topk + self.compress_ratio - 1

    @property
    def packed_output_width(self):
        return self.output_width + 1

    def _metadata(self):
        return (self._raw_meta, self._comp_meta)


_ROTARY = None
def get_rotary():
    global _ROTARY
    if _ROTARY is None:
        rotary = get_rope(
            head_size=256,
            max_position=81920,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "rope_type": "default",
            },
            dtype=torch.bfloat16,
            mrope_positions_factor=1,
        )
        _ROTARY = rotary.to("musa")
    return _ROTARY


def make_setup(q_len=3, num_reqs=64, seq_lens=None, page_size=PAGE, table_width=PTW,
               seed=0, max_seq_meta=40960, skip_topk=False):
    if seq_lens is None:
        seq_lens = [1500] * num_reqs
    seq_lens = [int(x) for x in seq_lens]
    assert len(seq_lens) == num_reqs
    M = q_len * num_reqs
    dev = "musa"
    torch.manual_seed(seed)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=dev), q_len
    )
    qsl = torch.arange(0, M + 1, q_len, dtype=torch.int32, device=dev)
    logical_pos = torch.empty(M, dtype=torch.int64, device=dev)
    for r, sl in enumerate(seq_lens):
        for t in range(q_len):
            logical_pos[r * q_len + t] = sl - q_len + t
    positions = logical_pos.clone()

    # unique physical compressed cache pages per request (no cross-request races)
    num_comp_blocks = num_reqs * table_width
    raw_bt = torch.empty((num_reqs, 1), dtype=torch.int32, device=dev)
    raw_bt[:, 0] = torch.arange(num_reqs, device=dev, dtype=torch.int32) + 1
    comp_bt = torch.empty((num_reqs, table_width), dtype=torch.int32, device=dev)
    for r in range(num_reqs):
        for p in range(table_width):
            comp_bt[r, p] = r * table_width + p
    raw_storage = torch.zeros((num_reqs + 2, RAW_PAGE, 1, 128), dtype=torch.bfloat16, device=dev)
    comp_storage = torch.zeros((num_comp_blocks + 1, page_size, 1, 128), dtype=torch.bfloat16, device=dev)
    torch.manual_seed(seed + 17)
    comp_storage.copy_(torch.randn_like(comp_storage) * 0.5)
    raw_storage.copy_(torch.randn_like(raw_storage) * 0.3)
    raw_slot = circular_qsa_slot_mapping(raw_bt, token_to_req, logical_pos, RAW_PAGE, query_start_loc=qsl)
    comp_slot = compressed_qsa_slot_mapping(comp_bt, token_to_req, logical_pos, page_size, 4)
    row_seq = seq_t.index_select(0, token_to_req.long())
    visible = torch.minimum((logical_pos + 1) // 4, row_seq // 4).clamp_min_(0).to(torch.int32)

    common = dict(
        seq_lens=seq_t, query_start_loc=qsl,
        token_to_req=token_to_req, logical_positions=logical_pos,
        visible_blocks=visible, num_actual_tokens=M,
        num_decodes=num_reqs, num_decode_tokens=M,
        num_prefills=0, num_prefill_tokens=0,
        max_query_len=q_len, decode_query_len=q_len,
        max_seq_len=max_seq_meta,
    )
    raw_meta = types.SimpleNamespace(
        block_table=raw_bt, slot_mapping=raw_slot,
        storage_block_size=RAW_PAGE, compress_ratio=1, **common,
    )
    comp_meta = types.SimpleNamespace(
        block_table=comp_bt, slot_mapping=comp_slot,
        storage_block_size=page_size, compress_ratio=4, **common,
    )

    qnorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    knorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    torch.manual_seed(seed + 31)
    qnorm.weight.data = (torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05)
    knorm.weight.data = (torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05)
    rotary = get_rotary()
    projected_qk = torch.randn(M, 640, dtype=torch.bfloat16, device=dev) * 0.2
    out = torch.full((M, 2052), -7, dtype=torch.int32, device=dev)
    fake = FakeSelf(raw_meta, comp_meta, rotary, qnorm, knorm, raw_storage, comp_storage)
    fake.skip_topk = skip_topk
    attn = types.SimpleNamespace(use_fused_qsa_prepare=False)
    return dict(
        fake=fake, attn=attn, projected_qk=projected_qk, positions=positions,
        out=out, raw_meta=raw_meta, comp_meta=comp_meta,
        raw_kv=raw_storage, comp_kv=comp_storage,
        logical_pos=logical_pos, visible=visible, token_to_req=token_to_req,
        qsl=qsl, seq_t=seq_t, raw_bt=raw_bt, comp_bt=comp_bt,
        M=M, q_len=q_len, num_reqs=num_reqs, page_size=page_size, table_width=table_width,
        meta_cache=dict(logical_pos=logical_pos.clone(), positions=positions.clone(),
                        visible=visible.clone(), raw_slot=raw_slot.clone(),
                        comp_slot=comp_slot.clone(), seq_t=seq_t.clone(),
                        token_to_req=token_to_req.clone(), qsl=qsl.clone()),
    )


def update_seq_lens(setup, new_seq_lens, seed_pqk=None):
    """Update all metadata tensors in place for graph replays."""
    q_len = setup['q_len']; num_reqs = setup['num_reqs']; M = setup['M']
    assert len(new_seq_lens) == num_reqs
    dev = 'musa'
    logical_pos = torch.empty(M, dtype=torch.int64, device=dev)
    for r, sl in enumerate(new_seq_lens):
        for t in range(q_len):
            logical_pos[r * q_len + t] = sl - q_len + t
    seq_t = torch.tensor(new_seq_lens, dtype=torch.int32, device=dev)
    with torch.no_grad():
        setup['raw_meta'].seq_lens.copy_(seq_t)
        setup['comp_meta'].seq_lens.copy_(seq_t)
        setup['raw_meta'].logical_positions.copy_(logical_pos)
        setup['comp_meta'].logical_positions.copy_(logical_pos)
        setup['logical_pos'].copy_(logical_pos)
        setup['positions'].copy_(logical_pos)
        row_seq = seq_t.index_select(0, setup['token_to_req'].long())
        vis = torch.minimum((logical_pos + 1) // 4, row_seq // 4).clamp_min_(0).to(torch.int32)
        setup['raw_meta'].visible_blocks.copy_(vis)
        setup['comp_meta'].visible_blocks.copy_(vis)
        setup['visible'].copy_(vis)
        raw_slot = circular_qsa_slot_mapping(
            setup['raw_bt'], setup['token_to_req'], logical_pos, RAW_PAGE,
            query_start_loc=setup['qsl'],
        )
        comp_slot = compressed_qsa_slot_mapping(
            setup['comp_bt'], setup['token_to_req'], logical_pos, setup['page_size'], 4,
        )
        setup['raw_meta'].slot_mapping.copy_(raw_slot)
        setup['comp_meta'].slot_mapping.copy_(comp_slot)
        if seed_pqk is not None:
            torch.manual_seed(seed_pqk)
            setup['projected_qk'].copy_(torch.randn_like(setup['projected_qk']) * 0.2)
        setup['out'].fill_(-7)


def clone_caches(setup):
    return setup['raw_kv'].clone(), setup['comp_kv'].clone()


def reset_caches(setup, raw_base, comp_base):
    setup['raw_kv'].copy_(raw_base)
    setup['comp_kv'].copy_(comp_base)


def run_reference(setup, raw_base, comp_base):
    raw_ref = raw_base.clone()
    comp_ref = comp_base.clone()
    # hijack cache tensors temporarily without changing metadata tensors
    fake = setup['fake']
    old_raw = fake.raw_key_cache.kv_cache
    old_key = fake.raw_key_cache.key_cache
    old_comp = fake.compressed_key_cache.kv_cache
    fake.raw_key_cache.kv_cache = raw_ref
    fake.raw_key_cache.key_cache = raw_ref
    fake.compressed_key_cache.kv_cache = comp_ref
    out_ref = torch.empty_like(setup['out'])
    orig_forward(fake, setup['projected_qk'], setup['positions'], out=out_ref, attn=setup['attn'])
    torch.musa.synchronize()
    fake.raw_key_cache.kv_cache = old_raw
    fake.raw_key_cache.key_cache = old_key
    fake.compressed_key_cache.kv_cache = old_comp
    return out_ref, raw_ref, comp_ref


def run_dynamic_eager(setup):
    out = setup['out']
    qdi._dynamic_forward(setup['fake'], setup['projected_qk'], setup['positions'],
                         out=out, attn=setup['attn'])
    torch.musa.synchronize()
    return out


def cmp_results(setup, out_ref, raw_ref, comp_ref, out_dyn, raw_dyn, comp_dyn, label, short_expected=False):
    raw_same = torch.equal(raw_ref, raw_dyn)
    comp_same = torch.equal(comp_ref, comp_dyn)
    raw_max = (raw_ref.float() - raw_dyn.float()).abs().max().item()
    comp_max = (comp_ref.float() - comp_dyn.float()).abs().max().item()
    valid_rows = setup['visible'].cpu()
    long_mask = (setup['logical_pos'] >= 2048).cpu()
    # per-row compare: for long rows exact expected (modulo exact-score ties)
    if short_expected:
        # dense fill expected for all rows (seq_len <= 2048)
        exact_short = torch.equal(out_dyn[:, :2051][:, :-1], torch.where(
            torch.arange(2051, device='musa').unsqueeze(0) < (setup['logical_pos'] + 1).clamp(max=2051).unsqueeze(1),
            torch.arange(2051, device='musa').unsqueeze(0).expand(setup['M'], -1).int(), -1))
    long_rows = torch.nonzero(long_mask, as_tuple=False).flatten().tolist()
    short_rows = torch.nonzero(~long_mask, as_tuple=False).flatten().tolist()
    mismatch_long = 0
    tie_swaps = 0
    for r in long_rows:
        a = out_dyn[r, :2051].cpu()
        b = out_ref[r, :2051].cpu()
        if not torch.equal(a, b):
            diff = (a != b).nonzero().flatten().tolist()
            cnt_a = int(out_dyn[r, 2051].item())
            cnt_b = int(out_ref[r, 2051].item())
            va = a[a >= 0]
            vb = b[b >= 0]
            same_set = (cnt_a == cnt_b) and torch.equal(torch.sort(va).values, torch.sort(vb).values)
            if same_set:
                tie_swaps += 1
            else:
                mismatch_long += 1
                if mismatch_long <= 3:
                    print(f"  long row {r} mismatch n={len(diff)} cnt={cnt_a}/{cnt_b} first cols={diff[:6]}")
                    for c in diff[:4]:
                        ia, ib = int(a[c]), int(b[c])
                        print(f"    col {c} ours={ia} ref={ib}")
    # short rows: compare set/count and exact dense fill
    short_bad = 0
    for r in short_rows:
        pos = int(setup['logical_pos'][r].item())
        cnt = min(max(pos + 1, 0), 2051)
        a = out_dyn[r, :2051].cpu()
        exp = torch.full((2051,), -1, dtype=torch.int32)
        if cnt > 0:
            exp[:cnt] = torch.arange(cnt, dtype=torch.int32)
        if not torch.equal(a, exp):
            short_bad += 1
        if int(out_dyn[r, 2051].item()) != cnt:
            short_bad += 1
        # set equality with original reference for representative rows
        if r in short_rows[:4]:
            b = out_ref[r, :2051].cpu()
            cnt_ref = int(out_ref[r, 2051].item())
            seta = set(a[a >= 0].tolist()); setb = set(b[b >= 0].tolist())
            if cnt_ref != cnt or seta != setb:
                short_bad += 1
                print(f"  short row {r} set mismatch cnt ours/ref={cnt}/{cnt_ref} setdiff={len(seta ^ setb)}")
    print(f"[{label}] raw_bit_exact={raw_same} (max={raw_max:.2e}) comp_bit_exact={comp_same} (max={comp_max:.2e}) "
          f"long_rows={len(long_rows)} long_mismatch_rows={mismatch_long} tie_swap_rows={tie_swaps} "
          f"short_rows={len(short_rows)} short_bad={short_bad}")
    return raw_same and comp_same and mismatch_long == 0 and short_bad == 0


def main():
    # 1) single-step correctness at required seq_lens (all 64 requests same seq)
    ok_all = True
    for seq_len in (1500, 3072, 32768, 66560):
        q_len = 3; num_reqs = 64
        s = make_setup(q_len, num_reqs, [seq_len] * num_reqs, seed=100 + seq_len % 100)
        raw_base, comp_base = clone_caches(s)
        out_ref, raw_ref, comp_ref = run_reference(s, raw_base, comp_base)
        reset_caches(s, raw_base, comp_base)
        s['out'].fill_(-7)
        out_dyn = run_dynamic_eager(s)
        ok = cmp_results(s, out_ref, raw_ref, comp_ref, out_dyn, s['raw_kv'], s['comp_kv'],
                         f"seq={seq_len}", short_expected=(seq_len <= 2048))
        ok_all = ok_all and ok
        del s
        torch.musa.empty_cache()
    print("single-step all ok:", ok_all)

    # 2) mixed seq_lens across 64 requests
    q_len = 3; num_reqs = 64
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
           for r in range(num_reqs)]
    s = make_setup(q_len, num_reqs, mix, seed=7)
    raw_base, comp_base = clone_caches(s)
    out_ref, raw_ref, comp_ref = run_reference(s, raw_base, comp_base)
    reset_caches(s, raw_base, comp_base)
    s['out'].fill_(-7)
    out_dyn = run_dynamic_eager(s)
    ok_mix = cmp_results(s, out_ref, raw_ref, comp_ref, out_dyn, s['raw_kv'], s['comp_kv'],
                         "mixed64", short_expected=False)
    print("mixed ok:", ok_mix)

    # 3) graph capture (all-short) + cross-2048 / mixed replays M=192 and M=64
    mix64 = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
             for r in range(64)]
    seq_steps_192 = [
        [1500] * 64,
        [2040] * 64,
        [3072] * 64,
        mix64,
        [66560] * 64,
    ]
    ok_g192 = run_graph_case("graph_M192", 3, 64, [1500] * 64, seq_steps_192, seed=55)
    seq_steps_64 = [
        [1500] * 64,
        mix64,
        [66560] * 64,
    ]
    ok_g64 = run_graph_case("graph_M64", 1, 64, [1500] * 64, seq_steps_64, seed=77)
    print("GRAPH OK:", ok_g192 and ok_g64)


def run_graph_case(name, q_len, num_reqs, seq_list_initial, seq_list_replay, seed=123):
    import time
    s = make_setup(q_len, num_reqs, seq_list_initial, seed=seed)
    # eager warmup (compiles kernels, allocates persistent workspace)
    base_raw, base_comp = clone_caches(s)
    t0 = time.time()
    qdi._dynamic_forward(s['fake'], s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
    torch.musa.synchronize()
    print(f"[{name}] eager warmup {time.time()-t0:.2f}s")
    # restore base before capture
    reset_caches(s, base_raw, base_comp)
    s['out'].fill_(-7)
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        qdi._dynamic_forward(s['fake'], s['projected_qk'], s['positions'], out=s['out'], attn=s['attn'])
    torch.musa.synchronize()
    print(f"[{name}] graph captured (M={s['M']} q_len={q_len} reqs={num_reqs})")
    # replay sequence across threshold
    ok_all = True
    for step, seqs in enumerate(seq_list_replay):
        update_seq_lens(s, seqs, seed_pqk=seed + 100 + step)
        snap_raw = base_raw.clone()
        snap_comp = base_comp.clone()
        # reference from same pre-step cache state
        out_ref, raw_ref, comp_ref = run_reference(s, snap_raw, snap_comp)
        reset_caches(s, snap_raw, snap_comp)
        s['out'].fill_(-7)
        g.replay()
        torch.musa.synchronize()
        ok = cmp_results(s, out_ref, raw_ref, comp_ref, s['out'], s['raw_kv'], s['comp_kv'],
                         f"{name} replay{step}")
        ok_all = ok_all and ok
        # advance base caches as production sequential step would
        base_raw = s['raw_kv'].clone()
        base_comp = s['comp_kv'].clone()
    # all-short replay after long
    seqs = [1500] * num_reqs
    update_seq_lens(s, seqs, seed_pqk=seed + 200)
    snap_raw = base_raw.clone(); snap_comp = base_comp.clone()
    out_ref, raw_ref, comp_ref = run_reference(s, snap_raw, snap_comp)
    reset_caches(s, snap_raw, snap_comp); s['out'].fill_(-7)
    g.replay(); torch.musa.synchronize()
    ok = cmp_results(s, out_ref, raw_ref, comp_ref, s['out'], s['raw_kv'], s['comp_kv'],
                     f"{name} replay_short")
    ok_all = ok_all and ok
    base_raw = s['raw_kv'].clone()
    base_comp = s['comp_kv'].clone()
    # mixed crossing 2048
    mix = [1500 if r % 4 == 0 else (3072 if r % 4 == 1 else (32768 if r % 4 == 2 else 66560))
           for r in range(num_reqs)]
    update_seq_lens(s, mix, seed_pqk=seed + 201)
    snap_raw = base_raw.clone(); snap_comp = base_comp.clone()
    out_ref, raw_ref, comp_ref = run_reference(s, snap_raw, snap_comp)
    reset_caches(s, snap_raw, snap_comp); s['out'].fill_(-7)
    g.replay(); torch.musa.synchronize()
    ok = cmp_results(s, out_ref, raw_ref, comp_ref, s['out'], s['raw_kv'], s['comp_kv'],
                     f"{name} replay_mixed")
    ok_all = ok_all and ok
    print(f"[{name}] graph replays all ok: {ok_all}")
    return ok_all


if __name__ == "__main__":
    from vllm.config import set_current_vllm_config
    from vllm.config.compilation import CompilationConfig
    import types as _types
    _dummy = _types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))
    with set_current_vllm_config(_dummy):
        main()
