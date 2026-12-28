import os, sys, types, importlib.util, torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
os.environ.setdefault('QWEN4_QSA_SHORT_FAST', '1')
if os.environ.get('QWEN4_FUSED_GEMMA_NORM') == '1':
    _sp = importlib.util.spec_from_file_location(
        'ple_norm_test', '/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_ple_norm.py')
    _pn = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_pn); _pn.install()
import profile_indexer as pi
import qsa_idx_short_min as sm
sm._guard_get = lambda: 1024
from vllm.config import set_current_vllm_config
from vllm.models.qwen4_exp.common.qsa_cache import (
    circular_qsa_slot_mapping, compressed_qsa_slot_mapping,
)

def refresh_metadata(setup, logical_pos):
    fs = setup['fakeself']
    raw_meta, comp_meta = fs._raw_meta, fs._comp_meta
    M = setup['M']
    raw_meta.logical_positions.copy_(logical_pos)
    comp_meta.logical_positions.copy_(logical_pos)
    t2r = raw_meta.token_to_req
    qsl = raw_meta.query_start_loc
    raw_slot = circular_qsa_slot_mapping(
        raw_meta.block_table, t2r, logical_pos, 8, query_start_loc=qsl
    )
    comp_slot = compressed_qsa_slot_mapping(
        comp_meta.block_table, t2r, logical_pos, 136, 4
    )
    raw_meta.slot_mapping.copy_(raw_slot)
    comp_meta.slot_mapping.copy_(comp_slot)
    seq_t = raw_meta.seq_lens
    row_seq = seq_t.index_select(0, t2r.long())
    vis = torch.minimum((logical_pos + 1) // 4, row_seq // 4).clamp_min_(0).to(torch.int32)
    raw_meta.visible_blocks.copy_(vis)
    comp_meta.visible_blocks.copy_(vis)

def clone_setup(setup, seed):
    new = pi.make_setup(3, 64, 'mix', 768, seed=seed)
    return new

def cache_views(setup):
    return setup['raw_kv'], setup['comp_kv']

def compare_tensors(name, a, b):
    d = (a.float() - b.float()).abs()
    n_diff = int((a != b).sum().item())
    print(f"  {name}: max_abs={d.max().item():.4e} mean_abs={d.mean().item():.4e} n_diff={n_diff}/{a.numel()}", flush=True)
    return d.max().item(), n_diff

def main():
    torch.musa.set_device(0)
    with set_current_vllm_config(pi.get_harness_config()):
        # 1) single-step cache + topk exactness
        s_ref = pi.make_setup(3, 64, 'mix', 768, seed=11, num_phys_blocks=256, side_block_stride=None)
        s_min = pi.make_setup(3, 64, 'mix', 768, seed=11, num_phys_blocks=256, side_block_stride=None)
        # randomize initial side caches identically (ring has prior history)
        torch.manual_seed(99)
        init_raw = torch.randn_like(s_ref['raw_kv']) * 0.3
        init_comp = torch.randn_like(s_ref['comp_kv']) * 0.3
        for s in (s_ref, s_min):
            s['raw_kv'].copy_(init_raw)
            s['comp_kv'].copy_(init_comp)
        torch.manual_seed(123)
        # correlated random keys like projected_qk
        pqk = torch.randn_like(s_ref['projected_qk']) * 0.2
        for s in (s_ref, s_min):
            s['projected_qk'].copy_(pqk)
        # reference original unfused path (fast fill metadata)
        pi.qf._qsa_indexer_forward_short_fast(
            s_ref['fakeself'], s_ref['projected_qk'], s_ref['positions'],
            out=s_ref['out'], attn=s_ref['attn'])
        args = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        assert args is not None
        sm.launch_short_min(args)
        torch.musa.synchronize()
        print("single-step cache compare:", flush=True)
        m1, n1 = compare_tensors("raw_cache", s_ref['raw_kv'], s_min['raw_kv'])
        m2, n2 = compare_tensors("comp_cache", s_ref['comp_kv'], s_min['comp_kv'])
        m3, n3 = compare_tensors("topk_out", s_ref['out'], s_min['out'])
        # compare only valid entries of topk (whole buffer should match)
        print(f"  topk exact={torch.equal(s_ref['out'], s_min['out'])} active_comp_rows={int((s_ref['comp_meta'].slot_mapping>=0).sum())}", flush=True)

        # 2) multi-step: 6 decode steps advancing positions by 2; compare caches each step
        s_ref = pi.make_setup(3, 64, 'mix', 768, seed=21, num_phys_blocks=256, side_block_stride=None)
        s_min = pi.make_setup(3, 64, 'mix', 768, seed=21, num_phys_blocks=256, side_block_stride=None)
        torch.manual_seed(77)
        init_raw = torch.randn_like(s_ref['raw_kv']) * 0.3
        init_comp = torch.randn_like(s_ref['comp_kv']) * 0.3
        for s in (s_ref, s_min):
            s['raw_kv'].copy_(init_raw)
            s['comp_kv'].copy_(init_comp)
        base_lp = s_ref['logical_pos'].clone()
        max_cache_diff = 0.0
        max_out_diff = 0.0
        for step in range(6):
            lp = base_lp + step * 2
            for s in (s_ref, s_min):
                refresh_metadata(s, lp)
                s['positions'].copy_(lp)
                torch.manual_seed(1000 + step)
                pqk = torch.randn_like(s['projected_qk']) * 0.2
                s['projected_qk'].copy_(pqk)
            pi.qf._qsa_indexer_forward_short_fast(
                s_ref['fakeself'], s_ref['projected_qk'], s_ref['positions'],
                out=s_ref['out'], attn=s_ref['attn'])
            args = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
                s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
                s_min['projected_qk'], s_min['out'])
            assert args is not None
            sm.launch_short_min(args)
            torch.musa.synchronize()
            d_raw = (s_ref['raw_kv'].float() - s_min['raw_kv'].float()).abs().max().item()
            d_comp = (s_ref['comp_kv'].float() - s_min['comp_kv'].float()).abs().max().item()
            d_out = (s_ref['out'].float() - s_min['out'].float()).abs().max().item()
            n_comp = int((s_ref['comp_kv'] != s_min['comp_kv']).sum().item())
            max_cache_diff = max(max_cache_diff, d_raw, d_comp)
            max_out_diff = max(max_out_diff, d_out)
            print(f"step {step}: raw_diff={d_raw:.4e} comp_diff={d_comp:.4e} n_diff_comp={n_comp} out_diff={d_out:.4e}", flush=True)
        print(f"multi-step max_cache_diff={max_cache_diff:.4e} max_out_diff={max_out_diff:.4e}", flush=True)

        # 3) >2048 fallback: guard_get > 2048 must make minimal path ineligible
        orig_guard = sm._guard_get
        sm._guard_get = lambda: 2049
        args_long = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        print("guard>2048 eligible:", args_long is not None, flush=True)
        sm._guard_get = lambda: 2048
        args_2048 = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        print("guard=2048 eligible:", args_2048 is not None, flush=True)
        sm._guard_get = orig_guard
        # prefill fallback
        s_min['fakeself']._raw_meta.num_prefills = 1
        s_min['fakeself']._comp_meta.num_prefills = 1
        args_pref = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        print("prefill eligible:", args_pref is not None, flush=True)
        s_min['fakeself']._raw_meta.num_prefills = 0
        s_min['fakeself']._comp_meta.num_prefills = 0

        # 4) q_len=1 eligibility
        s1 = pi.make_setup(1, 64, 'mix', 768, seed=31, num_phys_blocks=256, side_block_stride=None)
        args1 = sm.short_min_eligible(s1['fakeself'], s1['attn'],
            s1['fakeself']._raw_meta, s1['fakeself']._comp_meta,
            s1['projected_qk'], s1['out'])
        print("q_len=1 eligible:", args1 is not None, flush=True)
        if args1 is not None:
            # compare one step against original path
            s1r = pi.make_setup(1, 64, 'mix', 768, seed=31, num_phys_blocks=256, side_block_stride=None)
            torch.manual_seed(55)
            ir = torch.randn_like(s1r['raw_kv']) * 0.3; ic = torch.randn_like(s1r['comp_kv']) * 0.3
            for s in (s1r, s1):
                s['raw_kv'].copy_(ir); s['comp_kv'].copy_(ic)
                s['projected_qk'].copy_(s1['projected_qk'])
            pi.qf._qsa_indexer_forward_short_fast(s1r['fakeself'], s1r['projected_qk'],
                s1r['positions'], out=s1r['out'], attn=s1r['attn'])
            sm.launch_short_min(args1)
            torch.musa.synchronize()
            print("q1 raw_diff", (s1r['raw_kv'].float()-s1['raw_kv'].float()).abs().max().item(),
                  "comp_diff", (s1r['comp_kv'].float()-s1['comp_kv'].float()).abs().max().item(),
                  "out_diff", (s1r['out'].float()-s1['out'].float()).abs().max().item(), flush=True)

if __name__ == '__main__':
    main()
