import os, sys, torch, importlib.util
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
os.environ.setdefault('QWEN4_QSA_SHORT_FAST', '1')
if os.environ.get('QWEN4_FUSED_GEMMA_NORM') == '1':
    sp = importlib.util.spec_from_file_location('ple_norm_t', '/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl/patch_ple_norm.py')
    pn = importlib.util.module_from_spec(sp); sp.loader.exec_module(pn); pn.install()
import profile_indexer as pi
import qsa_idx_short_min as sm
sm._guard_get = lambda: 1024
from vllm.config import set_current_vllm_config

def maybe_compare(tag, a, b):
    d = (a.float() - b.float()).abs()
    print(f"  {tag}: max_abs={d.max().item():.4e} n_diff={int((a!=b).sum())}", flush=True)
    return d.max().item()

def main():
    torch.musa.set_device(0)
    with set_current_vllm_config(pi.get_harness_config()):
        # Long-context positions near 2048 (4 compressed blocks per request)
        nr = 8
        seqs = [2048,2047,2040,2000,1984,1800,1500,1089]
        s_ref = pi.make_setup(3, nr, seqs, 768, seed=41, num_phys_blocks=nr*4, side_block_stride=None)
        s_min = pi.make_setup(3, nr, seqs, 768, seed=41, num_phys_blocks=nr*4, side_block_stride=None)
        torch.manual_seed(5)
        ir = torch.randn_like(s_ref['raw_kv'])*0.3; ic = torch.randn_like(s_ref['comp_kv'])*0.3
        pqk = torch.randn_like(s_ref['projected_qk'])*0.2
        for s in (s_ref, s_min):
            s['raw_kv'].copy_(ir); s['comp_kv'].copy_(ic); s['projected_qk'].copy_(pqk)
        # original unfused path with fast-fill metadata
        pi.qf._qsa_indexer_forward_short_fast(s_ref['fakeself'], s_ref['projected_qk'],
            s_ref['positions'], out=s_ref['out'], attn=s_ref['attn'])
        args = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        assert args is not None
        sm.launch_short_min(args)
        torch.musa.synchronize()
        print("long(~2048) cache exactness:", flush=True)
        maybe_compare("raw_cache", s_ref['raw_kv'], s_min['raw_kv'])
        maybe_compare("comp_cache", s_ref['comp_kv'], s_min['comp_kv'])
        maybe_compare("topk_out", s_ref['out'], s_min['out'])

        # >2048 fallback: force metadata max_seq_len=40960 and guard_get > 2048;
        # original selection path should run from the identical side caches.
        sm._guard_get = lambda: 2049
        for s in (s_ref, s_min):
            s['fakeself']._raw_meta.max_seq_len = 40960
            s['fakeself']._comp_meta.max_seq_len = 40960
        elig = sm.short_min_eligible(s_min['fakeself'], s_min['attn'],
            s_min['fakeself']._raw_meta, s_min['fakeself']._comp_meta,
            s_min['projected_qk'], s_min['out'])
        print("long>2048 eligible:", elig is not None, flush=True)
        # run original selection path on both (uses side caches built above)
        pi.qf._qsa_indexer_forward_short_fast(s_ref['fakeself'], s_ref['projected_qk'],
            s_ref['positions'], out=s_ref['out'], attn=s_ref['attn'])
        pi.qf._qsa_indexer_forward_short_fast(s_min['fakeself'], s_min['projected_qk'],
            s_min['positions'], out=s_min['out'], attn=s_min['attn'])
        torch.musa.synchronize()
        print("fallback selection from minimal-built vs orig-built caches:", flush=True)
        maybe_compare("topk_out_selection", s_ref['out'], s_min['out'])
        maybe_compare("raw_after_fallback", s_ref['raw_kv'], s_min['raw_kv'])
        maybe_compare("comp_after_fallback", s_ref['comp_kv'], s_min['comp_kv'])

        # 32K-TTFT-like prefill guard: num_prefills>0 or q_len large/nonuniform -> fallback
        s_only = pi.make_setup(3, nr, seqs, 768, seed=41, num_phys_blocks=nr*4, side_block_stride=None)
        for fld in ['num_prefills']:
            s_only['fakeself']._raw_meta.num_prefills = 1
            s_only['fakeself']._comp_meta.num_prefills = 1
        print("prefill eligible:", sm.short_min_eligible(s_only['fakeself'], s_only['attn'],
            s_only['fakeself']._raw_meta, s_only['fakeself']._comp_meta,
            s_only['projected_qk'], s_only['out']) is not None, flush=True)
        s_only['fakeself']._raw_meta.num_prefills = 0
        s_only['fakeself']._comp_meta.num_prefills = 0
        # mrope/rope-position-cache layer fallback (draft-style)
        s_only['fakeself'].compressed_key_cache  # exists
        class RopeCache:
            rope_position_cache = torch.zeros((1,), dtype=torch.int64, device='musa')
            key_cache = s_only['raw_kv']
        s_only['fakeself'].raw_key_cache = RopeCache()
        print("rope-cache layer eligible:", sm.short_min_eligible(s_only['fakeself'], s_only['attn'],
            s_only['fakeself']._raw_meta, s_only['fakeself']._comp_meta,
            s_only['projected_qk'], s_only['out']) is not None, flush=True)

if __name__ == '__main__':
    main()
