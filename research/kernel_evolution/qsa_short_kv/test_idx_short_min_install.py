import os, sys, types, torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
os.environ.setdefault('QWEN4_QSA_SHORT_FAST', '1')
import profile_indexer as pi
import qsa_idx_short_min as sm
sm._guard_get = lambda: 1024
from vllm.config import set_current_vllm_config
from vllm.models.qwen4_exp.nvidia.indexer_qsa import QSAIndexer

def main():
    torch.musa.set_device(0)
    with set_current_vllm_config(pi.get_harness_config()):
        os.environ['QWEN4_QSA_IDX_SHORT_MIN'] = '1'
        # ensure kernel ready/warmed
        sm.warmup_indexer_short_min('musa:0')
        orig_forward = QSAIndexer.forward
        assert sm.install(), "install failed"
        assert getattr(QSAIndexer.forward, '_qwen4_qsa_idx_short_min', False)
        s = pi.make_setup(3, 64, 'mix', 768, seed=7, num_phys_blocks=256, side_block_stride=None)
        torch.manual_seed(4)
        s['raw_kv'].copy_(torch.randn_like(s['raw_kv'])*0.3)
        s['comp_kv'].copy_(torch.randn_like(s['comp_kv'])*0.3)
        s['projected_qk'].copy_(torch.randn_like(s['projected_qk'])*0.2)
        fs = s['fakeself']
        res, main_out = QSAIndexer.forward(fs, s['projected_qk'], s['positions'],
                                           out=s['out'], attn=s['attn'])
        torch.musa.synchronize()
        print("install wrapper fast path returned out shape", tuple(res.shape), "main_out", main_out, flush=True)
        raw_fast = s['raw_kv'].clone(); comp_fast = s['comp_kv'].clone(); out_fast = s['out'].clone()
        # reference: original QSAIndexer.forward (unfused) on fresh clone
        s2 = pi.make_setup(3, 64, 'mix', 768, seed=7, num_phys_blocks=256, side_block_stride=None)
        torch.manual_seed(4)
        s2['raw_kv'].copy_(torch.randn_like(s2['raw_kv'])*0.3)
        s2['comp_kv'].copy_(torch.randn_like(s2['comp_kv'])*0.3)
        s2['projected_qk'].copy_(torch.randn_like(s2['projected_qk'])*0.2)
        # rerun same random contents exactly
        torch.manual_seed(4); r_init = torch.randn_like(s2['raw_kv'])*0.3
        torch.manual_seed(5); c_init = torch.randn_like(s2['comp_kv'])*0.3
        torch.manual_seed(6); p_init = torch.randn_like(s2['projected_qk'])*0.2
        # reset both to exact same init then run reference original
        for ss in (s2,):
            ss['raw_kv'].copy_(r_init); ss['comp_kv'].copy_(c_init); ss['projected_qk'].copy_(p_init)
        # recompute fast result deterministic from same init
        s3 = pi.make_setup(3, 64, 'mix', 768, seed=7, num_phys_blocks=256, side_block_stride=None)
        s3['raw_kv'].copy_(r_init); s3['comp_kv'].copy_(c_init); s3['projected_qk'].copy_(p_init)
        QSAIndexer.forward(s3['fakeself'], s3['projected_qk'], s3['positions'], out=s3['out'], attn=s3['attn'])
        orig_forward(s2['fakeself'], s2['projected_qk'], s2['positions'], out=s2['out'], attn=s2['attn'])
        torch.musa.synchronize()
        # dense fill must match patch_qsa_fast's short fast fill exactly
        ref_out = torch.empty_like(s3['out'])
        pi.qf._launch_short_fill(s3['positions'], ref_out, 2051)
        torch.musa.synchronize()
        print("install vs original indexer: raw_diff",
              (s3['raw_kv'].float()-s2['raw_kv'].float()).abs().max().item(),
              "comp_diff", (s3['comp_kv'].float()-s2['comp_kv'].float()).abs().max().item(),
              "dense_out_vs_fastfill_diff", (s3['out'].float()-ref_out.float()).abs().max().item(),
              flush=True)
        # Graph capture/replay through installed wrapper
        fn = lambda: QSAIndexer.forward(s3['fakeself'], s3['projected_qk'], s3['positions'],
                                        out=s3['out'], attn=s3['attn'])
        for _ in range(2): fn()
        torch.musa.synchronize()
        import time as _t
        g = None; last = None
        for _ in range(8):
            try:
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g):
                    fn()
                torch.musa.synchronize()
                break
            except Exception as ex:
                last = ex; g = None
                try: torch.musa.synchronize()
                except Exception: pass
                _t.sleep(0.5)
        if g is None:
            raise last
        s3['out'].zero_(); torch.musa.synchronize()
        for _ in range(50): g.replay()
        torch.musa.synchronize()
        print("installed wrapper graph 50 replays out_diff",
              (s3['out'].float()-out_fast.float()).abs().max().item(), flush=True)
        # capture-guard: if kernel not marked ready, eligibility must be False
        saved = sm._KERNEL_READY
        sm._KERNEL_READY = False
        old_is_cap = sm._is_capturing
        sm._is_capturing = lambda: True
        args = sm.short_min_eligible(fs, s['attn'], fs._raw_meta, fs._comp_meta, s['projected_qk'], s['out'])
        print("unwarmed-capture eligible:", args is not None, flush=True)
        sm._is_capturing = old_is_cap; sm._KERNEL_READY = saved
        # env disabled after install falls back to previous forward
        os.environ['QWEN4_QSA_IDX_SHORT_MIN'] = '0'
        s4 = pi.make_setup(3, 64, 'mix', 768, seed=7, num_phys_blocks=256, side_block_stride=None)
        s4['raw_kv'].copy_(r_init); s4['comp_kv'].copy_(c_init); s4['projected_qk'].copy_(p_init)
        QSAIndexer.forward(s4['fakeself'], s4['projected_qk'], s4['positions'], out=s4['out'], attn=s4['attn'])
        torch.musa.synchronize()
        print("env-off fallback vs original: raw_diff",
              (s4['raw_kv'].float()-s2['raw_kv'].float()).abs().max().item(),
              "comp_diff", (s4['comp_kv'].float()-s2['comp_kv'].float()).abs().max().item(), flush=True)

if __name__ == '__main__':
    main()
