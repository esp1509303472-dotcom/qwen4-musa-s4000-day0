"""Profiling harness for QSAIndexer short-context unfused path (MUSA GPU1).

Reproduces QSAIndexer.forward (patch_qsa_fast._qsa_indexer_forward_short_fast)
with real vLLM ops and realistic TP4/MTP-k2 shapes:
  M=192 rows, q_len=3, 64 reqs, indexer_n_heads=4, kv=1, head_dim=128,
  token_topk=2048, compress_ratio=4, output_width=2051, packed=2052,
  ranks raw ring page=8, compressed page=136 states (544 tokens / 4),
  raw/compressed side-cache views with real layer-packed block stride
  (3,255,296 bf16 elems) but only 4 physical blocks to stay <300MB.
"""
import os, sys, time, types, importlib.util, argparse
import torch

HERE = '/workspace/qwen4_moe_plugin/track_b_fast_qsa'
PLUG = '/workspace/qwen4_moe_plugin/qwen4_moe_plugin_impl'
sys.path.insert(0, HERE)

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_select_paged_decode, expand_qsa_block_indices,
)
from vllm.models.qwen4_exp.nvidia.indexer_qsa import _gemma_rmsnorm, apply_qsa_rope
from vllm.models.qwen4_exp.common.qsa_cache import (
    circular_qsa_slot_mapping, compressed_qsa_slot_mapping, canonical_qsa_rope_positions,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.config import set_current_vllm_config

_CFG = None

def get_harness_config():
    global _CFG
    if _CFG is None:
        import logging
        logging.disable(logging.WARNING)
        from vllm.engine.arg_utils import EngineArgs
        args = EngineArgs(
            model='/workspace/models/Qwen4-35B-A3B-W4A16', trust_remote_code=True,
            dtype='bfloat16', max_model_len=40960, tensor_parallel_size=4,
            disable_custom_all_reduce=True, block_size=32,
            gpu_memory_utilization=0.78, language_model_only=True,
            max_num_batched_tokens=4096, max_num_seqs=64,
            speculative_config={'method': 'mtp', 'num_speculative_tokens': 2},
            compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY',
                                'cudagraph_capture_sizes': [3, 64, 192]},
            enable_prefix_caching=True, enable_chunked_prefill=True,
        )
        _CFG = args.create_engine_config()
    return _CFG

# load patch_qsa_fast without executing plugin registration
spec = importlib.util.spec_from_file_location("qf_harness", f"{PLUG}/patch_qsa_fast.py")
qf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qf)
qf._GEMMA_RMSNORM = _gemma_rmsnorm
qf._APPLY_QSA_ROPE = apply_qsa_rope
qf._CANONICAL_QSA_ROPE_POSITIONS = canonical_qsa_rope_positions
qf._QSA_PREPARE = None
qf._KERNEL_FAILED = False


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
    def output_width(self): return self.token_topk + self.compress_ratio - 1
    @property
    def packed_output_width(self): return self.output_width + 1
    def _metadata(self): return (self._raw_meta, self._comp_meta)


def make_setup(q_len=3, num_reqs=64, seq_mode='mix', max_seq_meta=768, seed=0, num_phys_blocks=4, side_block_stride=3255296):
    torch.manual_seed(seed)
    dev = 'musa'
    M = q_len * num_reqs
    if seq_mode == 'mix':
        seq_lens = [512 + (i * 7) % (1024 - 512 + 1) for i in range(num_reqs)]
    elif seq_mode == '1024':
        seq_lens = [1024] * num_reqs
    elif seq_mode == '512':
        seq_lens = [512] * num_reqs
    elif isinstance(seq_mode, (list, tuple)):
        seq_lens = [int(x) for x in seq_mode]
    else:
        seq_lens = [int(seq_mode)] * num_reqs
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32, device=dev),
        q_len,
    )
    logical_pos = torch.empty(M, dtype=torch.int64, device=dev)
    for r, sl in enumerate(seq_lens):
        for t in range(q_len):
            logical_pos[r * q_len + t] = sl - q_len + t
    query_start_loc = torch.arange(0, M + 1, q_len, dtype=torch.int32, device=dev)
    positions = logical_pos.clone()

    # side cache physical blocks; default real layer-packed stride (6,510,592 B)
    B = int(num_phys_blocks)
    def alloc_cache(page_tokens, width):
        span = page_tokens * width
        STRIDE = int(side_block_stride) if side_block_stride else page_tokens * width
        storage = torch.zeros((B - 1) * STRIDE + span, dtype=torch.bfloat16, device=dev)
        view = torch.as_strided(storage, size=(B, page_tokens, 1, width),
                                stride=(STRIDE, width, width, 1))
        return storage, view
    raw_storage, raw_kv = alloc_cache(8, 128)
    comp_storage, comp_kv = alloc_cache(136, 128)
    # randomize compressed cache lightly so topk has non-degenerate data
    with torch.no_grad():
        comp_kv.copy_(torch.randn_like(comp_kv) * 0.5)

    raw_bt = torch.empty((num_reqs, 1), dtype=torch.int32, device=dev)
    raw_bt[:, 0] = torch.arange(num_reqs, device=dev, dtype=torch.int32) % B
    comp_bt = torch.zeros((num_reqs, 76), dtype=torch.int32, device=dev)
    _ridx = torch.arange(num_reqs, device=dev, dtype=torch.int32)
    for p in range(4):
        comp_bt[:, p] = (_ridx * 4 + p) % B

    raw_slot = circular_qsa_slot_mapping(
        raw_bt, token_to_req, logical_pos, 8, query_start_loc=query_start_loc
    )
    comp_slot = compressed_qsa_slot_mapping(
        comp_bt, token_to_req, logical_pos, 136, 4
    )
    row_seq_lens = seq_t.index_select(0, token_to_req.long())
    visible_blocks = torch.minimum(
        (logical_pos + 1) // 4, row_seq_lens // 4
    ).clamp_min_(0).to(torch.int32)

    common = dict(
        seq_lens=seq_t, query_start_loc=query_start_loc,
        token_to_req=token_to_req, logical_positions=logical_pos,
        visible_blocks=visible_blocks, num_actual_tokens=M,
        num_decodes=num_reqs, num_decode_tokens=M,
        num_prefills=0, num_prefill_tokens=0,
        max_query_len=q_len, decode_query_len=q_len,
        max_seq_len=max_seq_meta,
    )
    raw_meta = types.SimpleNamespace(
        block_table=raw_bt, slot_mapping=raw_slot,
        storage_block_size=8, compress_ratio=1, **common,
    )
    comp_meta = types.SimpleNamespace(
        block_table=comp_bt, slot_mapping=comp_slot,
        storage_block_size=136, compress_ratio=4, **common,
    )

    projected_qk = torch.randn(M, 640, dtype=torch.bfloat16, device=dev) * 0.2
    out = torch.empty(M, 2052, dtype=torch.int32, device=dev)

    qnorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    knorm = GemmaRMSNorm(128, eps=1e-6).to(dev)
    qnorm.weight.data = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05
    knorm.weight.data = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.05
    rotary = get_rope(
        head_size=256, max_position=40960,
        rope_parameters={
            'partial_rotary_factor': 0.25,
            'rope_theta': 10000000.0,
            'rope_type': 'default',
        },
        dtype=torch.bfloat16, mrope_positions_factor=1,
    )
    rotary = rotary.to(dev)
    fakeself = FakeSelf(raw_meta, comp_meta, rotary, qnorm, knorm, raw_kv, comp_kv)
    attn = types.SimpleNamespace(use_fused_qsa_prepare=False)
    return dict(
        fakeself=fakeself, attn=attn, projected_qk=projected_qk,
        positions=positions, out=out, raw_meta=raw_meta, comp_meta=comp_meta,
        raw_kv=raw_kv, comp_kv=comp_kv, raw_slot=raw_slot, comp_slot=comp_slot,
        raw_bt=raw_bt, comp_bt=comp_bt, logical_pos=logical_pos,
        token_to_req=token_to_req, query_start_loc=query_start_loc,
        visible_blocks=visible_blocks, qlen=q_len, M=M,
    )


def event_bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) / iters


def full_forward(setup):
    return qf._qsa_indexer_forward_short_fast(
        setup['fakeself'], setup['projected_qk'], setup['positions'],
        out=setup['out'], attn=setup['attn'], qkv=None, slot_mapping=None,
    )


def instrumented(setup):
    """Mirror of _qsa_indexer_forward_short_fast with per-section events."""
    fs = setup['fakeself']
    raw_meta, comp_meta = fs._metadata()
    M = raw_meta.num_actual_tokens
    projected_qk = setup['projected_qk']
    positions = setup['positions']
    out = setup['out']
    projected_q, raw_keys = projected_qk.split((4 * 128, 1 * 128), dim=-1)
    raw_kv = setup['raw_kv']
    comp_kv = setup['comp_kv']
    ev = [torch.musa.Event(enable_timing=True) for _ in range(9)]
    ev[0].record()
    # S1: q reshape + gemma norm
    q = projected_q.reshape(-1, 4, 128)
    q = _gemma_rmsnorm(q.reshape(-1, 128), fs.q_layernorm).reshape_as(q)
    ev[1].record()
    # S2: q rope + dtype
    q = apply_qsa_rope(fs.rotary_emb, positions, q)
    q = q.to(fs.indexer_dtype)
    ev[2].record()
    # S3: compress groups
    position_rows = raw_meta.logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
    pooled, first_positions = qsa_compress_groups_with_ratio(
        raw_keys.reshape(-1, 1, 128), position_rows, raw_kv,
        raw_meta.block_table, raw_meta.token_to_req,
        raw_meta.query_start_loc, raw_meta.logical_positions,
        comp_meta.slot_mapping, fs.compress_ratio, None,
    )
    ev[3].record()
    # S4: k norm + rope
    compressed_keys = _gemma_rmsnorm(
        pooled.reshape(-1, 128), fs.k_layernorm
    ).reshape(-1, 1, 128)
    first_positions = first_positions[:, 0]
    compressed_keys = apply_qsa_rope(fs.rotary_emb, first_positions, compressed_keys)
    ev[4].record()
    # S5: stores
    qsa_store_cache_rows(comp_kv, comp_meta.slot_mapping, compressed_keys)
    qsa_store_cache_rows(raw_kv, raw_meta.slot_mapping, raw_keys)
    ev[5].record()
    # S6: selection
    if qf._qsa_fast_fill_enabled(fs, raw_meta, comp_meta, out):
        qf._launch_short_fill(comp_meta.logical_positions[:M], out, fs.output_width)
        mode = 'fast_fill'
    else:
        block_indices = torch.empty(M, fs.token_topk // fs.compress_ratio,
                                    dtype=torch.int32, device=out.device)
        num_decode_tokens = comp_meta.num_decode_tokens
        qsa_select_paged_decode(
            q[:num_decode_tokens], comp_kv, comp_meta.block_table[:comp_meta.num_decodes],
            comp_meta.visible_blocks[:M], fs.token_topk, fs.compress_ratio,
            comp_meta.decode_query_len, block_indices[:num_decode_tokens],
        )
        expand_qsa_block_indices(
            block_indices, comp_meta.logical_positions[:M], comp_meta.visible_blocks[:M],
            fs.compress_ratio, fs.token_topk, out,
        )
        mode = 'select'
    ev[6].record()
    # S7: dtype/shape checks + return
    if q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)
    selected = out
    if selected.shape != (M, fs.packed_output_width):
        raise RuntimeError('bad shape')
    ev[7].record()
    torch.musa.synchronize()
    deltas = [ev[i].elapsed_time(ev[i+1]) for i in range(7)]
    return mode, deltas


def components(setup, iters=20):
    fs = setup['fakeself']
    raw_meta, comp_meta = fs._raw_meta, fs._comp_meta
    M = setup['M']
    projected_q, raw_keys = setup['projected_qk'].split((4 * 128, 128), dim=-1)
    q = projected_q.reshape(-1, 4, 128)
    positions = setup['positions']
    raw_kv, comp_kv = setup['raw_kv'], setup['comp_kv']
    out = setup['out']
    # prepare pooled/first_positions/compressed
    position_rows = raw_meta.logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
    pooled, first_positions = qsa_compress_groups_with_ratio(
        raw_keys.reshape(-1, 1, 128), position_rows, raw_kv,
        raw_meta.block_table, raw_meta.token_to_req,
        raw_meta.query_start_loc, raw_meta.logical_positions,
        comp_meta.slot_mapping, 4, None,
    )
    ck = _gemma_rmsnorm(pooled.reshape(-1, 128), fs.k_layernorm).reshape(-1, 1, 128)
    ck = apply_qsa_rope(fs.rotary_emb, first_positions[:, 0], ck)
    qn = _gemma_rmsnorm(q.reshape(-1, 128), fs.q_layernorm).reshape_as(q)
    qr = apply_qsa_rope(fs.rotary_emb, positions, qn)
    block_indices = torch.empty(M, 512, dtype=torch.int32, device='musa')
    def do_qnorm(): return _gemma_rmsnorm(q.reshape(-1, 128), fs.q_layernorm).reshape_as(q)
    def do_qrope(): return apply_qsa_rope(fs.rotary_emb, positions, qn)
    def do_compress(): return qsa_compress_groups_with_ratio(raw_keys.reshape(-1, 1, 128), position_rows, raw_kv, raw_meta.block_table, raw_meta.token_to_req, raw_meta.query_start_loc, raw_meta.logical_positions, comp_meta.slot_mapping, 4, None)
    def do_knorm(): return _gemma_rmsnorm(pooled.reshape(-1, 128), fs.k_layernorm).reshape(-1, 1, 128)
    def do_krope(): return apply_qsa_rope(fs.rotary_emb, first_positions[:, 0], ck)
    def do_stores():
        qsa_store_cache_rows(comp_kv, comp_meta.slot_mapping, ck)
        qsa_store_cache_rows(raw_kv, raw_meta.slot_mapping, raw_keys)
    def do_fill():
        qf._launch_short_fill(comp_meta.logical_positions[:M], out, fs.output_width)
    def do_decode():
        qsa_select_paged_decode(qr[:M], comp_kv, comp_meta.block_table[:64],
            comp_meta.visible_blocks[:M], 2048, 4, 3, block_indices)
    def do_expand():
        expand_qsa_block_indices(block_indices, comp_meta.logical_positions[:M],
            comp_meta.visible_blocks[:M], 4, 2048, out)
    res = {}
    for name, fn in [('q_norm', do_qnorm), ('q_rope', do_qrope), ('compress', do_compress),
                     ('k_norm', do_knorm), ('k_rope', do_krope), ('stores', do_stores),
                     ('fill', do_fill), ('decode_select', do_decode), ('expand', do_expand)]:
        res[name] = event_bench(fn, iters)
    return res


def _main(args):
    setup = make_setup(3, 64, args.src_seq, args.max_seq_meta, seed=1)
    torch.musa.synchronize()
    print(f"mem_alloc={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)
    # warm
    for _ in range(5):
        full_forward(setup)
    torch.musa.synchronize()
    ms_full = event_bench(lambda: full_forward(setup), args.iters, 5)
    print(f"[full max_seq_meta={args.max_seq_meta} src_seq={args.src_seq}] per-layer {ms_full:.4f} ms x10 {ms_full*10:.3f} ms", flush=True)
    # instrumented single-call synced timeline (run iters times, average)
    modes = {}
    acc = [0.0] * 7
    for _ in range(args.iters):
        torch.musa.synchronize()
        mode, d = instrumented(setup)
        modes[mode] = modes.get(mode, 0) + 1
        for i, x in enumerate(d):
            acc[i] += x
    acc = [x / args.iters for x in acc]
    names = ['setup/split', 'q_norm', 'q_rope', 'compress', 'k_norm_rope', 'stores', 'selection', 'tail']
    print("mode:", modes, flush=True)
    print("section ms/layer:", " ".join(f"{n}={v:.4f}" for n, v in zip(names, acc)), "sum=", f"{sum(acc):.4f}", flush=True)
    comp = components(setup, args.iters)
    print("components ms/layer:", " ".join(f"{k}={v:.4f}" for k, v in comp.items()), flush=True)
    print(f"mem_alloc_end={torch.musa.memory_allocated()/1e6:.1f}MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-seq', default='mix')
    ap.add_argument('--max-seq-meta', type=int, default=768)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--fused-gemma', action='store_true')
    args = ap.parse_args()
    torch.musa.set_device(0)
    if args.fused_gemma:
        os.environ['QWEN4_FUSED_GEMMA_NORM'] = '1'
        sp = importlib.util.spec_from_file_location('ple_norm_harness', f'{PLUG}/patch_ple_norm.py')
        pn = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(pn)
        pn.install()
    with set_current_vllm_config(get_harness_config()):
        _main(args)


if __name__ == '__main__':
    main()
