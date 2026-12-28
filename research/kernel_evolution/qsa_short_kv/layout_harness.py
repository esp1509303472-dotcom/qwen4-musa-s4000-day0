"""Tiny single-layer KV layout harness (TP4, MUSA S4000, MTP k=2).

Rebuilds the Qwen4Exp KV cache specs/groups from the deployed model config
(main QSA full-attention block, QSA compressed MLA cache, raw circular ring,
GDN/PLE mamba states, MTP draft QSA layer) and prints the resulting per-layer
views/strides from vLLM's own create_kv_cache_views() on meta tensors.
No live-service state is touched and no GPU memory is allocated.
"""
import logging, torch
logging.disable(logging.WARNING)
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec, MLAAttentionSpec, CircularBufferSpec, MambaSpec,
    create_kv_cache_views,
)
from vllm.v1.core.kv_cache_utils import get_kv_cache_groups, get_kv_cache_config_from_groups

args = EngineArgs(
    model='/workspace/models/Qwen4-35B-A3B', trust_remote_code=True, dtype='bfloat16',
    max_model_len=40960, tensor_parallel_size=4, disable_custom_all_reduce=True,
    block_size=32, gpu_memory_utilization=0.78, language_model_only=True,
    max_num_batched_tokens=4096, max_num_seqs=64,
    speculative_config={'method': 'mtp', 'num_speculative_tokens': 2},
    compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY',
                        'cudagraph_capture_sizes': [3, 64, 192]},
    enable_prefix_caching=True, enable_chunked_prefill=True,
)
cfg = args.create_engine_config()
cfg.cache_config.kv_cache_layout = 'BLNHC'
# platform.interface adopted attention block size 544 (>= mamba page), padding mamba page to 557056
cfg.cache_config.block_size = 544
cfg.cache_config.mamba_block_size = 544
cfg.cache_config.mamba_page_size_padded = 557056
bf = torch.bfloat16
fs = FullAttentionSpec(block_size=544, num_kv_heads=1, head_size=256, head_size_v=256, dtype=bf)
ms = MLAAttentionSpec(block_size=544, num_kv_heads=1, head_size=128, head_size_v=0, dtype=bf, tokens_per_state=4)
cs = CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=128, head_size_v=0, dtype=bf)
def mamba(tp_rep=False, size=100):
    return MambaSpec(shapes=((size,),), dtypes=(torch.float32,), block_size=544,
                     page_size_padded=557056, tp_replicated=tp_rep, mamba_cache_mode='align')
specs = {}
for i in range(40):
    if i % 4 == 3:
        specs[f'target.layers.{i}.attn'] = fs
        specs[f'target.layers.{i}.indexer.raw_key_cache'] = cs
        specs[f'target.layers.{i}.indexer.compressed_key_cache'] = ms
    else:
        specs[f'target.layers.{i}.linear'] = mamba()
specs['target.layers.2.ple'] = mamba(tp_rep=True, size=200)
specs['draft.layers.0.attn'] = fs
specs['draft.layers.0.indexer.raw_key_cache'] = cs
specs['draft.layers.0.indexer.compressed_key_cache'] = ms
groups = get_kv_cache_groups(cfg, specs)
print("layout:", cfg.cache_config.get_resolved_kv_cache_layout())
print("num_groups:", len(groups))
print("group_block_sizes:", tuple(g.kv_cache_spec.block_size for g in groups))
print("group_layer_counts:", tuple(len(g.layer_names) for g in groups))
kvcfg = get_kv_cache_config_from_groups(cfg, groups, 10 * 1024**3)
print("num_blocks_at_10GiB:", kvcfg.num_blocks)
for ti, t in enumerate(kvcfg.kv_cache_tensors):
    print(f"tensor[{ti}]: layers={len(t.layers)} layer_stride={t.layer_stride} block_stride={t.block_stride} offset={t.offset}")
for t in kvcfg.kv_cache_tensors:
    if any('target.layers.3.attn' == n or n.endswith('layers.3.attn') for n in t.layers):
        raw = torch.empty(t.size, dtype=torch.int8, device='meta')
        views = create_kv_cache_views(raw, fs, kvcfg.num_blocks,
                                      cfg.cache_config.get_resolved_kv_cache_layout(), t)
        nm = [n for n in t.layers if n.endswith('layers.3.attn')][0]
        v = views[t.layers.index(nm)]
        print("main QSA per-layer kv_cache: shape", tuple(v.shape), "stride", v.stride(), "dtype", v.dtype)
        kc, vc = v.transpose(1, 2).split(256, dim=-1)
        print("k_cache: shape", tuple(kc.shape), "stride", kc.stride(), "offset", kc.storage_offset())
        print("v_cache: shape", tuple(vc.shape), "stride", vc.stride(), "offset", vc.storage_offset())
        print("=> PAGE_SIZE=544, BLOCK stride elems=", kc.stride(0), "TOKEN stride=", kc.stride(1), "K/V interleaved (V offset=256 elems)")
        break
