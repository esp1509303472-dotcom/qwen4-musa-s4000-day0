import os, sys, time, argparse
import torch
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_b_fast_qsa')
from qsa_shared_kv import qsa_shared_kv_attention, _WORKSPACE

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

PAGE = 544
D = 256
HQ = 4
OUT_WIDTH = 2051  # token_topk 2048 + compress_ratio 4 - 1


def make_kv(num_blocks, block_stride=None, seed=0):
    # runtime per-layer kv view is [B,1,PAGE,512] bf16 with token stride 512,
    # K/V interleaved per token (V offset 256), per-layer block stride ~3.25M
    if block_stride is None:
        block_stride = PAGE * 512
    # backing storage big enough for strided blocks
    needed = (num_blocks - 1) * block_stride + PAGE * 512
    torch.manual_seed(seed)
    storage = torch.randn(needed, dtype=torch.bfloat16, device='musa')
    view = torch.as_strided(
        storage,
        size=(num_blocks, 1, PAGE, 512),
        stride=(block_stride, PAGE * 512, 512, 1),
        storage_offset=0,
    )
    kv = view.transpose(1, 2)  # [B, PAGE, 1, 512]
    k, v = kv.split(D, dim=-1)
    return storage, k, v


def make_inputs(q_len, num_reqs, seq_lens, block_stride=None, seed=1, num_blocks=None):
    M = q_len * num_reqs
    max_seq = max(seq_lens)
    max_pages = (max_seq + PAGE - 1) // PAGE
    if num_blocks is None:
        num_blocks = num_reqs * max_pages + 4
    storage, k, v = make_kv(num_blocks, block_stride, seed=seed)
    table_width = 76
    block_table = torch.full((num_reqs, table_width), -1, dtype=torch.int32, device='musa')
    next_page = 0
    for r in range(num_reqs):
        npages = (seq_lens[r] + PAGE - 1) // PAGE
        for p in range(npages):
            block_table[r, p] = next_page
            next_page += 1
    logical_positions = torch.empty(M, dtype=torch.int64, device='musa')
    token_to_req = torch.empty(M, dtype=torch.int32, device='musa')
    for r in range(num_reqs):
        base = seq_lens[r] - q_len
        for t in range(q_len):
            row = r * q_len + t
            logical_positions[row] = base + t
            token_to_req[row] = r
    torch.manual_seed(seed + 100)
    q = torch.randn(M, HQ, D, dtype=torch.bfloat16, device='musa')
    gate = torch.randn(M, HQ, D, dtype=torch.bfloat16, device='musa')
    # packed baseline selection buffer [M, 2052]
    idx = torch.full((M, OUT_WIDTH + 1), -1, dtype=torch.int32, device='cpu')
    pos_cpu = logical_positions.cpu()
    for row in range(M):
        cnt = int(pos_cpu[row]) + 1
        cnt = min(cnt, OUT_WIDTH)
        if cnt > 0:
            idx[row, :cnt] = torch.arange(cnt, dtype=torch.int32)
        idx[row, OUT_WIDTH] = cnt
    logical_indices = idx.to('musa')
    return q, k, v, block_table, logical_positions, token_to_req, gate, logical_indices


def test_case(name, q_len, num_reqs, seq_lens, block_stride=None, num_blocks=None, num_splits=8, block_n=32, num_warps=2, num_stages=2):
    q, k, v, bt, lp, t2r, gate, li = make_inputs(q_len, num_reqs, seq_lens, block_stride, seed=hash(name)&0xffff, num_blocks=num_blocks)
    M = q.shape[0]
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q, k, v, li, bt, t2r, False, ref, output_gate=gate)
    out = torch.empty_like(q)
    qsa_shared_kv_attention(q, k, v, bt, lp, gate, out, q_len=q_len, num_splits=num_splits, block_n=block_n, num_warps=num_warps, num_stages=num_stages)
    torch.musa.synchronize()
    diff = (out.float() - ref.float()).abs()
    max_abs = diff.max().item()
    rel = (diff / ref.float().abs().clamp_min(1e-6)).max().item()
    denom = ref.float().abs().mean().clamp_min(1e-6).item()
    # also check invalid rows? all rows valid; compare finite
    print(f"[{name}] q={q_len} reqs={num_reqs} M={M} max_abs={max_abs:.6e} max_rel={rel:.6e} ref_mean_abs={denom:.4e} has_nan={torch.isnan(out).any().item()}", flush=True)
    del q,k,v,bt,lp,t2r,gate,li,ref,out
    return max_abs


if __name__ == '__main__':
    torch.musa.set_device(0)
    max_err = 0.0
    seqs64 = [256 + (i * 12) % (1024 - 256 + 1) for i in range(64)]
    max_err = max(max_err, test_case('q3_compact', 3, 64, seqs64))
    max_err = max(max_err, test_case('q4_compact', 4, 64, seqs64))
    max_err = max(max_err, test_case('q2_compact', 2, 32, seqs64[:32]))
    max_err = max(max_err, test_case('q5_compact', 5, 32, seqs64[:32]))
    # edge valid lengths
    edge = [1, 2, 3, 4, 5, 255, 256, 543, 544, 545, 1087, 1088, 1089, 1024, 1023, 1022]
    max_err = max(max_err, test_case('q3_edges', 3, len(edge), edge))
    max_err = max(max_err, test_case('q4_edges', 4, len(edge), edge))
    # max 2048 (4 pages)
    max_err = max(max_err, test_case('q3_2048', 3, 8, [2048, 2047, 1633, 1632, 1536, 1089, 1024, 544]))
    # single split path
    max_err = max(max_err, test_case('q3_split1', 3, 16, seqs64[:16], num_splits=1))
    # block_n=32 and 128
    max_err = max(max_err, test_case('q3_bn32', 3, 16, seqs64[:16], block_n=32))
    # actual runtime large block stride (use small blocks to stay <512MB)
    max_err = max(max_err, test_case('q3_bigstride', 3, 4, [700, 1024, 300, 544], block_stride=3255296, num_blocks=8))
    print(f"ALL MAX_ABS={max_err:.6e}")
